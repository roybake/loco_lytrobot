"""Checkpointed training using the repository's AMPJax/PPOJax algorithms."""
import argparse
import json
import os
from pathlib import Path
import time

# Set before the first JAX import, allowing coexistence with other GPU jobs.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import numpy as np
from omegaconf import OmegaConf

from loco_mujoco.algorithms import AMPJax, PPOJax
from .env import LYTRobot, MjxLYTRobot
from .model import PROJECT_ROOT
from .motion import save_audit
from .checkpoints import resolve_checkpoint
from .tracking import TrainingTracker
from .progress import TrainingProgress


def bind_agent_state(state, conf):
    """Keep optimizer values while making static callables stable across chunks."""
    state = state.replace(train_state=state.train_state.replace(apply_fn=conf.network.apply, tx=conf.tx))
    if hasattr(state, "disc_train_state"):
        state = state.replace(disc_train_state=state.disc_train_state.replace(
            apply_fn=conf.discriminator.apply, tx=conf.disc_tx))
    return state


CONFIG_DIR = PROJECT_ROOT / "configs"


def load_config(name, overrides=()):
    path = Path(name)
    if not path.is_file():
        path = CONFIG_DIR / (name if name.endswith(".yaml") else name + ".yaml")
    config = OmegaConf.merge(OmegaConf.load(CONFIG_DIR / "base.yaml"), OmegaConf.load(path),
                             OmegaConf.from_dotlist(list(overrides)))
    if config.algorithm not in ("amp", "deepmimic") or config.environment.task != config.algorithm:
        raise ValueError("algorithm and environment.task must both be amp or both deepmimic")
    e = config.experiment
    batch = int(e.num_envs)*int(e.num_steps)
    if min(e.num_envs, e.num_steps, e.num_minibatches, e.update_epochs, config.checkpoint_updates) < 1:
        raise ValueError("Training batch/checkpoint dimensions must be positive")
    if batch % e.num_minibatches or e.total_timesteps < batch:
        raise ValueError("Rollout batch must divide into minibatches; total_timesteps must cover one rollout")
    return config


def observation_contract(env):
    sensor = env.obs_container["sensors"]
    return {"imu_names": list(sensor.imu_names), "history_steps": sensor.history_steps,
            "frame_dim": sensor.frame_dim, "actor_dim": sensor.dim,
            "full_observation_dim": env.info.observation_space.shape[0],
            "actuator_names": [env.model.actuator(i).name for i in range(env.model.nu)],
            "control_ranges": env.model.actuator_ctrlrange.tolist(), "dt": env.dt,
            "task": env.task, "actor_indices": env.obs_container.get_obs_ind_by_group("actor").tolist(),
            "critic_indices": env.obs_container.get_obs_ind_by_group("critic").tolist(),
            "discriminator_indices": env.obs_container.get_obs_ind_by_group("discriminator").tolist()}


def run(config, output, dry_run=False, resume=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, output / "config.yaml")
    devices = jax.devices()
    print(f"[设备] JAX backend={jax.default_backend()}；"
          f"{', '.join(device.device_kind for device in devices)}", flush=True)
    cls = LYTRobot if dry_run else MjxLYTRobot
    env = cls(**OmegaConf.to_container(config.environment, resolve=True), headless=True)
    save_audit(env.reference_audit, output / "reference_audit.json")
    contract = observation_contract(env)
    (output / "observation_contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    projected = [r["terrain"] for r in env.reference_audit["clips"] if r["projected"]]
    print(f"{config.algorithm}: {contract['actor_dim']} actor inputs, {len(contract['actuator_names'])} tendon outputs, dt={env.dt}", flush=True)
    if projected:
        print(f"Reference projected to physical joint limits: {projected}; inspect {output / 'reference_audit.json'}", flush=True)
    if dry_run:
        obs = env.reset(jax.random.PRNGKey(config.seed))
        for _ in range(5):
            obs, reward, absorbing, done, _ = env.step(np.zeros(env.model.nu))
            if not np.isfinite(obs).all() or not np.isfinite(reward):
                raise RuntimeError("Nonfinite sensor observation or reward")
            if done:
                obs = env.reset()
        print("CPU reset/step and motion audit passed", flush=True)
        return
    algorithm = AMPJax if config.algorithm == "amp" else PPOJax
    state = None
    rollout_state = None
    completed = 0
    if resume:
        resume = resolve_checkpoint(resume)
        old_conf, state = algorithm.load_agent(resume)
        old_env = LYTRobot(**OmegaConf.to_container(old_conf.config.environment, resolve=True), headless=True)
        if observation_contract(old_env) != contract or old_conf.config.experiment.hidden_layers != config.experiment.hidden_layers:
            raise ValueError("Checkpoint observation/action/network contract differs from requested configuration")
        if (not np.array_equal(np.asarray(old_conf.network.actor_obs_ind), contract["actor_indices"])
                or not np.array_equal(np.asarray(old_conf.network.critic_obs_ind), contract["critic_indices"])):
            raise ValueError("Checkpoint network observation indices differ from the current environment")
        progress = Path(resume).parent / "progress.json"
        if progress.exists():
            completed = int(json.loads(progress.read_text())["completed_timesteps"])
    dataset = env.create_dataset() if config.algorithm == "amp" else None
    batch = int(config.experiment.num_envs)*int(config.experiment.num_steps)
    total_updates = int(config.experiment.total_timesteps)//batch
    completed_updates = completed//batch
    if completed_updates >= total_updates:
        print("Requested total_timesteps already reached by checkpoint", flush=True)
        return
    with TrainingTracker(config, output, contract, resume=resume is not None) as tracker:
        start = time.monotonic()
        configs, executables = {}, {}
        progress = TrainingProgress(tracker, output, batch, total_updates,
                                    int(config.get("console_interval_updates", 10)))
        print(f"[计划] {config.experiment.num_envs} 个并行环境，每次 PPO 更新 {batch:,} 步；"
              f"每 {config.checkpoint_updates} 次更新保存检查点", flush=True)
        with progress:
            while completed_updates < total_updates:
                first_update = completed_updates
                chunk = min(int(config.checkpoint_updates), total_updates-completed_updates)
                chunk_config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
                chunk_config.experiment.total_timesteps = chunk*batch
                if config.experiment.anneal_lr:
                    # Resumed optimizer counts span all chunks, so use the full-run
                    # progress instead of restarting a short annealing schedule.
                    fraction = 1-completed_updates/total_updates
                    chunk_config.experiment.lr = config.experiment.lr*fraction
                    chunk_config.experiment.disc_lr = config.experiment.disc_lr*fraction
                    chunk_config.experiment.anneal_lr = False
                signature = (chunk, float(chunk_config.experiment.lr), float(chunk_config.experiment.disc_lr))
                if signature not in configs:
                    conf = algorithm.init_agent_conf(env, chunk_config)
                    if dataset is not None:
                        conf = conf.add_expert_dataset(dataset)
                    configs[signature] = conf
                conf = configs[signature]
                key = jax.random.fold_in(jax.random.PRNGKey(config.seed), completed_updates)
                progress.begin_chunk(first_update, chunk)
                if state is None:
                    slot, args = (signature, "start"), (key,)
                else:
                    state = bind_agent_state(state, conf)
                    slot = (signature, "resume", rollout_state is not None)
                    args = (key, state, rollout_state)
                if slot not in executables:
                    progress.set_phase("JAX 追踪与编译训练函数，首次可能需要几分钟")
                    compile_started = time.monotonic()
                    builder = algorithm.build_train_fn if state is None else algorithm.build_resume_train_fn
                    function = jax.jit(builder(env, conf, progress_callback=progress.on_update))
                    executables[slot] = function.lower(*args).compile()
                    print(f"[编译完成] 本次耗时 {time.monotonic()-compile_started:.1f}s", flush=True)
                progress.set_phase(f"执行 {chunk} 次 PPO 更新，计算设备 {jax.default_backend()}")
                result = executables[slot](*args)
                state = jax.block_until_ready(result["agent_state"])
                rollout_state = result["rollout_state"]
                jax.effects_barrier()
                if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(state.train_state.params)):
                    raise RuntimeError("Nonfinite policy parameters; checkpoint not overwritten")
                completed_updates += chunk
                checkpoint = output / f"step_{completed_updates*batch:012d}"
                checkpoint.mkdir(exist_ok=True)
                progress.set_phase("保存检查点")
                # Keep the complete recipe in checkpoint metadata for evaluation/resume.
                from dataclasses import replace
                saved_conf = replace(conf, config=OmegaConf.create(OmegaConf.to_container(config, resolve=True)))
                path = algorithm.save_agent(checkpoint, saved_conf, state)
                progress_data = {"completed_timesteps": completed_updates*batch, "seed": int(config.seed),
                                 "checkpoint": str(path), "elapsed_seconds": time.monotonic()-start}
                for folder in (checkpoint, output):
                    (folder / "progress.json").write_text(json.dumps(progress_data, indent=2) + "\n")
                with (output / "metrics.jsonl").open("a") as stream:
                    metrics = result["training_metrics"]
                    def finite_mean(values):
                        values = np.asarray(values)
                        finite = values[np.isfinite(values)]
                        return float(finite.mean()) if finite.size else None
                    record = {**progress_data, "episode_return": finite_mean(metrics.mean_episode_return),
                              "episode_length": finite_mean(metrics.mean_episode_length)}
                    if config.algorithm == "amp":
                        record["discriminator_policy"] = float(np.mean(np.asarray(metrics.discriminator_output_policy)))
                        record["discriminator_expert"] = float(np.mean(np.asarray(metrics.discriminator_output_expert)))
                    stream.write(json.dumps(record) + "\n")
                tracker.log_checkpoint(path, completed_updates*batch)
                print(f"{completed_updates*batch:,}/{total_updates*batch:,} steps; checkpoint {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="amp")
    parser.add_argument("--output", default="runs/lytrobot")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run four tiny JAX updates, including repeated resume/JIT reuse")
    parser.add_argument("--resume")
    args, overrides = parser.parse_known_args()
    config = load_config(args.config, overrides)
    if args.smoke:
        config = OmegaConf.merge(config, {"checkpoint_updates": 1, "environment": {"horizon": 8,
                                 "randomization": {"enabled": False}}, "experiment": {
                                 "num_envs": 2, "num_steps": 4, "total_timesteps": 32,
                                 "num_minibatches": 1, "hidden_layers": [32, 32], "update_epochs": 1,
                                 "disc_minibatch_size": 4, "n_disc_epochs": 1}})
    run(config, args.output, args.dry_run, args.resume)


if __name__ == "__main__":
    main()
