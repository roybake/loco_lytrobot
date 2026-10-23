"""Checkpointed training using the repository's AMPJax/PPOJax algorithms."""
import argparse
from collections import deque
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

# Set before the first JAX import, allowing coexistence with other GPU jobs.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import numpy as np
from omegaconf import OmegaConf

from loco_mujoco.algorithms import AMPJax, PPOJax
from .env import LYTRobot, MjxLYTRobot
from .amp import LYTReferenceAMPJax, LYTWalkingAMPJax
from .model import PROJECT_ROOT
from .motion import save_audit
from .checkpoints import (ACTIVATIONS, checkpoint_run_directory, create_run_directory,
                          load_checkpoint, mean_episode_return, read_pt, resolve_checkpoint, save_checkpoint)
from .tracking import TrainingTracker, reward_breakdown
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
    return validate_config(config)


def validate_config(config):
    if config.algorithm not in ("amp", "deepmimic") or config.environment.task != config.algorithm:
        raise ValueError("algorithm and environment.task must both be amp or both deepmimic")
    e = config.experiment
    batch = int(e.num_envs)*int(e.num_steps)
    if min(e.num_envs, e.num_steps, e.num_minibatches, e.update_epochs, config.checkpoint_updates) < 1:
        raise ValueError("Training batch/checkpoint dimensions must be positive")
    if batch % e.num_minibatches or e.total_timesteps < batch:
        raise ValueError("Rollout batch must divide into minibatches; total_timesteps must cover one rollout")
    if config.environment.get("student_policy", False) and e.num_envs % e.num_minibatches:
        raise ValueError("Recurrent PPO minibatches must divide num_envs to preserve complete time sequences")
    if config.environment.get("student_policy", False) and e.activation != "elu":
        raise ValueError("The lytrobot-amp student architecture uses ELU hidden layers")
    if e.activation not in ACTIVATIONS:
        raise ValueError(f"PT/ONNX export supports activations: {', '.join(ACTIVATIONS)}")
    config.control_frequency_hz = float(config.get("control_frequency_hz", 100))
    if not np.isfinite(config.control_frequency_hz) or config.control_frequency_hz <= 0:
        raise ValueError("control_frequency_hz must be finite and positive")
    dt = float(config.environment.timestep)*int(config.environment.n_substeps)
    if not np.isclose(dt, 1/config.control_frequency_hz, rtol=0, atol=1e-12):
        raise ValueError("environment.timestep * environment.n_substeps must match "
                         f"control_frequency_hz={config.control_frequency_hz:g} (dt={1/config.control_frequency_hz:g}s)")
    return config


def observation_contract(env):
    sensor = env.obs_container["sensors"]
    controller = env._control_func
    reference_hash = (hashlib.sha256(np.asarray(env.reference_tendon_commands, dtype="<f4").tobytes()).hexdigest()
                      if controller.mode == "reference_length_residual" else None)
    contract = {"imu_names": list(sensor.imu_names), "history_steps": sensor.history_steps,
            "frame_dim": sensor.frame_dim, "actor_dim": len(env.obs_container.get_obs_ind_by_group("actor")),
            "full_observation_dim": env.info.observation_space.shape[0],
            "actuator_names": [env.model.actuator(i).name for i in range(env.model.nu)],
            "control_ranges": env.model.actuator_ctrlrange.tolist(), "dt": env.dt,
            "control_mode": controller.mode,
            "residual_scale_m": controller.residual_scale.tolist()
                                if controller.mode == "reference_length_residual" else None,
            "reference_commands_sha256": reference_hash,
            "include_tendon_velocity": sensor.include_tendon_velocity,
            "tendon_velocity_scale": sensor.tendon_velocity_scale,
            "tendon_velocity_filter_alpha": sensor.tendon_velocity_filter_alpha,
            "frame_order": ["imu", "tendon_lengths"]
                           +(["tendon_velocity"] if sensor.include_tendon_velocity else [])
                           +["previous_applied_action", "command"],
            "control_smoothing": controller.smoothing,
            "max_length_rate_m_s": controller.max_length_rate,
            "dynamics": {
                "integrator": int(env.model.opt.integrator),
                "force_ranges": env.model.actuator_forcerange.tolist(),
                "actuator_gainprm": env.model.actuator_gainprm.tolist(),
                "actuator_biasprm": env.model.actuator_biasprm.tolist(),
                "joint_ranges": env.model.jnt_range.tolist(),
                "joint_reference": env.model.qpos0.tolist(),
                "joint_stiffness": env.model.jnt_stiffness.tolist(),
                "dof_damping": env.model.dof_damping.tolist(),
                "dof_armature": env.model.dof_armature.tolist(),
            },
            "control_frequency_hz": 1/env.dt,
            "task": env.task, "actor_indices": env.obs_container.get_obs_ind_by_group("actor").tolist(),
            "critic_indices": env.obs_container.get_obs_ind_by_group(
                "student_context" if env.student_policy else "critic").tolist(),
            "discriminator_indices": env.obs_container.get_obs_ind_by_group("discriminator").tolist()}
    if env.student_policy:
        contract.update({"recurrent": True,
                         "include_tendon_velocity": True,
                         "tendon_velocity_scale": sensor.tendon_velocity_scale,
                         "tendon_velocity_filter_alpha": sensor.tendon_velocity_filter_alpha,
                         "frame_order": ["imu", "tendon_lengths", "tendon_velocity", "previous_action", "gait_command"],
                         "gait_lookahead_seconds": [0.0, 0.1, 0.2],
                         "reference_commands_sha256": hashlib.sha256(
                             env._reward_function.reference_tendon_commands.astype("<f4").tobytes()).hexdigest()})
    if env.walking_commands is not None:
        contract["walking_commands"] = {
            "speed_range_m_s": [0.6, 1.28], "max_yaw_rate_rad_s": env.walking_commands["max_yaw_rate"],
            "reference_speed_m_s": env.reference_speed,
            "gait_frames": int(env.th.len_trajectory(0)),
            "frame_command": ["speed/3", "yaw_rate_rad_s", "sin(heading_error)",
                              "cos(heading_error)", "sin(gait_phase)", "cos(gait_phase)",
                              "next_reference_tendon_commands_normalized[14]"],
            "phase_units": "reference_frames",
            "phase_advance": "speed/reference_speed per control step",
            "reference_interpolation": "linear_cyclic",
            "heading_input": "root IMU heading estimate in radians, in the command heading frame",
            "amp_heading_invariant": True}
    return contract


def weighted_mean(values, counts):
    values, counts = np.asarray(values, dtype=float), np.asarray(counts, dtype=float)
    valid = np.isfinite(values) & (counts > 0)
    return float(np.average(values[valid], weights=counts[valid])) if valid.any() else None


def run(config, output=None, dry_run=False, resume=None):
    resume = resolve_checkpoint(resume) if resume else None
    output = create_run_directory(config, output)
    print(f"[训练目录] {output}", flush=True)
    OmegaConf.save(config, output / "config.yaml")
    devices = jax.devices()
    print(f"[设备] JAX backend={jax.default_backend()}；"
          f"{', '.join(device.device_kind for device in devices)}", flush=True)
    env_params = OmegaConf.to_container(config.environment, resolve=True)
    env = (LYTRobot(**env_params, headless=True) if dry_run else
           MjxLYTRobot(**env_params, headless=True, n_envs=int(config.experiment.num_envs)))
    if not dry_run:
        print(f"[仿真] MJX-{env.sys.impl.value}；"
              "图模式 WARP_STAGED_EX；"
              f"接触容量按 {config.experiment.num_envs} 个并行环境分配", flush=True)
    save_audit(env.reference_audit, output / "reference_audit.json")
    contract = observation_contract(env)
    (output / "observation_contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    if env.task == "deepmimic":
        np.savez(output / "control_reference.npz", commands_m=env.reference_tendon_commands,
                 clock_features=env.obs_container["clock"].reference_features(env))
    elif env.walking_commands is not None:
        np.savez(output / "control_reference.npz", commands_m=env.reference_tendon_commands)
    if env.student_policy:
        np.savez(output / "control_reference.npz", normalized_commands=env._reward_function.reference_tendon_commands)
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
        return output
    algorithm = AMPJax if config.algorithm == "amp" else PPOJax
    if config.algorithm == "amp" and config.environment.get("reward_type") == "LYTReferenceReward":
        algorithm = LYTReferenceAMPJax
    elif config.algorithm == "amp" and env.walking_commands is not None:
        algorithm = LYTWalkingAMPJax
    state = None
    rollout_state = None
    resume_rng = None
    completed = 0
    best_score = None
    if resume:
        old_conf, state, saved_progress = load_checkpoint(resume)
        if old_conf.config.algorithm != config.algorithm:
            raise ValueError("Checkpoint algorithm differs from requested configuration")
        if saved_progress.get("observation_contract") != contract:
            raise ValueError("Checkpoint robot/observation/action contract differs from the current model; "
                             "start a new training run")
        if (old_conf.config.experiment.hidden_layers != config.experiment.hidden_layers
                or old_conf.config.experiment.activation != config.experiment.activation):
            raise ValueError("Checkpoint observation/action/network contract differs from requested configuration")
        if (not np.array_equal(np.asarray(old_conf.network.actor_obs_ind), contract["actor_indices"])
                or not np.array_equal(np.asarray(old_conf.network.critic_obs_ind), contract["critic_indices"])):
            raise ValueError("Checkpoint network observation indices differ from the current environment")
        completed = int(saved_progress.get("completed_timesteps", 0))
        resume_rng = saved_progress.get("rng")
        previous_tracking = checkpoint_run_directory(resume) / "wandb_run.json"
        if previous_tracking.is_file() and old_conf.config.environment == config.environment:
            shutil.copy2(previous_tracking, output / "wandb_run.json")
        previous_best = checkpoint_run_directory(resume) / "best.pt"
        if previous_best.is_file():
            best_data = read_pt(previous_best)
            if (best_data["algorithm"] == config.algorithm
                    and best_data["config"]["environment"] == OmegaConf.to_container(config.environment, resolve=True)):
                import torch
                best_score = best_data["metadata"].get("episode_return")
                best_data["metadata"]["checkpoint"] = str(output / "best.pt")
                torch.save(best_data, output / "best.pt")
                for name in ("best.onnx", "best_config.yaml"):
                    source = previous_best.parent / name
                    if source.is_file():
                        shutil.copy2(source, output / name)
                del best_data
    dataset = env.create_dataset() if config.algorithm == "amp" else None
    batch = int(config.experiment.num_envs)*int(config.experiment.num_steps)
    # Changing rollout size on resume must preserve every checkpointed step.
    completed_updates, timestep_offset = divmod(completed, batch)
    total_updates = (int(config.experiment.total_timesteps)-timestep_offset)//batch
    if completed_updates >= total_updates:
        print("Requested total_timesteps already reached by checkpoint", flush=True)
        return output
    with TrainingTracker(config, output, contract, resume=resume is not None,
                         timestep_offset=timestep_offset) as tracker:
        start = time.monotonic()
        conf = executable = None
        conf_signature = executable_slot = None
        # A single rollout only sees the episodes that happen to end inside it,
        # so its mean return jumps with the episode-length mix. Report and
        # select checkpoints by the episode-weighted average of recent updates.
        average_window = int(config.get("wandb", {}).get("smoothing_window_updates", 20))
        recent = deque(maxlen=average_window)
        progress = TrainingProgress(tracker, output, batch, total_updates,
                                    int(config.get("console_interval_updates", 10)),
                                    timestep_offset=timestep_offset, average_window=average_window)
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
                if signature != conf_signature:
                    conf = algorithm.init_agent_conf(env, chunk_config)
                    if dataset is not None:
                        conf = conf.add_expert_dataset(dataset)
                    conf_signature = signature
                key = jax.random.fold_in(jax.random.PRNGKey(config.seed), completed_updates)
                if rollout_state is None and resume_rng is not None:
                    key = jax.numpy.asarray(resume_rng)
                progress.begin_chunk(first_update, chunk)
                if state is None:
                    slot, args = (signature, "start"), (key,)
                else:
                    state = bind_agent_state(state, conf)
                    slot = (signature, "resume", rollout_state is not None)
                    args = (key, state, rollout_state)
                if slot != executable_slot:
                    progress.set_phase("JAX 追踪与编译训练函数，首次可能需要几分钟")
                    compile_started = time.monotonic()
                    # Startup, restart and previous learning-rate variants are
                    # never needed again. Release them before compiling the next
                    # variant so host memory cannot grow with checkpoint count.
                    executable = None
                    gc.collect()
                    builder = algorithm.build_train_fn if state is None else algorithm.build_resume_train_fn
                    function = jax.jit(builder(env, conf, progress_callback=progress.on_update))
                    executable = function.lower(*args).compile()
                    executable_slot = slot
                    del function
                    print(f"[编译完成] 本次耗时 {time.monotonic()-compile_started:.1f}s", flush=True)
                progress.set_phase(f"执行 {chunk} 次 PPO 更新，计算设备 {jax.default_backend()}")
                result = executable(*args)
                state = jax.block_until_ready(result["agent_state"])
                rollout_state = result["rollout_state"]
                jax.effects_barrier()
                if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(state.train_state.params)):
                    raise RuntimeError("Nonfinite policy parameters; checkpoint not overwritten")
                completed_updates += chunk
                completed_timesteps = timestep_offset+completed_updates*batch
                progress.set_phase("保存检查点")
                metrics = result["training_metrics"]
                chunk_return = weighted_mean(metrics.mean_episode_return, metrics.completed_episodes)
                recent.extend(zip(np.atleast_1d(np.asarray(metrics.mean_episode_return)),
                                  np.atleast_1d(np.asarray(metrics.mean_episode_length)),
                                  np.atleast_1d(np.asarray(metrics.completed_episodes))))
                returns, lengths, counts = (np.asarray(column) for column in zip(*recent))
                score = mean_episode_return(SimpleNamespace(mean_episode_return=returns, completed_episodes=counts))
                is_best = (not (output / "best.pt").exists()
                           or (score is not None and (best_score is None or score > best_score)))
                if is_best:
                    best_score = score
                path = output / "latest.pt"
                progress_data = {"completed_timesteps": completed_timesteps, "seed": int(config.seed),
                                 "checkpoint": str(path), "elapsed_seconds": time.monotonic()-start,
                                 "episode_return": score, "best_episode_return": best_score,
                                 "resume_from": str(resume) if resume else None}
                checkpoint_metadata = {**progress_data, "rng": np.asarray(rollout_state.rng)}
                save_checkpoint(output, "latest", algorithm, conf, state, config, contract, checkpoint_metadata)
                if is_best:
                    save_checkpoint(output, "best", algorithm, conf, state, config, contract, checkpoint_metadata)
                    score_text = f"{score:.3f}" if score is not None else "等待完整回合"
                    print(f"[最佳模型] 回报 {score_text}；{output / 'best.pt'}", flush=True)
                temporary = output / "progress.tmp"
                temporary.write_text(json.dumps(progress_data, indent=2) + "\n")
                temporary.replace(output / "progress.json")
                with (output / "metrics.jsonl").open("a") as stream:
                    # episode_return/episode_length: averages over the last
                    # average_window updates; *_chunk: this checkpoint only.
                    record = {**progress_data, "episode_length": weighted_mean(lengths, counts),
                              "average_window_updates": len(recent),
                              "episode_return_chunk": chunk_return,
                              "episode_length_chunk": weighted_mean(metrics.mean_episode_length,
                                                                    metrics.completed_episodes),
                              "completed_episodes": int(np.sum(metrics.completed_episodes)),
                              "step_reward": float(np.mean(np.asarray(metrics.mean_step_reward)))}
                    if config.algorithm == "amp":
                        record["discriminator_policy"] = float(np.mean(np.asarray(metrics.discriminator_output_policy)))
                        record["discriminator_expert"] = float(np.mean(np.asarray(metrics.discriminator_output_expert)))
                        record.update(reward_breakdown(record["step_reward"],
                            np.mean(np.asarray(metrics.mean_amp_reward)), config.experiment))
                    stream.write(json.dumps(record) + "\n")
                tracker.log_checkpoint(path, completed_timesteps)
                print(f"{completed_timesteps:,}/{timestep_offset+total_updates*batch:,} steps; checkpoint {path}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Training profile; defaults to checkpoint config on resume, otherwise deepmimic")
    parser.add_argument("--output", help="Task folder; each invocation creates a timestamped child")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run four tiny JAX updates, including repeated resume/JIT reuse")
    parser.add_argument("--resume")
    args, overrides = parser.parse_known_args()
    if args.resume and args.config is None:
        conf, _, metadata = load_checkpoint(args.resume)
        recipe = OmegaConf.create(metadata.get("training_config", OmegaConf.to_container(conf.config, resolve=True)))
        config = validate_config(OmegaConf.merge(recipe, OmegaConf.from_dotlist(list(overrides))))
    else:
        config = load_config(args.config or "deepmimic", overrides)
    if args.smoke:
        config = OmegaConf.merge(config, {"checkpoint_updates": 1, "environment": {"horizon": 8,
                                 "randomization": {"enabled": False}}, "experiment": {
                                 "num_envs": 2, "num_steps": 4, "total_timesteps": 32,
                                 "num_minibatches": 1, "hidden_layers": [32, 32], "update_epochs": 1,
                                 "disc_minibatch_size": 4, "n_disc_epochs": 1}})
    run(config, args.output, args.dry_run, args.resume)


if __name__ == "__main__":
    main()
