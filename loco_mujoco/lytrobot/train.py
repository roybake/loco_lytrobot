"""Checkpointed LYT training with AMP and DeepMimic."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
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
import warp as wp
from omegaconf import OmegaConf

from loco_mujoco.algorithms import AMPJax, PPOJax
from .env import LYTRobot, MjxLYTRobot
from .amp import LYTCommandAMPJax, LYTReferenceAMPJax, LYTWalkingAMPJax
from .model import PROJECT_ROOT
from .motion import save_audit
from .checkpoints import (ACTIVATIONS, checkpoint_run_directory, create_run_directory,
                          load_checkpoint, mean_episode_return, read_pt, resolve_checkpoint, save_checkpoint)
from .command_checkpoints import CommandCheckpoints
from .command_config import set_checkpoint_timing
from .tracking import TrainingTracker, ppo_breakdown, reward_breakdown, terrain_summary
from .progress import TrainingProgress
from .walking import STANDING_TRANSITION_SPEED


def bind_agent_state(state, conf):
    """Keep optimizer values while making static callables stable across chunks."""
    params = dict(state.train_state.params)
    params["log_std"] = jax.numpy.clip(params["log_std"], jax.numpy.log(conf.network.min_action_std),
                                     jax.numpy.log(conf.network.max_action_std))
    state = state.replace(train_state=state.train_state.replace(
        params=params, apply_fn=conf.network.apply, tx=conf.tx))
    if hasattr(state, "disc_train_state"):
        state = state.replace(disc_train_state=state.disc_train_state.replace(
            apply_fn=conf.discriminator.apply, tx=conf.disc_tx))
    return state


CONFIG_DIR = PROJECT_ROOT / "configs"


def load_config(name, overrides=()):
    path = Path(name)
    if not path.is_file():
        path = CONFIG_DIR / (name if name.endswith(".yaml") else name + ".yaml")
    profile = OmegaConf.load(path)
    parent = profile.pop("extends", None)
    config = OmegaConf.merge(OmegaConf.load(CONFIG_DIR / "base.yaml"),
                             OmegaConf.load(path.parent / parent) if parent else {},
                             profile, OmegaConf.from_dotlist(list(overrides)))
    if config.environment.reference.get("recorded_commands", False):
        speeds = []
        for source in config.environment.reference.expert_paths:
            source = Path(source)
            if not source.is_absolute():
                source = PROJECT_ROOT / source
            if source.stem in ("B3_walk", "walk_1p0_straight"):
                with np.load(source) as clip:
                    xy = clip["qpos"][:, :2].astype(float)
                    duration = (len(xy)-1)/float(clip["frequency"])
                    speeds.append(float(np.linalg.norm(xy[-1]-xy[0]))/duration)
        if not speeds:
            raise ValueError("Command AMP expert_paths must contain a straight walking clip")
        maximum = max(speeds)
        config.environment.walking_commands.walking_speed_range[1] = maximum
        config.environment.walking_commands.max_turn_speed = maximum
        config.environment.sensors.speed_range[1] = maximum
        config.environment.target_speed = min(config.environment.target_speed, maximum)
    return validate_config(config)


def validate_config(config):
    if config.algorithm not in ("amp", "deepmimic") or config.environment.task != config.algorithm:
        raise ValueError("Use task=amp for AMP and task=deepmimic for DeepMimic")
    e = config.experiment
    if "amp_reward_weight" in e:
        weight = float(e.amp_reward_weight)
        if config.algorithm != "amp" or not np.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError("amp_reward_weight requires algorithm=amp and a finite value in [0, 1]")
        e.proportion_env_reward = 1.0-weight
    normalization = e.get("reward_normalization", "none")
    if normalization not in ("none", "mean_abs"):
        raise ValueError("reward_normalization must be none or mean_abs")
    if normalization == "mean_abs":
        if config.algorithm != "amp" or e.normalize_env:
            raise ValueError("Task/AMP mean_abs normalization requires algorithm=amp and normalize_env=false")
        if float(e.get("amp_reward_coef", 1.0)) != 1.0:
            raise ValueError("With mean_abs normalization, use amp_reward_weight instead of amp_reward_coef")
    batch = int(e.num_envs)*int(e.num_steps)
    interval = config.checkpoint_interval if config.environment.reference.get("recorded_commands") else config.checkpoint_updates
    if min(e.num_envs, e.num_steps, e.num_minibatches, e.update_epochs, interval) < 1:
        raise ValueError("Training batch/checkpoint dimensions must be positive")
    if batch % e.num_minibatches or e.total_timesteps < batch:
        raise ValueError("Rollout batch must divide into minibatches; total_timesteps must cover one rollout")
    if config.environment.reference.get("recorded_commands", False):
        for field in ("disc_minibatch_size", "n_disc_epochs", "amp_replay_buffer_size"):
            value = e[field]
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{field} must be a positive integer")
        if e.disc_minibatch_size < 2 or e.amp_replay_buffer_size <= batch:
            raise ValueError("AMP needs discriminator minibatches >= 2 and a replay pool larger than one rollout")
        if normalization != "none":
            raise ValueError("Command AMP requires reward_normalization=none")
        if not np.isfinite(e.task_reward_scale) or e.task_reward_scale <= 0:
            raise ValueError("task_reward_scale must be finite and positive")
        if config.environment.walking_commands.initial_stand_time <= 0:
            raise ValueError("Autonomous command AMP starts with a standing hold")
    target_kl = e.get("target_kl", None)
    if config.algorithm == "amp" and target_kl is not None and (
            not np.isfinite(target_kl) or target_kl < 0):
        raise ValueError("AMP target_kl must be null, zero (disabled), or positive")
    if config.environment.get("student_policy", False) and e.num_envs % e.num_minibatches:
        raise ValueError("Recurrent PPO minibatches must divide num_envs to preserve complete time sequences")
    if config.environment.get("student_policy", False) and e.activation != "elu":
        raise ValueError("The lytrobot-amp student architecture uses ELU hidden layers")
    if e.activation not in ACTIVATIONS:
        raise ValueError(f"PT/ONNX export supports activations: {', '.join(ACTIVATIONS)}")
    if (not np.isfinite([e.min_action_std, e.init_std, e.max_action_std]).all()
            or not 0 < e.min_action_std <= e.init_std <= e.max_action_std):
        raise ValueError("Require 0 < min_action_std <= init_std <= max_action_std")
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
    reference_hash = None
    if controller.mode == "reference_length_residual":
        reference_commands = (env.walking_reference_commands if env.walking_commands is not None
                              else env.reference_tendon_commands)
        reference_hash = hashlib.sha256(np.asarray(reference_commands, dtype="<f4").tobytes()).hexdigest()
    contract = {"imu_names": list(sensor.imu_names), "history_steps": sensor.history_steps,
            "frame_dim": sensor.frame_dim, "actor_dim": len(env.obs_container.get_obs_ind_by_group("actor")),
            "full_observation_dim": env.info.observation_space.shape[0],
            "actuator_names": [env.model.actuator(i).name for i in range(env.model.nu)],
            "control_ranges": env.model.actuator_ctrlrange.tolist(), "dt": env.dt,
            "control_mode": controller.mode,
            "actor_output_activation": "tanh",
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
            "max_length_rate_m_s": controller.length_rates.tolist(),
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
    if env.reference_config.get("recorded_commands", False):
        if not np.array_equal(contract["actor_indices"], sensor.obs_ind):
            raise ValueError("Command AMP deployment requires the sensor history as the only actor input")
        sites = [env.model.sensor_objid[env.model.sensor(name+"acc").id] for name in sensor.imu_names]
        contract["imu_site_quat_wxyz_in_body"] = env.model.site_quat[sites].tolist()
        contract["imu_site_position_m_in_body"] = env.model.site_pos[sites].tolist()
        contract["tendon_names"] = [env.model.tendon(int(i)).name for i in sensor.tendon_ids]
    if controller.mode == "standing_length_offset":
        contract["action_offset_m"] = controller.action_offset.tolist()
        contract["action_scale_m"] = controller.action_scale.tolist()
    if "privileged" in env.obs_container:
        privileged = env.obs_container["privileged"]
        if privileged.include_walking_context:
            contract["critic_walking_context"] = {
                "fields": list(privileged.walking_context_fields),
                "indices": privileged.obs_ind[-len(privileged.walking_context_fields):].tolist(),
            }
    if env.walking_commands is not None:
        contract["walking_commands"] = {
            "speed_range_m_s": list(sensor.speed_range),
            "max_yaw_rate_rad_s": env.walking_commands["max_yaw_rate"],
            "max_turn_speed_m_s": env.walking_commands["max_turn_speed"],
            "initial_stand_time_s": env.walking_commands["initial_stand_time"],
            "initial_stand_steps": round(env.walking_commands["initial_stand_time"]/env.dt),
            "walking_speed_range_m_s": list(env.walking_commands["walking_speed_range"]),
            "acceleration_m_s2": env.walking_commands["acceleration"],
            "yaw_acceleration_rad_s2": env.walking_commands["yaw_acceleration"],
            "turn_speed_limit": "abs(yaw_rate) <= max_yaw_rate * min(speed / max_turn_speed, 1)",
            "frame_command": ["speed/3", "yaw_rate_rad_s", "sin(heading_error)",
                              "cos(heading_error)"],
            "heading_input": "root IMU heading estimate in radians, in the command heading frame",
            "amp_heading_invariant": True}
        if "turn_angle_range" in env.walking_commands:
            contract["walking_commands"]["turn_angle_range_deg"] = list(env.walking_commands["turn_angle_range"])
            contract["walking_commands"]["heading_control"] = "continuous_relative_target"
        if env.reference_config.get("recorded_commands", False):
            contract["walking_commands"].update(
                launch_steps=env.launch_steps,
                heading_input="pelvis yaw in radians, corrected for IMU mounting, in the target heading frame")
        if env._reward_function.get_name() == "LYTWalkingReward":
            contract["walking_commands"].update(
                amp_root_velocity="actual_horizontal_velocity",
                velocity_error_penalty="forward_error_over_tracking_sigma_uncapped")
    if env.walking_commands is not None and env.reference_control:
        contract["walking_commands"].update({
            "standing_transition_speed_m_s": STANDING_TRANSITION_SPEED,
            "turn_radius_m": env.turn_radius,
            "standing_commands_sha256": hashlib.sha256(
                env.standing_tendon_commands.astype("<f4").tobytes()).hexdigest(),
            "reference_speed_m_s": env.reference_speed,
            "walk_transition_time_s": env.walking_commands["walk_transition_time"],
            "walk_transition_enabled": env.walk_transition_enabled,
            "walking_start_phase": env.walking_start_phase,
            "gait_frames": int(env.th.len_trajectory(0)),
            "frame_command": ["speed/3", "yaw_rate_rad_s", "sin(heading_error)",
                              "cos(heading_error)", "sin(gait_phase)", "cos(gait_phase)",
                              "next_reference_tendon_commands_normalized[14]"],
            "phase_units": "reference_frames",
            "phase_advance": (
                "gait_speed=hypot(speed,yaw_rate*turn_radius); 0 at rest; "
                "walk_blend*max(gait_speed,standing_transition_speed)/reference_speed"
                if env.turn_radius > 0 else
                "0 at rest; walk_blend*max(speed, standing_transition_speed)/reference_speed per control step"),
            "reference_interpolation": "linear_clip_speed_and_cyclic_phase"})
        if env.reference_walking_contract is not None:
            contract["walking_commands"].update(
                stop_phases=env.walking_stop_phases.tolist(),
                phase_advance="speed cadence with double-support-aligned braking",
                reference_interpolation="joint_amplitude_then_cyclic_phase",
                reference_velocity="finite difference of consecutive commanded poses")
            for name, value in (
                    ("amp_root_velocity", "actual_minus_commanded_horizontal_velocity"),
                    ("velocity_error_penalty", "forward_error_over_tracking_sigma_uncapped")):
                if env.reference_walking_contract.get(name) == value:
                    contract["walking_commands"][name] = value
    return contract


def weighted_mean(values, counts):
    values, counts = np.asarray(values, dtype=float), np.asarray(counts, dtype=float)
    valid = np.isfinite(values) & (counts > 0)
    return float(np.average(values[valid], weights=counts[valid])) if valid.any() else None


def compatible_command_ranges(saved_contract, current_contract):
    """Allow curriculum stages to change speed and yaw-rate limits."""
    def normalized(contract):
        if contract is None:
            return None
        contract = json.loads(json.dumps(contract))
        walking = contract.get("walking_commands", {})
        walking.pop("speed_range_m_s", None)
        walking.pop("walking_speed_range_m_s", None)
        walking.pop("max_yaw_rate_rad_s", None)
        return contract
    return normalized(saved_contract) == normalized(current_contract)


def _run(config, output=None, dry_run=False, resume=None, run_dir=None, stage=None,
         stage_start=0, advance_check=None, allow_command_range_change=False):
    resume = resolve_checkpoint(resume) if resume else None
    if run_dir is None:
        output = (checkpoint_run_directory(resume) if resume and output is None
                  else create_run_directory(config, output))
    else:
        output = Path(run_dir)
    if run_dir is None:
        print(f"[训练目录] {output}", flush=True)
    devices = jax.devices()
    print(f"[设备] JAX backend={jax.default_backend()}；"
          f"{', '.join(device.device_kind for device in devices)}", flush=True)
    env_params = OmegaConf.to_container(config.environment, resolve=True)
    env_params["training"] = True
    env = (LYTRobot(**env_params, headless=True) if dry_run else
           MjxLYTRobot(**env_params, headless=True, n_envs=int(config.experiment.num_envs)))
    if not dry_run:
        impl = getattr(getattr(env.sys, "impl", None), "value", jax.default_backend())
        graph_mode = getattr(getattr(getattr(env.sys, "opt", None), "_impl", None), "graph_mode", None)
        mode = getattr(graph_mode, "name", None)
        print(f"[仿真] MJX-{impl}；" + (f"图模式 {mode}；" if mode else "")
              + f"接触容量按 {config.experiment.num_envs} 个并行环境分配", flush=True)
    contract = observation_contract(env)
    state = None
    if resume:
        old_conf, state, saved_progress = load_checkpoint(resume)
        if old_conf.config.algorithm != config.algorithm:
            raise ValueError("Checkpoint algorithm differs from requested configuration")
        if saved_progress.get("observation_contract") != contract:
            if not (allow_command_range_change
                    and compatible_command_ranges(saved_progress.get("observation_contract"), contract)):
                raise ValueError("Checkpoint robot/observation/action contract differs from the current model; "
                                 "start a new training run")
        if (any(old_conf.config.experiment.get(k) != config.experiment.get(k)
                for k in ("hidden_layers", "critic_hidden_layers", "discriminator_hidden_layers", "layer_norm"))
                or old_conf.config.experiment.activation != config.experiment.activation
                or old_conf.config.experiment.get("residual_connections", False)
                != config.experiment.get("residual_connections", False)
                or old_conf.config.experiment.get("discriminator_activation", old_conf.config.experiment.activation)
                != config.experiment.get("discriminator_activation", config.experiment.activation)):
            raise ValueError("Checkpoint observation/action/network contract differs from requested configuration")
        if (not np.array_equal(np.asarray(old_conf.network.actor_obs_ind), contract["actor_indices"])
                or not np.array_equal(np.asarray(old_conf.network.critic_obs_ind), contract["critic_indices"])):
            raise ValueError("Checkpoint network observation indices differ from the current environment")
    randomizer = getattr(env, "_domain_randomizer", None)
    completed = int(saved_progress.get("completed_timesteps", 0)) if resume else 0
    if randomizer is not None and randomizer.ramp_steps is not None:
        randomizer.set_training_progress(completed, int(config.experiment.num_envs))
    OmegaConf.save(config, output / "config.yaml")
    save_audit(env.reference_audit, output / "reference_audit.json")
    (output / "observation_contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    walking_reference = None
    if env.task == "deepmimic":
        np.savez(output / "control_reference.npz", commands_m=env.reference_tendon_commands,
                 clock_features=env.obs_container["clock"].reference_features(env))
    elif env.walking_commands is not None and env.reference_control:
        walking_reference = env.walking_reference_commands
        np.savez(output / "control_reference.npz", commands_m=walking_reference,
                 standing_commands_m=env.standing_tendon_commands)
    if env.student_policy:
        np.savez(output / "control_reference.npz", normalized_commands=env._reward_function.reference_tendon_commands)
    projected = [r["terrain"] for r in env.reference_audit["clips"] if r["projected"]]
    task_name = "DeepMimic 上下楼梯" if config.algorithm == "deepmimic" else "AMP 行走"
    print(f"[任务] {task_name} | 策略优化 PPO | 观测 {contract['actor_dim']} 维 | "
          f"肌腱输出 {len(contract['actuator_names'])} 维 | 控制频率 {1/env.dt:g} Hz", flush=True)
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
    elif config.algorithm == "amp" and config.environment.reference.get("recorded_commands", False):
        algorithm = LYTCommandAMPJax
    elif config.algorithm == "amp" and env.walking_commands is not None:
        algorithm = LYTWalkingAMPJax
    rollout_state = None
    resume_rng = None
    best_score = None
    best_policy_score = None
    command_amp = algorithm is LYTCommandAMPJax
    if resume:
        resume_rng = saved_progress.get("rng")
        previous_tracking = checkpoint_run_directory(resume) / "wandb_run.json"
        if (previous_tracking.is_file() and previous_tracking.parent != output
                and old_conf.config.environment == config.environment):
            shutil.copy2(previous_tracking, output / "wandb_run.json")
        previous_best = checkpoint_run_directory(resume) / "best.pt"
        if not command_amp and previous_best.is_file():
            best_data = read_pt(previous_best)
            if (best_data["algorithm"] == config.algorithm
                    and best_data["config"]["environment"] == OmegaConf.to_container(config.environment, resolve=True)):
                import torch
                best_score = best_data["metadata"].get("episode_return")
                saved_score = best_data["metadata"].get("policy_score")
                best_policy_score = tuple(saved_score) if saved_score is not None else None
                if previous_best.parent != output:
                    best_data["metadata"]["checkpoint"] = str(output / "best.pt")
                    torch.save(best_data, output / "best.pt")
                    for name in ("best.onnx", "best_controller.onnx", "best_config.yaml"):
                        source = previous_best.parent / name
                        if source.is_file():
                            shutil.copy2(source, output / name)
                del best_data
    dataset = env.create_dataset(jax.random.PRNGKey(config.seed)) if config.algorithm == "amp" else None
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
        cadence_updates = (config.checkpoint_interval / config.experiment.num_steps
                           if command_amp else config.checkpoint_updates)
        compiled = {}
        # Weight recent returns by the number of completed episodes.
        average_window = int(config.get("wandb", {}).get("smoothing_window_updates", 20))
        recent = deque(maxlen=average_window)
        progress = TrainingProgress(tracker, output, batch, total_updates,
                                    int(config.get("console_interval_updates", 10)),
                                    timestep_offset=timestep_offset, average_window=average_window,
                                    task_name=task_name)
        cadence = (f"每个环境每 {config.checkpoint_interval} 步，在整轮结束时" if command_amp
                   else f"每 {cadence_updates} 轮")
        print(f"[计划] 共 {total_updates:,} 轮 | 每轮 {config.experiment.num_envs:,} 个环境 × "
              f"{config.experiment.num_steps} 步 = {batch:,} 步 | {cadence}保存检查点", flush=True)
        with progress, ThreadPoolExecutor(max_workers=1) as pool:
            selection = CommandCheckpoints(env, tracker, pool) if command_amp else None
            if selection and resume:
                selection.restore(resume, completed)
            while completed_updates < total_updates:
                first_update = completed_updates
                remaining = total_updates - first_update
                if selection:
                    chunk, randomization_stage, stage_end = selection.next_save(
                        timestep_offset + first_update * batch, batch, remaining)
                    chunk_end = timestep_offset + (first_update + chunk) * batch
                    nominal = not randomizer.enabled or (selection.terrain and chunk_end <= randomizer.start_steps)
                    randomizer.nominal = nominal
                else:
                    chunk = min(cadence_updates, remaining)
                    nominal = False
                cache_key = (chunk, nominal)
                chunk_config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
                chunk_config.experiment.total_timesteps = chunk*batch
                if config.experiment.anneal_lr:
                    # Resumed optimizer counts span all chunks, so use the full-run
                    # progress instead of restarting a short annealing schedule.
                    fraction = 1-completed_updates/total_updates
                    chunk_config.experiment.lr = config.experiment.lr*fraction
                    chunk_config.experiment.disc_lr = config.experiment.disc_lr*fraction
                    chunk_config.experiment.anneal_lr = False
                reusable = (rollout_state is not None and not config.experiment.anneal_lr
                            and abs(chunk - cadence_updates) < 1)
                if reusable and cache_key in compiled:
                    conf, executable = compiled[cache_key]
                else:
                    executable = None
                    conf = algorithm.init_agent_conf(env, chunk_config)
                    if resume and not np.array_equal(getattr(old_conf.network, "fixed_obs_ind", None),
                                                      getattr(conf.network, "fixed_obs_ind", None)):
                        raise ValueError("Checkpoint command normalization differs from the current policy; "
                                         "start a new training run")
                    if dataset is not None:
                        conf = conf.add_expert_dataset(dataset)
                key = jax.random.fold_in(jax.random.PRNGKey(config.seed), completed_updates)
                if rollout_state is None and resume_rng is not None:
                    key = jax.numpy.asarray(resume_rng)
                progress.begin_chunk(first_update, chunk)
                if state is not None:
                    state = bind_agent_state(state, conf)
                args = (key,) if state is None else (key, state, rollout_state)
                if executable is None:
                    progress.set_phase("JAX 追踪与编译训练函数，首次可能需要几分钟")
                    compile_started = time.monotonic()
                    gc.collect()
                    builder = algorithm.build_train_fn if state is None else algorithm.build_resume_train_fn
                    # The saved chunk no longer needs its replay or physics buffers.
                    donate = (1, 2) if command_amp and rollout_state is not None else ()
                    function = jax.jit(builder(env, conf, progress_callback=progress.on_update),
                                       donate_argnums=donate)
                    executable = function.lower(*args).compile()
                    if reusable:
                        compiled[cache_key] = conf, executable
                    del function
                    print(f"[编译完成] 本次耗时 {time.monotonic()-compile_started:.1f}s", flush=True)
                progress.set_phase(f"{task_name} | 第 {first_update+1:,} 至 {first_update+chunk:,} 轮")
                result = executable(*args)
                state = jax.block_until_ready(result["agent_state"])
                rollout_state = result["rollout_state"]
                jax.effects_barrier()
                # Warp captures include buffer addresses, even when the JIT executable is reused.
                wp.clear_jax_callable_graph_cache()
                del args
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
                check = (advance_check(metrics, recent, completed_updates, completed_timesteps)
                         if advance_check is not None else None)
                policy_score = None
                if selection:
                    # The previous candidate must finish before latest.pt is replaced.
                    selection.finish()
                    best_score = selection.best_return
                    is_best = False
                elif config.environment.get("walking_commands") is not None:
                    survival = weighted_mean(metrics.survival_rate, metrics.completed_episodes)
                    speed_error = float(np.nanmean(np.asarray(metrics.mean_speed_error)))
                    if score is not None and survival is not None and np.isfinite(speed_error):
                        policy_score = (survival, -speed_error, score)
                    is_best = (policy_score is not None
                               and (best_policy_score is None or policy_score > best_policy_score))
                else:
                    is_best = (not (output / "best.pt").exists()
                               or (score is not None and (best_score is None or score > best_score)))
                if is_best:
                    best_score = score
                    best_policy_score = policy_score
                path = output / "latest.pt"
                progress_data = {"completed_timesteps": completed_timesteps, "seed": int(config.seed),
                                 "checkpoint": str(path), "elapsed_seconds": time.monotonic()-start,
                                 "episode_return": score, "best_episode_return": best_score,
                                 "optimizer_steps": int(np.asarray(state.train_state.step)),
                                 "resume_from": str(resume) if resume else None}
                if hasattr(state.train_state, "actor_updates"):
                    progress_data["actor_optimizer_steps"] = int(np.asarray(state.train_state.actor_updates))
                if selection:
                    progress_data["randomization_stage"] = randomization_stage
                    for key in ("step_length", "step_symmetry"):
                        counts_by_step = getattr(metrics, f"{key}_count")
                        progress_data[f"{key}_count"] = int(np.sum(counts_by_step))
                        progress_data[f"mean_{key}_error"] = weighted_mean(
                            getattr(metrics, f"mean_{key}_error"), counts_by_step)
                    progress_data["start_attempts"] = int(np.sum(metrics.start_attempts))
                    progress_data["first_step_rate"] = weighted_mean(metrics.first_step_rate, metrics.start_attempts)
                    if selection.terrain:
                        for name in ("mean_route_fraction", "mean_route_distance_m", "mean_route_progress_m",
                                     "fall_rate", "stall_rate", "route_completion_rate"):
                            progress_data[name] = weighted_mean(getattr(metrics, name), metrics.completed_episodes)
                        fraction = progress_data["mean_route_fraction"]
                        progress_data["mean_goals_reached"] = (
                            fraction * len(env.course.centers) if fraction is not None else None)
                if policy_score is not None:
                    progress_data["policy_score"] = policy_score
                if stage is not None:
                    progress_data.update({"task_stage": int(stage),
                                          "task_stage_start": int(stage_start)})
                if check is not None:
                    progress_data["task_curriculum_check"] = check
                checkpoint_metadata = {**progress_data, "rng": np.asarray(rollout_state.rng)}
                save_checkpoint(output, "latest", algorithm, conf, state, config, contract, checkpoint_metadata,
                                walking_reference=walking_reference)
                if is_best:
                    save_checkpoint(output, "best", algorithm, conf, state, config, contract, checkpoint_metadata,
                                    walking_reference=walking_reference)
                    score_text = f"{score:.3f}" if score is not None else "等待完整回合"
                    print(f"[最佳模型] 回报 {score_text}；{output / 'best.pt'}", flush=True)
                if selection:
                    selection.submit(completed_timesteps, randomization_stage)
                    if stage_end or (check is not None and check["passed"]):
                        progress.set_phase("评估阶段步态")
                        selection.finish()
                        progress_data["best_episode_return"] = selection.best_return
                        if completed_updates == total_updates:
                            selection.evaluate_best(completed_timesteps)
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
                    for name in ("mean_speed_error", "survival_rate", "mean_heading_error"):
                        values = np.asarray(getattr(metrics, name, np.nan), dtype=float).ravel()
                        finite = values[np.isfinite(values)]
                        if name == "survival_rate":
                            record[name] = weighted_mean(values, metrics.completed_episodes)
                        else:
                            record[name] = float(finite.mean()) if finite.size else None
                    if randomizer is not None and randomizer.ramp_steps is not None:
                        record["randomization_intensity"] = float(randomizer.intensity(completed_timesteps, np))
                    if config.algorithm == "amp":
                        record["discriminator_policy"] = float(np.mean(np.asarray(metrics.discriminator_output_policy)))
                        record["discriminator_expert"] = float(np.mean(np.asarray(metrics.discriminator_output_expert)))
                        record.update(reward_breakdown(metrics, config.experiment))
                        record.update(ppo_breakdown(metrics))
                    stream.write(json.dumps(record) + "\n")
                tracker.log_checkpoint(path, completed_timesteps)
                print(f"[检查点] 第 {completed_updates:,} 轮 | 已完成 {completed_timesteps:,} 步 | {path}", flush=True)
                if selection:
                    print(f"[地形] {terrain_summary(record)}", flush=True)
                if check is not None and check.get("passed"):
                    print(f"[课程] 阶段 {int(stage)+1} 达标："
                          f"episode_length={check.get('episode_length')}, "
                          f"survival_rate={check.get('survival_rate')}, "
                          f"speed_error={check.get('mean_speed_error')}", flush=True)
                    break
    return output


def _curriculum_enabled(config):
    curriculum = config.get("curriculum")
    return (config.algorithm == "amp" and curriculum is not None
            and bool(curriculum.get("enabled", True)))


def _stage_success_check(stage, stage_start, config, status):
    success = stage.get("success")
    if success is None:
        return None
    min_updates = int(success.get("min_updates", 0))
    min_survival = success.get("min_survival_rate")
    max_speed_error = success.get("max_speed_error")
    length_ratio = success.get("episode_length_ratio")
    min_episodes = int(success.get("min_completed_episodes", 1))
    consecutive = int(success.get(
        "consecutive_checks", config.curriculum.get("consecutive_checks", 3)))
    if consecutive < 1:
        raise ValueError("curriculum consecutive_checks must be positive")
    horizon = float(config.environment.horizon)
    batch = int(config.experiment.num_envs)*int(config.experiment.num_steps)
    checks = 0

    def check(metrics, recent, completed_updates, completed_timesteps):
        nonlocal checks
        returns, lengths, counts = (np.asarray(column) for column in zip(*recent))
        episode_count = int(np.sum(counts))
        episode_length = weighted_mean(lengths, counts)
        episode_return = weighted_mean(returns, counts)

        def finite_mean(value):
            values = np.asarray(value, dtype=float).ravel()
            finite = values[np.isfinite(values)]
            return float(finite.mean()) if finite.size else float("nan")

        survival = weighted_mean(metrics.survival_rate, metrics.completed_episodes)
        speed_error = finite_mean(metrics.mean_speed_error)
        enough_updates = completed_timesteps-stage_start >= min_updates*batch
        enough_episodes = episode_count >= min_episodes
        length_ok = (length_ratio is None or
                     (episode_length is not None and episode_length >= float(length_ratio)*horizon))
        survival_ok = (min_survival is None or
                       (survival is not None and survival >= float(min_survival)))
        speed_ok = (max_speed_error is None or
                    (np.isfinite(speed_error) and speed_error <= float(max_speed_error)))
        passed = bool(enough_updates and enough_episodes and length_ok and survival_ok and speed_ok)
        checks = checks+1 if passed else 0
        result = {"passed": checks >= consecutive, "checks": checks,
                  "required_checks": consecutive, "completed_episodes": episode_count,
                  "min_updates": min_updates,
                  "episode_length": episode_length, "episode_return": episode_return,
                  "survival_rate": survival,
                  "mean_speed_error": speed_error if np.isfinite(speed_error) else None}
        status["passed"] = bool(result["passed"])
        return result

    return check


def _archive_stage_best(output, stage):
    output = Path(output)
    for suffix in (".pt", ".onnx", "_controller.onnx", "_config.yaml"):
        source = output / f"best{suffix}"
        if source.is_file():
            target = output / f"best_stage_{int(stage)}{suffix}"
            if target.exists():
                target.unlink()
            source.replace(target)


def _write_curriculum_state(output, stage, stage_start, passed, criteria):
    output = Path(output)
    state_path = output / "curriculum_state.json"
    history = []
    if state_path.is_file():
        try:
            history = json.loads(state_path.read_text()).get("history", [])
        except (OSError, ValueError):
            pass
    entry = {"stage": int(stage), "name": str(criteria.get("name", stage)),
             "stage_start_timesteps": int(stage_start), "passed": bool(passed),
             "completed_timesteps": int(criteria.get("completed_timesteps", stage_start))}
    history = [row for row in history if row.get("stage") != int(stage)] + [entry]
    state_path.write_text(json.dumps({"current_stage": int(stage), "history": history}, indent=2) + "\n")


def run_curriculum(config, output=None, resume=None):
    """Run the inline curriculum stages in one process and one run directory."""
    base = config
    resume_path = resolve_checkpoint(resume) if resume else None
    if resume_path is not None:
        run_dir = checkpoint_run_directory(resume_path)
        progress_path = run_dir / "progress.json"
        progress = json.loads(progress_path.read_text()) if progress_path.is_file() else {}
        if "task_stage" not in progress:
            raise ValueError("Checkpoint was not created by the amp_command curriculum; "
                             "start a new run with --config amp_command")
        stage_index = int(progress["task_stage"])
        stage_start = int(progress.get("task_stage_start", 0))
    else:
        run_dir = create_run_directory(config, output)
        stage_index, stage_start = 0, 0
        progress = {}
        print(f"[训练目录] {run_dir}", flush=True)
    stages = list(base.curriculum.get("stages", []))
    if not stages:
        raise ValueError("curriculum.stages must contain at least one stage")
    if any(not stage.get("name") for stage in stages):
        raise ValueError("Every curriculum stage needs a name")
    OmegaConf.save(base, run_dir / "curriculum_base.yaml")
    if stage_index >= len(stages):
        print("[课程] 所有阶段已完成", flush=True)
        return run_dir
    completed = int(progress.get("completed_timesteps", stage_start))
    if (resume_path is not None and stage_index < len(stages)-1
            and progress.get("task_curriculum_check", {}).get("passed", False)):
        _write_curriculum_state(run_dir, stage_index, stage_start, True,
                                {"name": stages[stage_index].name, "completed_timesteps": completed})
        _archive_stage_best(run_dir, stage_index)
        stage_index += 1
        stage_start = completed
        progress.update(task_stage=stage_index, task_stage_start=stage_start)
    base_total = int(base.experiment.total_timesteps)
    batch = int(base.experiment.num_envs)*int(base.experiment.num_steps)
    resume_checkpoint = resume_path
    for index in range(stage_index, len(stages)):
        stage = stages[index]
        if index == stage_index:
            stage_start = int(progress.get("task_stage_start", stage_start)) if resume_path else stage_start
        else:
            stage_start = completed
        max_timesteps = stage.get("max_timesteps")
        stage_end = (stage_start+int(max_timesteps) if max_timesteps is not None
                     else base_total)
        stage_end = min(stage_end, base_total)
        if stage_end <= stage_start:
            print(f"[课程] 阶段 {index+1}/{len(stages)} 已无剩余步数，训练结束", flush=True)
            return run_dir
        stage_config = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
        overrides = stage.get("overrides")
        if overrides is not None:
            stage_config = OmegaConf.merge(stage_config, overrides)
        stage_config.experiment.total_timesteps = int(stage_end)
        stage_config.curriculum.current_stage = int(index)
        total_updates = (stage_end-stage_start)//batch
        print(f"[课程] 阶段 {index+1}/{len(stages)}：{stage.get('name')}；"
              f"目标 {stage_start:,} → {stage_end:,} 步"
              f"（约 {total_updates:,} 次更新）", flush=True)
        status = {"passed": False}
        check = _stage_success_check(stage, stage_start, stage_config, status)
        _run(stage_config, resume=resume_checkpoint, run_dir=run_dir, stage=index,
             stage_start=stage_start, advance_check=check,
             allow_command_range_change=resume_checkpoint is not None)
        progress_path = run_dir / "progress.json"
        progress = json.loads(progress_path.read_text()) if progress_path.is_file() else {}
        completed = int(progress.get("completed_timesteps", stage_start))
        _write_curriculum_state(run_dir, index, stage_start, status["passed"],
                                {"name": stage.get("name"), "completed_timesteps": completed})
        if index < len(stages)-1:
            _archive_stage_best(run_dir, index)
            reason = "达标" if status["passed"] else "已完成训练预算"
            print(f"[课程] 阶段 {index+1}/{len(stages)} {reason}，进入下一阶段", flush=True)
        resume_checkpoint = run_dir / "latest.pt"
    print("[课程] 训练结束", flush=True)
    return run_dir


def run(config, output=None, dry_run=False, resume=None):
    if _curriculum_enabled(config) and not dry_run:
        return run_curriculum(config, output, resume)
    return _run(config, output, dry_run, resume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Training profile; defaults to checkpoint config on resume, otherwise deepmimic")
    parser.add_argument("--output", help="Task folder; each invocation creates a timestamped child")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run four tiny JAX updates, including repeated resume/JIT reuse")
    parser.add_argument("--resume", help="Restore a checkpoint and continue in its original run directory")
    args, overrides = parser.parse_known_args()
    if args.resume and args.config is None:
        checkpoint = resolve_checkpoint(args.resume)
        base_path = checkpoint_run_directory(checkpoint) / "curriculum_base.yaml"
        if base_path.is_file():
            recipe = OmegaConf.load(base_path)
        elif checkpoint.suffix == ".pt":
            recipe = OmegaConf.create(read_pt(checkpoint)["config"])
        else:
            conf, _, metadata = load_checkpoint(checkpoint)
            recipe = OmegaConf.create(metadata.get("training_config", OmegaConf.to_container(conf.config, resolve=True)))
        base = OmegaConf.load(CONFIG_DIR / "base.yaml")
        if recipe.environment.reference.get("recorded_commands"):
            recipe.wandb.project = base.wandb.project
        else:
            recipe = OmegaConf.merge(base, recipe)
        set_checkpoint_timing(recipe.environment)
        config = validate_config(OmegaConf.merge(recipe, OmegaConf.from_dotlist(list(overrides))))
    else:
        config = load_config(args.config or "deepmimic", overrides)
    if args.smoke:
        interval = {"checkpoint_interval": 4} if config.environment.reference.get("recorded_commands") else {"checkpoint_updates": 1}
        config = OmegaConf.merge(config, {**interval, "environment": {"horizon": 8,
                                 "randomization": {"enabled": False}}, "experiment": {
                                 "num_envs": 2, "num_steps": 4, "total_timesteps": 32,
                                 "num_minibatches": 1, "hidden_layers": [32, 32], "update_epochs": 1,
                                 "disc_minibatch_size": 4, "n_disc_epochs": 1}})
        if config.get("curriculum") is not None:
            config.curriculum.enabled = False
    run(config, args.output, args.dry_run, args.resume)


if __name__ == "__main__":
    main()
