"""Evaluate trained terrain policies in MuJoCo."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl" if "--headless" in sys.argv else "glfw")

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from .env import LYTRobot
from .checkpoints import checkpoint_run_directory, load_checkpoint, resolve_checkpoint, timed_directory
from .command_config import set_checkpoint_timing
from .preview import KeyboardPolicyViewer, PolicyViewer
from .components import motion_tracking_errors
from .tracking import terrain_summary


def load_evaluation_policy(checkpoint, num_robots=1):
    if checkpoint.suffix == ".onnx":
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(checkpoint), sess_options=options,
                                       providers=["CPUExecutionProvider"])
        metadata = session.get_modelmeta().custom_metadata_map
        config = OmegaConf.create(json.loads(metadata["config"]))
        indices = np.asarray(json.loads(metadata["actor_indices"]), dtype=int)
        contract = json.loads(metadata["observation_contract"])
        hidden_dim = (next(item.shape[1] for item in session.get_inputs() if item.name == "hidden_state")
                      if contract.get("recurrent", False) else 0)
        hidden = np.zeros((num_robots, hidden_dim), dtype=np.float32)
        def apply(observation, robot_index=0):
            inputs = np.asarray(observation, dtype=np.float32)[indices][None]
            if contract.get("recurrent", False):
                actions, next_hidden = session.run(["actions", "next_hidden_state"],
                    {"observations": inputs, "hidden_state": hidden[robot_index:robot_index+1]})
                hidden[robot_index:robot_index+1] = next_hidden
                return actions[0]
            return session.run(["actions"], {"observations": inputs})[0][0]
        def reset(robot_index=0):
            hidden[robot_index].fill(0)
        apply.reset = reset
        return config, apply, contract
    if checkpoint.suffix == ".pt":
        import torch
        from .torch_policy import load_actor
        torch.set_num_threads(1)
        actor, data = load_actor(checkpoint)
        config = OmegaConf.create(data["config"])
        indices = np.asarray(data["actor_config"]["actor_indices"], dtype=int)
        recurrent = data["actor_config"].get("recurrent", False)
        hidden = torch.zeros(num_robots, data["actor_config"].get("recurrent_hidden_dim", 0))
        def apply(observation, robot_index=0):
            inputs = torch.from_numpy(np.asarray(observation, dtype=np.float32)[indices][None])
            with torch.inference_mode():
                if recurrent:
                    actions, next_hidden = actor(inputs, hidden[robot_index:robot_index+1])
                    hidden[robot_index:robot_index+1] = next_hidden
                    return actions.numpy()[0]
                return actor(inputs).numpy()[0]
        def reset(robot_index=0):
            hidden[robot_index].zero_()
        apply.reset = reset
        return config, apply, data["observation_contract"]
    conf, state, metadata = load_checkpoint(checkpoint)
    return conf.config, jax.jit(lambda obs, robot_index=0: conf.network.apply(
        {"params": state.train_state.params, "run_stats": state.train_state.run_stats}, jnp.asarray(obs))[0].mean()), metadata.get("observation_contract")


class EvaluationEpisode:
    def __init__(self, env, apply, robot_index, seed, limit, video_path, viewer):
        self.env, self.apply, self.robot_index = env, apply, robot_index
        self.seed, self.limit = seed, limit
        self.video_path = video_path
        self.obs = env.reset(jax.random.PRNGKey(seed))
        if isinstance(viewer, KeyboardPolicyViewer):
            self.command = (0.0, 0.0)
            self.obs = env.set_walking_command(*self.command)
        if hasattr(apply, "reset"):
            apply.reset(robot_index)
        self.initial = env._data.qpos[:3].copy()
        self.episode_return, self.steps_done = 0.0, 0
        self.absorbing = self.done = False
        self.motion_failed = self.route_failed = False
        self.up_complete = self.down_complete = False
        self.root_error, self.joint_error, self.foot_error = [], [], []
        self.step_errors = {"step_length": 0.0, "step_symmetry": 0.0}
        self.step_counts = dict.fromkeys(self.step_errors, 0)

    @property
    def finished(self):
        return self.done or self.steps_done >= self.limit

    def step(self, command=None):
        env = self.env
        if command is not None:
            if env.course is not None and env._data.time < env.walking_commands["initial_stand_time"]:
                command = (0.0, 0.0)
            # Heading commands advance in the environment between key changes.
            if "turn_angle_range" not in env.walking_commands or command != self.command:
                self.obs = env.set_walking_command(*command)
                self.command = command
        action = np.asarray(self.apply(self.obs, self.robot_index))
        # PolicyViewer renders its own MjData snapshot, so physics does not
        # need to wait for the window's render lock on every control step.
        self.obs, reward, self.absorbing, self.done, info = env.step(action)
        self.steps_done += 1
        self.episode_return += float(reward)
        if env.course is not None and not env.manual_commands:
            for key in self.step_errors:
                self.step_errors[key] += float(info[f"{key}_error"])
                self.step_counts[key] += int(info[f"{key}_active"])
        if env.task == "deepmimic":
            ref = env.th.get_current_traj_data(env._additional_carry, np)
            self.root_error.append(float(np.linalg.norm(env._data.qpos[:3]-ref.qpos[:3])))
            joints, feet = motion_tracking_errors(env, env._data, env._additional_carry, np)
            self.joint_error.append(joints.copy())
            self.foot_error.append(np.linalg.norm(feet, axis=-1))
            self.motion_failed |= bool(env._terminal_state_handler.motion_failed(
                env, env._data, env._additional_carry, np))
            self.route_failed |= bool(env._terminal_state_handler.route_failed(
                env, env._data, env._additional_carry, np))
            self.up_complete |= bool(env._data.qpos[0] >= env.platform_start and not self.absorbing)
            self.down_complete |= bool(self.up_complete and env._data.qpos[0] >= env.stairs_end
                                       and not self.absorbing)

    def result(self, stop_reason=None):
        env = self.env
        final = env._data.qpos[:3].copy()
        distance = float(final[0]-self.initial[0])
        route_metrics = {}
        if env.task == "deepmimic":
            target = np.asarray(env.th.traj.data.qpos[-1, :3])
            success = bool(not self.absorbing and not self.motion_failed and np.linalg.norm(final-target) < 0.35
                           and env._additional_carry.traj_state.subtraj_step_no >= env.th.len_trajectory(0)-2)
        elif env.course is not None and not env.manual_commands:
            carry = env._additional_carry
            route = carry.observation_states.sensors.route
            distance = float(route.distance_m)
            route_metrics = {"goals_reached": int(route.index), "route_complete": bool(route.complete),
                             "route_fraction": float(route.fraction),
                             "route_progress_m": float(route.progress_m),
                             "start_attempts": int(carry.reward_state.start_attempts),
                             "first_steps": int(carry.reward_state.first_steps)}
            for key, count in self.step_counts.items():
                route_metrics[f"{key}_count"] = count
                route_metrics[f"mean_{key}_error"] = self.step_errors[key] / count if count else None
            success = bool(self.done and not self.absorbing and route.index > 0)
        elif env.walking_commands is not None:
            # Commanded routes include turns and stationary holds, so a fixed
            # world-X displacement cannot define a successful full episode.
            success = bool(not self.absorbing and (self.done or self.steps_done >= self.limit))
        else:
            success = bool(not self.absorbing and final[0]-self.initial[0] >= 4.0
                           and abs(final[1]-self.initial[1]) < 0.5)
        fell = bool(self.absorbing and env._terminal_state_handler.health_failed(env, env._data, np))
        outside = env.course is not None and env.course.outside(final[:2], np)
        if env.course is not None:
            success &= not (fell or outside or env._additional_carry.observation_states.sensors.stalled)
        if stop_reason is not None:
            termination_reason = stop_reason
        elif outside:
            termination_reason = "terrain_boundary"
        elif route_metrics.get("route_complete"):
            termination_reason = "route_complete"
        elif self.absorbing:
            termination_reason = ("insufficient_progress" if env.walking_commands is not None
                                  and env._additional_carry.observation_states.sensors.stalled and not fell
                                  else "health_failed")
        elif env.task == "deepmimic" and env._additional_carry.traj_state.subtraj_step_no >= env.th.len_trajectory(0)-1:
            termination_reason = "reference_complete"
        else:
            termination_reason = "horizon" if self.done or self.steps_done >= env.info.horizon else "step_limit"
        return {"robot_id": self.robot_index+1, "episode": self.seed+1,
                "steps": self.steps_done, "return": self.episode_return, "fell": fell,
                "termination_reason": termination_reason,
                "tracking_failed": self.route_failed,
                "route_failed": self.route_failed, "motion_failed": self.motion_failed,
                "distance_m": distance, "success": bool(success), **route_metrics,
                "interrupted": stop_reason is not None,
                "video": str(self.video_path) if self.video_path is not None else None,
                "stairs_up_completed": self.up_complete if env.task == "deepmimic" else None,
                "stairs_down_completed": self.down_complete if env.task == "deepmimic" else None,
                "mean_root_tracking_error_m": float(np.mean(self.root_error)) if self.root_error else None,
                "mean_joint_tracking_error_rad": float(np.sqrt(np.mean(np.asarray(self.joint_error)**2)))
                    if self.joint_error else None,
                "max_joint_tracking_error_rad": float(np.max(np.abs(self.joint_error))) if self.joint_error else None,
                "mean_foot_tracking_error_m": float(np.mean(self.foot_error)) if self.foot_error else None,
                "max_foot_tracking_error_m": float(np.max(self.foot_error)) if self.foot_error else None}


def run_episodes(envs, apply, start_seed, episodes, limit, video=None, viewer=None):
    """Advance every robot once per tick, resetting completed episodes independently."""
    active = [None]*len(envs)
    completed = [0]*len(envs)
    next_seed, stop_reason = start_seed, None

    def new_episode(index):
        nonlocal next_seed
        episode = EvaluationEpisode(envs[index], apply, index, next_seed, limit,
                                    video.path if video is not None else None, viewer)
        next_seed += 1
        return episode

    try:
        for index in range(len(envs)):
            active[index] = new_episode(index)
        if video is not None:
            video.capture()
        playback_start = time.monotonic()
        ticks = 0
        while any(episode is not None for episode in active):
            command = (viewer.update_commands()
                       if isinstance(viewer, KeyboardPolicyViewer) else None)
            if viewer is not None and not viewer.is_running():
                stop_reason = "window_closed"
                break
            for episode in active:
                if episode is not None:
                    episode.step(command)
            if video is not None:
                video.capture(envs[0].dt)
            ticks += 1
            if viewer is not None and not viewer.sync():
                stop_reason = "window_closed"
                break
            for index, episode in enumerate(active):
                if episode is not None and episode.finished:
                    paused_at = time.monotonic()
                    result = episode.result()
                    active[index] = None
                    completed[index] += 1
                    yield result, None
                    if completed[index] < episodes:
                        active[index] = new_episode(index)
                    # Report writes and resets are outside simulated time;
                    # resume the clock after they finish.
                    playback_start += time.monotonic()-paused_at
            if viewer is not None and any(episode is not None for episode in active):
                remaining = playback_start+ticks*envs[0].dt-time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
    if stop_reason is not None:
        for index, episode in enumerate(active):
            if episode is not None:
                result = episode.result(stop_reason)
                active[index] = None
                yield result, stop_reason


def update_report(report, kind, results):
    report["terrains"][kind] = {
        "success_rate": float(np.mean([r["success"] for r in results])), "episodes": results}
    if results and "route_fraction" in results[0]:
        attempts = sum(r["start_attempts"] for r in results)
        summary = report["terrains"][kind]
        summary.update(
            start_attempts=attempts,
            first_step_rate=sum(r["first_steps"] for r in results) / attempts if attempts else None,
            mean_goals_reached=float(np.mean([r["goals_reached"] for r in results])),
            mean_route_fraction=float(np.mean([r["route_fraction"] for r in results])),
            mean_route_distance_m=float(np.mean([r["distance_m"] for r in results])),
            mean_route_progress_m=float(np.mean([r["route_progress_m"] for r in results])))
        for key in ("step_length", "step_symmetry"):
            count = sum(r[f"{key}_count"] for r in results)
            total = sum(r[f"mean_{key}_error"] * r[f"{key}_count"] for r in results if r[f"{key}_count"])
            summary[f"{key}_count"] = count
            summary[f"mean_{key}_error"] = total / count if count else None
    if kind == "stairs":
        for direction in ("up", "down"):
            report["terrains"][f"stairs_{direction}"] = {"completion_rate":
                float(np.mean([r[f"stairs_{direction}_completed"] for r in results]))}


def save_report(report, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)


def record_best_video(checkpoint, output, episodes=5, training_step=None):
    """Keep the highest-return complete episode without a fall."""
    from .video import EvaluationVideo

    if episodes < 2:
        raise ValueError("Best video selection requires at least two evaluation episodes")
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    config, apply, saved_contract = load_evaluation_policy(checkpoint)
    env_config = OmegaConf.to_container(config.environment, resolve=True)
    set_checkpoint_timing(env_config)
    env_config["fixed_start"] = config.environment.get("reward_type") not in (
        "LYTWalkingReward", "LYTReferenceWalkingReward")
    output.parent.mkdir(parents=True, exist_ok=True)
    env = LYTRobot(**env_config, policy_contract=saved_contract, headless=True)
    if training_step is not None:
        env._domain_randomizer.set_training_progress(training_step, 0)
    results, best = [], None
    try:
        limit = (int(env.th.len_trajectory(0))+10 if env.task == "deepmimic"
                 else int(env.info.horizon))
        with tempfile.TemporaryDirectory(prefix=".best-video-", dir=output.parent) as staging:
            staging = Path(staging)
            for index in range(episodes):
                candidate = staging / "episode.mp4"
                episode = EvaluationEpisode(env, apply, 0, int(config.seed)+index, limit, None, None)
                fell = bool(env._terminal_state_handler.health_failed(env, env._data, np))
                video = EvaluationVideo([env], candidate, fps=60, width=1920, height=1080)
                try:
                    video.capture()
                    while not episode.finished:
                        episode.step()
                        fell |= bool(env._terminal_state_handler.health_failed(env, env._data, np))
                        video.capture(env.dt)
                    result = episode.result()
                    result["fell"] |= fell
                    result["success"] &= not fell
                finally:
                    video.close()
                results.append(result)
                eligible = (not result["fell"] and (not episode.absorbing or result["success"])
                            and np.isfinite(result["return"]))
                if eligible and (best is None or result["return"] > best["return"]):
                    candidate.replace(staging / "best.mp4")
                    best = result
                else:
                    candidate.unlink()
                print(f"[最佳模型评估] {index+1}/{episodes}；回报 {result['return']:.3f}；"
                      f"{result['steps']} 步；结束原因 {result['termination_reason']}；"
                      f"可选 {eligible}", flush=True)
            if best is not None:
                (staging / "best.mp4").replace(output)
                best["video"] = str(output)
    finally:
        env.stop()
    report = {"best_episode": best, "episodes": results}
    save_report(report, output.with_suffix(".json"))
    return report


def evaluation_contract_matches(saved, current):
    if saved == current:
        return True
    if not saved or not current.get("walking_commands") or current["control_mode"] != "standing_length_offset":
        return False

    # The actor outputs normalized offsets. Only the rear knee tendons changed routing.
    offsets = current["action_offset_m"].copy()
    shorten, extend = (row.copy() for row in current["action_scale_m"])
    saved_offsets = saved.get("action_offset_m", [])
    if len(saved_offsets) != len(offsets):
        return False
    for i, name in enumerate(current["actuator_names"]):
        if name in ("knee_rb", "knee_lb"):
            low, high = current["control_ranges"][i]
            if not low <= saved_offsets[i] <= high:
                return False
            offsets[i] = saved_offsets[i]
            shorten[i] = offsets[i] - low
            extend[i] = high - offsets[i]
    return saved == {**current, "action_offset_m": offsets, "action_scale_m": [shorten, extend]}


def evaluate(checkpoint, episodes=3, steps=None, render=False, randomized=False, terrain=None,
             record=False, output=None, checkpoint_kind="best", video_fps=60, until_closed=False,
             num_robots=1, keyboard=False):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if steps is not None and steps < 1:
        raise ValueError("steps must be positive")
    if num_robots < 1:
        raise ValueError("num_robots must be positive")
    if until_closed and not render:
        raise ValueError("until_closed requires a MuJoCo window (render=True)")
    if keyboard and not render:
        raise ValueError("Keyboard control requires a MuJoCo window (render=True); remove --headless")
    checkpoint = resolve_checkpoint(checkpoint, checkpoint_kind, allow_onnx=True)
    config, apply, saved_contract = load_evaluation_policy(checkpoint, num_robots)
    task = config.environment.task
    commanded_walking = config.environment.get("walking_commands") is not None
    command_terrains = list(config.environment.get("terrain", {}).get("types", ["flat"]))
    keyboard = keyboard or (render and commanded_walking and command_terrains == ["flat"])
    walking_contract = saved_contract.get("walking_commands", {}) if saved_contract is not None else {}
    translation_only_gait = (bool(walking_contract) and saved_contract["control_mode"] == "reference_length_residual"
                             and "turn_radius_m" not in walking_contract)
    if translation_only_gait:
        # Without a turn radius, gait speed is the forward command alone.
        saved_contract = {**saved_contract, "walking_commands": {**walking_contract, "turn_radius_m": 0.0}}
    cyclic_reference = walking_contract.get("reference_interpolation") == "linear_cyclic"
    if cyclic_reference:
        with np.load(checkpoint_run_directory(checkpoint) / "control_reference.npz") as reference:
            reference_commands = reference["commands_m"]
    if keyboard and not commanded_walking:
        raise ValueError("Keyboard control requires a commanded walking checkpoint")
    terrains = ["flat", "slope_up", "slope_down", "rough"] if task == "amp" else ["stairs"]
    if commanded_walking:
        terrains = command_terrains
    if terrain is not None:
        if terrain not in terrains:
            raise ValueError(f"{terrain} is not supported by this {task} checkpoint")
        terrains = [terrain]
    directory = timed_directory(checkpoint_run_directory(checkpoint) / "evaluation",
                                str(config.get("run_timezone", "Asia/Singapore")))
    report_path = Path(output).expanduser().resolve() if output else directory / "report.json"
    video_path = directory / "videos" / "simulation.mp4" if record else None
    report = {"checkpoint": str(checkpoint), "task": task, "randomized": randomized, "num_robots": num_robots,
              "output_directory": str(directory), "report": str(report_path), "terrains": {},
              "video": str(video_path) if video_path is not None else None,
              "control_frequency_hz": float(config.get("control_frequency_hz", 100)),
              "stop_reason": "running"}
    print(f"[测试目录] {directory}", flush=True)
    print(f"[机器人] 同时运行 {num_robots} 台，分别统计回合", flush=True)
    if record:
        print(f"[录屏] 整次仿真保存为一个视频：{video_path}", flush=True)
    if until_closed:
        print("[测试] 持续循环，关闭 MuJoCo 窗口后停止并保存报告", flush=True)
    if keyboard:
        if "turn_angle_range" in config.environment.walking_commands:
            print("[键盘] ↑ 直行，←/→ 转向，Shift 配合转向 90°，+/- 调速，↓ 或空格停车，Esc 退出", flush=True)
        else:
            print("[键盘] ↑/↓ 调速，←/→ 转向，松开方向键停车，Esc 退出", flush=True)
    environments, results = {}, {kind: [] for kind in terrains}
    viewer, active_kind, stop_reason = None, None, None
    video = None
    try:
        rounds = itertools.count() if until_closed else range(1)
        for _ in rounds:
            for kind in terrains:
                if viewer is not None and not viewer.is_running():
                    stop_reason = "window_closed"
                    break
                if kind not in environments:
                    env_config = OmegaConf.to_container(config.environment, resolve=True)
                    set_checkpoint_timing(env_config)
                    env_config["fixed_start"] = True
                    if keyboard:
                        env_config["target_speed"] = 0.0
                    env_config.setdefault("randomization", {})["enabled"] = randomized
                    if not randomized:
                        env_config["sensors"].update(imu_noise_std=0, length_noise_std=0, imu_bias=0,
                            length_bias=0, delay_max_steps=0, normalized_noise_std=0)
                        if not commanded_walking:
                            env_config["sensors"]["speed_range"] = [env_config["target_speed"]]*2
                        env_config["control"]["delay_max_steps"] = 0
                    if task == "amp":
                        env_config.setdefault("terrain", {})["types"] = [kind]
                    environments[kind] = []
                    from .train import observation_contract
                    for _ in range(num_robots):
                        env = LYTRobot(**env_config, policy_contract=saved_contract, headless=True)
                        environments[kind].append(env)
                        if translation_only_gait:
                            env.turn_radius = 0.0
                        if cyclic_reference:
                            if reference_commands.shape != (env.th.len_trajectory(0), env.model.nu):
                                raise ValueError("Saved walking reference shape differs from the current model")
                            # Two speed endpoints reproduce the saved standing/gait length blend.
                            env.walking_reference_commands = np.stack((
                                np.broadcast_to(env.standing_tendon_commands, reference_commands.shape),
                                reference_commands))
                        current_contract = observation_contract(env)
                        if cyclic_reference:
                            current_contract["reference_commands_sha256"] = hashlib.sha256(
                                np.asarray(reference_commands, dtype="<f4").tobytes()).hexdigest()
                            current_contract["walking_commands"]["reference_interpolation"] = "linear_cyclic"
                        if walking_contract and "turn_speed_limit" not in walking_contract:
                            # The current command driver only narrows the saved command range.
                            current_contract["walking_commands"].pop("turn_speed_limit")
                        if not evaluation_contract_matches(saved_contract, current_contract):
                            raise ValueError("Checkpoint robot/observation/action contract differs from the current model; "
                                             "evaluate a model trained with the current robot")
                envs = environments[kind]
                if render and active_kind != kind:
                    if viewer is not None:
                        viewer.close()
                    viewer = KeyboardPolicyViewer(envs) if keyboard else PolicyViewer(envs)
                    active_kind = kind
                if record:
                    from .video import EvaluationVideo
                    if video is None:
                        video = EvaluationVideo(envs, video_path, fps=video_fps)
                    else:
                        video.set_environments(envs)
                limit = steps if steps is not None else (
                    int(envs[0].th.len_trajectory(0))+10 if task == "deepmimic" else int(envs[0].info.horizon))
                for result, stop_reason in run_episodes(
                        envs, apply, len(results[kind]), episodes, limit, video, viewer):
                    results[kind].append(result)
                    update_report(report, kind, results[kind])
                    save_report(report, report_path)
                    if "route_fraction" in result:
                        print(f"[回合] {kind} 机器人 {result['robot_id']} #{result['episode']} | "
                              f"{result['termination_reason']} | 到达 {result['goals_reached']} 个目标 | "
                              f"行进 {result['distance_m']:.3f}m | 净推进 {result['route_progress_m']:.3f}m", flush=True)
                        print(f"[地形累计] {terrain_summary(report['terrains'][kind])}", flush=True)
                        continue
                    print(f"[回合] {kind} 机器人 {result['robot_id']} #{result['episode']}；{result['steps']} 步；"
                          f"回报 {result['return']:.3f}；前进 {result['distance_m']:.3f}m；"
                          f"结束原因 {result['termination_reason']}；成功 {result['success']}；"
                          f"路线误差曾超标 {result['route_failed']}；"
                          f"动作误差曾超标 {result['motion_failed']}", flush=True)
                if stop_reason is not None:
                    break
            if stop_reason is not None:
                break
        report["stop_reason"] = stop_reason or "completed"
    except KeyboardInterrupt:
        report["stop_reason"] = "keyboard_interrupt"
    except BaseException:
        report["stop_reason"] = "error"
        raise
    finally:
        try:
            if video is not None:
                video.close()
        except BaseException:
            report["stop_reason"] = "error"
            raise
        finally:
            if viewer is not None:
                viewer.close()
            for envs in environments.values():
                for env in envs:
                    env.stop()
            save_report(report, report_path)
    if video is not None:
        print(f"[视频已保存] {video_path}", flush=True)
    print(f"[报告已保存] {report_path}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--episodes", type=int, default=3,
                        help="Episodes per robot and terrain per round; GUI repeats until closed, headless runs one round")
    parser.add_argument("--num-robots", type=int, default=1,
                        help="Number of independent robots running together in the MuJoCo window")
    parser.add_argument("--steps", type=int)
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--render", action="store_true", help="Open MuJoCo (the default)")
    display.add_argument("--headless", action="store_true", help="Run a fixed number of episodes without a window")
    parser.add_argument("--keyboard", action="store_true", help="Control a commanded walking policy with the arrow keys")
    parser.add_argument("--randomized", action="store_true", help="Enable domain randomization during evaluation")
    parser.add_argument("--terrain", choices=("flat", "slope_up", "slope_down", "rough", "complex", "stairs"))
    parser.add_argument("--output", help="Optional report JSON path")
    parser.add_argument("--checkpoint-kind", choices=("best", "latest"), default="best")
    parser.add_argument("--video", action="store_true", help="Record the evaluation as an MP4")
    parser.add_argument("--video-fps", type=int, default=60)
    parser.add_argument("--best-video-output", help="Select one complete 1080p episode without a fall for training")
    parser.add_argument("--training-step", type=int, help="Freeze the randomization schedule at this step for the training video")
    args = parser.parse_args()
    if args.best_video_output is not None:
        record_best_video(args.checkpoint, args.best_video_output, args.episodes, args.training_step)
        return
    result = evaluate(args.checkpoint, args.episodes, args.steps, not args.headless, args.randomized, args.terrain,
                      record=args.video, output=args.output, checkpoint_kind=args.checkpoint_kind,
                      video_fps=args.video_fps, until_closed=not args.headless, num_robots=args.num_robots,
                      keyboard=args.keyboard)
    print(json.dumps({name: {k: v for k, v in entry.items() if k != "episodes"}
                      for name, entry in result["terrains"].items()}, indent=2))


if __name__ == "__main__":
    main()
