"""Evaluate trained terrain policies and automatically record MP4 videos."""
import argparse
from contextlib import nullcontext
import itertools
import json
import os
from pathlib import Path
import sys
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
from .preview import KeyboardPolicyViewer, PolicyViewer
from .components import motion_tracking_errors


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
    def __init__(self, env, apply, robot_index, seed, kind, directory, limit, record, video_fps, viewer):
        self.env, self.apply, self.robot_index = env, apply, robot_index
        self.seed, self.limit, self.viewer = seed, limit, viewer
        self.video = None
        self.video_path = directory / "videos" / f"{kind}_{seed+1:03d}.mp4" if record else None
        with viewer.lock() if viewer is not None else nullcontext():
            self.obs = env.reset(jax.random.PRNGKey(seed))
            if isinstance(viewer, KeyboardPolicyViewer):
                self.obs = env.set_walking_command(viewer.speed, viewer.yaw_rate)
        if hasattr(apply, "reset"):
            apply.reset(robot_index)
        self.initial = env._data.qpos[:3].copy()
        self.episode_return, self.steps_done = 0.0, 0
        self.absorbing = self.done = False
        self.motion_failed = self.route_failed = False
        self.up_complete = self.down_complete = False
        self.root_error, self.joint_error, self.foot_error = [], [], []
        if record:
            from .video import EpisodeVideo
            with viewer.lock() if viewer is not None else nullcontext():
                self.video = EpisodeVideo(env, self.video_path, fps=video_fps)
            try:
                self.video.capture(0)
            except BaseException:
                self.close()
                raise

    @property
    def finished(self):
        return self.done or self.steps_done >= self.limit

    def step(self):
        env = self.env
        action = np.asarray(self.apply(self.obs, self.robot_index))
        # PolicyViewer renders its own MjData snapshot, so physics does not
        # need to wait for the window's render lock on every control step.
        self.obs, reward, self.absorbing, self.done, _ = env.step(action)
        self.steps_done += 1
        self.episode_return += float(reward)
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
            self.up_complete |= bool(env._data.qpos[0] >= 3.716708815217782 and not self.absorbing)
            self.down_complete |= bool(self.up_complete and env._data.qpos[0] >= 6.873168815217782
                                       and not self.absorbing)
        if self.video is not None:
            self.video.capture(self.steps_done*env.dt)

    def close(self):
        if self.video is not None:
            self.video.close()
            self.video = None

    def result(self, stop_reason=None):
        self.close()
        env = self.env
        final = env._data.qpos[:3].copy()
        if env.task == "deepmimic":
            target = np.asarray(env.th.traj.data.qpos[-1, :3])
            success = bool(not self.absorbing and not self.motion_failed and np.linalg.norm(final-target) < 0.35
                           and env._additional_carry.traj_state.subtraj_step_no >= env.th.len_trajectory(0)-2)
        else:
            success = bool(not self.absorbing and final[0]-self.initial[0] >= 4.0
                           and abs(final[1]-self.initial[1]) < 0.5)
        fell = bool(self.absorbing and env._terminal_state_handler.health_failed(env, env._data, np))
        if stop_reason is not None:
            termination_reason = stop_reason
        elif self.absorbing:
            termination_reason = ("insufficient_progress" if env.walking_commands is not None
                                  and env._additional_carry.observation_states.sensors.stalled and not fell
                                  else "health_failed")
        elif env.task == "deepmimic" and env._additional_carry.traj_state.subtraj_step_no >= env.th.len_trajectory(0)-1:
            termination_reason = "reference_complete"
        else:
            termination_reason = "horizon" if self.done else "step_limit"
        return {"robot_id": self.robot_index+1, "episode": self.seed+1,
                "steps": self.steps_done, "return": self.episode_return, "fell": fell,
                "termination_reason": termination_reason, "tracking_failed": self.route_failed,
                "route_failed": self.route_failed, "motion_failed": self.motion_failed,
                "distance_m": float(final[0]-self.initial[0]), "success": success,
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


def run_episodes(envs, apply, start_seed, episodes, kind, directory, limit, record, video_fps, viewer=None):
    """Advance every robot once per tick, resetting completed episodes independently."""
    active = [None]*len(envs)
    completed = [0]*len(envs)
    next_seed, stop_reason = start_seed, None

    def new_episode(index):
        nonlocal next_seed
        episode = EvaluationEpisode(envs[index], apply, index, next_seed, kind, directory,
                                    limit, record, video_fps, viewer)
        next_seed += 1
        return episode

    try:
        for index in range(len(envs)):
            active[index] = new_episode(index)
        playback_start = next_render = time.monotonic()
        ticks = 0
        try:
            while any(episode is not None for episode in active):
                command = (viewer.update_commands(envs[0].dt)
                           if isinstance(viewer, KeyboardPolicyViewer) else None)
                if viewer is not None and not viewer.is_running():
                    stop_reason = "window_closed"
                    break
                for episode in active:
                    if episode is not None:
                        if command is not None:
                            episode.obs = episode.env.set_walking_command(*command)
                        episode.step()
                ticks += 1
                now = time.monotonic()
                if viewer is not None and (
                        now >= next_render or all(episode is None or episode.finished for episode in active)):
                    if not viewer.sync():
                        stop_reason = "window_closed"
                        break
                    next_render = time.monotonic()+1/60
                for index, episode in enumerate(active):
                    if episode is not None and episode.finished:
                        paused_at = time.monotonic()
                        result = episode.result()
                        active[index] = None
                        completed[index] += 1
                        yield result, None
                        if completed[index] < episodes:
                            active[index] = new_episode(index)
                        # Encoding flushes, report writes and resets are outside
                        # simulated time; resume the clock after they finish.
                        paused_for = time.monotonic()-paused_at
                        playback_start += paused_for
                        next_render += paused_for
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
    finally:
        for episode in active:
            if episode is not None:
                episode.close()


def update_report(report, kind, results):
    report["terrains"][kind] = {
        "success_rate": float(np.mean([r["success"] for r in results])), "episodes": results}
    if kind == "stairs":
        for direction in ("up", "down"):
            report["terrains"][f"stairs_{direction}"] = {"completion_rate":
                float(np.mean([r[f"stairs_{direction}_completed"] for r in results]))}


def save_report(report, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)


def evaluate(checkpoint, episodes=3, steps=None, render=False, randomized=False, terrain=None,
             record=True, output=None, checkpoint_kind="best", video_fps=30, until_closed=False,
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
    if keyboard and not commanded_walking:
        raise ValueError("Keyboard control requires a commanded walking checkpoint trained with amp_command")
    terrains = ["flat", "slope_up", "slope_down", "rough"] if task == "amp" else ["stairs"]
    if commanded_walking:
        terrains = ["flat"]
    if terrain is not None:
        if terrain not in terrains:
            raise ValueError(f"{terrain} is not supported by this {task} checkpoint")
        terrains = [terrain]
    directory = timed_directory(checkpoint_run_directory(checkpoint) / "evaluation",
                                str(config.get("run_timezone", "Asia/Singapore")))
    report_path = Path(output).expanduser().resolve() if output else directory / "report.json"
    report = {"checkpoint": str(checkpoint), "task": task, "randomized": randomized, "num_robots": num_robots,
              "output_directory": str(directory), "report": str(report_path), "terrains": {},
              "control_frequency_hz": float(config.get("control_frequency_hz", 100)),
              "stop_reason": "running"}
    print(f"[测试目录] {directory}", flush=True)
    print(f"[机器人] 同时运行 {num_robots} 台，分别统计回合与保存视频", flush=True)
    if until_closed:
        print("[测试] 持续循环，关闭 MuJoCo 窗口后停止并保存视频、报告", flush=True)
    if keyboard:
        print("[键盘] 点击 MuJoCo 窗口后，↑/↓ 调整速度，←/→ 转向，长按持续控制，Esc 退出", flush=True)
    environments, results = {}, {kind: [] for kind in terrains}
    viewer, active_kind, stop_reason = None, None, None
    try:
        rounds = itertools.count() if until_closed else range(1)
        for _ in rounds:
            for kind in terrains:
                if viewer is not None and not viewer.is_running():
                    stop_reason = "window_closed"
                    break
                if kind not in environments:
                    env_config = OmegaConf.to_container(config.environment, resolve=True)
                    env_config["fixed_start"] = True
                    if not randomized:
                        env_config["randomization"] = {"enabled": False}
                        env_config["sensors"].update(imu_noise_std=0, length_noise_std=0, imu_bias=0,
                            length_bias=0, delay_max_steps=0)
                        if not commanded_walking:
                            env_config["sensors"]["speed_range"] = [env_config["target_speed"]]*2
                        env_config["control"]["delay_max_steps"] = 0
                    if task == "amp":
                        env_config.setdefault("terrain", {})["types"] = [kind]
                    environments[kind] = []
                    from .train import observation_contract
                    for _ in range(num_robots):
                        env = LYTRobot(**env_config, headless=True)
                        environments[kind].append(env)
                        if saved_contract != observation_contract(env):
                            raise ValueError("Checkpoint robot/observation/action contract differs from the current model; "
                                             "evaluate a model trained with the current robot")
                envs = environments[kind]
                if render and active_kind != kind:
                    if viewer is not None:
                        viewer.close()
                    viewer = KeyboardPolicyViewer(envs) if keyboard else PolicyViewer(envs)
                    active_kind = kind
                limit = steps if steps is not None else (
                    int(envs[0].th.len_trajectory(0))+10 if task == "deepmimic" else 1000)
                for result, stop_reason in run_episodes(
                        envs, apply, len(results[kind]), episodes, kind, directory,
                        limit, record, video_fps, viewer):
                    results[kind].append(result)
                    update_report(report, kind, results[kind])
                    save_report(report, report_path)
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
        if viewer is not None:
            viewer.close()
        for envs in environments.values():
            for env in envs:
                env.stop()
        save_report(report, report_path)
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
    parser.add_argument("--keyboard", action="store_true", help="Control an amp_command policy with the arrow keys")
    parser.add_argument("--randomized", action="store_true")
    parser.add_argument("--terrain", choices=("flat", "slope_up", "slope_down", "rough", "stairs"))
    parser.add_argument("--output", help="Optional report JSON path; videos are saved inside the selected run")
    parser.add_argument("--checkpoint-kind", choices=("best", "latest"), default="best")
    parser.add_argument("--no-video", action="store_true", help="Skip video recording for metric-only evaluation")
    parser.add_argument("--video-fps", type=int, default=30)
    args = parser.parse_args()
    result = evaluate(args.checkpoint, args.episodes, args.steps, not args.headless, args.randomized, args.terrain,
                      record=not args.no_video, output=args.output, checkpoint_kind=args.checkpoint_kind,
                      video_fps=args.video_fps, until_closed=not args.headless, num_robots=args.num_robots,
                      keyboard=args.keyboard)
    print(json.dumps({name: {k: v for k, v in entry.items() if k != "episodes"}
                      for name, entry in result["terrains"].items()}, indent=2))


if __name__ == "__main__":
    main()
