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
if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl" if "--headless" in sys.argv else "glfw")

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from .env import LYTRobot
from .checkpoints import checkpoint_run_directory, load_checkpoint, resolve_checkpoint, timed_directory
from .preview import PolicyViewer
from .components import motion_tracking_errors


def load_evaluation_policy(checkpoint):
    if checkpoint.suffix == ".onnx":
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(checkpoint), sess_options=options,
                                       providers=["CPUExecutionProvider"])
        metadata = session.get_modelmeta().custom_metadata_map
        config = OmegaConf.create(json.loads(metadata["config"]))
        indices = np.asarray(json.loads(metadata["actor_indices"]), dtype=int)
        def apply(observation):
            inputs = np.asarray(observation, dtype=np.float32)[indices][None]
            return session.run(["actions"], {"observations": inputs})[0][0]
        return config, apply, json.loads(metadata["observation_contract"])
    if checkpoint.suffix == ".pt":
        import torch
        from .torch_policy import load_actor
        actor, data = load_actor(checkpoint)
        config = OmegaConf.create(data["config"])
        indices = np.asarray(data["actor_config"]["actor_indices"], dtype=int)
        def apply(observation):
            inputs = torch.from_numpy(np.asarray(observation, dtype=np.float32)[indices][None])
            with torch.inference_mode():
                return actor(inputs).numpy()[0]
        return config, apply, data["observation_contract"]
    conf, state, metadata = load_checkpoint(checkpoint)
    return conf.config, jax.jit(lambda obs: conf.network.apply(
        {"params": state.train_state.params, "run_stats": state.train_state.run_stats}, jnp.asarray(obs))[0].mean()), metadata.get("observation_contract")


def run_episode(env, apply, seed, kind, directory, limit, record, video_fps, viewer=None):
    with viewer.lock() if viewer is not None else nullcontext():
        obs = env.reset(jax.random.PRNGKey(seed))
    initial = env._data.qpos[:3].copy()
    episode_return, root_error, absorbing = 0.0, [], False
    joint_error, foot_error = [], []
    motion_failed = False
    route_failed, done = False, False
    up_complete = down_complete = False
    steps_done, stop_reason = 0, None
    video = None
    video_path = directory / "videos" / f"{kind}_{seed+1:03d}.mp4"
    try:
        if record:
            from .video import EpisodeVideo
            with viewer.lock() if viewer is not None else nullcontext():
                video = EpisodeVideo(env, video_path, fps=video_fps)
            video.capture(0)
        for _ in range(limit):
            if viewer is not None and not viewer.is_running():
                stop_reason = "window_closed"
                break
            started = time.monotonic()
            action = np.asarray(apply(obs))
            with viewer.lock() if viewer is not None else nullcontext():
                obs, reward, absorbing, done, _ = env.step(action)
            steps_done += 1
            episode_return += float(reward)
            if env.task == "deepmimic":
                ref = env.th.get_current_traj_data(env._additional_carry, np)
                root_error.append(float(np.linalg.norm(env._data.qpos[:3]-ref.qpos[:3])))
                joints, feet = motion_tracking_errors(env, env._data, env._additional_carry, np)
                joint_error.append(joints.copy())
                foot_error.append(np.linalg.norm(feet, axis=-1))
                # Keep recording and assessing imitation after a deviation.
                # It must not cut the episode before the robot can recover.
                motion_failed |= bool(env._terminal_state_handler.motion_failed(
                    env, env._data, env._additional_carry, np))
                route_failed |= bool(env._terminal_state_handler.route_failed(
                    env, env._data, env._additional_carry, np))
                up_complete |= bool(env._data.qpos[0] >= 3.716708815217782 and not absorbing)
                down_complete |= bool(up_complete and env._data.qpos[0] >= 6.873168815217782 and not absorbing)
            if video is not None:
                video.capture(steps_done*env.dt)
            if viewer is not None:
                if not viewer.sync():
                    stop_reason = "window_closed"
                    break
                remaining = env.dt-(time.monotonic()-started)
                if remaining > 0:
                    time.sleep(remaining)
            if done:
                break
    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
    finally:
        if video is not None:
            video.close()
    final = env._data.qpos[:3].copy()
    if env.task == "deepmimic":
        target = np.asarray(env.th.traj.data.qpos[-1, :3])
        success = bool(not absorbing and not motion_failed and np.linalg.norm(final-target) < 0.35
                       and env._additional_carry.traj_state.subtraj_step_no >= env.th.len_trajectory(0)-2)
    else:
        success = bool(not absorbing and final[0]-initial[0] >= 4.0 and abs(final[1]-initial[1]) < 0.5)
    terminal = env._terminal_state_handler
    tracking_failed = route_failed
    fell = bool(absorbing and terminal.health_failed(env, env._data, np))
    if stop_reason is not None:
        termination_reason = stop_reason
    elif absorbing:
        termination_reason = "health_failed"
    elif env.task == "deepmimic" and env._additional_carry.traj_state.subtraj_step_no >= env.th.len_trajectory(0)-1:
        termination_reason = "reference_complete"
    else:
        termination_reason = "horizon" if done else "step_limit"
    return {"steps": steps_done, "return": episode_return, "fell": fell,
            "termination_reason": termination_reason,
            "tracking_failed": tracking_failed,
            "route_failed": route_failed, "motion_failed": motion_failed,
            "distance_m": float(final[0]-initial[0]), "success": success,
            "interrupted": stop_reason is not None, "video": str(video_path) if record else None,
            "stairs_up_completed": up_complete if env.task == "deepmimic" else None,
            "stairs_down_completed": down_complete if env.task == "deepmimic" else None,
            "mean_root_tracking_error_m": float(np.mean(root_error)) if root_error else None,
            "mean_joint_tracking_error_rad": float(np.sqrt(np.mean(np.asarray(joint_error)**2))) if joint_error else None,
            "max_joint_tracking_error_rad": float(np.max(np.abs(joint_error))) if joint_error else None,
            "mean_foot_tracking_error_m": float(np.mean(foot_error)) if foot_error else None,
            "max_foot_tracking_error_m": float(np.max(foot_error)) if foot_error else None}, stop_reason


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
             record=True, output=None, checkpoint_kind="best", video_fps=30, until_closed=False):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if steps is not None and steps < 1:
        raise ValueError("steps must be positive")
    if until_closed and not render:
        raise ValueError("until_closed requires a MuJoCo window (render=True)")
    checkpoint = resolve_checkpoint(checkpoint, checkpoint_kind, allow_onnx=True)
    config, apply, saved_contract = load_evaluation_policy(checkpoint)
    task = config.environment.task
    terrains = ["flat", "slope_up", "slope_down", "rough"] if task == "amp" else ["stairs"]
    if terrain is not None:
        if terrain not in terrains:
            raise ValueError(f"{terrain} is not supported by this {task} checkpoint")
        terrains = [terrain]
    directory = timed_directory(checkpoint_run_directory(checkpoint) / "evaluation",
                                str(config.get("run_timezone", "Asia/Singapore")))
    report_path = Path(output).expanduser().resolve() if output else directory / "report.json"
    report = {"checkpoint": str(checkpoint), "task": task, "randomized": randomized,
              "output_directory": str(directory), "report": str(report_path), "terrains": {},
              "control_frequency_hz": float(config.get("control_frequency_hz", 100)),
              "stop_reason": "running"}
    print(f"[测试目录] {directory}", flush=True)
    if until_closed:
        print("[测试] 持续循环，关闭 MuJoCo 窗口后停止并保存视频、报告", flush=True)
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
                            length_bias=0, delay_max_steps=0, speed_range=[env_config["target_speed"]]*2)
                        env_config["control"]["delay_max_steps"] = 0
                    if task == "amp":
                        env_config.setdefault("terrain", {})["types"] = [kind]
                    environments[kind] = LYTRobot(**env_config, headless=True)
                    from .train import observation_contract
                    if saved_contract != observation_contract(environments[kind]):
                        raise ValueError("Checkpoint robot/observation/action contract differs from the current model; "
                                         "evaluate a model trained with the current robot")
                env = environments[kind]
                if render and active_kind != kind:
                    if viewer is not None:
                        viewer.close()
                    viewer = PolicyViewer(env)
                    active_kind = kind
                limit = steps if steps is not None else (
                    int(env.th.len_trajectory(0))+10 if task == "deepmimic" else 1000)
                for _ in range(episodes):
                    seed = len(results[kind])
                    result, stop_reason = run_episode(
                        env, apply, seed, kind, directory, limit, record, video_fps, viewer)
                    results[kind].append(result)
                    update_report(report, kind, results[kind])
                    save_report(report, report_path)
                    print(f"[回合] {kind} #{seed+1}；{result['steps']} 步；"
                          f"回报 {result['return']:.3f}；前进 {result['distance_m']:.3f}m；"
                          f"结束原因 {result['termination_reason']}；成功 {result['success']}；"
                          f"路线误差曾超标 {result['route_failed']}；"
                          f"动作误差曾超标 {result['motion_failed']}", flush=True)
                    if stop_reason is not None:
                        break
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
        for env in environments.values():
            env.stop()
        save_report(report, report_path)
    print(f"[报告已保存] {report_path}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--episodes", type=int, default=3,
                        help="Episodes per terrain per round; GUI repeats until closed, headless runs one round")
    parser.add_argument("--steps", type=int)
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--render", action="store_true", help="Open MuJoCo (the default)")
    display.add_argument("--headless", action="store_true", help="Run a fixed number of episodes without a window")
    parser.add_argument("--randomized", action="store_true")
    parser.add_argument("--terrain", choices=("flat", "slope_up", "slope_down", "rough", "stairs"))
    parser.add_argument("--output", help="Optional report JSON path; videos are saved inside the selected run")
    parser.add_argument("--checkpoint-kind", choices=("best", "latest"), default="best")
    parser.add_argument("--no-video", action="store_true", help="Skip video recording for metric-only evaluation")
    parser.add_argument("--video-fps", type=int, default=30)
    args = parser.parse_args()
    result = evaluate(args.checkpoint, args.episodes, args.steps, not args.headless, args.randomized, args.terrain,
                      record=not args.no_video, output=args.output, checkpoint_kind=args.checkpoint_kind,
                      video_fps=args.video_fps, until_closed=not args.headless)
    print(json.dumps({name: {k: v for k, v in entry.items() if k != "episodes"}
                      for name, entry in result["terrains"].items()}, indent=2))


if __name__ == "__main__":
    main()
