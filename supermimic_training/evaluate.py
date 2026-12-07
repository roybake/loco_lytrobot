import argparse
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

if "--keyboard" in sys.argv:
  os.environ["MUJOCO_GL"] = "glfw"
  os.environ["LIBGL_ALWAYS_SOFTWARE"] = "0"
elif "--video" in sys.argv:
  os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

from supermimic.tasks.lyt.config import RobotConfig
from supermimic.tasks.lyt.evaluation import (
  CommandSimulation,
  DriveCommand,
  OnnxPolicy,
  advance_history,
  keyboard,
  terrain_trial,
)
from supermimic.tasks.lyt.policy import FORMAT
from supermimic.tasks.lyt.runner import build_evaluation_policy, read_checkpoint


@torch.no_grad()
def rollout(robot, policy, speeds, video, policy_format=FORMAT):
  sim = CommandSimulation(robot)
  results = []
  with ExitStack() as stack:
    render = None
    if video is not None:
      import imageio.v2 as imageio
      import mujoco

      video.parent.mkdir(parents=True, exist_ok=True)
      renderer = stack.enter_context(mujoco.Renderer(sim.model, height=480, width=640))
      stride = max(1, round(1 / (25 * robot.dt)))
      writer = stack.enter_context(
        imageio.get_writer(str(video), fps=1 / (stride * robot.dt))
      )
      camera = mujoco.MjvCamera()
      camera.distance, camera.azimuth, camera.elevation = 2.5, 135, -15

      def render(step):
        if step % stride == 0:
          camera.lookat[:] = sim.data.xpos[sim.root_id]
          renderer.update_scene(sim.data, camera=camera)
          writer.append_data(renderer.render())

    for speed in speeds:
      if sim.terrain is not None:
        results.append(terrain_trial(sim, policy, speed, render))
        continue
      obs = sim.reset()
      history = obs["actor"][:, None].repeat(1, robot.history, 1)
      drive = DriveCommand(float(speed), robot if policy_format == FORMAT else None)
      start = sim.data.qpos[:2].copy()
      for step in range(1, robot.episode_steps + 1):
        command = drive.update(True, 0, obs["full_state"][:, 3:7])
        obs, done = sim.step(policy(history, command))
        if render is not None:
          render(step - 1)
        if done.item():
          break
        history = advance_history(history, obs["actor"], done)
      seconds = step * robot.dt
      direction = np.array([np.cos(drive.target_heading), np.sin(drive.target_heading)])
      results.append(
        dict(
          target_mps=float(speed),
          mean_forward_mps=float((sim.data.qpos[:2] - start) @ direction / seconds),
          seconds=seconds,
          completed=not bool(done.item()),
        )
      )
  return results


def main():
  parser = argparse.ArgumentParser(
    description="Run the autonomous LYT policy from standing, without motion files."
  )
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--episodes", type=int, default=5)
  parser.add_argument(
    "--walk-speed", type=float, help="Target straight walking speed (m/s)"
  )
  display = parser.add_mutually_exclusive_group()
  display.add_argument("--keyboard", action="store_true")
  display.add_argument("--video", type=Path)
  args = parser.parse_args()
  torch.set_num_threads(1)
  path = args.checkpoint.expanduser()
  if path.suffix == ".onnx":
    policy = OnnxPolicy(path)
    policy_format = policy.policy_format
    robot_config = json.loads((path.parent / "config.json").read_text())["robot"]
    robot = RobotConfig.for_evaluation(robot_config)
  else:
    robot, actor = build_evaluation_policy(read_checkpoint(path), "cpu")
    policy = actor.act
    policy_format = actor.policy_format
  low, high = robot.walking_speed
  if args.walk_speed is not None and not low <= args.walk_speed <= high:
    parser.error(f"--walk-speed must be in [{low}, {high}] m/s")
  if args.episodes < 1:
    parser.error("--episodes must be positive")
  if args.keyboard:
    keyboard(robot, policy, walk_speed=args.walk_speed, policy_format=policy_format)
  else:
    speeds = (
      np.linspace(low, high, args.episodes)
      if args.walk_speed is None
      else [args.walk_speed] * args.episodes
    )
    print(
      json.dumps(rollout(robot, policy, speeds, args.video, policy_format), indent=2)
    )


if __name__ == "__main__":
  main()
