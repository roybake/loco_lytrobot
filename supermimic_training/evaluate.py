import argparse
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from queue import SimpleQueue

if "--keyboard" in sys.argv or "--viewer" in sys.argv:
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
def view_policy(robot, policy, speed, policy_format):
  import glfw
  import mujoco.viewer

  sim = CommandSimulation(robot)
  obs = sim.reset()
  history = obs["actor"][:, None].repeat(1, robot.history, 1)
  drive = DriveCommand(speed, robot if policy_format == FORMAT else None)
  keys = SimpleQueue()
  moving = False
  with mujoco.viewer.launch_passive(
    sim.model, sim.data, key_callback=keys.put, show_left_ui=True, show_right_ui=True
  ) as viewer:
    with viewer.lock():
      viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
      viewer.cam.trackbodyid = sim.root_id
      viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.5, 135, -15
    while viewer.is_running():
      started = time.monotonic()
      while not keys.empty():
        key = keys.get()
        if key == glfw.KEY_UP:
          moving = True
        elif key == glfw.KEY_DOWN:
          moving = False
      command = drive.update(moving, 0, obs["full_state"][:, 3:7])
      action = policy(history, command)
      with viewer.lock():
        obs, done = sim.step(action)
        if done.item():
          obs = sim.reset()
          drive.reset()
          moving = False
      history = advance_history(history, obs["actor"], done)
      viewer.sync()
      time.sleep(max(0, robot.dt - (time.monotonic() - started)))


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
  terrain = parser.add_mutually_exclusive_group()
  for name in ("rough", "slope"):
    terrain.add_argument(f"--{name}", dest="scene_name", action="store_const", const=name,
                         help=f"Use robot/terrains/{name}.xml with --keyboard")
  parser.add_argument("--domain-randomization", action="store_true",
                      help="Sample the full checkpoint randomization ranges with --keyboard")
  display.add_argument("--keyboard", action="store_true")
  display.add_argument(
    "--viewer",
    action="store_true",
    help="Open the native MuJoCo viewer (Up: walk, Down: stop)",
  )
  display.add_argument("--video", type=Path)
  args = parser.parse_args()
  if args.domain_randomization and not args.keyboard:
    parser.error("--domain-randomization requires --keyboard")
  if args.scene_name and not args.keyboard:
    parser.error(f"--{args.scene_name} requires --keyboard")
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
    keyboard(robot, policy, walk_speed=args.walk_speed, policy_format=policy_format,
             scene_name=args.scene_name, domain_randomization=args.domain_randomization)
  elif args.viewer:
    speed = low if args.walk_speed is None else args.walk_speed
    view_policy(robot, policy, speed, policy_format)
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
