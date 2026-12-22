import argparse
import queue
import tempfile
import time
from pathlib import Path

import glfw
import mujoco
import mujoco.viewer
import numpy as np
from scipy.spatial.transform import Rotation

from supermimic.tasks.lyt.config import ROOT, load_config
from supermimic.tasks.lyt.reference import prepare_motions
from supermimic.tasks.lyt.robot import build_model


def load_motions(cfg):
  motions = []
  with tempfile.TemporaryDirectory(prefix="supermimic_preview_") as folder:
    for path in prepare_motions(cfg, folder):
      with np.load(path) as clip:
        poses = np.concatenate(
          (clip["root_pos_w"], clip["root_quat_w"], clip["joint_pos"]), axis=1
        )
        rotation = Rotation.from_quat(poses[:, [4, 5, 6, 3]])
        velocities = np.concatenate(
          (
            clip["root_lin_vel_w"],
            rotation.inv().apply(clip["root_ang_vel_w"]),
            clip["joint_vel"],
          ),
          axis=1,
        )
        motions.append((Path(path).stem, poses, velocities))
  return motions


def preview(cfg, motions, index):
  model = build_model(cfg, detailed=True)
  data = mujoco.MjData(model)
  keys = queue.SimpleQueue()
  elapsed, rate, paused = 0.0, 1.0, False
  data.qpos[:] = motions[index][1][0]
  mujoco.mj_forward(model, data)
  with mujoco.viewer.launch_passive(
    model, data, key_callback=keys.put, show_left_ui=False, show_right_ui=False
  ) as viewer:
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.5, 135, -15
    previous = time.monotonic()
    while viewer.is_running():
      started = time.monotonic()
      if not paused:
        elapsed += (started - previous) * rate
      previous = started
      while not keys.empty():
        key = keys.get()
        if key == glfw.KEY_SPACE:
          paused = not paused
        elif key in (glfw.KEY_RIGHT, glfw.KEY_LEFT):
          index = (index + (1 if key == glfw.KEY_RIGHT else -1)) % len(motions)
          elapsed = 0.0
        elif key == glfw.KEY_R:
          elapsed = 0.0
        elif key in (glfw.KEY_UP, glfw.KEY_DOWN):
          rate = min(4.0, max(0.125, rate * (2 if key == glfw.KEY_UP else 0.5)))
      name, poses, velocities = motions[index]
      duration = (len(poses) - 1) * cfg.dt
      # Show the endpoint for one frame before advancing to the next recording.
      if elapsed > duration + 1 / 60 * rate:
        index = (index + 1) % len(motions)
        elapsed = 0.0
        name, poses, velocities = motions[index]
        duration = (len(poses) - 1) * cfg.dt
      frame = min(round(elapsed / cfg.dt), len(poses) - 1)
      with viewer.lock():
        data.qpos[:], data.qvel[:] = poses[frame], velocities[frame]
        data.time = frame * cfg.dt
        mujoco.mj_forward(model, data)
        viewer.cam.lookat[:] = data.xpos[model.body("pelvis").id]
      viewer.set_texts(
        (
          mujoco.mjtFontScale.mjFONTSCALE_150,
          mujoco.mjtGridPos.mjGRID_TOPLEFT,
          f"SuperMimic reference {index + 1}/{len(motions)}: {name}\n"
          f"Time {frame * cfg.dt:.2f}/{duration:.2f} s | "
          f"Speed {np.linalg.norm(data.qvel[:2]):.2f} m/s\n"
          f"Playback {rate:g}x | {'Paused' if paused else 'Playing'}\n"
          "Left/Right: motion | Space: pause | Up/Down: playback speed | R: restart\n"
          "Reference pose playback",
          "",
        )
      )
      viewer.sync()
      time.sleep(max(0.0, 1 / 60 - (time.monotonic() - started)))


def main():
  parser = argparse.ArgumentParser(description="Preview SuperMimic training motions.")
  parser.add_argument("--config", type=Path, default=ROOT / "config.toml")
  parser.add_argument("--motion", default="B1_stand_to_walk", help="Initial motion name")
  args = parser.parse_args()
  cfg, _ = load_config(args.config)
  motions = load_motions(cfg)
  names = [motion[0] for motion in motions]
  if args.motion not in names:
    parser.error(f"Unknown motion {args.motion!r}; choose from: {', '.join(names)}")
  for name, poses, velocities in motions:
    print(
      f"{name}: {(len(poses) - 1) * cfg.dt:.2f} s, "
      f"mean speed {np.linalg.norm(velocities[:, :2], axis=1).mean():.2f} m/s",
      flush=True,
    )
  print("Opening SuperMimic reference viewer", flush=True)
  preview(cfg, motions, names.index(args.motion))


if __name__ == "__main__":
  main()
