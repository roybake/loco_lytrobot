"""Render recorded motion poses on the training robot."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import mujoco
import numpy as np

from loco_mujoco.core.visuals.mp4 import MP4Writer
from loco_mujoco.lytrobot.model import PROJECT_ROOT, build_spec
from loco_mujoco.lytrobot.motion import load_clip
from loco_mujoco.lytrobot.train import load_config


def render_motion(model, source, output, fps, clip_index, reference):
    with np.load(source) as archive:
        clip_count = len(archive["split_points"])-1
    clips = range(clip_count) if clip_index is None else (clip_index,)
    if clip_index is not None and not 0 <= clip_index < clip_count:
        raise ValueError(f"Clip index must be in [0, {clip_count-1}]")
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("feet_down").id)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 135, -15, 2.4
    writer = MP4Writer(output, fps, 1920, 1080, compress=False)
    try:
        with mujoco.Renderer(model, height=1080, width=1920) as renderer:
            for clip in clips:
                poses, velocities, _ = load_clip(
                    source, model, 1/fps, clip_to_joint_limits=reference.clip_to_joint_limits,
                    offset=(reference.get("root_x_offset", 0.0), 0.0, 0.0),
                    knee_flexion_slowdown=reference.get("knee_flexion_slowdown"),
                    preserve_root_xy_velocity=True, clip_index=clip)
                for frame, (pose, velocity) in enumerate(zip(poses, velocities)):
                    data.qpos[:], data.qvel[:] = pose, velocity
                    mujoco.mj_forward(model, data)
                    camera.lookat[:] = data.qpos[:3]+np.array([0, 0, -0.3])
                    renderer.update_scene(data, camera=camera)
                    pixels = renderer.render().copy()
                    cv2.rectangle(pixels, (0, 0), (1920, 100), (20, 25, 35), -1)
                    cv2.putText(pixels, source.name, (28, 40), cv2.FONT_HERSHEY_SIMPLEX,
                                0.9, (240, 240, 240), 2, cv2.LINE_AA)
                    label = (f"Clip {clip+1}/{clip_count}    t={frame/fps:.2f}s    "
                             f"root speed={np.linalg.norm(velocity[:2]):.2f} m/s")
                    cv2.putText(pixels, label, (28, 80), cv2.FONT_HERSHEY_SIMPLEX,
                                0.8, (190, 215, 235), 2, cv2.LINE_AA)
                    writer.write(pixels)
                print(f"{source.name}: {clip+1}/{clip_count}, {len(poses)} frames", flush=True)
    finally:
        writer.release()
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--config", default="amp_command")
    parser.add_argument("--output")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--clip", type=int, help="Zero-based clip index; defaults to all clips")
    args = parser.parse_args()
    if args.fps < 1:
        parser.error("fps must be positive")
    env = load_config(args.config).environment
    paths = args.paths or env.reference.get("expert_paths", [env.reference.path])
    output = Path(args.output) if args.output else PROJECT_ROOT/"runs/motion_preview"/datetime.now(
        ZoneInfo("Asia/Singapore")).strftime("%m%d-%H%M%S")
    output.mkdir(parents=True, exist_ok=True)
    model = build_spec(task=env.task, collision=env.collision, terrain=env.get("terrain")).compile()
    model.vis.global_.offwidth, model.vis.global_.offheight = 1920, 1080
    for path in paths:
        source = Path(path)
        if not source.is_absolute():
            source = PROJECT_ROOT/source
        suffix = "" if args.clip is None else f"_clip{args.clip+1}"
        render_motion(model, source, output/f"{source.stem}{suffix}.mp4", args.fps, args.clip, env.reference)


if __name__ == "__main__":
    main()
