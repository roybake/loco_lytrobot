import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .config import ROOT, RobotConfig


def render_video(
  path,
  motions,
  fps,
  velocity=None,
  readings=None,
  stages=None,
  velocity_result="",
):
  path = path.resolve()
  path.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=path.parent) as folder:
    data = Path(folder) / "poses.npz"
    fields = dict(
      motion=np.concatenate([clip["motion"] for clip in motions]),
      motion_ends=np.cumsum([len(clip["motion"]) for clip in motions]),
      motion_names=[clip["name"] for clip in motions],
      motion_results=[clip["motion_result"] for clip in motions],
      fps=fps,
    )
    if velocity is None or readings is not None:
      fields["reference"] = np.concatenate([clip["reference"] for clip in motions])
    if velocity is not None:
      fields["velocity"] = velocity
    if readings is not None:
      fields.update(
        readings=readings,
        stages=stages,
        velocity_result=velocity_result,
      )
    np.savez(data, **fields)
    environment = {**os.environ, "MUJOCO_GL": "egl"}
    if environment.get("LIBGL_ALWAYS_SOFTWARE") == "1":
      environment["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run(
      [sys.executable, "-m", "supermimic.tasks.lyt.video", str(data), str(path)],
      cwd=ROOT,
      env=environment,
      check=True,
    )
  return path


def encode(data, path):
  import mujoco

  if os.environ.get("LIBGL_ALWAYS_SOFTWARE") == "1":
    import ctypes

    from mujoco.egl import egl_ext as EGL

    extensions = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(
      EGL.eglGetProcAddress(b"eglQueryDeviceStringEXT")
    )
    for index, device in enumerate(EGL.eglQueryDevicesEXT()):
      if b"EGL_MESA_device_software" in (extensions(device, 0x3055) or b""):
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(index)
        break
    else:
      raise RuntimeError("No Mesa software rendering device is available")

  from .robot import build_model

  with np.load(data) as poses:
    motion = poses["motion"].astype(np.float64)
    tracking_only = "velocity" not in poses
    trajectories = (motion,) if tracking_only else (motion, poses["velocity"])
    fps = float(poses["fps"])
    motion_ends = poses["motion_ends"]
    motion_starts = np.concatenate(([0], motion_ends[:-1]))
    motion_names = poses["motion_names"]
    motion_results = poses["motion_results"]
    control = "readings" in poses
    if tracking_only or control:
      reference = poses["reference"].astype(np.float64)
    if control:
      readings, stages = poses["readings"], poses["stages"]
      velocity_result = str(poses["velocity_result"])
  model = build_model(RobotConfig(), detailed=True)
  state = mujoco.MjData(model)
  reference_state = mujoco.MjData(model)
  options = mujoco.MjvOption()
  perturb = mujoco.MjvPerturb()
  camera = mujoco.MjvCamera()
  camera.distance, camera.azimuth, camera.elevation = 2.5, 135, -13
  width, height, video_fps = 960, 1080, 60
  panels = 1 if tracking_only else 2
  motion_video_ends = np.cumsum(
    np.ceil((motion_ends - motion_starts) * video_fps / fps).astype(int)
  )
  motion_video_starts = np.concatenate(([0], motion_video_ends[:-1]))
  model.vis.global_.offwidth, model.vis.global_.offheight = width, height
  delta = np.empty(model.nv)
  label = "fontcolor=white:fontsize=36:box=1:boxcolor=black@0.65:boxborderw=6:y=16"
  overlay = f"drawtext=text='Motion tracking':x=16:{label}"
  if not tracking_only:
    overlay += f",drawtext=text='Velocity control':x={width + 16}:{label}"
  if control:
    overlay = (
      f"drawtext=text='Motion + reference gait':x=16:{label},"
      f"drawtext=text='Speed and direction commands':x={width + 16}:{label}"
    )
  command = [
    "ffmpeg",
    "-hide_banner",
    "-loglevel",
    "error",
    "-y",
    "-f",
    "rawvideo",
    "-pixel_format",
    "rgb24",
    "-video_size",
    f"{width * panels}x{height}",
    "-framerate",
    str(video_fps),
    "-i",
    "-",
    "-an",
    "-vf",
    overlay,
    "-c:v",
    "libx264",
    "-preset",
    "veryfast",
    "-threads",
    "2",
    "-pix_fmt",
    "yuv420p",
    "-movflags",
    "+faststart",
    str(path),
  ]
  with (
    mujoco.Renderer(model, height=height, width=width) as renderer,
    subprocess.Popen(command, stdin=subprocess.PIPE) as encoder,
  ):
    image = np.empty((height, width * panels, 3), dtype=np.uint8)
    pixels = np.empty((height, width, 3), dtype=np.uint8)
    viewport = mujoco.MjrRect(0, 0, width, height)
    frames = int(motion_video_ends[-1])
    if not tracking_only:
      frames = max(frames, math.ceil(len(trajectories[1]) * video_fps / fps))
    if control:
      frames += video_fps
    for i in range(frames):
      clip = min(
        np.searchsorted(motion_video_ends, i, side="right"), len(motion_ends) - 1
      )
      for panel, trajectory in enumerate(trajectories):
        if panel == 0:
          start, end = motion_starts[clip], motion_ends[clip]
          source_frame = start + (i - motion_video_starts[clip]) * fps / video_fps
        else:
          end = len(trajectory)
          source_frame = i * fps / video_fps
        first = min(int(source_frame), end - 1)
        following = min(first + 1, end - 1)
        state.qpos[:] = trajectory[first]
        # Interpolate at 60 Hz in configuration space, including the free-root
        # quaternion, while keeping the simulation's original playback speed.
        mujoco.mj_differentiatePos(
          model, delta, 1.0, trajectory[first], trajectory[following]
        )
        mujoco.mj_integratePos(model, state.qpos, delta, min(source_frame - first, 1.0))
        mujoco.mj_forward(model, state)
        camera.lookat[:] = (state.qpos[0], state.qpos[1], 0.50)
        renderer.update_scene(state, camera)
        if (tracking_only or control) and panel == 0:
          reference_state.qpos[:] = reference[first]
          mujoco.mj_differentiatePos(
            model, delta, 1.0, reference[first], reference[following]
          )
          mujoco.mj_integratePos(
            model, reference_state.qpos, delta, min(source_frame - first, 1.0)
          )

          # Match XY and heading to compare joint poses without obscuring the
          # gait under root-position drift. Reference height stays unchanged.
          def heading(quat):
            w, x, y, z = quat
            return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

          angle = heading(state.qpos[3:7]) - heading(reference_state.qpos[3:7])
          rotation = np.array([math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)])
          mujoco.mju_mulQuat(
            reference_state.qpos[3:7], rotation, reference_state.qpos[3:7].copy()
          )
          reference_state.qpos[:2] = state.qpos[:2]
          mujoco.mj_forward(model, reference_state)
          first_geom = renderer.scene.ngeom
          mujoco.mjv_addGeoms(
            model,
            reference_state,
            options,
            perturb,
            mujoco.mjtCatBit.mjCAT_DYNAMIC,
            renderer.scene,
          )
          for geom in renderer.scene.geoms[first_geom : renderer.scene.ngeom]:
            geom.rgba[:] = (0.1, 0.75, 1.0, 0.35)
        rendered = renderer.render()
        if panel == 0:
          elapsed = (min(source_frame, end) - start) / fps
          status = motion_results[clip] if source_frame >= end - 1 else "Running"
          text = (
            f"Clip {clip + 1}/{len(motion_ends)}: {motion_names[clip]}\n"
            f"Time: {elapsed:.2f} s | {status}"
          )
          if tracking_only or control:
            # Use consecutive source frames from this clip, including at its end.
            left = max(start, min(first, end - 2))
            right = min(left + 1, end - 1)
            speed = np.linalg.norm(trajectory[right, :2] - trajectory[left, :2]) * fps
            ref_speed = np.linalg.norm(reference[right, :2] - reference[left, :2]) * fps
            text += (
              f"\nGround speed: {speed:.2f} m/s | Reference: {ref_speed:.2f} m/s\n"
              "Solid: policy | Cyan: reference\n"
              "Reference XY/yaw aligned for pose comparison"
            )
        elif control:
          elapsed = min(source_frame, end) / fps
          status = velocity_result if source_frame >= end - 1 else "Running"
          target_speed, target_turn, speed, turn, vx, vy, yaw = readings[first]
          text = (
            f"Time: {elapsed:.2f} s | {stages[first]} | {status}\n"
            f"Requested: {target_speed:.2f} m/s | {target_turn:+.2f} rad/s\n"
            f"Slewed cmd: {speed:.2f} m/s | {turn:+.2f} rad/s\n"
            f"Actual: {vx:.2f} m/s | {yaw:+.2f} rad/s\n"
            f"Error: {math.hypot(vx - speed, vy):.2f} m/s | {abs(yaw - turn):.2f} rad/s"
          )
        if panel == 0 or control:
          # Overlay onto the current framebuffer after the scene render.
          mujoco.mjr_overlay(
            mujoco.mjtFont.mjFONT_NORMAL,
            mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
            viewport,
            text,
            "",
            renderer._mjr_context,
          )
          mujoco.mjr_readPixels(pixels, None, viewport, renderer._mjr_context)
          rendered = np.flipud(pixels)
        image[:, panel * width : (panel + 1) * width] = rendered
      encoder.stdin.write(image.tobytes())
    encoder.stdin.close()
    if encoder.wait() != 0:
      raise subprocess.CalledProcessError(encoder.returncode, command)


if __name__ == "__main__":
  encode(*sys.argv[1:])
