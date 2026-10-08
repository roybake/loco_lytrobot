"""Replay every frame of the original stair reference in its authoring scene."""
import os
from pathlib import Path
import time

os.environ["MUJOCO_GL"] = "glfw"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import mujoco
import mujoco.viewer
import numpy as np
from omegaconf import OmegaConf
from loco_mujoco.lytrobot.motion import reference_frame_times


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_reference():
    reference = OmegaConf.load(PROJECT_ROOT / "configs/deepmimic.yaml").environment.reference
    path = PROJECT_ROOT / reference.path
    robot = PROJECT_ROOT / "robot"
    spec = mujoco.MjSpec.from_file(str(robot / "terrains/stairs.xml"))
    for mesh in spec.meshes:
        mesh.file = str(robot / Path(mesh.file).name)
    model = spec.compile()
    with np.load(path) as clip:
        names = clip["joint_names"].tolist()
        qpos = clip["qpos"].astype(np.float64)
        qvel = clip["qvel"].astype(np.float64)
        frequency = float(clip["frequency"])
    if names != [model.joint(i).name for i in range(model.njnt)]:
        raise ValueError("The reference joint order must match the stair scene")
    if qpos.shape != (len(qpos), model.nq) or qvel.shape != (len(qpos), model.nv):
        raise ValueError("The reference state dimensions must match the stair scene")
    qpos[:, 0] += float(reference.root_x_offset)
    knees = [model.joint("knee_angle_"+side).qposadr[0] for side in ("r", "l")]
    times, _ = reference_frame_times(qpos[:, knees], frequency, reference.knee_flexion_slowdown)
    for frame in range(len(qpos)):
        a, b = max(0, frame-1), min(len(qpos)-1, frame+1)
        mujoco.mj_differentiatePos(model, qvel[frame], times[b]-times[a], qpos[a], qpos[b])
    return model, qpos, qvel, times


def set_frame(model, data, qpos, qvel, frame, times):
    data.qpos[:] = qpos[frame]
    data.qvel[:] = qvel[frame]
    data.time = times[frame]
    mujoco.mj_forward(model, data)


def main():
    model, qpos, qvel, times = load_reference()
    data = mujoco.MjData(model)
    set_frame(model, data, qpos, qvel, 0, times)
    paused = False

    def key_callback(key):
        nonlocal paused
        if key == 32:  # Space.
            paused = not paused

    print(f"Stair reference: {len(qpos)} poses, {times[-1]:.3f} s; "
          "rapid knee flexion slowed locally. Space: pause/resume.", flush=True)
    with mujoco.viewer.launch_passive(
            model, data, key_callback=key_callback,
            show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = model.body("pelvis").id
            viewer.cam.distance = 3.8
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -20
            viewer.opt.sitegroup[:] = 0
        frame = 0
        while viewer.is_running():
            started = time.monotonic()
            with viewer.lock():
                set_frame(model, data, qpos, qvel, frame, times)
            viewer.sync(state_only=True)
            duration = times[frame+1]-times[frame] if frame+1 < len(times) else 0.025
            time.sleep(max(0.0, duration - (time.monotonic() - started)))
            if not paused:
                frame = (frame + 1) % len(qpos)


if __name__ == "__main__":
    main()
