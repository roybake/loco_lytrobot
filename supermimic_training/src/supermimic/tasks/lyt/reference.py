from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

from .config import ROOT
from .robot import build_model


def resample_clip(model, names, poses, velocities, hz, dt):
  if names[0] != "root" or len(names) != len(set(names)):
    raise ValueError("Reference requires a free root and unique joint names")
  if (
    len(poses) < 2
    or not np.isfinite(hz)
    or hz <= 0
    or poses.shape[1] != len(names) + 6
    or velocities.shape != (len(poses), len(names) + 5)
    or not np.isfinite(poses).all()
    or not np.isfinite(velocities).all()
  ):
    raise ValueError("Invalid reference pose, velocity or frequency")
  q = np.broadcast_to(model.qpos0, (len(poses), model.nq)).copy()
  v = np.zeros((len(poses), model.nv))
  q[:, :7], v[:, :6] = poses[:, :7], velocities[:, :6]
  for joint in range(1, model.njnt):
    name = model.joint(joint).name
    if name in names:
      column = names.index(name)
      q[:, model.jnt_qposadr[joint]] = poses[:, 6 + column]
      v[:, model.jnt_dofadr[joint]] = velocities[:, 5 + column]
    elif not name.startswith("mtp_angle_"):
      raise ValueError(f"Reference is missing joint {name}")
  times = np.arange(len(q)) / hz
  ticks = np.minimum(np.arange(int(np.ceil(times[-1] / dt - 1e-9)) + 1) * dt, times[-1])
  rotations = Rotation.from_quat(q[:, [4, 5, 6, 3]])
  q = interp1d(times, q, axis=0)(ticks)
  q[:, 3:7] = Slerp(times, rotations)(ticks).as_quat()[:, [3, 0, 1, 2]]
  for joint in np.flatnonzero(model.jnt_limited):
    values = q[:, model.jnt_qposadr[joint]]
    low, high = model.jnt_range[joint]
    if ((values < low - 1e-5) | (values > high + 1e-5)).any():
      raise ValueError(f"Reference exceeds physical limits: {model.joint(joint).name}")
  for kind, child, parent, coefficients in zip(
    model.eq_type, model.eq_obj1id, model.eq_obj2id, model.eq_data, strict=True
  ):
    if kind == mujoco.mjtEq.mjEQ_JOINT and parent >= 0:
      q[:, model.jnt_qposadr[child]] = np.polynomial.polynomial.polyval(
        q[:, model.jnt_qposadr[parent]], coefficients[:5]
      )
  source_velocity = interp1d(times, v, axis=0)(ticks)
  v = np.empty((len(q), model.nv))
  for index in range(len(q)):
    before, after = max(0, index - 1), min(len(q) - 1, index + 1)
    mujoco.mj_differentiatePos(
      model, v[index], (after - before) * dt, q[before], q[after]
    )
  if np.ptp(poses[:, :2], axis=0).max() < 1e-6:
    v[:, :2] = source_velocity[:, :2]
  return q.astype(np.float32), v.astype(np.float32)


def prepare_motions(cfg, output):
  model = build_model(cfg)
  path = ROOT / cfg.reference_path
  output = Path(output)
  output.mkdir(parents=True, exist_ok=True)
  with np.load(path) as source:
    if not bool(source["loop"]) or not np.array_equal(
      source["split_points"], [0, len(source["qpos"])]
    ):
      raise ValueError("Commanded walking requires one looping reference clip")
    q, v = resample_clip(
      model,
      source["joint_names"].tolist(),
      source["qpos"],
      source["qvel"],
      float(source["frequency"]),
      cfg.dt,
    )
  target = output / path.name
  rotation = Rotation.from_quat(q[:, [4, 5, 6, 3]])
  np.savez(
    target,
    root_pos_w=q[:, :3],
    root_quat_w=q[:, 3:7],
    root_lin_vel_w=v[:, :3],
    root_ang_vel_w=rotation.apply(v[:, 3:6]),
    joint_pos=q[:, 7:],
    joint_vel=v[:, 6:],
    joint_names=np.asarray([model.joint(i).name for i in range(1, model.njnt)]),
    fps=1 / cfg.dt,
  )
  return [str(target.resolve())]
