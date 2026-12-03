from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import interp1d
from scipy.sparse import csr_matrix, eye, hstack, vstack
from scipy.sparse.linalg import lsmr
from scipy.spatial.transform import Rotation, Slerp

from .config import FAST_WALK_REFERENCE, ROOT, STRIDE_SPEEDS, stride_reference
from .episode import ground_height
from .robot import FEET, build_model


def align_root_to_support(model, poses, dt):
  """Fit a smooth periodic root path to the reference's material-point motion."""
  poses = poses.astype(np.float64).copy()
  count = len(poses) - 1
  translation = poses[-1, :3] - poses[0, :3]
  data = mujoco.MjData(model)
  floor = model.geom("floor").id
  floor = model.geom("floor").id
  geoms = [model.geom(name).id for feet in FEET for name in feet]
  for pose in poses:
    pose[2], _ = ground_height(model, data, pose)
  velocities, counts = [], []
  jacobian = np.zeros((3, model.nv))
  for index, pose in enumerate(poses[:-1]):
    before = poses[index - 1].copy() if index else poses[-2].copy()
    if index == 0:
      before[:3] -= translation
    after = poses[index + 1]
    mujoco.mj_differentiatePos(model, data.qvel, 2 * dt, before, after)
    data.qpos[:] = pose
    data.qpos[2] -= 0.0005
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_collision(model, data)
    speeds, count_per_geom = np.zeros((4, 2)), np.zeros(4)
    for contact in data.contact:
      if contact.dist > 0 or floor not in contact.geom:
        continue
      geom = int(contact.geom[1] if contact.geom[0] == floor else contact.geom[0])
      if geom not in geoms:
        continue
      slot = geoms.index(geom)
      mujoco.mj_jac(
        model, data, jacobian, None, contact.pos, int(model.geom_bodyid[geom])
      )
      speeds[slot] += (jacobian @ data.qvel)[:2]
      count_per_geom[slot] += 1
    speeds /= count_per_geom.clip(min=1)[:, None]
    velocities.append(speeds)
    counts.append(count_per_geom)
  counts = np.asarray(counts).reshape(count, 2, 2)
  support = counts.sum(-1) > 0
  interior = support.copy()
  for offset in range(-max(1, round(0.05 / dt)), max(1, round(0.05 / dt)) + 1):
    interior &= np.roll(support, offset, axis=0)
  load = (counts * interior[..., None]).reshape(count, 4)
  weights = np.sqrt(load.sum(-1))
  velocities = (np.asarray(velocities) * load[..., None]).sum(1) / load.sum(1).clip(
    min=1e-6
  )[:, None]
  rows = np.repeat(np.arange(count), 2)
  columns = np.column_stack(
    ((np.arange(count) - 1) % count, (np.arange(count) + 1) % count)
  ).ravel()
  derivative = csr_matrix(
    (np.tile([-0.5 / dt, 0.5 / dt], count), (rows, columns)), shape=(count, count)
  )
  weighted = derivative.multiply(np.asarray(weights)[:, None])
  fit = hstack((weighted, np.asarray(weights)[:, None]))
  curvature = csr_matrix(
    (
      np.tile([1.0, -2.0, 1.0], count) / dt**2,
      (
        np.repeat(np.arange(count), 3),
        np.column_stack(
          (
            (np.arange(count) - 1) % count,
            np.arange(count),
            (np.arange(count) + 1) % count,
          )
        ).ravel(),
      ),
    ),
    shape=(count, count),
  )
  # A 30 ms curvature scale suppresses contact-switch impulses; the position
  # prior keeps the fitted path near the recorded motion without changing joints.
  regularizer = vstack((0.03 * curvature, 2.0 * eye(count)))
  regularizer = hstack((regularizer, csr_matrix((2 * count, 1))))
  operator = vstack((fit, regularizer)).tocsr()
  time = np.arange(count + 1) * dt
  for axis in range(2):
    target = np.r_[-velocities[:, axis] * weights, np.zeros(2 * count)]
    solution = lsmr(operator, target, atol=1e-8, btol=1e-8, maxiter=4 * count)[0]
    offset = np.r_[solution[:-1], solution[0]] - solution[0]
    poses[:, axis] += offset + time * solution[-1]
  poses[-1, 2:] = poses[0, 2:]
  velocities = np.empty((len(poses), model.nv))
  translation = poses[-1, :3] - poses[0, :3]
  for index in range(count):
    before = poses[index - 1].copy() if index else poses[-2].copy()
    if index == 0:
      before[:3] -= translation
    mujoco.mj_differentiatePos(
      model, velocities[index], 2 * dt, before, poses[index + 1]
    )
  velocities[-1] = velocities[0]
  return poses.astype(np.float32), velocities.astype(np.float32)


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
  sources = sorted(path.glob("*.npz")) if path.is_dir() else [path]
  if not sources:
    raise ValueError(f"No reference motions found in {path}")
  if path.is_dir():
    strides = [stride_reference(speed) for speed in STRIDE_SPEEDS]
    missing = [str(source) for source in strides if not source.is_file()]
    if missing:
      raise FileNotFoundError(
        f"Missing stride references, run prepare_strides.py first: {missing[0]}"
      )
    sources.append(FAST_WALK_REFERENCE)
    sources.extend(strides)
  targets = []
  joint_names = np.asarray([model.joint(i).name for i in range(1, model.njnt)])
  for source_path in sources:
    with np.load(source_path, allow_pickle=True) as source:
      q, v = resample_clip(
        model,
        source["joint_names"].tolist(),
        source["qpos"],
        source["qvel"],
        float(source["frequency"]),
        cfg.dt,
      )
    rotation = Rotation.from_quat(q[:, [4, 5, 6, 3]])
    target = output / source_path.name
    np.savez(
      target,
      root_pos_w=q[:, :3],
      root_quat_w=q[:, 3:7],
      root_lin_vel_w=v[:, :3],
      root_ang_vel_w=rotation.apply(v[:, 3:6]),
      joint_pos=q[:, 7:],
      joint_vel=v[:, 6:],
      joint_names=joint_names,
      fps=1 / cfg.dt,
    )
    targets.append(str(target.resolve()))
  return targets
