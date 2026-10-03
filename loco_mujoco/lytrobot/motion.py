"""Name based conversion, resampling and mechanical-limit audit of local clips."""
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp
import jax.numpy as jnp

from loco_mujoco.trajectory import Trajectory, TrajectoryData, TrajectoryInfo, TrajectoryModel
from .model import ROBOT_ROOT


def load_clip(path, model, dt, clip_to_joint_limits=False, offset=(0, 0, 0), preserve_root_xy_velocity=False):
    # The user-supplied local walk1 file stores joint names as object arrays.
    with np.load(path, allow_pickle=True) as source:
        names = source["joint_names"].tolist()
        qpos, qvel = source["qpos"].copy(), source["qvel"].copy()
        frequency = float(source["frequency"])
    if len(names) != len(set(names)) or names[0] != "root":
        raise ValueError(f"{path}: expected unique names and a root free joint first")
    if (qpos.shape[1] != 7 + len(names) - 1 or qvel.shape != (len(qpos), 6 + len(names) - 1)
            or len(qpos) < 2 or frequency <= 0 or not np.isfinite(qpos).all()
            or not np.isfinite(qvel).all()):
        raise ValueError(f"{path}: invalid motion layout or nonfinite data")
    q = np.tile(model.qpos0, (len(qpos), 1))
    v = np.zeros((len(qpos), model.nv))
    missing = []
    for jid in range(model.njnt):
        name = model.joint(jid).name
        if name not in names:
            missing.append(name)
            continue
        index = names.index(name)
        qi, vi = model.jnt_qposadr[jid], model.jnt_dofadr[jid]
        if index == 0:
            q[:, qi:qi+7], v[:, vi:vi+6] = qpos[:, :7], qvel[:, :6]
        else:
            q[:, qi], v[:, vi] = qpos[:, 6+index], qvel[:, 5+index]
    unsupported_missing = [name for name in missing if not name.startswith("mtp_angle_")]
    if unsupported_missing:
        raise ValueError(f"{path}: missing required joints {unsupported_missing}")
    times = np.arange(len(q)) / frequency
    target = np.arange(int(np.floor(times[-1] / dt)) + 1) * dt
    resampled = interp1d(times, q, axis=0)(target)
    quaternion = q[:, 3:7]
    norm = np.linalg.norm(quaternion, axis=1, keepdims=True)
    if (norm < 1e-6).any():
        raise ValueError(f"{path}: zero root quaternion")
    rotations = Rotation.from_quat((quaternion / norm)[:, [1, 2, 3, 0]])
    resampled[:, 3:7] = Slerp(times, rotations)(target).as_quat()[:, [3, 0, 1, 2]]
    q = resampled
    violations = {}
    for jid in range(1, model.njnt):
        if not model.jnt_limited[jid]:
            continue
        qi = model.jnt_qposadr[jid]
        lo, hi = model.jnt_range[jid]
        outside = (q[:, qi] < lo - 1e-5) | (q[:, qi] > hi + 1e-5)
        if outside.any():
            violations[model.joint(jid).name] = {
                "fraction": float(outside.mean()), "reference_range": [float(q[:, qi].min()), float(q[:, qi].max())],
                "model_range": [float(lo), float(hi)],
            }
        if clip_to_joint_limits:
            q[:, qi] = np.clip(q[:, qi], lo, hi)
    if violations and not clip_to_joint_limits:
        raise ValueError(f"{path}: motion exceeds physical joint limits: {list(violations)}. "
                         "Use reference.clip_to_joint_limits=true to explicitly project the reference; "
                         "review the audit before long training.")
    q[:, :3] += np.asarray(offset)
    # Recompute tangent velocities after interpolation/projection; copying the
    # source velocities would disagree with the constrained reference.
    source_velocity = interp1d(times, v, axis=0)(target)
    v = np.empty((len(q), model.nv))
    for i in range(len(q)):
        a, b = max(0, i-1), min(len(q)-1, i+1)
        mujoco.mj_differentiatePos(model, v[i], (b-a)*dt, q[a], q[b])
    anchored_xy = bool(np.max(np.ptp(qpos[:, :2], axis=0)) < 1e-6)
    if preserve_root_xy_velocity and anchored_xy:
        # walk1 stores its root at XY=0 but includes the original translational
        # velocities. Retain those measured reference velocities for AMP.
        v[:, :2] = source_velocity[:, :2]
    return q.astype(np.float32), v.astype(np.float32), {
        "source": str(Path(path).resolve()), "source_frequency": frequency,
        "frames": len(q), "filled_passive_joints": missing,
        "projected": bool(clip_to_joint_limits and violations), "joint_limit_violations": violations,
        "anchored_xy": anchored_xy, "preserved_root_xy_velocity": bool(preserve_root_xy_velocity and anchored_xy),
    }


def make_trajectory(model, task, dt, reference=None):
    reference = dict(reference or {})
    root = Path(reference.get("directory", ROBOT_ROOT / "reference_data" / "multimotion"))
    kinds = ["flat"] if task == "amp" else ["stairs"]
    qs, vs, split, reports = [], [], [0], []
    for kind in kinds:
        default_path = ROBOT_ROOT / "reference_data" / "walk1_mjcf.npz" if task == "amp" else root / "stairs_supported.npz"
        path = Path(reference.get("path", default_path))
        q, v, report = load_clip(path, model, dt, reference.get("clip_to_joint_limits", False),
                                  preserve_root_xy_velocity=(task == "amp"))
        qs.append(q); vs.append(v); split.append(split[-1] + len(q))
        reports.append({"terrain": kind, **report})
    info = TrajectoryInfo([model.joint(i).name for i in range(model.njnt)],
                          TrajectoryModel(model.njnt, jnp.asarray(model.jnt_type)), frequency=1/dt)
    data = TrajectoryData(qpos=jnp.asarray(np.concatenate(qs)), qvel=jnp.asarray(np.concatenate(vs)),
                          split_points=jnp.asarray(split, dtype=jnp.int32))
    return Trajectory(info, data), {"task": task, "dt": dt, "clips": reports}


def save_audit(report, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
