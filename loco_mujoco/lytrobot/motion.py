"""Name based conversion, resampling and mechanical-limit audit of local clips."""
import json
from fractions import Fraction
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp
import jax.numpy as jnp

from loco_mujoco.trajectory import Trajectory, TrajectoryData, TrajectoryInfo, TrajectoryModel
from .contacts import FOOT_GEOM_NAMES
from .footsteps import mesh_vertices, stair_surfaces
from .model import ROBOT_ROOT


def audit_actuators(model, qpos, qvel):
    """Check the force interval available from each length servo along a clip.

    A joint-limit check alone cannot detect a tendon that cannot release or
    pull. For the supplied P/PD servos, F = kp*(ctrl-length) - kv*velocity.
    This audit evaluates the actual transmission at every reference frame.
    """
    data = mujoco.MjData(model)
    length, velocity = [], []
    for q, v in zip(qpos, qvel):
        data.qpos[:], data.qvel[:] = q, v
        mujoco.mj_forward(model, data)
        length.append(data.actuator_length.copy())
        velocity.append(data.actuator_velocity.copy())
    length, velocity = np.asarray(length), np.asarray(velocity)
    kp = model.actuator_gainprm[:, 0]
    kv = -model.actuator_biasprm[:, 2]
    neutral = length + velocity*kv/kp
    low, high = model.actuator_ctrlrange.T
    force_low, force_high = model.actuator_forcerange.T
    at_low = np.clip(kp*(low-neutral), force_low, force_high)
    at_high = np.clip(kp*(high-neutral), force_low, force_high)
    return {model.actuator(i).name: {
        "reference_length_range_m": [float(length[:, i].min()), float(length[:, i].max())],
        "reference_velocity_range_m_s": [float(velocity[:, i].min()), float(velocity[:, i].max())],
        "control_range_m": [float(low[i]), float(high[i])],
        "kp_N_m": float(kp[i]), "kv_N_s_m": float(kv[i]),
        "force_range_N": [float(force_low[i]), float(force_high[i])],
        "required_control_range_m": [float((neutral[:, i]+force_low[i]/kp[i]).min()),
                                     float(neutral[:, i].max())],
        "cannot_release_fraction": float(np.mean(at_high[:, i] < -1e-4)),
        "maximum_unavoidable_tension_N": float(np.maximum(-at_high[:, i], 0).max()),
        "cannot_pull_fraction": float(np.mean(at_low[:, i] >= -1e-4)),
        "full_force_unavailable_fraction": float(np.mean(at_low[:, i] > force_low[i]+1e-4)),
    } for i in range(model.nu)}


def reference_frame_times(knee_angles, frequency, slowdown=None):
    """Stretch only intervals containing rapid knee flexion, for the whole pose."""
    durations = np.full(len(knee_angles)-1, 1.0/frequency)
    flexion_speed = np.maximum(knee_angles[:-1]-knee_angles[1:], 0).max(axis=1)*frequency
    fast = np.zeros(len(durations), dtype=bool)
    if slowdown is not None:
        threshold, factor = float(slowdown["speed_threshold_rad_s"]), float(slowdown["factor"])
        if not np.isfinite(threshold) or threshold <= 0 or not np.isfinite(factor) or factor < 1:
            raise ValueError("knee_flexion_slowdown requires a positive finite speed threshold and factor >= 1")
        fast = flexion_speed > threshold
        durations[fast] *= factor
    times = np.concatenate(([0.0], np.cumsum(durations)))
    return times, {
        "slowed_interval_indices": np.flatnonzero(fast).tolist(),
        "slowed_intervals": int(fast.sum()),
        "original_intervals": len(durations),
        "added_duration_s": float(times[-1]-(len(knee_angles)-1)/frequency),
    }


def couple_reference_joints(model, poses):
    for kind, child, parent, coefficients in zip(model.eq_type, model.eq_obj1id,
                                                model.eq_obj2id, model.eq_data):
        if kind == mujoco.mjtEq.mjEQ_JOINT and parent >= 0:
            poses[..., model.jnt_qposadr[child]] = np.polynomial.polynomial.polyval(
                poses[..., model.jnt_qposadr[parent]], coefficients[:5])


def align_reference_height(model, poses):
    """Place the lowest supporting foot or toe on the recorded floor or stair tread."""
    data = mujoco.MjData(model)
    feet = [model.geom(name).id for name in FOOT_GEOM_NAMES]
    vertices = {foot: mesh_vertices(model, foot) for foot in feet}
    steps = stair_surfaces(model)
    if steps:
        # Adjacent treads span the entire width of the fixed route.
        edges = np.array([start for start, _, _ in steps] + [steps[-1][1]])
        heights = np.array([0.0] + [top for _, _, top in steps] + [0.0])
    for pose in poses:
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        clearance = np.inf
        for foot, points in vertices.items():
            world = points @ data.geom_xmat[foot].reshape(3, 3).T + data.geom_xpos[foot]
            surface = heights[np.searchsorted(edges, world[:, 0], side="right")] if steps else 0.0
            clearance = min(clearance, np.min(world[:, 2] - surface))
        # Stair labels require actual contact at zero margin. Walking uses signed distances.
        pose[2] -= clearance + (0.0005 if steps else 0.0)


def load_clip(path, model, dt, clip_to_joint_limits=False, offset=(0, 0, 0),
              preserve_root_xy_velocity=False, knee_flexion_slowdown=None, loop=False,
              clip_index=0):
    """Resample an endpoint-inclusive clip; walking repeats its full duration."""
    with np.load(path, allow_pickle=True) as source:
        names = source["joint_names"].tolist()
        start, end = source["split_points"][clip_index:clip_index+2]
        qpos, qvel = source["qpos"][start:end].copy(), source["qvel"][start:end].copy()
        frequency = float(source["frequency"])
        contacts = source["foot_contact"][start:end].copy() if "foot_contact" in source else None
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
    # The recordings stand at hip=-0.08 and ankle=0.028. Plan1_Hip55 stands at zero.
    for side in ("r", "l"):
        q[:, model.joint(f"hip_flexion_{side}").qposadr[0]] += 0.08
        q[:, model.joint(f"ankle_angle_{side}").qposadr[0]] -= 0.028
    translation = np.zeros(3)
    if loop:
        translation[:2] = q[-1, :2]-q[0, :2]
    knees = [model.joint("knee_angle_"+side).qposadr[0] for side in ("r", "l")]
    times, timing_audit = reference_frame_times(q[:, knees], frequency, knee_flexion_slowdown)
    repetitions = 1
    cycle_duration = float(times[-1])
    if loop:
        # The final source frame is the translated endpoint. Repeat whole
        # clips until the boundary lies on a control tick, without retiming.
        ticks = Fraction(cycle_duration/dt).limit_denominator(1000)
        repetitions = ticks.denominator
        duration = cycle_duration*repetitions
        if not np.isclose(duration/dt, round(duration/dt), rtol=0, atol=1e-8):
            raise ValueError(f"{path}: loop duration does not align with control dt={dt}")
        cycles = []
        for i in range(repetitions):
            cycle = q[:-1].copy()
            cycle[:, :3] += i*translation
            cycles.append(cycle)
        endpoint = q[-1].copy()
        endpoint[:3] += (repetitions-1)*translation
        q = np.concatenate((*cycles, endpoint[None]))
        v = np.concatenate((np.tile(v[:-1], (repetitions, 1)), v[-1:]))
        if contacts is not None:
            contacts = np.concatenate((np.tile(contacts[:-1], (repetitions, 1)), contacts[-1:]))
        times = np.concatenate((*[times[:-1]+i*cycle_duration for i in range(repetitions)], [duration]))
        target = np.arange(round(duration/dt))*dt
    else:
        # Keep an endpoint that lands exactly on a control tick despite roundoff.
        target = np.arange(int(np.floor(times[-1] / dt + 1e-9)) + 1) * dt
        target = np.minimum(target, times[-1])
    if contacts is not None:
        contacts = contacts[np.searchsorted(times, target, side="right")-1]
    resampled = interp1d(times, q, axis=0)(target)
    quaternion = q[:, 3:7]
    norm = np.linalg.norm(quaternion, axis=1, keepdims=True)
    if (norm < 1e-6).any():
        raise ValueError(f"{path}: zero root quaternion")
    rotations = Rotation.from_quat((quaternion / norm)[:, [1, 2, 3, 0]])
    resampled[:, 3:7] = Slerp(times, rotations)(target).as_quat()[:, [3, 0, 1, 2]]
    q = resampled
    couple_reference_joints(model, q)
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
    if clip_to_joint_limits:
        couple_reference_joints(model, q)
    q[:, :2] += offset[:2]
    align_reference_height(model, q)
    q[:, 2] += offset[2]
    # Recompute tangent velocities after interpolation/projection; copying the
    # source velocities would disagree with the resampled reference.
    source_velocity = interp1d(times, v, axis=0)(target)
    v = np.empty((len(q), model.nv))
    for i in range(len(q)):
        if loop:
            previous, following = q[(i-1) % len(q)].copy(), q[(i+1) % len(q)].copy()
            if i == 0:
                previous[:3] -= repetitions*translation
            if i == len(q)-1:
                following[:3] += repetitions*translation
            mujoco.mj_differentiatePos(model, v[i], 2*dt, previous, following)
        else:
            a, b = max(0, i-1), min(len(q)-1, i+1)
            mujoco.mj_differentiatePos(model, v[i], (b-a)*dt, q[a], q[b])
    anchored_xy = bool(np.max(np.ptp(qpos[:, :2], axis=0)) < 1e-6)
    if preserve_root_xy_velocity and anchored_xy:
        # walk1 stores its root at XY=0 but includes the original translational
        # velocities. Retain those measured reference velocities for AMP.
        v[:, :2] = source_velocity[:, :2]
    return q.astype(np.float32), v.astype(np.float32), {
        "source": str(Path(path).resolve()), "source_frequency": frequency,
        "source_duration_s": float((len(qpos)-1)/frequency),
        "keyframe_duration_s": float(times[-1]),
        "playback_duration_s": float(times[-1] if loop else target[-1]),
        "loop": loop, "cycle_duration_s": cycle_duration if loop else None,
        "loop_repetitions": repetitions, "cycle_translation_m": translation.tolist() if loop else None,
        "foot_contact": contacts.tolist() if contacts is not None else None,
        "knee_flexion_slowdown": {"settings": dict(knee_flexion_slowdown or {}), **timing_audit},
        "frames": len(q), "filled_passive_joints": missing,
        "projected": bool(clip_to_joint_limits and violations), "joint_limit_violations": violations,
        "anchored_xy": anchored_xy, "preserved_root_xy_velocity": bool(preserve_root_xy_velocity and anchored_xy),
    }


def make_trajectory(model, task, dt, reference=None):
    reference = dict(reference or {})
    if "time_scale" in reference:
        raise ValueError("Global reference.time_scale was replaced by reference.knee_flexion_slowdown")
    root = Path(reference.get("directory", ROBOT_ROOT / "reference_data" / "multimotion"))
    kinds = ["flat"] if task == "amp" else ["stairs"]
    root_x_offset = float(reference.get("root_x_offset", 0.0))
    qs, vs, split, reports = [], [], [0], []
    for kind in kinds:
        default_path = ROBOT_ROOT / "reference_data" / "prepared" / "walking_cycle.npz" if task == "amp" else root / "stairs_supported.npz"
        path = Path(reference.get("path", default_path))
        q, v, report = load_clip(path, model, dt, reference.get("clip_to_joint_limits", task == "deepmimic"),
                                  offset=(root_x_offset, 0.0, 0.0),
                                  preserve_root_xy_velocity=(task == "amp"),
                                  knee_flexion_slowdown=reference.get("knee_flexion_slowdown"),
                                  loop=(task == "amp" and not reference.get("recorded_commands", False)))
        report["root_x_offset_m"] = root_x_offset
        if not reference.get("recorded_commands", False):
            report["actuators"] = audit_actuators(model, q, v)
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
