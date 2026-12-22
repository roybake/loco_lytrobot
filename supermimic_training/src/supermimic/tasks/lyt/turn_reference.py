import mujoco
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from .robot import FEET, tendon_length_rates


def spans(mask):
  changes = np.diff(np.r_[False, mask, False].astype(int))
  return zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True)


def audit_turn(model, cfg, qpos, qvel, controls, initial_control, warmstart, direction):
  window = 2 * max(2, round(0.05 / cfg.dt)) + 1
  if (
    qpos.ndim != 2
    or qpos.shape[1] != model.nq
    or len(qpos) < window
    or qvel.shape != (len(qpos), model.nv)
    or controls.shape != (len(qpos) - 1, model.nu)
    or initial_control.shape != (model.nu,)
    or warmstart.shape != (model.nv,)
    or not all(
      np.isfinite(array).all()
      for array in (qpos, qvel, controls, initial_control, warmstart)
    )
  ):
    raise ValueError("Invalid physical turn trajectory")
  data = mujoco.MjData(model)
  data.qpos[:], data.qvel[:] = qpos[0], qvel[0]
  data.ctrl[:], data.qacc_warmstart[:] = initial_control, warmstart
  floor = model.geom("floor").id
  feet = [[model.geom(name).id for name in names] for names in FEET]
  sides = {geom: side for side, geoms in enumerate(feet) for geom in geoms}
  bodies = [model.body(names[0]).id for names in FEET]
  samples = len(controls) * cfg.substeps
  loads = np.zeros((samples, 2))
  slip = np.zeros_like(loads)
  clearance = np.empty_like(loads)
  foot_xy = np.empty((samples, 2, 2))
  accelerations = np.empty(samples)
  jacobian = np.empty((3, model.nv))
  wrench = np.empty(6)
  pose_error = velocity_error = joint_violation = 0.0
  limited = np.flatnonzero(model.jnt_limited)
  addresses = model.jnt_qposadr[limited]
  joint_low, joint_high = model.jnt_range[limited].T
  for frame in range(len(qpos)):
    pose_error = max(pose_error, np.abs(qpos[frame] - data.qpos).max())
    velocity_error = max(velocity_error, np.abs(qvel[frame] - data.qvel).max())
    if frame == len(controls):
      break
    data.ctrl[:] = controls[frame]
    for step in range(cfg.substeps):
      i = frame * cfg.substeps + step
      mujoco.mj_forward(model, data)
      angles = data.qpos[addresses]
      joint_violation = max(
        joint_violation, (joint_low - angles).max(), (angles - joint_high).max()
      )
      accelerations[i] = np.abs(data.qacc[6:]).max()
      foot_xy[i] = data.xpos[bodies, :2]
      for side, geoms in enumerate(feet):
        clearance[i, side] = min(
          mujoco.mj_geomDistance(model, data, floor, geom, 1.0, None) for geom in geoms
        )
      for contact_id, contact in enumerate(data.contact):
        a, b = contact.geom
        geom = b if a == floor else a if b == floor else -1
        if geom not in sides:
          continue
        side = sides[geom]
        mujoco.mj_contactForce(model, data, contact_id, wrench)
        mujoco.mj_jac(model, data, jacobian, None, contact.pos, model.geom_bodyid[geom])
        loads[i, side] += wrench[0]
        slip[i, side] += wrench[0] * np.linalg.norm((jacobian @ data.qvel)[:2])
      mujoco.mj_step(model, data)

  swing_counts, slip_p95, stance_slip = [], [], []
  for side in range(2):
    normal = loads[:, side]
    speed = slip[:, side] / np.maximum(normal, 1e-6)
    loaded = normal >= 20.0
    slip_p95.append(float(np.quantile(speed[loaded], 0.95)) if loaded.any() else None)
    stance_slip.append(
      max(
        (
          float(speed[a:b].sum() * cfg.timestep)
          for a, b in spans(loaded)
          if (b - a) * cfg.timestep >= 0.15
        ),
        default=0.0,
      )
    )
    swing_counts.append(
      sum(
        (b - a) * cfg.timestep >= 0.06
        and b < samples
        and np.linalg.norm(foot_xy[b, side] - foot_xy[a, side]) >= 0.05
        for a, b in spans(clearance[:, side] > 0.01)
      )
    )

  rotation = Rotation.from_quat(qpos[:, [4, 5, 6, 3]])
  euler = rotation.as_euler("ZYX")
  heading = np.unwrap(euler[:, 0])
  averaging = 2 * round(0.10 / cfg.dt) + 1
  forward = uniform_filter1d(rotation.inv().apply(qvel[:, :3])[:, 0], averaging)
  yaw = uniform_filter1d(np.gradient(heading, cfg.dt), averaging)
  turning = direction * yaw > 0.10
  slow_turn = max(
    ((b - a) * cfg.dt for a, b in spans(turning & (forward < 0.06))), default=0.0
  )
  unsupported = loads.sum(axis=1) < 5.0
  no_support = max(((b - a) * cfg.timestep for a, b in spans(unsupported)), default=0.0)
  peak = float(loads.sum(axis=1).max())
  weight = -model.opt.gravity[2] * model.body_mass.sum()
  previous = np.vstack((initial_control, controls[:-1]))
  low, high = model.actuator_ctrlrange.T
  rate = tendon_length_rates(model, cfg) * cfg.dt
  min_control = previous + np.maximum(cfg.control_smoothing * (low - previous), -rate)
  max_control = previous + np.minimum(cfg.control_smoothing * (high - previous), rate)
  control_violation = max(
    0.0,
    (min_control - controls).max(),
    (controls - max_control).max(),
    (low - controls).max(),
    (controls - high).max(),
  )
  filtered_acceleration = savgol_filter(
    qvel[:, 6:], window, 3, deriv=1, delta=cfg.dt, axis=0
  )
  max_acceleration = float(np.abs(filtered_acceleration).max())
  heading_change = float(np.rad2deg(heading[-1] - heading[0]))
  travel = float(np.linalg.norm(qpos[-1, :2] - qpos[0, :2]))
  tilt = float(np.rad2deg(np.max(np.abs(euler[:, 1:]))))
  mean_forward = float(forward[turning].mean()) if turning.any() else 0.0
  report = {
    "mujoco_version": mujoco.__version__,
    "physics_timestep_s": float(model.opt.timestep),
    "reference_frequency_hz": 1 / cfg.dt,
    "frames": len(qpos),
    "duration_s": len(controls) * cfg.dt,
    "heading_deg": heading_change,
    "displacement_m": travel,
    "mean_forward_during_turn_m_s": mean_forward,
    "longest_slow_turn_s": slow_turn,
    "root_minimum_height_m": float(qpos[:, 2].min()),
    "max_tilt_deg": tilt,
    "supported_fraction": float((~unsupported).mean()),
    "single_support_fraction": float(((loads >= 5.0).sum(axis=1) == 1).mean()),
    "double_support_fraction": float(((loads >= 5.0).sum(axis=1) == 2).mean()),
    "longest_unsupported_s": no_support,
    "average_ground_force_N": float(loads.sum(axis=1).mean()),
    "peak_ground_force_N": peak,
    "swing_count_right_left": list(map(int, swing_counts)),
    "max_clearance_m_right_left": clearance.max(axis=0).tolist(),
    "max_penetration_m_right_left": (-clearance.min(axis=0)).tolist(),
    "loaded_slip_p95_m_s_right_left": slip_p95,
    "max_slip_per_stance_m_right_left": stance_slip,
    "control_limit_violation_m": float(control_violation),
    "joint_limit_violation_rad": float(joint_violation),
    "max_smoothed_joint_acceleration_rad_s2": max_acceleration,
    "peak_substep_joint_acceleration_rad_s2": float(accelerations.max()),
    "replay_qpos_error": float(pose_error),
    "replay_qvel_error": float(velocity_error),
  }
  checks = {
    "replay": pose_error < 1e-7 and velocity_error < 1e-6,
    "controls": control_violation < 1e-8,
    "joint_limits": joint_violation < 1e-4,
    "upright": tilt < 12.0 and qpos[:, 2].min() > 0.75,
    "moving_turn": direction * heading_change >= 45.0
    and travel > 0.9
    and mean_forward >= 0.12
    and slow_turn <= 0.12,
    "support": (~unsupported).mean() >= 0.995
    and no_support <= 0.02
    and peak < 4.0 * weight
    and clearance.min() > -0.008,
    "swing": min(swing_counts) >= 4,
    "stance": all(speed is not None and speed <= 0.08 for speed in slip_p95)
    and max(stance_slip) <= 0.04,
    "acceleration": max_acceleration < 300.0,
  }
  report["failed_checks"] = [name for name, passed in checks.items() if not passed]
  mujoco.mj_forward(model, data)
  last_load = np.zeros(2)
  for contact_id, contact in enumerate(data.contact):
    a, b = contact.geom
    geom = b if a == floor else a if b == floor else -1
    if geom in sides:
      mujoco.mj_contactForce(model, data, contact_id, wrench)
      last_load[sides[geom]] += wrench[0]
  loads = loads.reshape(-1, cfg.substeps, 2).mean(axis=1)
  return report, np.vstack((loads, last_load))
