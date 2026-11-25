import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from supermimic.tasks.lyt.config import ROOT, RobotConfig
from supermimic.tasks.lyt.reference import recorded_paths, resampled_clips
from supermimic.tasks.lyt.robot import FEET, build_model


def inspect(model, qpos, qvel, frequency):
  data = mujoco.MjData(model)
  floor = model.geom("floor").id
  pelvis = model.body("pelvis").id
  feet = [[model.geom(name).id for name in names] for names in FEET]
  foot_ids = {geom for side in feet for geom in side}
  gap = np.empty((len(qpos), 2))
  contact = np.zeros(len(qpos), dtype=bool)
  loads = np.zeros(len(qpos))
  com_vz = np.empty(len(qpos))
  jacobian = np.empty((3, model.nv))
  wrench = np.empty(6)
  length_offset = -model.actuator_biasprm[:, 2] / model.actuator_gainprm[:, 0]
  for k, (pose, velocity) in enumerate(zip(qpos, qvel, strict=True)):
    data.qpos[:], data.qvel[:] = pose, velocity
    mujoco.mj_forward(model, data)
    data.ctrl[:] = np.clip(
      data.actuator_length + length_offset * data.actuator_velocity,
      *model.actuator_ctrlrange.T,
    )
    mujoco.mj_forward(model, data)
    mujoco.mj_jacSubtreeCom(model, data, jacobian, pelvis)
    com_vz[k] = jacobian[2] @ velocity
    for side, geoms in enumerate(feet):
      gap[k, side] = min(
        mujoco.mj_geomDistance(model, data, floor, geom, 1.0, None) for geom in geoms
      )
    for i, c in enumerate(data.contact):
      a, b = c.geom
      if (a == floor and b in foot_ids) or (b == floor and a in foot_ids):
        if c.efc_address >= 0:
          contact[k] = True
          mujoco.mj_contactForce(model, data, i, wrench)
          loads[k] += wrench[0]

  nearest = gap.min(axis=1)
  rot = Rotation.from_quat(qpos[:, [4, 5, 6, 3]])
  forward = rot.inv().apply(qvel[:, :3])[:, 0]
  yaw = np.unwrap(rot.as_euler("ZYX")[:, 0])
  limited = np.flatnonzero(model.jnt_limited)
  joint = qpos[:, model.jnt_qposadr[limited]]
  low, high = model.jnt_range[limited].T
  violations = np.maximum(low - joint, joint - high).max(axis=1)
  # Rate of vertical momentum gives the minimum required external support.
  window = 2 * max(2, round(0.05 * frequency)) + 1
  com_az = savgol_filter(com_vz, window, 3, deriv=1, delta=1 / frequency)
  weight = -model.opt.gravity[2] * model.body_mass.sum()
  required_load = model.body_mass.sum() * com_az + weight
  impossible = (required_load > 0.2 * weight) & ~contact
  moving = forward > 0.15
  return {
    "frames": len(qpos),
    "frequency_hz": frequency,
    "duration_s": (len(qpos) - 1) / frequency,
    "forward_mean_m_s": float(forward.mean()),
    "walking_forward_mean_m_s": float(forward[moving].mean()) if moving.any() else None,
    "forward_peak_m_s": float(forward.max()),
    "heading_span_deg": float(np.rad2deg(np.ptp(yaw))),
    "lateral_travel_span_m": float(np.ptp(qpos[:, 1])),
    "minimum_sole_gap_mm": float(1000 * nearest.min()),
    "maximum_nearest_sole_gap_mm": float(1000 * nearest.max()),
    "geometric_contact_frames": int(contact.sum()),
    "loaded_frames_with_neutral_control": int((loads > 5.0).sum()),
    "peak_ground_force_with_neutral_control_N": float(loads.max()),
    "required_ground_force_median_N": float(np.median(required_load)),
    "unsupported_required_load_frames": int(impossible.sum()),
    "hard_joint_limit_violation_frames": int((violations > 1e-4).sum()),
    "maximum_hard_joint_limit_excess_rad": float(max(0.0, violations.max())),
    "maximum_smoothed_joint_acceleration_rad_s2": float(
      np.abs(
        savgol_filter(qvel[:, 6:], window, 3, deriv=1, delta=1 / frequency, axis=0)
      ).max()
    ),
  }


def source_clips(model, path):
  with np.load(path) as motion:
    names = motion["joint_names"].tolist()
    raw_q, raw_v = motion["qpos"], motion["qvel"]
    qpos = np.broadcast_to(model.qpos0, (len(raw_q), model.nq)).copy()
    qvel = np.zeros((len(raw_q), model.nv))
    qpos[:, :7], qvel[:, :6] = raw_q[:, :7], raw_v[:, :6]
    for joint in range(1, model.njnt):
      name = model.joint(joint).name
      if name in names:
        col = names.index(name)
        qpos[:, model.jnt_qposadr[joint]] = raw_q[:, 6 + col]
        qvel[:, model.jnt_dofadr[joint]] = raw_v[:, 5 + col]
    splits = motion["split_points"]
    hz = float(motion["frequency"])
  for start, stop in zip(splits[:-1], splits[1:], strict=True):
    yield qpos[start:stop], qvel[start:stop], hz


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("output", type=Path)
  args = parser.parse_args()
  cfg = RobotConfig()
  model = build_model(cfg)
  paths = recorded_paths()
  records = {}
  for path, index, qpos, qvel in resampled_clips(model, cfg, paths):
    key = str(path.relative_to(ROOT))
    records.setdefault(key, []).append(
      {"clip": index, "training": inspect(model, qpos, qvel, 1 / cfg.dt)}
    )
  for path in paths:
    for record, source in zip(
      records[str(path.relative_to(ROOT))], source_clips(model, path), strict=True
    ):
      record["source"] = inspect(model, *source)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(
    json.dumps({"mujoco_version": mujoco.__version__, "clips": records}, indent=2)
    + "\n"
  )
  print(args.output.resolve())


if __name__ == "__main__":
  main()
