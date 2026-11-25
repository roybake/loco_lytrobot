import argparse
import json
from pathlib import Path

import numpy as np

from supermimic.tasks.lyt.config import RobotConfig
from supermimic.tasks.lyt.reference import REFERENCE_ROOT
from supermimic.tasks.lyt.robot import build_model
from supermimic.tasks.lyt.turn_reference import audit_turn


def prepare_turns(left, right, output, report_path):
  cfg = RobotConfig()
  model = build_model(cfg)
  names = np.array([model.joint(i).name for i in range(model.njnt)])
  results = {}
  for direction, path, sign in (("left", left, 1), ("right", right, -1)):
    with np.load(path) as rollout:
      qpos, qvel, control = (rollout[key] for key in ("qpos", "qvel", "ctrl"))
      initial_control, warmstart = rollout["initial_ctrl"], rollout["initial_warmstart"]
    report, loads = audit_turn(
      model, cfg, qpos, qvel, control, initial_control, warmstart, sign
    )
    results[f"turn_{direction}"] = (
      report,
      dict(
        qpos=qpos,
        qvel=qvel,
        ctrl=control,
        initial_ctrl=initial_control,
        initial_warmstart=warmstart,
        frequency=1 / cfg.dt,
        physics_timestep=cfg.timestep,
        joint_names=names,
        split_points=[0, len(qpos)],
        loop=False,
        yaw_rate_rad_s=np.deg2rad(report["heading_deg"]) / report["duration_s"],
        normal_force_N=loads,
        foot_contact=loads >= 5.0,
        provenance="MuJoCo tendon control rollout",
      ),
    )
  report_path.parent.mkdir(parents=True, exist_ok=True)
  report_path.write_text(
    json.dumps({name: report for name, (report, _) in results.items()}, indent=2) + "\n"
  )
  failures = {
    name: report["failed_checks"]
    for name, (report, _) in results.items()
    if report["failed_checks"]
  }
  if failures:
    raise ValueError(f"Turn audit failed: {failures}; see {report_path}")
  output.mkdir(parents=True, exist_ok=True)
  for name, (_, clip) in results.items():
    np.savez_compressed(output / f"{name}.npz", **clip)


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("left", type=Path)
  parser.add_argument("right", type=Path)
  parser.add_argument("--output", type=Path, default=REFERENCE_ROOT)
  parser.add_argument("--report", type=Path, required=True)
  args = parser.parse_args()
  prepare_turns(args.left, args.right, args.output, args.report)
