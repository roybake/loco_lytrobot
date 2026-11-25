from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from supermimic.tasks.lyt.config import RobotConfig
from supermimic.tasks.lyt.environment import environment_config, standing_pose
from supermimic.tasks.lyt.reference import (
  REFERENCE_ROOT,
  prepare_motions,
  resample_clip,
)
from supermimic.tasks.lyt.robot import build_model


def test_training_limits_and_physical_turn_export(tmp_path):
  model = build_model(RobotConfig())
  joints = np.flatnonzero(model.jnt_limited)
  paths = prepare_motions(RobotConfig(), tmp_path)
  assert len(paths) == 21
  for path in paths:
    with np.load(path) as clip:
      rotations = Rotation.from_quat(clip["root_quat_w"][:, [1, 2, 3, 0]])
      q = np.c_[clip["root_pos_w"], clip["root_quat_w"], clip["joint_pos"]]
      v = np.c_[
        clip["root_lin_vel_w"],
        rotations.inv().apply(clip["root_ang_vel_w"]),
        clip["joint_vel"],
      ]
    assert np.isfinite(q).all() and np.isfinite(v).all()
    assert (q[:, model.jnt_qposadr[joints]] >= model.jnt_range[joints, 0] - 1e-6).all()
    assert (q[:, model.jnt_qposadr[joints]] <= model.jnt_range[joints, 1] + 1e-6).all()
    name = Path(path).stem.removesuffix("_0")
    if name.startswith("turn_"):
      with np.load(REFERENCE_ROOT / f"{name}.npz") as turn:
        np.testing.assert_array_equal(q, turn["qpos"])
        np.testing.assert_allclose(v, turn["qvel"], atol=1e-12, rtol=0.0)
        assert turn["foot_contact"].shape == (len(q), 2)


def test_standing_reference_and_reset_use_the_same_limits(tmp_path):
  cfg = RobotConfig()
  _, pose = standing_pose(cfg)
  paths = prepare_motions(cfg, tmp_path)
  env = environment_config(cfg, paths)
  assert env.scene.entities["robot"].articulation.soft_joint_pos_limit_factor == 1.0
  with np.load(paths[0]) as clip:
    np.testing.assert_array_equal(
      clip["joint_pos"][:100], np.repeat(pose[None, 7:], 100, axis=0)
    )
    assert not np.any(clip["joint_vel"][:100])
    assert not np.any(clip["root_lin_vel_w"][:100])


def test_straight_walking_dominates_and_turns_keep_moving():
  combinations = set()
  for path in REFERENCE_ROOT.glob("walk_*.npz"):
    with np.load(path) as clip:
      speed = float(clip["speed_m_s"])
      turn = float(clip["yaw_rate_rad_s"])
      combinations.add((round(speed, 1), round(turn, 1)))
      rotations = Rotation.from_quat(clip["qpos"][:, [4, 5, 6, 3]])
      forward = rotations.inv().apply(clip["qvel"][:, :3])[:, 0]
      duration = (len(forward) - 1) / float(clip["frequency"])
      heading = np.unwrap(rotations.as_euler("ZYX")[:, 0])
      assert abs(forward.mean() - speed) < 0.05
      assert abs((heading[-1] - heading[0]) / duration - turn) < 0.1
  assert combinations == {(speed / 10, 0.0) for speed in range(6, 15)}
  for direction, sign in (("left", 1), ("right", -1)):
    with np.load(REFERENCE_ROOT / f"turn_{direction}.npz") as clip:
      rotation = Rotation.from_quat(clip["qpos"][:, [4, 5, 6, 3]])
      heading = np.unwrap(rotation.as_euler("ZYX")[:, 0])
      assert sign * (heading[-1] - heading[0]) > np.pi / 4


def test_preparation_preserves_recorded_joint_shape():
  model = build_model(RobotConfig())
  with np.load(REFERENCE_ROOT.parent / "stand_walk9_stand_40hz.npz") as data:
    original, _ = resample_clip(
      model,
      data["joint_names"].tolist(),
      data["qpos"],
      data["qvel"],
      float(data["frequency"]),
      0.01,
    )
  with np.load(REFERENCE_ROOT / "stand_walk_stand.npz") as data:
    prepared = data["qpos"]
  assert len(prepared) == len(original)
  assert np.rad2deg(np.abs(prepared[:, 7:] - original[:, 7:]).max()) < 10.0
  for side in ("r", "l"):
    knee = model.joint("knee_angle_" + side).qposadr[0]
    assert prepared[:, knee].min() < -0.9
