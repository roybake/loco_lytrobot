from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.tasks.lyt.config import ROOT, RobotConfig
from supermimic.tasks.lyt.environment import environment_config, standing_pose
from supermimic.tasks.lyt.episode import (
  BLEND,
  HEADING,
  STAND,
  WalkingEpisode,
  limit_velocity,
)
from supermimic.tasks.lyt.reference import prepare_motions, resample_clip
from supermimic.tasks.lyt.robot import build_model


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
  cfg = RobotConfig()
  paths = prepare_motions(cfg, tmp_path_factory.mktemp("reference"))
  with np.load(paths[0]) as archive:
    data = dict(archive)
  motion = SimpleNamespace(
    **{
      key: torch.tensor(data[key])
      for key in (
        "root_pos_w",
        "root_quat_w",
        "joint_pos",
        "root_lin_vel_w",
        "root_ang_vel_w",
        "joint_vel",
      )
    }
  )
  motion.motion_ends = torch.tensor([len(data["joint_pos"])])
  return paths, data, WalkingEpisode(cfg, motion)


def test_training_limits_and_loop_export(prepared):
  paths, data, _ = prepared
  assert len(paths) == 1
  model = build_model(RobotConfig())
  q = np.c_[data["root_pos_w"], data["root_quat_w"], data["joint_pos"]]
  assert np.isfinite(q).all() and np.isfinite(data["joint_vel"]).all()
  limited = np.flatnonzero(model.jnt_limited)
  assert (q[:, model.jnt_qposadr[limited]] >= model.jnt_range[limited, 0] - 1e-6).all()
  assert (q[:, model.jnt_qposadr[limited]] <= model.jnt_range[limited, 1] + 1e-6).all()
  np.testing.assert_allclose(q[0, 2:], q[-1, 2:], atol=1e-6)
  np.testing.assert_array_equal(data["joint_vel"][0], data["joint_vel"][-1])
  assert q[-1, 0] - q[0, 0] > 1.0
  assert float(data["fps"]) == 100


def test_standing_reference_and_reset_use_the_same_limits(prepared):
  paths, _, episode = prepared
  cfg = RobotConfig()
  _, pose = standing_pose(cfg)
  env = environment_config(cfg, paths)
  assert env.scene.entities["robot"].articulation.soft_joint_pos_limit_factor == 1.0
  state = episode.sample(1)
  state[:, HEADING] = 0
  position, rotation, joints, linear, angular, velocities = episode.reference(
    state, torch.arange(50)
  )
  torch.testing.assert_close(
    joints, torch.tensor(pose[None, None, 7:]).float().expand_as(joints)
  )
  torch.testing.assert_close(
    rotation, torch.tensor(pose[None, None, 3:7]).float().expand_as(rotation)
  )
  torch.testing.assert_close(
    position[..., 2], torch.full_like(position[..., 2], float(pose[2]))
  )
  assert (
    not linear.count_nonzero()
    and not angular.count_nonzero()
    and not velocities.count_nonzero()
  )


def test_straight_walking_and_turns_keep_moving(prepared):
  _, _, episode = prepared
  state = episode.sample(3)
  state[:, STAND], state[:, BLEND], state[:, HEADING] = 0, 1, 0
  commands = limit_velocity(
    torch.tensor([[1.0, 0.0, 0.0], [0.8, 0.0, 0.6], [0.8, 0.0, -0.6]]), episode.cfg
  )
  state = episode.set_velocity(state, commands, commands)
  position, rotation, *_ = episode.reference(state, torch.tensor([0.0, 200.0]))
  assert ((position[:, 1, :2] - position[:, 0, :2]).norm(dim=-1) > 0.5).all()
  w, x, y, z = rotation.unbind(-1)
  headings = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
  delta = headings[:, 1] - headings[:, 0]
  assert abs(float(delta[0])) < 0.25
  assert float(delta[1]) > 0.9
  assert float(delta[2]) < -0.9


def test_preparation_preserves_recorded_joint_shape(prepared):
  _, data, _ = prepared
  cfg = RobotConfig()
  model = build_model(cfg)
  with np.load(ROOT / cfg.reference_path) as source:
    original, _ = resample_clip(
      model,
      source["joint_names"].tolist(),
      source["qpos"],
      source["qvel"],
      float(source["frequency"]),
      cfg.dt,
    )
  np.testing.assert_allclose(data["joint_pos"], original[:, 7:], atol=1e-7)
  for side in ("r", "l"):
    knee = model.joint("knee_angle_" + side).qposadr[0] - 7
    assert data["joint_pos"][:, knee].min() < -0.9
