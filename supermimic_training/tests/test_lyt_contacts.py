from types import SimpleNamespace

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import pytest
import torch
import warp as wp

from supermimic.tasks.lyt.config import RobotConfig
from supermimic.tasks.lyt.contact import ContactSlip, material_velocity, support_score
from supermimic.tasks.lyt.deployment import WalkingReference
from supermimic.tasks.lyt.episode import (
  BLEND,
  PHASE,
  SCHEDULE,
  SPEED,
  WalkingEpisode,
  X,
  standing_configuration,
)
from supermimic.tasks.lyt.evaluation import evaluation_score
from supermimic.tasks.lyt.reference import prepare_motions
from supermimic.tasks.lyt.robot import FEET, build_model


def test_missing_expected_contact_is_not_a_perfect_support():
  speed = torch.zeros(3, 4)
  contact = torch.tensor(
    [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0]]
  )
  score = support_score(speed, contact, torch.ones(3, 2), 0.15)
  torch.testing.assert_close(score, torch.tensor([0.0, 0.5, 1.0]))
  assert support_score(speed[:1], contact[:1], torch.zeros(1, 2), 0.15).item() == 1


def test_large_slip_keeps_a_cost_and_gradient():
  speed = torch.tensor([[0.3, 0.3, 1.0, 1.0]], requires_grad=True)
  score = support_score(speed, torch.ones(1, 4), torch.ones(1, 2), 0.15)
  score.sum().backward()
  assert (speed.grad < -0.1).all()
  assert score.item() < 0


def test_rolling_material_point_can_stop_while_body_origin_moves():
  spatial = torch.tensor([[0.0, 2.0, 0.0, 0.2, 0.0, 0.0]])
  offset = torch.tensor([[0.0, 0.0, -0.1]])
  torch.testing.assert_close(material_velocity(spatial, offset), torch.zeros(1, 3))


def test_warp_contact_speed_matches_mujoco_jacobians_and_ignores_stale_slots():
  model = build_model(RobotConfig())
  data = mujoco.MjData(model)
  data.qpos[:] = standing_configuration(model)
  data.qpos[2] -= 0.001
  data.qvel[0], data.qvel[4] = 0.4, 3.0
  mujoco.mj_forward(model, data)
  geoms = [model.geom(name).id for feet in FEET for name in feet]
  floor = model.geom("floor").id
  expected = [[] for _ in geoms]
  jac = np.zeros((3, model.nv))
  for contact in data.contact:
    if contact.dist > 0 or floor not in contact.geom:
      continue
    geom = int(contact.geom[1] if contact.geom[0] == floor else contact.geom[0])
    if geom not in geoms:
      continue
    mujoco.mj_jac(model, data, jac, None, contact.pos, int(model.geom_bodyid[geom]))
    expected[geoms.index(geom)].append(np.sum((jac @ data.qvel)[:2] ** 2))
  expected = np.array(
    [np.sqrt(np.mean(values)) if values else 0 for values in expected]
  )
  assert expected.max() > 0.1
  wp.init()
  with wp.ScopedDevice("cpu"):
    warped = mjwarp.put_data(model, data, nconmax=32, njmax=128)
  prefixed = SimpleNamespace(
    geom=lambda name: model.geom(name.removeprefix("robot/")),
    geom_bodyid=model.geom_bodyid,
    body_rootid=model.body_rootid,
  )
  env = SimpleNamespace(
    sim=SimpleNamespace(mj_model=prefixed, wp_data=warped), num_envs=1, device="cpu"
  )
  slip = ContactSlip(env, geoms)
  np.testing.assert_allclose(slip()[0].numpy(), expected, atol=1e-5, rtol=1e-5)
  inactive = int(slip.count[0])
  slip.dimension[inactive] = 3
  slip.distance[inactive] = -0.001
  slip.world[inactive] = 0
  slip.geom[inactive] = torch.tensor([floor, geoms[0]])
  slip.position[inactive] = 1000
  np.testing.assert_allclose(slip()[0].numpy(), expected, atol=1e-5, rtol=1e-5)


@pytest.fixture(scope="module")
def walking(tmp_path_factory):
  path = prepare_motions(RobotConfig(), tmp_path_factory.mktemp("contact_reference"))[0]
  with np.load(path) as data:
    motion = SimpleNamespace(
      **{
        key: torch.tensor(data[key])
        for key in (
          "joint_pos",
          "root_pos_w",
          "root_quat_w",
          "root_lin_vel_w",
          "root_ang_vel_w",
          "joint_vel",
        )
      }
    )
  motion.motion_ends = torch.tensor([len(motion.joint_pos)])
  return WalkingEpisode(RobotConfig(), motion)


def steady_states(reference, speed):
  rate = speed / reference.reference_speed
  count = int(np.ceil(reference.period / rate))
  state = torch.zeros(count, reference.state_dim)
  state[:, SPEED], state[:, BLEND] = speed, 1.0
  state[:, PHASE] = torch.arange(count) * rate % reference.period
  state[:, X] = torch.arange(count) * reference.cfg.dt * speed
  schedule = state[:, SCHEDULE:].reshape(count, -1, 3)
  schedule[..., 0], schedule[..., 2] = speed, 1e9
  return state


@pytest.mark.parametrize("speed", [0.6, 1.0, 1.4])
def test_reference_support_motion_is_consistent(walking, speed):
  state = steady_states(walking, speed)
  with torch.no_grad():
    p, q, j = walking.poses(state, torch.tensor([0.0, 1.0, 2.0]))
  poses = torch.cat((p, q, j), -1).numpy()
  model = build_model(RobotConfig())
  limited = np.flatnonzero(model.jnt_limited)
  positions = poses[..., model.jnt_qposadr[limited]]
  assert (positions >= model.jnt_range[limited, 0] - 1e-5).all()
  assert (positions <= model.jnt_range[limited, 1] + 1e-5).all()
  data = mujoco.MjData(model)
  floor = model.geom("floor").id
  geoms = [model.geom(name).id for feet in FEET for name in feet]
  jac = np.zeros((3, model.nv))
  gaps, speeds = [], []
  for triplet in poses:
    data.qpos[:] = triplet[1]
    data.qpos[2] -= 0.0005
    mujoco.mj_differentiatePos(model, data.qvel, 0.02, triplet[0], triplet[2])
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_collision(model, data)
    row_gaps, row_speeds = [], []
    for geom in geoms:
      nearest = np.zeros(6)
      row_gaps.append(mujoco.mj_geomDistance(model, data, floor, geom, 1.0, nearest))
      material = []
      for contact in data.contact:
        if contact.dist <= 0 and floor in contact.geom and geom in contact.geom:
          mujoco.mj_jac(
            model, data, jac, None, contact.pos, int(model.geom_bodyid[geom])
          )
          material.append(np.sum((jac @ data.qvel)[:2] ** 2))
      row_speeds.append(np.sqrt(np.mean(material)) if material else np.nan)
    gaps.append(row_gaps)
    speeds.append(row_speeds)
  gaps, speeds = np.array(gaps).reshape(-1, 2, 2), np.array(speeds).reshape(-1, 2, 2)
  near = np.isfinite(speeds).any(-1)
  interior = near.copy()
  for offset in range(-5, 6):
    interior &= np.roll(near, offset, axis=0)
  selected = speeds[np.repeat(interior[..., None], 2, axis=-1) & np.isfinite(speeds)]
  assert len(selected) > 200
  assert selected.mean() < 0.035 * speed
  assert np.quantile(selected, 0.95) < 0.10 * speed


def test_exported_reference_and_rewards_follow_same_phase(walking, tmp_path):
  path = tmp_path / "reference.npz"
  WalkingReference.save(walking, path)
  with np.load(path) as data:
    exported = WalkingReference(walking.cfg, dict(data))
  state = steady_states(walking, 1.0)[::100]
  with torch.no_grad():
    expected = walking.reference(state, torch.tensor([0.0, 10.0, 20.0]))
    actual = exported.reference(state, torch.tensor([0.0, 10.0, 20.0]))
    target = walking.reward_targets(state)
    following = walking.reference(walking.advance(state), torch.zeros(1))
  for a, b in zip(actual, expected, strict=True):
    torch.testing.assert_close(a, b)
  for a, b in zip(
    (target[0], target[1], target[9], target[10], target[11]),
    (
      following[2][:, 0],
      following[1][:, 0],
      following[5][:, 0],
      following[3][:, 0],
      following[4][:, 0],
    ),
    strict=True,
  ):
    torch.testing.assert_close(a, b)
  phase = state.clone()
  phase[:, PHASE] = walking.period
  assert all(
    value.isfinite().all() for value in exported.reference(phase, torch.zeros(1))
  )


def test_checkpoint_ranking_penalizes_real_slip():
  common = dict(
    velocity_survival=1.0,
    velocity_seconds=30.0,
    velocity_error_mps=0.05,
    velocity_joint_acceleration_rad_s2=10.0,
    velocity_foot_lateral_error_m=0.01,
    velocity_foot_heading_error_rad=0.03,
  )
  clean = evaluation_score(dict(common, velocity_foot_slip_mps=0.01), RobotConfig())
  sliding = evaluation_score(dict(common, velocity_foot_slip_mps=0.15), RobotConfig())
  assert clean > sliding
