import torch

from supermimic.tasks.lyt.config import RobotConfig
from supermimic.tasks.lyt.evaluation import gait_metrics, gait_ok


def test_gait_ok_accepts_terrain_and_rejects_short_steps_or_falls():
  assert gait_ok({})
  good = {"gait/survived": 1.0, "gait/max_short_fraction": 0.2}
  assert gait_ok(good)
  assert not gait_ok(good | {"gait/max_short_fraction": 0.9})
  assert not gait_ok(good | {"gait/survived": 0.0})


def test_gait_ok_requires_landing_lead_to_grow_with_speed():
  good = {
    "gait/survived": 1.0,
    "gait/max_short_fraction": 0.2,
    "gait/lead_gain": 0.15,
  }
  assert gait_ok(good)
  assert not gait_ok(good | {"gait/lead_gain": 0.0})
  assert not gait_ok(good | {"gait/lead_gain": -0.1})


def test_gait_metrics_flags_a_policy_that_never_steps():
  robot = RobotConfig()
  action_dim = 14

  def policy(history, command):
    return torch.zeros(history.shape[0], action_dim)

  metrics = gait_metrics(robot, policy, speeds=(0.6,), seconds=8.0)
  assert set(metrics) == {
    "gait/min_stride_m",
    "gait/max_short_fraction",
    "gait/max_steps_per_s",
    "gait/survived",
    "gait/lead_gain",
  }
  assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
  assert metrics["gait/min_stride_m"] < 0.1
  assert not gait_ok(metrics)
