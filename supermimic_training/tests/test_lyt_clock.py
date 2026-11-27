from dataclasses import replace
from types import SimpleNamespace

import torch

from supermimic.tasks.lyt.config import RobotConfig, TrainingConfig, runner_config
from supermimic.tasks.lyt.representation import LytWorldModelEnv
from supermimic.tasks.task_spec import resolve_task_specs


def test_soft_termination_matches_survival_over_physical_time():
  env = object.__new__(LytWorldModelEnv)
  env._anchor_index, env._anchor_pos_threshold, env._anchor_ori_threshold = 0, 0.25, 0.8
  env._termination_softness = 0.05
  env.representation = SimpleNamespace(dt=0.01, physical_rep_dim=4)
  env.rep_state = torch.zeros(1, 4)
  env.command_state = torch.zeros(1, 1)
  env.episode = SimpleNamespace(
    progress=lambda state, position, soft: state,
    stalled=lambda state: torch.zeros(len(state)),
    finished=lambda state: torch.zeros(len(state), dtype=torch.bool),
  )
  aux = torch.tensor([[0.0, 0.0, 0.78, 1.0, 0.0, 0.0, 0.0]], requires_grad=True)
  reference_pos = torch.tensor([[[0.0, 0.0, 1.0]]])
  reference_quat = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
  fine = env._compute_term_prob(aux, reference_pos, reference_quat)
  env.representation.dt = 0.02
  coarse = env._compute_term_prob(aux, reference_pos, reference_quat)
  torch.testing.assert_close((1 - fine) ** 2, 1 - coarse, atol=1e-6, rtol=1e-6)
  extreme = aux.detach().clone().requires_grad_()
  with torch.no_grad():
    extreme[:, 2] = -0.1
  probability = env._compute_term_prob(extreme, reference_pos, reference_quat)
  probability.sum().backward()
  assert probability.isfinite().all() and extreme.grad.isfinite().all()


def test_reference_velocity_keeps_heading_correction_information():
  cfg = runner_config(RobotConfig(), TrainingConfig())
  cfg.tasks = replace(
    cfg.tasks, velocity=replace(cfg.tasks.velocity, command_noise=(0.0, 0.0, 0.0))
  )
  velocity = resolve_task_specs(cfg.tasks, None, 410)[1]
  motion = SimpleNamespace(
    root_lin_vel_w=torch.tensor([[1.0, 0.0, 0.0]] * 10),
    root_ang_vel_w=torch.zeros(10, 3),
    motion_ends=torch.tensor([10]),
  )
  heading = torch.tensor(0.5)
  aux = torch.tensor(
    [[0.0, 0.0, 0.95, (heading / 2).cos(), 0.0, 0.0, (heading / 2).sin()]]
  )
  goal = velocity.extract_training_goal(motion, torch.tensor([4]), aux)
  torch.testing.assert_close(goal[:, 1], -heading.sin()[None], atol=1e-6, rtol=1e-6)


def test_velocity_task_and_slew_disallow_stationary_turns():
  from supermimic.tasks.lyt.evaluation import control_sequence, slew_command

  robot = RobotConfig()
  from supermimic.tasks.lyt.episode import limit_velocity

  command = limit_velocity(torch.tensor([[0.0, 0.0, 0.6], [0.6, 0.0, 0.6]]), robot)
  torch.testing.assert_close(command, torch.tensor([[0.0, 0.0, 0.0], [0.6, 0.0, 0.45]]))
  stopped = slew_command(
    torch.zeros(1, 3), torch.tensor([[0.0, 0.0, 0.6]]), torch.tensor([1000]), robot
  )
  assert not stopped.count_nonzero()
  assert all(speed > 0 or turn == 0 for _, _, speed, turn in control_sequence(robot))
