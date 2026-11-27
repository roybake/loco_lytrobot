import numpy as np
import pytest
import torch
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import matrix_from_quat

from supermimic.runners.supermimic_runner import build_world_model
from supermimic.tasks.lyt.config import RobotConfig, TrainingConfig, runner_config
from supermimic.tasks.lyt.environment import LytEnv, environment_config, sensor_frame
from supermimic.tasks.lyt.episode import BLEND, PHASE, SPEED, STAND
from supermimic.tasks.lyt.evaluation import KeyboardCommand, slew_command
from supermimic.tasks.lyt.reference import prepare_motions
from supermimic.tasks.lyt.robot import build_model


@pytest.fixture(scope="module")
def motions(tmp_path_factory):
  return prepare_motions(RobotConfig(), tmp_path_factory.mktemp("motions"))


@pytest.fixture(scope="module")
def robot_env(motions):
  cfg = environment_config(RobotConfig(), motions)
  cfg.scene.num_envs = 8
  env = LytEnv(cfg, "cuda:0")
  yield env
  env.close()


def test_prepared_motion_library_contains_one_looping_reference(motions):
  assert len(motions) == 1
  assert motions[0].endswith("walking_cycle.npz")
  for path in motions:
    with np.load(path) as data:
      assert float(data["fps"]) == 100
      assert data["joint_pos"].shape[1] == 16
      assert np.isfinite(data["joint_vel"]).all()
      np.testing.assert_allclose(
        np.linalg.norm(data["root_quat_w"], axis=-1), 1, atol=1e-6
      )
  with np.load(motions[0]) as data:
    np.testing.assert_allclose(data["joint_pos"][0], data["joint_pos"][-1], atol=1e-6)
    assert data["root_pos_w"][-1, 0] > data["root_pos_w"][0, 0] + 1


def test_keyboard_limits_and_slew():
  cfg = RobotConfig()
  command = KeyboardCommand(cfg)
  command.key(265)
  command.key(263)
  for _ in range(1000):
    command.update()
  assert command.target == [1.4, 0, 0.6]
  command.key(257)
  assert command.target[2] == 0
  command.key(265, pressed=False)
  assert command.target == [0, 0, 0]
  command.key(262)
  command.key(264)
  for _ in range(1000):
    command.update()
  assert command.target == [0, 0, 0]
  command.key(32)
  assert command.target == [0, 0, 0]
  target = torch.tensor([[1.4, 0.0, -0.6]])
  velocity = torch.zeros_like(target)
  for tick in range(100):
    velocity = slew_command(velocity, target, torch.tensor([tick]), cfg)
    assert not velocity.count_nonzero()
  following = slew_command(velocity, target, torch.tensor([100]), cfg)
  torch.testing.assert_close(following, torch.tensor([[0.6, 0.0, -0.012]]))


def test_robot_actuators_match_original_xml(robot_env):
  original = build_model(RobotConfig())
  model = robot_env.sim.mj_model
  assert model.nu == original.nu == 14
  for index in range(model.nu):
    name = original.actuator(index).name
    actual = model.actuator(f"robot/{name}").id
    for field in (
      "actuator_ctrlrange",
      "actuator_forcerange",
      "actuator_gainprm",
      "actuator_biasprm",
    ):
      np.testing.assert_array_equal(
        getattr(model, field)[actual], getattr(original, field)[index]
      )
  assert model.opt.integrator == original.opt.integrator


def test_sensor_frame_is_causal_and_cached(robot_env):
  env = robot_env
  obs, _ = env.reset()
  frame = obs["actor"].clone()
  assert frame.shape == (8, 84)
  torch.testing.assert_close(sensor_frame(env), frame)
  action = env.action_manager.get_term("tendons")
  assert not frame[:, 56:70].count_nonzero()
  env.step(torch.randn(8, 14, device=env.device))
  frame = sensor_frame(env).clone()
  for _ in range(3):
    torch.testing.assert_close(sensor_frame(env), frame)
  applied = action.applied.clone()
  env.reset(env_ids=torch.tensor([0], device=env.device))
  torch.testing.assert_close(sensor_frame(env)[1:], frame[1:])
  torch.testing.assert_close(action.applied[1:], applied[1:])


def test_world_state_sensor_and_control_match_real_robot(robot_env):
  env = robot_env
  wrapper = RslRlVecEnvWrapper(env)
  cfg = runner_config(
    RobotConfig(),
    TrainingConfig(
      num_envs=8,
      model_layers=(32, 32),
      actor_layers=(32, 16),
      critic_layers=(16, 8),
      policy_batch_size=8,
    ),
  )
  wm = build_world_model(cfg, wrapper, env.device)
  obs, _ = env.reset()
  state = obs["full_state"]
  rep = wm.representation
  represented, aux = rep.represent(state), rep.extract_aux_state(state)
  torch.testing.assert_close(
    rep.reconstruct_full_state(aux, represented), state, rtol=1e-5, atol=1e-6
  )
  torch.testing.assert_close(
    rep.compute_actor_sensor(represented, torch.zeros(8, 1, device=env.device)),
    obs["actor"],
  )
  privileged = represented.clone()
  privileged[:, 10:42] += 0.1
  torch.testing.assert_close(
    rep.compute_actor_sensor(privileged, torch.zeros(8, 1, device=env.device)),
    obs["actor"],
  )
  actions = torch.linspace(-2, 2, 14, device=env.device).repeat(8, 1)
  predicted_control = wm.dynamics.process_action(represented, actions)
  old_applied = env.action_manager.get_term("tendons").applied.clone()
  env.action_manager.process_action(actions)
  action = env.action_manager.get_term("tendons")
  torch.testing.assert_close(predicted_control, action._processed_actions)
  env.action_manager.apply_action()
  env.scene.write_data_to_sim()
  torch.testing.assert_close(
    env.sim.data.ctrl[:, env.scene["robot"].indexing.ctrl_ids], predicted_control
  )
  assert ((predicted_control - action.io.lengths(old_applied)).abs() <= 0.010001).all()
  pos, rot, vel, angular = rep.world_frame_bodies(aux, represented)
  command = env.command_manager.get_term("motion")
  torch.testing.assert_close(
    pos, command.robot_body_pos_w - env.scene.env_origins[:, None], rtol=1e-4, atol=1e-5
  )
  torch.testing.assert_close(
    rot, matrix_from_quat(command.robot_body_quat_w), rtol=1e-4, atol=1e-5
  )
  torch.testing.assert_close(vel, command.robot_body_lin_vel_w, rtol=1e-4, atol=1e-5)
  torch.testing.assert_close(
    angular, command.robot_body_ang_vel_w, rtol=1e-4, atol=1e-5
  )
  model_reward, _, _ = command.reward(
    aux,
    env.scene["robot"].data.joint_pos,
    env.scene["robot"].data.joint_vel,
    env.scene["robot"].data.root_link_lin_vel_w,
    env.scene["robot"].data.root_link_ang_vel_w,
    command.reward.points(aux, pos, rot),
    represented[:, rep.reward_offset : rep.sensor_offset],
    command.reward_state.clone(),
    env.action_manager.action,
    env.action_manager.prev_action,
    command.episode.reward_targets(command.state),
    command.episode.stalled(command.state),
  )
  real_reward = env.reward_manager.compute(dt=env.step_dt)
  torch.testing.assert_close(
    model_reward * env.step_dt, real_reward, rtol=1e-4, atol=1e-5
  )


def test_keyboard_mode_does_not_reset_at_motion_end(motions):
  cfg = environment_config(RobotConfig(), motions, play=True, external_control=True)
  cfg.scene.num_envs = 2
  env = LytEnv(cfg, "cuda:0")
  try:
    env.reset()
    command = env.command_manager.get_term("motion")
    command.state[:, PHASE] = command.episode.period - 0.25
    command.state[:, STAND], command.state[:, BLEND], command.state[:, SPEED] = (
      0,
      1,
      0.6,
    )
    velocity = torch.tensor([[0.6, 0.0, 0.0]], device=env.device).repeat(2, 1)
    command.set_velocity(velocity, velocity)
    position = env.scene["robot"].data.root_link_pos_w.clone()
    position[:, 0] += 1
    pose = env.scene["robot"].data.root_link_pose_w.clone()
    pose[:, :3] = position
    env.scene["robot"].write_root_link_pose_to_sim(pose)
    env.sim.forward()
    for _ in range(4):
      action = command.episode.control_baseline(command.state).clamp(-1, 1)
      _, _, terminated, truncated, _ = env.step(action)
      assert not (terminated | truncated).any()
    assert (command.state[:, PHASE] < 5).all()
    torch.testing.assert_close(
      env.scene["robot"].data.root_link_pos_w[:, 0], position[:, 0], atol=0.1, rtol=0
    )
  finally:
    env.close()
