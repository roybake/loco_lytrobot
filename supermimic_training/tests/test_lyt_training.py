from dataclasses import replace

import numpy as np
import onnxruntime as ort
import torch

from supermimic.envs.world_model_env import sample_start
from supermimic.learners.policy_learner import ActorCriticPolicyLearner
from supermimic.learners.wm_learner import WorldModelLearner
from supermimic.runners.supermimic_runner import build_actor
from supermimic.tasks.lyt.config import RobotConfig, TrainingConfig
from supermimic.tasks.lyt.evaluation import Evaluation, SinglePolicy
from supermimic.tasks.lyt.policy import WalkingPolicy
from supermimic.tasks.lyt.runner import LytRunner, export_policy, read_checkpoint


def test_official_learners_capture_checkpoint_resume_and_onnx(tmp_path):
  robot = RobotConfig(history=3)
  training = TrainingConfig(
    num_envs=8,
    model_layers=(64, 64),
    actor_layers=(64, 32),
    critic_layers=(32, 16),
    model_batches=2,
    model_batch_size=8,
    policy_batch_size=8,
    replay_steps=32,
  )
  runner = LytRunner(robot, training, tmp_path, "cuda:0")
  restored = None
  try:
    assert isinstance(runner.world_model_learner, WorldModelLearner)
    assert isinstance(runner.policy_learner, ActorCriticPolicyLearner)
    assert "actor_obs" not in runner.replay_buffer._storage
    runner.cfg.policy.horizon = 4
    runner.cfg.wm.horizon = 5
    runner.env.reset()
    runner._seed_sim_history()
    for _ in range(20):
      runner.step()
    actor = runner.policy_learner.actor
    assert isinstance(actor, WalkingPolicy)
    initial = {
      name: parameter.detach().clone() for name, parameter in actor.named_parameters()
    }
    for _ in range(5):
      world = runner.world_model_learner.update(
        runner.replay_buffer.sample(5, 8) for _ in range(2)
      )
      policy = runner.policy_learner.update([sample_start(runner.replay_buffer, 3, 8)])
      assert all(
        value.isfinite().all() for value in (*world.values(), *policy.values())
      )
    assert any(
      not torch.equal(parameter, initial[name])
      for name, parameter in actor.named_parameters()
    )
    assert runner.world_model_learner._captured_update._graph is not None
    assert runner.policy_learner._captured_update._graph is not None
    inputs = runner.env.get_observations()["actor"][:2, None].repeat(
      1, robot.history, 1
    )
    goals = torch.tensor([[0.7, 0, 0.2], [0.4, 0, -0.3]], device="cuda:0")
    motion = runner.motion_cmd
    _, motion_goals = motion.episode.goal(
      motion.state, runner.env.get_observations()["full_state"][:, :7]
    )
    motion_goals = motion_goals[:2]
    output_layer = [layer for layer in actor.mlp if isinstance(layer, torch.nn.Linear)][
      -1
    ]
    bias = output_layer.bias.detach().clone()
    with torch.no_grad():
      output_layer.bias.fill_(3.0)
    bounded = SinglePolicy(actor)(inputs, motion_goals, goals)
    assert (bounded.abs() <= 1).all()
    gradient = torch.autograd.grad(bounded.sum(), output_layer.bias)[0]
    assert gradient.isfinite().all() and (gradient > 0).any()
    saturated = (bounded.abs() == 1).all(0)
    assert not gradient[saturated].count_nonzero()
    with torch.no_grad():
      output_layer.bias.copy_(bias)
    with torch.no_grad():
      expected = SinglePolicy(actor)(inputs, motion_goals, goals)
    runner.save("latest")
    checkpoint = read_checkpoint(tmp_path / "latest.pt")
    restored = LytRunner(robot, training, tmp_path / "resume", "cuda:0")
    restored.restore(checkpoint)
    with torch.no_grad():
      actual = SinglePolicy(restored.policy_learner.actor)(inputs, motion_goals, goals)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    restored.cfg.policy.horizon = 4
    restored.cfg.wm.horizon = 5
    restored.env.reset()
    restored._seed_sim_history()
    for _ in range(8):
      restored.step()
    world = restored.world_model_learner.update(
      restored.replay_buffer.sample(5, 8) for _ in range(2)
    )
    policy = restored.policy_learner.update(
      [sample_start(restored.replay_buffer, 3, 8)]
    )
    assert all(value.isfinite().all() for value in (*world.values(), *policy.values()))
    export_policy(tmp_path, actor, robot)
    session = ort.InferenceSession(
      str(tmp_path / "best.onnx"), providers=["CPUExecutionProvider"]
    )
    exported = session.run(
      None,
      {
        "sensor_history": inputs.cpu().numpy(),
        "motion_goal": motion_goals.cpu().numpy(),
        "velocity_goal": goals.cpu().numpy(),
      },
    )[0]
    np.testing.assert_allclose(exported, expected.cpu().numpy(), rtol=1e-4, atol=1e-5)
    stationary = build_actor(runner.cfg, runner._wm, "cuda:0")
    stationary.load_state_dict(actor.state_dict())
    output_layer = [
      layer for layer in stationary.mlp if isinstance(layer, torch.nn.Linear)
    ][-1]
    with torch.no_grad():
      output_layer.weight.zero_()
      output_layer.bias.zero_()
    evaluation_robot = replace(
      robot,
      stand_seconds=0.0,
      acceleration=50.0,
      yaw_acceleration=50.0,
      episode_steps=50,
    )
    evaluator = Evaluation(
      evaluation_robot,
      stationary,
      runner.motions,
      "cuda:0",
      episodes=1,
    )
    try:
      metrics, _ = evaluator.run()
      for case in range(8):
        assert f"velocity_case_{case}/target_vx_mps" in metrics
        assert metrics[f"velocity_case_{case}/steady_seconds"] > 0
        assert metrics[f"velocity_case_{case}/steady_velocity_error_mps"] is not None
    finally:
      evaluator.close()
  finally:
    runner.env.close()
    if restored is not None:
      restored.env.close()
