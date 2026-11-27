import copy
import json
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import pytest
import torch

from supermimic.envs.world_model_env import sample_start
from supermimic.tasks.lyt import runner as runner_module
from supermimic.tasks.lyt.config import RobotConfig, TrainingConfig
from supermimic.tasks.lyt.deployment import TendonController, WalkingReference
from supermimic.tasks.lyt.environment import LytEnv
from supermimic.tasks.lyt.episode import BLEND, PHASE, SPEED
from supermimic.tasks.lyt.robot import TendonSensors, build_model
from supermimic.tasks.lyt.runner import LytRunner, export_policy, read_checkpoint


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA integration")
def test_contact_reward_training_checkpoint_and_export(tmp_path, monkeypatch, capsys):
  with torch.compiler.set_stance("force_eager"):
    robot = RobotConfig(history=3)
    training = TrainingConfig(
      num_envs=2,
      model_layers=(32, 32),
      actor_layers=(32, 16),
      critic_layers=(16, 8),
      model_batches=1,
      model_batch_size=2,
      policy_batch_size=2,
      replay_steps=24,
      model_warmup_updates=0,
    )
    runner = LytRunner(robot, training, tmp_path, "cuda:0")
    try:
      env, motion = runner.env.unwrapped, runner.motion_cmd
      runner.cfg.wm.horizon = 3
      runner.cfg.policy.horizon = 4
      runner.env.reset()
      runner._seed_sim_history()
      for _ in range(12):
        runner.step()
      observation = env.observation_manager.compute()
      start = sample_start(runner.replay_buffer, robot.history, 2)
      start["state"] = observation["full_state"].clone()
      start["command_state"] = motion.state.clone()
      start["reward_state"] = motion.reward_state.clone()
      start["prev_action"] = env.action_manager.prev_action.clone()
      assert motion.reward.measure(env).shape == (2, 26)
      runner.wm_env.reset(start)
      imagined_reward = runner.wm_env._compute_reward(env.action_manager.action)
      real_reward = env.reward_manager.compute(dt=env.step_dt)
      torch.testing.assert_close(imagined_reward, real_reward, atol=1e-5, rtol=1e-4)
      for _ in range(5):
        world = runner.world_model_learner.update([runner.replay_buffer.sample(3, 2)])
        assert "Loss/contact_speed" in world
        policy = runner.policy_learner.update(
          [sample_start(runner.replay_buffer, 3, 2)]
        )
        assert all(
          value.isfinite().all() for value in (*world.values(), *policy.values())
        )
      assert runner.world_model_learner._captured_update._graph is not None
      assert runner.policy_learner._captured_update._graph is not None
      actor = runner.policy_learner.actor
      inputs = observation["actor"][:, None].repeat(1, robot.history, 1)
      _, goal = motion.episode.goal(motion.state, observation["full_state"][:, :7])
      velocity = motion.episode.command(motion.state)
      with torch.no_grad():
        expected = actor.act(inputs, goal, velocity).cpu().numpy()
      runner.save("latest")
      checkpoint = read_checkpoint(tmp_path / "latest.pt")
      assert checkpoint["format"] == "supermimic_lyt_v15"
      export_policy(tmp_path, actor, robot)
      session = ort.InferenceSession(
        str(tmp_path / "best.onnx"), providers=["CPUExecutionProvider"]
      )
      actual = session.run(
        None,
        {
          "sensor_history": inputs.cpu().numpy(),
          "motion_goal": goal.cpu().numpy(),
          "velocity_goal": velocity.cpu().numpy(),
        },
      )[0]
      np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
      with np.load(tmp_path / "control_reference.npz") as data:
        reference = WalkingReference(robot, dict(data))
      io = TendonSensors(build_model(robot), robot)
      controller = TendonController(copy.deepcopy(actor).cpu().eval(), reference, io)
      state = torch.zeros(1, controller.state_width)
      state[:, SPEED], state[:, BLEND], state[:, PHASE] = (
        1.0,
        1.0,
        reference.period - 0.5,
      )
      controller_inputs = (
        torch.zeros(1, 7, 6),
        io.mid[None],
        torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        torch.tensor([[1.0, 0.0, 0.0]]),
        torch.zeros(1, dtype=torch.bool),
        state,
      )
      with torch.no_grad():
        expected_controller = controller(*controller_inputs)
      session = ort.InferenceSession(
        str(tmp_path / "controller.onnx"), providers=["CPUExecutionProvider"]
      )
      actual_controller = session.run(
        None,
        {
          item.name: value.numpy()
          for item, value in zip(session.get_inputs(), controller_inputs, strict=True)
        },
      )
      for actual, expected in zip(actual_controller, expected_controller, strict=True):
        np.testing.assert_allclose(actual, expected.numpy(), atol=1e-4, rtol=1e-4)
      rng = torch.cuda.get_rng_state().clone()
      initial = []
      original_reset = LytEnv.reset

      def record_reset(environment, *args, **kwargs):
        result = original_reset(environment, *args, **kwargs)
        if environment.num_envs == 24:
          initial.append(result[0]["full_state"].clone())
        return result

      monkeypatch.setattr(LytEnv, "reset", record_reset)
      actor_state = {name: value.clone() for name, value in actor.state_dict().items()}
      capsys.readouterr()
      metrics = runner.evaluate()
      output = capsys.readouterr().out
      assert "[评估]" in output and "[评估完成]" in output
      assert "Active Action Terms" not in output
      assert "Active Action Terms" in (tmp_path / "evaluation.log").read_text()
      assert runner.evaluation.envs[0] is None
      torch.testing.assert_close(torch.cuda.get_rng_state(), rng)
      assert "eval/velocity_foot_slip_mps" in metrics
      assert np.isfinite(metrics["eval/velocity_foot_slip_mps"])
      assert metrics["eval/velocity_seconds"] > 0
      repeated = runner.evaluate()
      assert len(initial) == 2
      torch.testing.assert_close(initial[0], initial[1], atol=0, rtol=0)
      for name, value in actor.state_dict().items():
        torch.testing.assert_close(value, actor_state[name], atol=0, rtol=0)
      assert repeated["eval/velocity_survival"] == metrics["eval/velocity_survival"]
      # Initial conditions are exact above; floating-point contact solves can
      # still diverge slightly along a rollout. Compare speeds within 5 mm/s.
      for key in ("eval/velocity_foot_slip_mps", "eval/velocity_error_mps"):
        assert repeated[key] == pytest.approx(metrics[key], abs=0.005)
    finally:
      if runner.evaluation is not None:
        runner.evaluation.close()
      runner.env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA training boundary")
def test_training_continues_after_checkpoint_evaluation(tmp_path, monkeypatch, capsys):
  tracking = SimpleNamespace(url=None, define_metric=lambda *args, **kwargs: None)
  monkeypatch.setattr(runner_module.wandb, "init", lambda **kwargs: tracking)
  monkeypatch.setattr(runner_module.wandb, "log", lambda *args, **kwargs: None)
  monkeypatch.setattr(runner_module.wandb, "finish", lambda: None)
  with torch.compiler.set_stance("force_eager"):
    robot = RobotConfig(history=3)
    training = TrainingConfig(
      num_envs=2,
      total_steps=50,
      model_layers=(32, 32),
      actor_layers=(32, 16),
      critic_layers=(16, 8),
      model_batches=1,
      model_batch_size=2,
      policy_batch_size=2,
      replay_steps=24,
      replay_ratio=0.2,
      model_warmup_updates=0,
      log_interval=5,
      checkpoint_interval=20,
    )
    runner = LytRunner(robot, training, tmp_path, "cuda:0")
    runner.cfg.wm.horizon, runner.cfg.policy.horizon = 3, 4
    runner.run()
  rows = [
    json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()
  ]
  assert rows[-1]["steps"] == 50
  assert any(
    row["steps"] == 40 and "eval/velocity_foot_slip_mps" in row for row in rows
  )
  assert read_checkpoint(tmp_path / "latest.pt")["iteration"] == 25
  assert (tmp_path / "best.onnx").is_file()
  output = capsys.readouterr().out
  assert "[评估完成]" in output and "[完成]" in output
  assert "Active Action Terms" not in output
