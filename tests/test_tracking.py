"""Exercise WandB locally without sending test metrics to a remote service."""
import json
from types import SimpleNamespace

import numpy as np

from loco_mujoco.lytrobot.train import load_config
from loco_mujoco.lytrobot.tracking import TrainingTracker


def amp_metrics():
    """Per-update AMP summaries, including the weighted rewards used by GAE."""
    return SimpleNamespace(
        mean_episode_return=np.array([np.nan, 0.75]),
        mean_episode_length=np.array([np.nan, 32]),
        mean_step_reward=np.array([0.2, 0.3]),
        mean_amp_reward=np.array([1.0, 1.2]),
        mean_task_reward_weighted=np.array([0.7, 0.7]),
        mean_amp_reward_weighted=np.array([0.3, 0.3]),
        std_task_reward_weighted=np.array([0.4, 0.5]),
        std_amp_reward_weighted=np.array([0.1, 0.2]),
        discriminator_output_policy=np.array([0.1, 0.2]),
        discriminator_output_expert=np.array([0.9, 0.95]),
    )


def test_wandb_offline_records_metrics_and_checkpoint(tmp_path):
    config = load_config("amp", ["wandb.mode=offline"])
    metrics = amp_metrics()
    with TrainingTracker(config, tmp_path, {"actor_dim": 365}) as tracker:
        tracker.log_updates(metrics, first_update=2, batch=8, elapsed_seconds=1.5)
        tracker.log_checkpoint(tmp_path / "AMPJax_saved.pkl", 32)
        assert tracker.run.config["observation_contract"]["actor_dim"] == 365
    state = json.loads((tmp_path / "wandb_run.json").read_text())
    assert state["mode"] == "offline" and state["id"]
    assert list((tmp_path / "wandb").glob("offline-run-*/*.wandb"))


def test_update_logging_keeps_global_steps_and_omits_nonfinite_rewards(tmp_path):
    config = load_config("amp")
    records = []
    tracker = TrainingTracker(config, tmp_path, {})
    tracker.run = SimpleNamespace(
        log=lambda values: records.append(values), summary={})
    metrics = amp_metrics()
    tracker.log_updates(metrics, first_update=2, batch=8, elapsed_seconds=1.5)
    assert [row["train/timesteps"] for row in records] == [24, 32]
    assert np.isclose(records[1]["train/amp_reward_fraction"], 0.3)
    assert "train/episode_return" not in records[0]
    assert records[1]["train/episode_return"] == 0.75
    assert records[1]["amp/discriminator_expert"] == 0.95
    assert all(np.isfinite(value) for row in records for value in row.values())


def test_smoothing_weights_completed_episodes_and_keeps_raw_values(tmp_path):
    config = load_config("deepmimic", ["wandb.smoothing_window_updates=2"])
    rows = []
    tracker = TrainingTracker(config, tmp_path, {})
    tracker.run = SimpleNamespace(log=lambda values: rows.append(values), summary={})
    metrics = SimpleNamespace(mean_episode_return=np.array([10.0, 100.0, np.nan]),
        mean_episode_length=np.array([20.0, 200.0, np.nan]),
        completed_episodes=np.array([9, 1, 0]), mean_step_reward=np.array([0.5, 0.6, 0.7]))
    tracker.log_updates(metrics, 0, 4096, 1.0)
    assert rows[1]["train/episode_return"] == 100.0
    assert rows[1]["train/episode_return_smoothed"] == 19.0
    assert rows[2]["train/episode_return_smoothed"] == 100.0
    assert "train/episode_return" not in rows[2]
    assert [row["train/task_step_reward"] for row in rows] == [0.5, 0.6, 0.7]


def test_disabled_wandb_creates_no_run(tmp_path):
    config = load_config("deepmimic", ["wandb.enabled=false"])
    with TrainingTracker(config, tmp_path, {}) as tracker:
        assert tracker.run is None
        tracker.log_updates(None, 0, 8, 0.0)
        tracker.log_checkpoint(tmp_path / "PPOJax_saved.pkl", 8)
    assert not (tmp_path / "wandb_run.json").exists()


def test_changed_rollout_size_keeps_checkpoint_timestep_remainder(tmp_path):
    config = load_config("deepmimic", ["experiment.num_envs=1024", "experiment.num_minibatches=64"])
    batch = int(config.experiment.num_envs)*int(config.experiment.num_steps)
    checkpoint_steps = 50_380_800
    first_update, remainder = divmod(checkpoint_steps, batch)
    rows = []
    tracker = TrainingTracker(config, tmp_path, {}, resume=True, timestep_offset=remainder)
    tracker.run = SimpleNamespace(log=lambda values: rows.append(values), summary={})
    metrics = SimpleNamespace(mean_episode_return=np.array([0.5, 0.6]),
                             mean_episode_length=np.array([20.0, 24.0]))
    tracker.log_updates(metrics, first_update, batch, 1.0)
    assert [row["train/timesteps"] for row in rows] == [
        checkpoint_steps+batch, checkpoint_steps+2*batch]
