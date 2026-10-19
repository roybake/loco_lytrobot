"""Progress reports keep live steps separate from checkpointed steps."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from loco_mujoco.lytrobot.progress import TrainingProgress


@pytest.mark.parametrize("timestep_offset", [0, 2048])
def test_live_progress_uses_resumed_update_offset(tmp_path, capsys, timestep_offset):
    logged = []
    tracker = SimpleNamespace(log_updates=lambda metrics, first, batch, elapsed: logged.append((first, batch)))
    progress = TrainingProgress(tracker, tmp_path, batch=4096, total_updates=1000, heartbeat_seconds=3600,
                                timestep_offset=timestep_offset)
    with progress:
        progress.begin_chunk(100, 100)
        progress.set_phase("训练")
        progress.on_update(np.asarray(1), SimpleNamespace(mean_episode_return=np.asarray(0.5)))
        state = json.loads((tmp_path / "training_status.json").read_text())
        assert state["completed_timesteps"] == timestep_offset+101*4096
        assert state["total_timesteps"] == timestep_offset+1000*4096
        assert logged == [(100, 4096)]
        assert not (tmp_path / "progress.json").exists()
    assert "101/1,000" in capsys.readouterr().out
    assert json.loads((tmp_path / "training_status.json").read_text())["phase"] == "完成"


def test_console_return_is_episode_weighted_window_average(tmp_path, capsys):
    tracker = SimpleNamespace(log_updates=lambda *args: None)
    progress = TrainingProgress(tracker, tmp_path, batch=1, total_updates=10, interval=1,
                                heartbeat_seconds=3600, average_window=2)
    with progress:
        progress.begin_chunk(0, 10)
        for value, count in ((1000.0, 1), (100.0, 3), (np.nan, 0), (200.0, 1)):
            progress.on_update(np.asarray(progress.completed_updates-progress.first_update+1),
                               SimpleNamespace(mean_episode_return=np.asarray(value),
                                               completed_episodes=np.asarray(count)))
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[训练]")]
    # Window of two updates: (1000*1+100*3)/4, then 100 (NaN update has no episodes), then 200.
    assert "平均回报 1000.000" in lines[0]
    assert "平均回报 325.000" in lines[1]
    assert "平均回报 100.000" in lines[2]
    assert "平均回报 200.000" in lines[3]
