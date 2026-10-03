"""Progress reports keep live steps separate from checkpointed steps."""
import json
from types import SimpleNamespace

import numpy as np

from loco_mujoco.lytrobot.progress import TrainingProgress


def test_live_progress_uses_resumed_update_offset(tmp_path, capsys):
    logged = []
    tracker = SimpleNamespace(log_updates=lambda metrics, first, batch, elapsed: logged.append((first, batch)))
    progress = TrainingProgress(tracker, tmp_path, batch=4096, total_updates=1000, heartbeat_seconds=3600)
    with progress:
        progress.begin_chunk(100, 100)
        progress.set_phase("训练")
        progress.on_update(np.asarray(1), SimpleNamespace(mean_episode_return=np.asarray(0.5)))
        state = json.loads((tmp_path / "training_status.json").read_text())
        assert state["completed_timesteps"] == 101*4096
        assert logged == [(100, 4096)]
        assert not (tmp_path / "progress.json").exists()
    assert "101/1,000" in capsys.readouterr().out
    assert json.loads((tmp_path / "training_status.json").read_text())["phase"] == "完成"
