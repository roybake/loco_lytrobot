"""Evaluation records playable MP4s for both PyTorch and ONNX policies."""
import json
import subprocess
from pathlib import Path

import cv2
import jax
import jax.numpy as jnp
from omegaconf import OmegaConf
import pytest

from loco_mujoco.algorithms import PPOJax, TrainState
from loco_mujoco.lytrobot.checkpoints import save_checkpoint
from loco_mujoco.lytrobot.env import LYTRobot
from loco_mujoco.lytrobot.evaluate import evaluate
from loco_mujoco.lytrobot import evaluate as evaluation
from loco_mujoco.lytrobot.train import load_config, observation_contract


def save_test_models(tmp_path):
    config = load_config("deepmimic", ["experiment.hidden_layers=[16,16]", "experiment.total_timesteps=8192",
                                     "experiment.num_envs=128"])
    env = LYTRobot(**OmegaConf.to_container(config.environment, resolve=True), headless=True)
    conf = PPOJax.init_agent_conf(env, config)
    variables = conf.network.init(jax.random.PRNGKey(42), jnp.zeros(env.info.observation_space.shape))
    train = TrainState.create(apply_fn=conf.network.apply, params=variables["params"],
                              run_stats=variables["run_stats"], tx=conf.tx)
    state = PPOJax._agent_state(train)
    for name in ("latest", "best"):
        save_checkpoint(tmp_path, name, PPOJax, conf, state, config, observation_contract(env),
                        {"completed_timesteps": 0})


@pytest.mark.parametrize("format", ["pt", "onnx"])
def test_evaluation_rejects_changed_robot_dynamics(tmp_path, monkeypatch, format):
    from loco_mujoco.lytrobot import evaluate as evaluation
    save_test_models(tmp_path)
    constructor = evaluation.LYTRobot

    def changed_robot(**kwargs):
        env = constructor(**kwargs)
        env.model.actuator_biasprm[0, 2] *= 0.5
        return env

    monkeypatch.setattr(evaluation, "LYTRobot", changed_robot)
    with pytest.raises(ValueError, match="contract differs"):
        evaluate(tmp_path / f"best.{format}", terrain="stairs", episodes=1, steps=1, record=False)


@pytest.mark.parametrize("format", ["pt", "onnx"])
def test_evaluation_automatically_saves_playable_videos(tmp_path, format):
    save_test_models(tmp_path)
    # A run folder defaults to best.pt; ONNX can also be evaluated directly.
    target = tmp_path if format == "pt" else tmp_path / "best.onnx"
    report = evaluate(target, terrain="stairs", episodes=2, steps=12)
    assert Path(report["checkpoint"]).name == f"best.{format}"
    saved = json.loads(Path(report["report"]).read_text())
    for episode in saved["terrains"]["stairs"]["episodes"]:
        path = Path(episode["video"])
        assert path.is_file() and path.stat().st_size > 1000
        probe = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,pix_fmt", "-of", "json", str(path),
        ]))
        assert probe["streams"][0] == {"codec_name": "h264", "pix_fmt": "yuv420p"}
        capture = cv2.VideoCapture(str(path))
        try:
            assert capture.isOpened()
            ok, frame = capture.read()
            assert ok and frame.shape == (1080, 1920, 3) and frame.std() > 1
            assert capture.get(cv2.CAP_PROP_FRAME_COUNT) >= 1
            assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(60)
        finally:
            capture.release()


def test_live_evaluation_repeats_until_window_closed_and_saves_partial_video(tmp_path, monkeypatch):
    from contextlib import nullcontext
    save_test_models(tmp_path)
    viewers = []
    steps = [0]
    original_step = evaluation.EvaluationEpisode.step

    def counted_step(episode):
        original_step(episode)
        steps[0] += 1

    monkeypatch.setattr(evaluation.EvaluationEpisode, "step", counted_step)

    class ClosingViewer:
        def __init__(self, env):
            self.updates = 0
            self.closed = False
            viewers.append(self)

        def lock(self):
            return nullcontext()

        def is_running(self):
            return steps[0] < 7

        def sync(self):
            self.updates += 1
            return self.is_running()

        def close(self):
            self.closed = True

    monkeypatch.setattr(evaluation, "PolicyViewer", ClosingViewer)
    report = evaluate(tmp_path, terrain="stairs", episodes=3, steps=2, render=True, until_closed=True)
    episodes = report["terrains"]["stairs"]["episodes"]
    assert len(episodes) == 4
    assert [row["steps"] for row in episodes] == [2, 2, 2, 1]
    assert episodes[-1]["interrupted"] is True
    assert report["stop_reason"] == "window_closed"
    assert len(viewers) == 1 and viewers[0].closed
    assert json.loads(Path(report["report"]).read_text())["stop_reason"] == "window_closed"
    for row in episodes:
        capture = cv2.VideoCapture(row["video"])
        try:
            assert capture.read()[0]
        finally:
            capture.release()


def test_cli_defaults_to_live_window_and_headless_stays_bounded(monkeypatch, capsys):
    import sys
    calls = []

    def fake_evaluate(*args, **kwargs):
        calls.append((args, kwargs))
        return {"terrains": {}}

    monkeypatch.setattr(evaluation, "evaluate", fake_evaluate)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "runs/stairs", "--terrain", "stairs"])
    evaluation.main()
    assert calls[-1][0][3] is True and calls[-1][1]["until_closed"] is True
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "runs/stairs", "--headless", "--episodes", "2"])
    evaluation.main()
    assert calls[-1][0][1] == 2 and calls[-1][0][3] is False
    assert calls[-1][1]["until_closed"] is False
    capsys.readouterr()
