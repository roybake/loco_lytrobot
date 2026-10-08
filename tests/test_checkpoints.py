"""Real tensor formats, exact optimizer restoration and timestamped run discovery."""
from datetime import datetime
import json
import os
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import jax
import jax.numpy as jnp
import numpy as np
import onnxruntime as ort
from omegaconf import OmegaConf
import pytest
import torch

from loco_mujoco.algorithms import AMPJax, PPOJax, TrainState
from loco_mujoco.lytrobot import checkpoints
from loco_mujoco.lytrobot.checkpoints import (
    create_run_directory, load_checkpoint, mean_episode_return, resolve_checkpoint, save_checkpoint, timed_directory)
from loco_mujoco.lytrobot.torch_policy import load_actor
from loco_mujoco.lytrobot.train import load_config
from loco_mujoco.trajectory import TrajectoryTransitions


@pytest.mark.parametrize("with_config", [False, True])
def test_timestamp_collision_and_newest_completed_run(tmp_path, monkeypatch, with_config):
    now = datetime(2026, 10, 4, 10, 35, tzinfo=ZoneInfo("Asia/Singapore"))
    first = timed_directory(tmp_path / "stairs", now=now)
    second = timed_directory(tmp_path / "stairs", now=now)
    assert first.name == "1004-10:35" and second.name == "1004-10:35_01"
    for path in (first / "latest.pt", first / "best.pt", second / "latest.pt", second / "best.pt"):
        path.touch()
    # Fast CI filesystems can give both runs exactly the same timestamp.
    timestamp = first.stat().st_mtime_ns
    for run in (first, second):
        target = run / "config.yaml" if with_config else run
        if with_config:
            target.touch()
        os.utime(target, ns=(timestamp, timestamp))
    # Directory iteration order must not decide which tied run is newest.
    iterdir = Path.iterdir
    monkeypatch.setattr(Path, "iterdir", lambda path: iter(sorted(iterdir(path))))
    assert resolve_checkpoint(tmp_path / "stairs") == second / "latest.pt"
    assert resolve_checkpoint(tmp_path / "stairs", "best") == second / "best.pt"
    empty = timed_directory(tmp_path / "stairs", now=now)
    assert not list(empty.iterdir())
    assert resolve_checkpoint(tmp_path / "stairs") == second / "latest.pt"


def test_default_task_folder_and_timestamped_resume_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config("deepmimic")
    first = create_run_directory(config)
    second = create_run_directory(config, first)
    assert first.parent == second.parent == tmp_path / "runs" / "stairs"
    assert first != second


@pytest.mark.parametrize("algorithm,profile", [(PPOJax, "deepmimic"), (AMPJax, "amp")])
@pytest.mark.parametrize("anneal", [False, True])
def test_pt_optimizer_roundtrip_and_onnx_torch_parity(algorithm, profile, anneal, tmp_path):
    recipe = load_config(profile, ["experiment.actor_obs_group=null", "experiment.critic_obs_group=null",
        "experiment.discriminator_obs_group=null", "experiment.hidden_layers=[8,8]",
        "experiment.num_envs=2", "experiment.num_steps=3", "experiment.num_minibatches=1",
        "experiment.total_timesteps=120", "experiment.update_epochs=1",
        "experiment.disc_minibatch_size=4", "experiment.n_disc_epochs=1",
        f"experiment.anneal_lr={str(anneal).lower()}"])
    actual = OmegaConf.create(OmegaConf.to_container(recipe, resolve=True))
    actual.experiment.total_timesteps = 6
    actual.experiment.anneal_lr = False
    spaces = SimpleNamespace(observation_space=SimpleNamespace(shape=(4,)),
                             action_space=SimpleNamespace(shape=(1,)))
    env = SimpleNamespace(info=spaces, mdp_info=spaces)
    conf = algorithm.init_agent_conf(env, actual)
    variables = conf.network.init(jax.random.PRNGKey(42), jnp.zeros(4))
    train = TrainState.create(apply_fn=conf.network.apply, params=variables["params"],
                              run_stats=variables["run_stats"], tx=conf.tx)
    train = train.apply_gradients(grads=jax.tree.map(lambda x: jnp.ones_like(x)*0.2, train.params))
    if algorithm is AMPJax:
        demo = jnp.zeros((8, 4))
        conf = conf.add_expert_dataset(TrajectoryTransitions(demo, demo, jnp.zeros(8), jnp.zeros(8)))
        disc = conf.discriminator.init(jax.random.PRNGKey(19), jnp.zeros(4))
        disc_state = TrainState.create(apply_fn=conf.discriminator.apply, params=disc["params"],
                                       run_stats=disc["run_stats"], tx=conf.disc_tx)
        disc_state = disc_state.apply_gradients(
            grads=jax.tree.map(lambda x: jnp.ones_like(x)*0.1, disc_state.params))
        state = algorithm._agent_state(train, disc_state)
    else:
        state = algorithm._agent_state(train)
    path = save_checkpoint(tmp_path, "latest", algorithm, conf, state, recipe,
                           {"actor_dim": 4}, {"completed_timesteps": 6, "rng": np.array([1, 2], np.uint32)})
    _, restored, metadata = load_checkpoint(path)
    assert metadata["completed_timesteps"] == 6
    assert metadata["observation_contract"] == {"actor_dim": 4}
    assert metadata["training_config"]["experiment"]["total_timesteps"] == 120
    assert metadata["training_config"]["experiment"]["anneal_lr"] == anneal
    for expected, actual in zip(jax.tree.leaves(state), jax.tree.leaves(restored)):
        np.testing.assert_array_equal(actual, expected)
    # No module classes or NumPy pickles are needed by the native PT loader.
    raw = torch.load(path, weights_only=True, map_location="cpu")
    assert int(raw["agent"]["agent_state"]["train_state"]["step"]) == 1
    actor, _ = load_actor(path)
    inputs = np.random.default_rng(9).normal(size=(3, 4)).astype(np.float32)
    expected = np.asarray(conf.network.apply(
        {"params": train.params, "run_stats": train.run_stats}, jnp.asarray(inputs))[0].mean())
    with torch.inference_mode():
        np.testing.assert_allclose(actor(torch.from_numpy(inputs)).numpy(), expected, atol=1e-6)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(tmp_path / "latest.onnx"), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    np.testing.assert_allclose(session.run(["actions"], {"observations": inputs})[0], expected, atol=1e-6)
    assert json.loads(session.get_modelmeta().custom_metadata_map["config"])["algorithm"] == profile
    with pytest.raises(ValueError, match="inference"):
        resolve_checkpoint(tmp_path / "latest.onnx")
    assert resolve_checkpoint(tmp_path / "latest.onnx", allow_onnx=True).suffix == ".onnx"


def test_failed_export_preserves_previous_checkpoint(tmp_path, monkeypatch):
    previous = tmp_path / "latest.pt"
    previous.write_bytes(b"previous")
    # A failure while producing the staged ONNX must not replace the old PT.
    monkeypatch.setattr(checkpoints, "actor_arrays", lambda *args: {
        "mean": np.zeros(4, np.float32), "variance": np.ones(4, np.float32),
        "kernel_0": np.zeros((4, 1), np.float32), "bias_0": np.zeros(1, np.float32)})
    monkeypatch.setattr(checkpoints, "_module_config", lambda *args: {})
    def fail(*args):
        raise RuntimeError("export failed")
    monkeypatch.setattr(checkpoints, "write_onnx", fail)
    config = load_config("deepmimic", ["experiment.hidden_layers=[]"])
    conf = SimpleNamespace(network=SimpleNamespace(actor_obs_ind=np.arange(4)))
    algorithm = SimpleNamespace(serialize=lambda *args: {"agent_conf": {"network": {}}})
    with pytest.raises(RuntimeError, match="export failed"):
        save_checkpoint(tmp_path, "latest", algorithm, conf, None, config, {}, {})
    assert previous.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".latest-*"))


def test_best_score_weights_completed_episodes():
    metrics = SimpleNamespace(mean_episode_return=np.array([2.0, 8.0, np.nan]),
                              completed_episodes=np.array([2, 1, 0]))
    assert mean_episode_return(metrics) == 4.0
