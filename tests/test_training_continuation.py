"""Checkpoint boundaries must preserve live episode and random state."""
import json
from types import SimpleNamespace
import weakref

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct
import optax

from loco_mujoco.algorithms import PPOJax, AMPJax
from loco_mujoco.core.wrappers.mjx import LogEnvState, Metrics
from loco_mujoco.environments.base import TrajState
from loco_mujoco.trajectory import TrajectoryTransitions
from loco_mujoco.lytrobot.train import load_config, bind_agent_state
from loco_mujoco.lytrobot import train as training


@struct.dataclass
class ToyCarry:
    traj_state: object


@struct.dataclass
class ToyState:
    ticks: object
    additional_carry: object
    final_observation: object


class CounterEnvironment:
    def __init__(self):
        self.num_envs = 2
        self.task = "counter"
        self.sys = SimpleNamespace(impl=SimpleNamespace(value="jax"))
        self.walking_commands = None
        self.student_policy = False
        self.info = self.mdp_info = SimpleNamespace(
            observation_space=SimpleNamespace(shape=(4,)), action_space=SimpleNamespace(shape=(1,)))
        self.reset_calls = 0

    def reset(self, keys):
        self.reset_calls += 1
        zero = jnp.zeros(self.num_envs)
        carry = ToyCarry(TrajState(zero.astype(int), zero.astype(int), zero.astype(int)))
        state = LogEnvState(ToyState(zero.astype(int), carry, jnp.zeros((self.num_envs, 4))),
                            Metrics(zero, zero.astype(int), zero, zero, zero.astype(int), zero.astype(bool)))
        return jnp.zeros((self.num_envs, 4)), state

    def step(self, state, action):
        tick = state.env_state.ticks+1
        reward = jnp.ones(self.num_envs)
        zero = jnp.zeros(self.num_envs)
        metrics = Metrics(state.metrics.episode_returns+reward, tick, zero, zero, tick, zero.astype(bool))
        next_state = LogEnvState(state.env_state.replace(ticks=tick), metrics)
        observation = jnp.broadcast_to(tick[:, None], (self.num_envs, 4)).astype(float)/10
        next_state = next_state.replace(env_state=next_state.env_state.replace(final_observation=observation))
        return observation, reward, zero.astype(bool), zero.astype(bool), {}, next_state


@pytest.mark.parametrize("epochs,vf_clip_eps,expected", [
    (1, 0.0, 4.8), (3, 0.0, 4.4295), (3, None, 4.4295), (3, 0.05, 4.8)])
def test_finished_reference_does_not_bootstrap_from_next_episode(monkeypatch, epochs, vf_clip_eps, expected):
    from loco_mujoco.algorithms.common.dataclasses import TrainState

    class OneStepReference(CounterEnvironment):
        def step(self, state, action):
            obs, reward, absorbing, _, info, state = super().step(state, action)
            return obs, reward, absorbing, jnp.ones(self.num_envs, dtype=bool), info, state

    env = OneStepReference()
    monkeypatch.setattr(PPOJax, "_wrap_env", staticmethod(lambda unused, config: env))
    config = load_config("deepmimic", ["experiment.actor_obs_group=null", "experiment.critic_obs_group=null",
        "experiment.hidden_layers=[8,8]", "experiment.num_envs=2", "experiment.num_steps=1",
        "experiment.num_minibatches=1", "experiment.total_timesteps=2",
        f"experiment.update_epochs={epochs}", "experiment.ent_coef=0",
        f"experiment.vf_clip_eps={'null' if vf_clip_eps is None else vf_clip_eps}"])
    conf = PPOJax.init_agent_conf(env, config)
    conf = conf.__class__(config=conf.config, network=conf.network, tx=optax.sgd(0.1))
    variables = conf.network.init(jax.random.PRNGKey(0), jnp.zeros(4))
    params = jax.tree.map(jnp.zeros_like, variables["params"])
    params["FullyConnectedNet_1"]["Dense_2"]["bias"] = jnp.array([5.0])
    train = TrainState.create(apply_fn=conf.network.apply, params=params,
                              run_stats=variables["run_stats"], tx=conf.tx)
    result = jax.jit(PPOJax.build_resume_train_fn(env, conf))(
        jax.random.PRNGKey(0), PPOJax._agent_state(train))
    value_bias = result["agent_state"].train_state.params["FullyConnectedNet_1"]["Dense_2"]["bias"]
    # One final reward of 1 must pull V=5 down. Bootstrapping from the next
    # episode's V=5 would instead increase the estimate toward 1 + gamma*5.
    assert float(value_bias[0]) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("algorithm,profile", [(PPOJax, "deepmimic"), (AMPJax, "amp")])
def test_resume_keeps_unfinished_episodes_and_rng(algorithm, profile, monkeypatch):
    env = CounterEnvironment()
    monkeypatch.setattr(algorithm, "_wrap_env", staticmethod(lambda unused, config: env))
    config = load_config(profile, ["experiment.actor_obs_group=null", "experiment.critic_obs_group=null",
        "experiment.discriminator_obs_group=null", "experiment.hidden_layers=[8,8]",
        "experiment.num_envs=2", "experiment.num_steps=3", "experiment.num_minibatches=1",
        "experiment.total_timesteps=6", "experiment.update_epochs=1",
        "experiment.disc_minibatch_size=4", "experiment.n_disc_epochs=1"])
    conf = algorithm.init_agent_conf(env, config)
    if algorithm is AMPJax:
        demo = jnp.zeros((8, 4))
        conf = conf.add_expert_dataset(TrajectoryTransitions(demo, demo, jnp.zeros(8), jnp.zeros(8)))
    first = jax.jit(algorithm.build_train_fn(env, conf))(jax.random.PRNGKey(0))
    state = bind_agent_state(first["agent_state"], conf)
    resume = jax.jit(algorithm.build_resume_train_fn(env, conf))
    second = resume(jax.random.PRNGKey(100), state, first["rollout_state"])
    same = resume(jax.random.PRNGKey(999), state, first["rollout_state"])
    assert env.reset_calls == 1
    np.testing.assert_array_equal(second["rollout_state"].env_state.env_state.ticks, [6, 6])
    np.testing.assert_allclose(second["rollout_state"].env_state.metrics.episode_returns, [6, 6])
    np.testing.assert_array_equal(second["rollout_state"].rng, same["rollout_state"].rng)
    for actual, expected in zip(jax.tree.leaves(second["agent_state"].train_state.params),
                                jax.tree.leaves(same["agent_state"].train_state.params)):
        np.testing.assert_allclose(actual, expected)
    # A process restart without an in-memory rollout still performs one reset.
    resume(jax.random.PRNGKey(100), state)
    assert env.reset_calls == 2


@pytest.mark.parametrize("algorithm,profile", [(PPOJax, "deepmimic"), (AMPJax, "amp")])
@pytest.mark.parametrize("anneal", [False, True])
def test_checkpoint_loop_bounds_compiled_memory(algorithm, profile, anneal, tmp_path, monkeypatch):
    """Repeated checkpoints must reuse or release compiled training programs."""
    env = CounterEnvironment()
    env.reference_audit = {"clips": []}
    env.dt = 0.01
    demo = jnp.zeros((8, 4))
    env.create_dataset = lambda rng_key: TrajectoryTransitions(demo, demo, jnp.zeros(8), jnp.zeros(8))
    monkeypatch.setattr(training, "MjxLYTRobot", lambda **kwargs: env)
    monkeypatch.setattr(training, "save_audit", lambda *args: None)
    monkeypatch.setattr(training, "observation_contract", lambda unused: {
        "actor_dim": 4, "actuator_names": ["counter"]})
    monkeypatch.setattr(algorithm, "_wrap_env", staticmethod(lambda unused, config: env))

    compiled_refs, live_counts = [], []
    scores = iter([2.0, 3.0]+[1.0]*7)
    monkeypatch.setattr(training, "mean_episode_return", lambda metrics: next(scores))
    real_jit = jax.jit

    def tracked_jit(function):
        jitted = real_jit(function)

        def lower(*args):
            lowered = jitted.lower(*args)

            def compile():
                executable = lowered.compile()
                compiled_refs.append(weakref.ref(executable))
                live_counts.append(sum(ref() is not None for ref in compiled_refs))
                return executable

            return SimpleNamespace(compile=compile)

        return SimpleNamespace(lower=lower)

    monkeypatch.setattr(training.jax, "jit", tracked_jit)
    config = load_config(profile, ["wandb.enabled=false", "checkpoint_updates=2",
        "experiment.actor_obs_group=null", "experiment.critic_obs_group=null",
        "experiment.discriminator_obs_group=null", "experiment.hidden_layers=[8,8]",
        "experiment.num_envs=2", "experiment.num_steps=3", "experiment.num_minibatches=1",
        "experiment.total_timesteps=102", "experiment.update_epochs=1",
        "experiment.disc_minibatch_size=4", "experiment.n_disc_epochs=1",
        f"experiment.anneal_lr={str(anneal).lower()}"])
    output = training.run(config, tmp_path)

    # Nine checkpoints include a shorter final chunk. Constant-rate runs need
    # only startup, continuation and final-chunk compilation; changing rates
    # require new programs, but previous programs must be released each time.
    assert len((output / "metrics.jsonl").read_text().splitlines()) == 9
    assert {p.name for p in output.glob("*.pt")} == {"latest.pt", "best.pt"}
    assert {p.name for p in output.glob("*.onnx")} == {"latest.onnx", "best.onnx"}
    assert not list(output.glob("step_*"))
    assert len(compiled_refs) == (9 if anneal else 3)
    assert max(live_counts) == 1
    assert env.reset_calls == 1
    assert json.loads((output / "progress.json").read_text())["completed_timesteps"] == 102
    _, _, best = training.load_checkpoint(output / "best.pt")
    assert best["completed_timesteps"] == 24 and best["episode_return"] == 3.0
    _, latest_state, latest = training.load_checkpoint(output)
    assert latest["completed_timesteps"] == 102
    assert int(latest_state.train_state.step) == 17


@pytest.mark.parametrize("algorithm,profile", [(PPOJax, "deepmimic"), (AMPJax, "amp")])
def test_resume_with_more_environments_preserves_exact_steps(algorithm, profile, tmp_path, monkeypatch):
    env = CounterEnvironment()
    env.reference_audit = {"clips": []}
    env.dt = 0.01
    demo = jnp.zeros((8, 4))
    env.create_dataset = lambda rng_key: TrajectoryTransitions(demo, demo, jnp.zeros(8), jnp.zeros(8))
    for name in ("MjxLYTRobot", "LYTRobot"):
        monkeypatch.setattr(training, name, lambda **kwargs: env)
    monkeypatch.setattr(training, "save_audit", lambda *args: None)
    monkeypatch.setattr(training, "observation_contract", lambda unused: {
        "actor_dim": 4, "actuator_names": ["counter"],
        "actor_indices": list(range(4)), "critic_indices": list(range(4))})
    monkeypatch.setattr(algorithm, "_wrap_env", staticmethod(lambda unused, config: env))
    scores = iter([10.0, 5.0, 4.0])
    monkeypatch.setattr(training, "mean_episode_return", lambda metrics: next(scores))
    config = load_config(profile, ["wandb.enabled=false", "checkpoint_updates=1",
        "experiment.actor_obs_group=null", "experiment.critic_obs_group=null",
        "experiment.discriminator_obs_group=null", "experiment.hidden_layers=[8,8]",
        "experiment.num_envs=2", "experiment.num_steps=3", "experiment.num_minibatches=1",
        "experiment.total_timesteps=6", "experiment.update_epochs=1",
        "experiment.disc_minibatch_size=4", "experiment.n_disc_epochs=1"])
    original = training.run(config, tmp_path / "original")

    # Six saved steps are not divisible by the new twelve-step rollout batch.
    env.num_envs = config.experiment.num_envs = 4
    config.experiment.total_timesteps = 30
    resumed = training.run(config, tmp_path / "resumed", resume=original)

    records = [json.loads(line) for line in (resumed / "metrics.jsonl").read_text().splitlines()]
    assert [row["completed_timesteps"] for row in records] == [18, 30]
    assert (resumed / "latest.pt").is_file()
    assert json.loads((resumed / "training_status.json").read_text())["completed_timesteps"] == 30
    conf, state, _ = training.load_checkpoint(resumed)
    assert conf.config.experiment.num_envs == 4
    assert int(state.train_state.step) == 3
    assert env.reset_calls == 2
    _, best_state, best_metadata = training.load_checkpoint(resumed / "best.pt")
    assert best_metadata["completed_timesteps"] == 6 and best_metadata["episode_return"] == 10.0
    assert int(best_state.train_state.step) == 1
