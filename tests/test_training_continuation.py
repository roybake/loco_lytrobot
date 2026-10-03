"""Checkpoint boundaries must preserve live episode and random state."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct

from loco_mujoco.algorithms import PPOJax, AMPJax
from loco_mujoco.core.wrappers.mjx import LogEnvState, Metrics
from loco_mujoco.environments.base import TrajState
from loco_mujoco.trajectory import TrajectoryTransitions
from loco_mujoco.lytrobot.train import load_config, bind_agent_state


@struct.dataclass
class ToyCarry:
    traj_state: object


@struct.dataclass
class ToyState:
    ticks: object
    additional_carry: object


class CounterEnvironment:
    def __init__(self):
        self.info = self.mdp_info = SimpleNamespace(
            observation_space=SimpleNamespace(shape=(4,)), action_space=SimpleNamespace(shape=(1,)))
        self.reset_calls = 0

    def reset(self, keys):
        self.reset_calls += 1
        zero = jnp.zeros(2)
        carry = ToyCarry(TrajState(zero.astype(int), zero.astype(int), zero.astype(int)))
        state = LogEnvState(ToyState(zero.astype(int), carry),
                            Metrics(zero, zero.astype(int), zero, zero, zero.astype(int), zero.astype(bool)))
        return jnp.zeros((2, 4)), state

    def step(self, state, action):
        tick = state.env_state.ticks+1
        reward = jnp.ones(2)
        zero = jnp.zeros(2)
        metrics = Metrics(state.metrics.episode_returns+reward, tick, zero, zero, tick, zero.astype(bool))
        next_state = LogEnvState(state.env_state.replace(ticks=tick), metrics)
        observation = jnp.broadcast_to(tick[:, None], (2, 4)).astype(float)/10
        return observation, reward, zero.astype(bool), zero.astype(bool), {}, next_state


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
