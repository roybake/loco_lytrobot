"""AMP discriminator reward used by lytrobot-amp Teacher/Student training."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import flax.serialization
import optax
from flax import struct

from loco_mujoco.algorithms import AMPJax, GAILJax
from loco_mujoco.algorithms.common.dataclasses import TrainState
from loco_mujoco.algorithms.gail_jax import GAILAgentState
from loco_mujoco.core.wrappers.mjx import BaseWrapper, LocoMjxWrapper, LogWrapper
from .amp_equations import style_reward
from .student import StudentAgentConf, student_agent_conf, train_student


def fixed_sensor_normalization(conf, env, config):
    sensor = env.obs_container["sensors"]
    critic = env.obs_container["privileged"]
    privileged = critic.obs_ind
    start = env.model.nq+env.model.nv
    fixed = jnp.concatenate((jnp.asarray(sensor.obs_ind),
                             jnp.asarray(privileged[start:start+sensor.command_dim])))
    if env.reference_config.get("recorded_commands", False):
        # First landings and launches can be absent from an entire rollout.
        fields = critic.walking_context_fields
        context = privileged[-len(fields):]
        physical = [i for i, name in enumerate(fields) if name.startswith(("launch_", "landing_", "height_m_"))]
        fixed = jnp.concatenate((fixed, jnp.asarray(context[physical])))
    obs_dim = env.info.observation_space.shape[0]
    fixed = jnp.concatenate([fixed+i*obs_dim for i in range(config.experiment.len_obs_history)])
    return replace(conf, network=conf.network.clone(fixed_obs_ind=fixed))


class LYTWalkingAMPJax(GAILJax):
    @classmethod
    def init_agent_conf(cls, env, config):
        # Sensor frames already use physical scales. Keep the actor's input
        # transform fixed so statistics updates cannot bypass the PPO KL limit.
        return fixed_sensor_normalization(super().init_agent_conf(env, config), env, config)

    @classmethod
    def _predict_rewards(cls, obs, discriminator, disc_train_state):
        logits = discriminator.apply({'params': disc_train_state.params,
                                      'run_stats': disc_train_state.run_stats}, obs)
        return jnp.clip(jax.nn.softplus(logits), 0.0, 5.0)

    @classmethod
    def _get_discriminator_targets(cls, plcy_batch_size, expert_batch_size):
        return jnp.full((plcy_batch_size,), 0.2), jnp.full((expert_batch_size,), 0.8)


class CommandDiscriminatorState(TrainState):
    replay: object = None
    replay_size: object = 0
    replay_cursor: object = 0


class CommandPolicyState(TrainState):
    critic_opt_state: object = None
    actor_updates: object = 0

    @classmethod
    def create(cls, *, apply_fn, params, tx, run_stats):
        actor = {key: value for key, value in params.items() if key != "FullyConnectedNet_1"}
        return cls(step=jnp.asarray(0, dtype=jnp.int32), apply_fn=apply_fn, params=params,
                   tx=tx, opt_state=tx.init(actor), run_stats=run_stats,
                   critic_opt_state=tx.init(params["FullyConnectedNet_1"]),
                   actor_updates=jnp.asarray(0, dtype=jnp.int32))


@struct.dataclass
class CommandAMPState(GAILAgentState):
    @classmethod
    def from_dict(cls, data, conf):
        saved = data["discriminator"]
        if "replay" not in saved or "critic_opt_state" not in data["train_state"]:
            raise ValueError("Command AMP requires replay and separate critic optimizer state")
        policy = CommandPolicyState.create(apply_fn=conf.network.apply, tx=conf.tx,
                                           params=data["train_state"]["params"],
                                           run_stats=data["train_state"]["run_stats"])
        policy = flax.serialization.from_state_dict(policy, data["train_state"])
        discriminator = CommandDiscriminatorState.create(
            apply_fn=conf.discriminator.apply, tx=conf.disc_tx,
            params=saved["params"], run_stats=saved["run_stats"],
            replay=jnp.asarray(saved["replay"]), replay_size=jnp.asarray(saved["replay_size"]),
            replay_cursor=jnp.asarray(saved["replay_cursor"]))
        discriminator = flax.serialization.from_state_dict(discriminator, saved)
        return cls(policy, discriminator)


class TerrainVecEnv(BaseWrapper):
    """Reset only finished worlds, in fixed-size batches for Warp."""

    def __init__(self, env):
        super().__init__(LogWrapper(LocoMjxWrapper(env, autoreset=False)))
        self.reset = jax.vmap(self.env.reset, axis_name="env")
        self.step_worlds = jax.vmap(self.env.step, axis_name="env")
        self.reset_worlds = jax.vmap(self._reset_world, axis_name="env")

    def _reset_world(self, carry):
        data, obs, carry = self.env._reset_episode(self.reset_data, carry)
        return obs, carry, data.qpos, data.qvel, data.ctrl, data.qacc_warmstart

    def step(self, state, action):
        obs, reward, absorbing, done, info, logged = self.step_worlds(state, action)
        world = logged.env_state
        data = world.data
        size, count = self.reset_batch_size, done.size
        indices = jnp.nonzero(done, size=count + size, fill_value=count)[0]

        def reset_batch(i, arrays):
            ids = jax.lax.dynamic_slice_in_dim(indices, i * size, size)
            carry = jax.tree.map(lambda x: x[ids], arrays[1])
            reset = self.reset_worlds(carry)
            # Padding has index count, outside the output arrays.
            return jax.tree.map(lambda x, y: x.at[ids].set(y, mode="drop"), arrays, reset)

        arrays = (obs, world.additional_carry, data.qpos, data.qvel, data.ctrl, data.qacc_warmstart)
        batches = (done.sum() + size - 1) // size
        next_obs, carry, qpos, qvel, ctrl, warmstart = jax.lax.fori_loop(0, batches, reset_batch, arrays)
        # Position servos have no activation state. Warp rebuilds all derived fields
        # at the next step and keeps its contact workspace shared across worlds.
        data = data.replace(qpos=qpos, qvel=qvel, ctrl=ctrl, qacc_warmstart=warmstart,
                            time=jnp.where(done, 0.0, data.time),
                            xfrc_applied=jnp.where(done[:, None, None], 0.0, data.xfrc_applied))
        carry = carry.replace(final_observation=obs, final_info=info)
        world = world.replace(data=data, observation=next_obs, additional_carry=carry)
        return next_obs, reward, absorbing, done, info, logged.replace(env_state=world)


class LYTCommandAMPJax(AMPJax):
    """Original AMP least-squares objective with current and replayed motions."""
    _agent_state = CommandAMPState
    _discriminator_state = CommandDiscriminatorState
    _policy_state = CommandPolicyState
    _post_step_style = True
    _cover_discriminator_rollout = True
    _independent_actor_updates = True

    @classmethod
    def _wrap_env(cls, env, config):
        if env.course is not None and config.len_obs_history == 1 and not config.normalize_env:
            return TerrainVecEnv(env)
        return super()._wrap_env(env, config)

    @classmethod
    def init_agent_conf(cls, env, config):
        return fixed_sensor_normalization(super().init_agent_conf(env, config), env, config)

    @classmethod
    def _predict_rewards(cls, obs, discriminator, disc_train_state):
        logits = discriminator.apply({"params": disc_train_state.params, "run_stats": disc_train_state.run_stats},
                                     obs, features=True)
        return style_reward(logits, jnp)

    @classmethod
    def _mix_rewards(cls, task_reward, amp_reward, config, observations):
        weight = cls._amp_weight(observations, config)
        return (1 - weight) * config.task_reward_scale * task_reward, weight * amp_reward

    @staticmethod
    def _apply_policy_gradients(state, gradients, actor_active):
        actor = {key: value for key, value in state.params.items() if key != "FullyConnectedNet_1"}
        actor_grad = {key: gradients[key] for key in actor}

        def update_actor():
            updates, optimizer = state.tx.update(actor_grad, state.opt_state, actor)
            return optax.apply_updates(actor, updates), optimizer

        actor, optimizer = jax.lax.cond(
            actor_active, update_actor, lambda: (actor, state.opt_state))
        critic = state.params["FullyConnectedNet_1"]
        updates, critic_optimizer = state.tx.update(
            gradients["FullyConnectedNet_1"], state.critic_opt_state, critic)
        params = dict(actor, FullyConnectedNet_1=optax.apply_updates(critic, updates))
        return state.replace(params=params, opt_state=optimizer, critic_opt_state=critic_optimizer,
                             step=state.step+1, actor_updates=state.actor_updates+actor_active.astype(jnp.int32))

    @staticmethod
    def _initialize_discriminator_state(state, discriminator, config):
        if state.replay is None:
            state = state.replace(
                replay=jnp.zeros((int(config.amp_replay_buffer_size), len(discriminator.input_obs_ind))),
                replay_size=jnp.asarray(0, dtype=jnp.int32),
                replay_cursor=jnp.asarray(0, dtype=jnp.int32))
        return state

    @staticmethod
    def _prepare_discriminator_state(state, observations, discriminator):
        count = min(len(observations), len(state.replay))
        features = observations[-count:]
        indices = (state.replay_cursor+jnp.arange(count)) % len(state.replay)
        return state.replace(replay=state.replay.at[indices].set(features),
                             replay_size=jnp.minimum(state.replay_size+count, len(state.replay)),
                             replay_cursor=(state.replay_cursor+count) % len(state.replay))

    @staticmethod
    def _sample_policy_observations(observations, batch_size, rng, state, discriminator):
        current_key, replay_key = jax.random.split(rng)
        current_count = batch_size//2
        current = jax.random.randint(current_key, (current_count,), 0, len(observations))
        indices = jax.random.randint(replay_key, (batch_size-current_count,), 0, state.replay_size)
        return jnp.concatenate((observations[current], state.replay[indices]), axis=0)


class LYTReferenceAMPJax(LYTWalkingAMPJax):
    _agent_conf = StudentAgentConf

    @classmethod
    def init_agent_conf(cls, env, config):
        return student_agent_conf(env, config)

    @classmethod
    def _train_fn(cls, rng, env, agent_conf, agent_state=None, mh=None,
                  progress_callback=None, rollout_state=None):
        return train_student(cls, rng, env, agent_conf, agent_state, mh,
                             progress_callback, rollout_state)
