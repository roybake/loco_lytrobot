"""GRU student and recurrent PPO using the lytrobot-amp default architecture."""
from dataclasses import dataclass
from typing import Any

import distrax
import flax.linen as nn
from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
import optax
from omegaconf import OmegaConf

from loco_mujoco.algorithms import TrainState
from loco_mujoco.algorithms.gail_jax import GAILAgentConf, GAILJax, GailSummaryMetrics
from loco_mujoco.core.wrappers import LogEnvState
from loco_mujoco.utils import ValidationSummary


def torch_uniform(key, shape, dtype=jnp.float32):
    bound = 1/np.sqrt(shape[0])
    return jax.random.uniform(key, shape, dtype, -bound, bound)


def symmetric_uniform(bound):
    def initialize(key, shape, dtype=jnp.float32):
        return jax.random.uniform(key, shape, dtype, -bound, bound)
    return initialize


class StudentMLP(nn.Module):
    widths: tuple
    output_tanh: bool = False

    @nn.compact
    def __call__(self, x):
        for index, width in enumerate(self.widths):
            bound = 1/np.sqrt(x.shape[-1])
            x = nn.Dense(width, kernel_init=torch_uniform,
                         bias_init=symmetric_uniform(bound), name=f"Dense_{index}")(x)
            if index+1 < len(self.widths):
                x = nn.elu(x)
        return nn.tanh(x) if self.output_tanh else x


class StudentGRU(nn.Module):
    hidden_dim: int = 128

    @nn.compact
    def __call__(self, x, hidden):
        init = symmetric_uniform(1/np.sqrt(self.hidden_dim))
        weight_ih = self.param("weight_ih", init, (x.shape[-1], 3*self.hidden_dim))
        weight_hh = self.param("weight_hh", init, (self.hidden_dim, 3*self.hidden_dim))
        bias_ih = self.param("bias_ih", init, (3*self.hidden_dim,))
        bias_hh = self.param("bias_hh", init, (3*self.hidden_dim,))
        ir, iz, candidate = jnp.split(x @ weight_ih+bias_ih, 3, axis=-1)
        hr, hz, hidden_candidate = jnp.split(hidden @ weight_hh+bias_hh, 3, axis=-1)
        reset, update = nn.sigmoid(ir+hr), nn.sigmoid(iz+hz)
        candidate = jnp.tanh(candidate+reset*hidden_candidate)
        return (1-update)*candidate+update*hidden


class StudentActorCritic(nn.Module):
    action_dim: int
    actor_obs_ind: Any
    critic_obs_ind: Any
    hidden_layer_dims: tuple = (256, 128)
    recurrent_hidden_dim: int = 128
    init_std: float = 0.35
    min_action_std: float = 0.05
    max_action_std: float = 0.6

    @nn.compact
    def __call__(self, observation, hidden):
        hidden = StudentGRU(self.recurrent_hidden_dim, name="recurrent")(
            observation[..., self.actor_obs_ind], hidden)
        mean = StudentMLP((*self.hidden_layer_dims, self.action_dim), True, name="actor")(hidden)
        log_std = self.param("log_std", nn.initializers.constant(jnp.log(self.init_std)), (self.action_dim,))
        std = jnp.exp(jnp.clip(log_std, jnp.log(self.min_action_std), jnp.log(self.max_action_std)))
        context = observation[..., self.critic_obs_ind]
        critic_features = jnp.concatenate((hidden, context), axis=-1)
        value = StudentMLP((*self.hidden_layer_dims, 1), name="critic")(critic_features)[..., 0]
        median = StudentMLP((*self.hidden_layer_dims, 1), name="median_critic")(critic_features)[..., 0]
        estimate = StudentMLP((64, len(self.critic_obs_ind)), True, name="context_estimator")(hidden)
        return distrax.MultivariateNormalDiag(mean, std), value, median, hidden, estimate


@dataclass(frozen=True)
class StudentAgentConf(GAILAgentConf):
    @classmethod
    def from_dict(cls, data):
        config = OmegaConf.create(data["config"])
        tx, disc_tx = GAILJax._get_optimizer(config)
        return cls(config, data["network"], data["discriminator"], tx, disc_tx)


@struct.dataclass
class StudentRollout:
    env_state: Any
    observation: Any
    rng: Any
    hidden: Any


def student_agent_conf(env, config):
    conf = GAILJax.init_agent_conf(env, config)
    e = config.experiment
    network = StudentActorCritic(
        env.model.nu, jnp.asarray(env.obs_container.get_obs_ind_by_group("actor")),
        jnp.asarray(env.obs_container.get_obs_ind_by_group("student_context")),
        tuple(e.hidden_layers), int(e.recurrent_hidden_dim), float(e.init_std),
        float(e.min_action_std), float(e.max_action_std))
    # SensorActorCritic has no running observation normalization.
    return StudentAgentConf(conf.config, network, conf.discriminator, conf.tx, conf.disc_tx)


def train_student(algorithm, rng, env, conf, agent_state=None, mh=None,
                  progress_callback=None, rollout_state=None):
    config, network, discriminator = conf.config.experiment, conf.network, conf.discriminator
    if mh is not None:
        raise ValueError("Use the evaluation entry point for recurrent student evaluation")
    rng, policy_key, disc_key, reset_key = jax.random.split(rng, 4)
    zero_obs = jnp.zeros((1, env.info.observation_space.shape[0]))
    if agent_state is None:
        variables = network.init(policy_key, zero_obs, jnp.zeros((1, network.recurrent_hidden_dim)))
        disc_variables = discriminator.init(disc_key, zero_obs)
        policy = TrainState.create(apply_fn=network.apply, params=variables["params"], run_stats={}, tx=conf.tx)
        disc = TrainState.create(apply_fn=discriminator.apply, params=disc_variables["params"],
                                 run_stats=disc_variables["run_stats"], tx=conf.disc_tx)
    else:
        policy, disc = agent_state.train_state, agent_state.disc_train_state
    wrapped = algorithm._wrap_env(env, config)
    if rollout_state is None:
        observation, env_state = wrapped.reset(jax.random.split(reset_key, config.num_envs))
        hidden = jnp.zeros((config.num_envs, network.recurrent_hidden_dim))
    else:
        env_state, observation, rng, hidden = (rollout_state.env_state, rollout_state.observation,
                                               rollout_state.rng, rollout_state.hidden)
    context_weights = jnp.asarray([2.0]*5+[1.0]*14+[0.5]*6)

    def update(runner, update_index):
        policy, disc, env_state, observation, hidden, rng = runner
        initial_hidden = hidden

        def step(carry, unused):
            env_state, obs, hidden, rng = carry
            rng, key = jax.random.split(rng)
            pi, value, _, next_hidden, _ = network.apply({"params": policy.params}, obs, hidden)
            action = pi.sample(seed=key)
            next_obs, task_reward, absorbing, done, _, next_env = wrapped.step(env_state, action)
            bootstrap_obs = jnp.where(done[:, None], next_env.final_observation, next_obs)
            _, next_value, _, _, _ = network.apply({"params": policy.params}, bootstrap_obs, next_hidden)
            style = algorithm._predict_rewards(obs, discriminator, disc)
            transition = dict(obs=obs, action=action, value=value, log_prob=pi.log_prob(action),
                              task_reward=task_reward, amp_reward=style,
                              next_value=next_value, done=done, absorbing=absorbing,
                              metrics=next_env.find(LogEnvState).metrics)
            next_hidden = jnp.where(done[:, None], 0.0, next_hidden)
            return (next_env, next_obs, next_hidden, rng), transition

        (env_state, observation, hidden, rng), trajectory = jax.lax.scan(
            step, (env_state, observation, hidden, rng), None, config.num_steps)
        task_weighted, amp_weighted = algorithm._mix_rewards(
            trajectory["task_reward"], trajectory["amp_reward"], config, trajectory["obs"])
        trajectory["reward"] = task_weighted+amp_weighted

        def advantage(gae, t):
            delta = t["reward"]+config.gamma*(1-t["absorbing"])*t["next_value"]-t["value"]
            gae = delta+config.gamma*config.gae_lambda*(1-t["done"])*gae
            return gae, gae
        _, advantages = jax.lax.scan(advantage, jnp.zeros(config.num_envs), trajectory, reverse=True)
        targets = advantages+trajectory["value"]
        starts = jnp.concatenate((jnp.zeros((1, config.num_envs), dtype=bool), trajectory["done"][:-1]))

        def epoch(carry, unused):
            policy, rng = carry
            rng, key = jax.random.split(rng)
            order = jax.random.permutation(key, config.num_envs)
            sequence = (trajectory["obs"], trajectory["action"], trajectory["log_prob"],
                        trajectory["value"], advantages, targets, starts)
            def minibatches(x):
                x = x[:, order].reshape((config.num_steps, config.num_minibatches,
                                          config.num_envs//config.num_minibatches)+x.shape[2:])
                return jnp.swapaxes(x, 0, 1)
            batches = (*jax.tree.map(minibatches, sequence),
                       initial_hidden[order].reshape((config.num_minibatches, -1, network.recurrent_hidden_dim)))

            def minibatch(policy, batch):
                obs, actions, old_log_prob, old_values, gae, returns, resets, h0 = batch
                def loss(params):
                    def forward(h, inputs):
                        x, reset, action = inputs
                        h = jnp.where(reset[:, None], 0.0, h)
                        pi, value, median, h, estimate = network.apply({"params": params}, x, h)
                        return h, (pi.log_prob(action), pi.entropy(), value, median, estimate)
                    _, (log_prob, entropy, value, median, estimate) = jax.lax.scan(forward, h0, (obs, resets, actions))
                    ratio = jnp.exp(jnp.clip(log_prob-old_log_prob, -20, 20))
                    normalized = (gae-gae.mean())/(gae.std()+1e-8)
                    actor_loss = -jnp.minimum(ratio*normalized, jnp.clip(ratio, 1-config.clip_eps, 1+config.clip_eps)*normalized).mean()
                    clipped = old_values+jnp.clip(value-old_values, -config.clip_eps, config.clip_eps)
                    value_loss = 0.5*jnp.maximum((value-returns)**2, (clipped-returns)**2).mean()
                    median_loss = 0.5*jnp.abs(returns-median).mean()
                    context_error = optax.huber_loss(estimate, obs[..., network.critic_obs_ind])
                    context_loss = jnp.mean(jnp.sum(context_error*context_weights, axis=-1)/context_weights.sum())
                    return (actor_loss+config.vf_coef*value_loss-config.ent_coef*entropy.mean()
                            +config.median_value_coef*median_loss+config.privileged_context_loss_coef*context_loss)
                grads = jax.grad(loss)(policy.params)
                policy = policy.apply_gradients(grads=grads)
                # The source clamps the learned Gaussian scale after updates.
                params = dict(policy.params)
                params["log_std"] = jnp.clip(params["log_std"], jnp.log(network.min_action_std), jnp.log(network.max_action_std))
                return policy.replace(params=params), None
            policy, _ = jax.lax.scan(minibatch, policy, batches)
            return (policy, rng), None
        (policy, rng), _ = jax.lax.scan(epoch, (policy, rng), None, config.update_epochs)

        def train_discriminator(carry, unused):
            disc, rng = carry
            rng, agent_key, expert_key = jax.random.split(rng, 3)
            observations = trajectory["obs"].reshape((-1, observation.shape[-1]))
            agent = observations[jax.random.randint(agent_key, (config.disc_minibatch_size,), 0, len(observations))]
            expert = conf.expert_dataset.observations[jax.random.randint(expert_key, (config.disc_minibatch_size,), 0,
                                                                         len(conf.expert_dataset.observations))]
            inputs = jnp.concatenate((agent, expert))
            labels = jnp.concatenate(algorithm._get_discriminator_targets(len(agent), len(expert)))
            def loss(params):
                logits, updates = discriminator.apply({"params": params, "run_stats": disc.run_stats},
                                                        inputs, mutable=["run_stats"])
                loss, probabilities = algorithm._discriminator_loss(config, logits, labels)
                if config.get("disc_grad_penalty_coef", 0.0) > 0:
                    loss += config.disc_grad_penalty_coef * algorithm._discriminator_gradient_penalty(
                        discriminator, params, updates["run_stats"], expert)
                return loss, (updates["run_stats"], probabilities)
            (_, (stats, probabilities)), grads = jax.value_and_grad(loss, has_aux=True)(disc.params)
            return (disc.apply_gradients(grads=grads).replace(run_stats=stats), rng), probabilities
        (disc, rng), probabilities = jax.lax.scan(train_discriminator, (disc, rng), None, config.n_disc_epochs)
        metrics = trajectory["metrics"]
        completed = metrics.done.sum()
        summary = GailSummaryMetrics(
            discriminator_output_policy=probabilities[:, :config.disc_minibatch_size].mean(),
            discriminator_output_expert=probabilities[:, config.disc_minibatch_size:].mean(),
            mean_episode_return=jnp.where(completed > 0, jnp.where(metrics.done, metrics.returned_episode_returns, 0).sum()/jnp.maximum(completed, 1), jnp.nan),
            mean_episode_length=jnp.where(completed > 0, jnp.where(metrics.done, metrics.returned_episode_lengths, 0).sum()/jnp.maximum(completed, 1), jnp.nan),
            max_timestep=jnp.max(metrics.timestep)*config.num_envs,
            mean_step_reward=trajectory["task_reward"].mean(),
            mean_amp_reward=trajectory["amp_reward"].mean(),
            mean_task_reward_weighted=task_weighted.mean(),
            mean_amp_reward_weighted=amp_weighted.mean(),
            std_task_reward_weighted=task_weighted.std(),
            std_amp_reward_weighted=amp_weighted.std(),
            completed_episodes=completed)
        if progress_callback is not None:
            jax.debug.callback(progress_callback, update_index+1, summary, ordered=True)
        return (policy, disc, env_state, observation, hidden, rng), (summary, ValidationSummary())

    runner, metrics = jax.lax.scan(update, (policy, disc, env_state, observation, hidden, rng), jnp.arange(config.num_updates))
    return {"agent_state": algorithm._agent_state(runner[0], runner[1]),
            "rollout_state": StudentRollout(runner[2], runner[3], runner[5], runner[4]),
            "training_metrics": metrics[0], "validation_metrics": metrics[1]}
