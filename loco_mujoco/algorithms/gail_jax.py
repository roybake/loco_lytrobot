import ast
from omegaconf import open_dict
import warnings
from dataclasses import dataclass, replace
from typing import Any
from omegaconf import DictConfig, OmegaConf, ListConfig

import numpy as np
import distrax
import jax
import jax.numpy as jnp
from flax import struct
import flax
import flax.linen as nn
import optax

from loco_mujoco.algorithms import (JaxRLAlgorithmBase, AgentConfBase, AgentStateBase,
                                    ActorCritic, FullyConnectedNet, Transition, TrainState,
                                    TrainStateBuffer, MetricHandlerTransition, RolloutContinuation)
from loco_mujoco.core.wrappers import LogWrapper, NStepWrapper, LogEnvState, VecEnv, NormalizeVecReward, SummaryMetrics
from loco_mujoco.utils import MetricsHandler, ValidationSummary
from loco_mujoco.trajectory import TrajectoryTransitions


@struct.dataclass
class GailSummaryMetrics(SummaryMetrics):
    discriminator_output_policy: float = 0.0
    discriminator_output_expert: float = 0.0
    mean_amp_reward: float = 0.0
    mean_task_reward_weighted: float = 0.0
    mean_abs_task_reward_weighted: float = 0.0
    mean_amp_reward_weighted: float = 0.0
    std_task_reward_weighted: float = 0.0
    std_amp_reward_weighted: float = 0.0
    policy_kl: float = float("nan")
    approx_kl: float = float("nan")
    actor_update_fraction: float = float("nan")
    actor_lr: float = float("nan")
    clip_fraction: float = float("nan")
    value_loss: float = float("nan")
    action_std_mean: float = float("nan")
    action_std_max: float = float("nan")
    mean_heading_error: float = float("nan")
    mean_step_length_error: float = float("nan")
    mean_step_symmetry_error: float = float("nan")
    step_length_count: int = 0
    step_symmetry_count: int = 0
    route_completion_rate: float = float("nan")
    mean_route_fraction: float = float("nan")
    mean_route_distance_m: float = float("nan")
    mean_route_progress_m: float = float("nan")
    start_attempts: int = 0
    first_step_rate: float = float("nan")
    fall_rate: float = float("nan")
    stall_rate: float = float("nan")


@dataclass(frozen=True)
class GAILAgentConf(AgentConfBase):
    config: DictConfig
    network: ActorCritic
    discriminator: FullyConnectedNet
    tx: Any
    disc_tx: Any
    expert_dataset: TrajectoryTransitions = None

    def add_expert_dataset(self, expert_dataset):
        return replace(self, expert_dataset=expert_dataset)

    def serialize(self):
        """
        Serialize the agent configuration and network configuration.

        Returns:
            Serialized agent configuration as a dictionary.

        """
        _all = {"config": OmegaConf.to_container(self.config, resolve=True, throw_on_missing=True),
                "network": flax.serialization.to_state_dict(self.network),
                "discriminator": flax.serialization.to_state_dict(self.discriminator),
                "expert_dataset": None} # never save dataset
        return _all

    @classmethod
    def from_dict(cls, d):
        config = OmegaConf.create(d["config"])
        tx, disc_tx = GAILJax._get_optimizer(config)
        expert_dataset = d.get("expert_dataset")
        # expert_dataset is not saved; caller must re-attach via add_expert_dataset to resume training
        if expert_dataset is not None:
            expert_dataset = flax.serialization.from_state_dict(TrajectoryTransitions, expert_dataset)
        return cls(config=config,
                   network=flax.serialization.from_state_dict(ActorCritic, d["network"]),
                   discriminator=flax.serialization.from_state_dict(FullyConnectedNet, d["discriminator"]),
                   tx=tx, disc_tx=disc_tx,
                   expert_dataset=expert_dataset)


@struct.dataclass
class GAILAgentState(AgentStateBase):
    train_state: TrainState
    disc_train_state: TrainState

    def serialize(self):
        serialized_train_state = flax.serialization.to_state_dict(self.train_state)
        serialized_discriminator = flax.serialization.to_state_dict(self.disc_train_state)
        return {"train_state": serialized_train_state,
                "discriminator": serialized_discriminator}

    @classmethod
    def from_dict(cls, d, agent_conf):
        train_state = TrainState.create(
            apply_fn=agent_conf.network.apply,
            tx=agent_conf.tx,
            params=d["train_state"]["params"],
            run_stats=d["train_state"]["run_stats"],
        )
        opt_state = flax.serialization.from_state_dict(
            train_state.opt_state, d["train_state"]["opt_state"]
        )
        train_state = train_state.replace(opt_state=opt_state, step=d["train_state"].get("step", 0))

        disc_train_state = TrainState.create(
            apply_fn=agent_conf.discriminator.apply,
            tx=agent_conf.disc_tx,
            params=d["discriminator"]["params"],
            run_stats=d["discriminator"]["run_stats"],
        )
        disc_opt_state = flax.serialization.from_state_dict(
            disc_train_state.opt_state, d["discriminator"]["opt_state"]
        )
        disc_train_state = disc_train_state.replace(opt_state=disc_opt_state, step=d["discriminator"].get("step", 0))

        return cls(train_state, disc_train_state)


class GAILJax(JaxRLAlgorithmBase):

    _agent_conf = GAILAgentConf
    _agent_state = GAILAgentState
    _discriminator_state = TrainState
    _policy_state = TrainState
    _post_step_style = False
    _cover_discriminator_rollout = False
    _independent_actor_updates = False

    @staticmethod
    def _apply_policy_gradients(state, gradients, actor_active):
        return state.apply_gradients(grads=gradients)

    @staticmethod
    def _initialize_discriminator_state(state, discriminator, config):
        return state

    @staticmethod
    def _prepare_discriminator_state(state, observations, discriminator):
        return state

    @staticmethod
    def _sample_policy_observations(observations, batch_size, rng, state, discriminator):
        indices = jax.random.randint(rng, (batch_size,), 0, len(observations))
        return observations[indices]

    @staticmethod
    def _amp_weight(observations, config):
        return 1.0-config.proportion_env_reward

    @classmethod
    def _mix_rewards(cls, task_reward, amp_reward, config, observations):
        """Mix complete rollout rewards; keep task component weights intact."""
        if config.get("reward_normalization", "none") == "mean_abs":
            # Normalize both channels before command-dependent mixing. Preserve
            # positive per-step rewards and relative task reward/penalty weights.
            task_reward = task_reward/jnp.maximum(jnp.mean(jnp.abs(task_reward)), 1e-8)
            amp_reward = amp_reward/jnp.maximum(jnp.mean(jnp.abs(amp_reward)), 1e-8)
        amp_weight = cls._amp_weight(observations, config)
        scale = config.get("reward_scale", 1.0)
        return (scale*(1-amp_weight)*task_reward,
                scale*amp_weight*config.get("amp_reward_coef", 1.0)*amp_reward)

    @classmethod
    def init_agent_conf(cls, env, config):

        with (open_dict(config.experiment)):
            config.experiment.num_updates = (
                    config.experiment.total_timesteps // config.experiment.num_steps // config.experiment.num_envs)
            config.experiment.minibatch_size = (
                    config.experiment.num_envs * config.experiment.num_steps // config.experiment.num_minibatches)
            if config.experiment.num_updates < 1:
                raise ValueError("total_timesteps must cover at least one rollout")
            config.experiment.validation_interval = max(1, config.experiment.num_updates // max(1, config.experiment.validation.num))
            config.experiment.validation.num = int(
                config.experiment.num_updates // config.experiment.validation_interval)

        # INIT NETWORK
        hidden_layers = config.experiment.hidden_layers \
            if isinstance(config.experiment.hidden_layers, (list, ListConfig)) \
            else ast.literal_eval(config.experiment.hidden_layers)
        if hasattr(config.experiment, "actor_obs_group") and config.experiment.actor_obs_group is not None:
            actor_obs_ind = env.obs_container.get_obs_ind_by_group(config.experiment.actor_obs_group)
        else:
            actor_obs_ind = jnp.arange(env.mdp_info.observation_space.shape[0])
        if hasattr(config.experiment, "critic_obs_group") and config.experiment.critic_obs_group is not None:
            critic_obs_ind = env.obs_container.get_obs_ind_by_group(config.experiment.critic_obs_group)
        else:
            critic_obs_ind = jnp.arange(env.mdp_info.observation_space.shape[0])
        if hasattr(config.experiment, "len_obs_history") and config.experiment.len_obs_history > 1:
            obs_len = env.info.observation_space.shape[0]
            actor_obs_ind = jnp.concatenate([actor_obs_ind + i*obs_len
                                             for i in range(config.experiment.len_obs_history)])
            critic_obs_ind = jnp.concatenate([critic_obs_ind + i*obs_len
                                              for i in range(config.experiment.len_obs_history)])
        network = ActorCritic(
            env.info.action_space.shape[0],
            activation=config.experiment.activation,
            init_std=config.experiment.init_std,
            min_action_std=config.experiment.get("min_action_std", 0.05),
            max_action_std=config.experiment.get("max_action_std", 0.6),
            learnable_std=config.experiment.learnable_std,
            hidden_layer_dims=hidden_layers,
            critic_hidden_layer_dims=config.experiment.get("critic_hidden_layers"),
            layer_norm=config.experiment.get("layer_norm", False),
            residual_connections=config.experiment.get("residual_connections", False),
            actor_obs_ind=actor_obs_ind,
            critic_obs_ind=critic_obs_ind
        )
        discriminator = FullyConnectedNet(activation=config.experiment.get(
                                              "discriminator_activation", config.experiment.activation),
                                          hidden_layer_dims=config.experiment.get("discriminator_hidden_layers", hidden_layers),
                                          residual_connections=config.experiment.get("residual_connections", False),
                                          output_dim=1, output_activation=None,
                                          use_running_mean_stand=True,
                                          squeeze_output=True,
                                          input_obs_ind=(jnp.asarray(env.obs_container.get_obs_ind_by_group(
                                              config.experiment.discriminator_obs_group))
                                              if config.experiment.get("discriminator_obs_group") else None))

        # set up optimizers
        tx, disc_tx = cls._get_optimizer(config)

        return cls._agent_conf(config, network, discriminator, tx, disc_tx)

    @classmethod
    def _get_optimizer(cls, config):

        if config.experiment.anneal_lr:
            tx = optax.chain(
                optax.clip_by_global_norm(config.experiment.max_grad_norm),
                optax.adamw(weight_decay=config.experiment.weight_decay, eps=1e-5,
                            learning_rate=lambda count: cls._linear_lr_schedule(count, config.experiment.num_minibatches,
                                                                                config.experiment.update_epochs, config.experiment.lr,
                                                                                config.experiment.num_updates))
            )
        else:
            tx = optax.chain(
                optax.clip_by_global_norm(config.experiment.max_grad_norm),
                optax.adamw(config.experiment.lr, weight_decay=config.experiment.weight_decay, eps=1e-5),
            )

        disc_tx = optax.chain(
            optax.clip_by_global_norm(config.experiment.max_grad_norm),
            optax.adamw(config.experiment.disc_lr, weight_decay=config.experiment.weight_decay, eps=1e-5),
        )
        # A rare non-finite batch must not poison either optimizer state.
        tx = optax.apply_if_finite(tx, max_consecutive_errors=10000000)
        disc_tx = optax.apply_if_finite(disc_tx, max_consecutive_errors=10000000)

        return tx, disc_tx

    @classmethod
    def _train_fn(cls, rng, env,
                  agent_conf: GAILAgentConf,
                  agent_state: GAILAgentState = None,
                  mh: MetricsHandler = None, progress_callback=None, rollout_state=None):

        # extract static agent info
        config, network, discriminator, tx, disc_tx, expert_dataset =\
            (agent_conf.config.experiment, agent_conf.network,
             agent_conf.discriminator, agent_conf.tx, agent_conf.disc_tx, agent_conf.expert_dataset)

        # extract current agent state
        if agent_state is not None:
            train_state, disc_train_state = agent_state.train_state, agent_state.disc_train_state
        else:
            train_state, disc_train_state = None, None

        if train_state is None:

            rng, _rng1, _rng2 = jax.random.split(rng, 3)
            init_x = jnp.zeros(env.info.observation_space.shape)
            network_params = network.init(_rng1, init_x)
            discrim_params = discriminator.init(_rng2, init_x)

        # init new train states from old params (or use loaded state when resuming)
        train_state = cls._policy_state.create(
            apply_fn=network.apply,
            params=network_params["params"] if train_state is None else train_state.params,
            run_stats=network_params["run_stats"] if train_state is None else train_state.run_stats,
            tx=tx,
        ) if train_state is None else train_state.replace(apply_fn=network.apply, tx=tx)

        disc_train_state = cls._discriminator_state.create(
            apply_fn=discriminator.apply,
            params=discrim_params["params"] if disc_train_state is None else disc_train_state.params,
            run_stats=discrim_params["run_stats"] if disc_train_state is None else disc_train_state.run_stats,
            tx=disc_tx,
        ) if disc_train_state is None else disc_train_state.replace(apply_fn=discriminator.apply, tx=disc_tx)
        disc_train_state = cls._initialize_discriminator_state(disc_train_state, discriminator, config)

        env = cls._wrap_env(env, config)

        # INIT ENV
        if rollout_state is None:
            rng, _rng = jax.random.split(rng)
            reset_rng = jax.random.split(_rng, config.num_envs)
            obsv, env_state = env.reset(reset_rng)
        else:
            env_state, obsv, rng = rollout_state.env_state, rollout_state.observation, rollout_state.rng

        train_state_buffer = TrainStateBuffer.create(train_state, config.validation.num)

        # TRAIN LOOP
        def _update_step(runner_state, unused):
            # COLLECT TRAJECTORIES
            def _env_step(runner_state, unused):
                train_state, disc_train_state, env_state, last_obs, train_state_buffer, rng = runner_state

                # SELECT ACTION
                rng, _rng = jax.random.split(rng)
                pi, value = network.apply({'params': train_state.params,
                                           'run_stats': train_state.run_stats}, last_obs)
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)

                # STEP ENV
                obsv, reward, absorbing, done, info, env_state = env.step(env_state, action)
                # Autoreset returns the next episode's observation. Timeouts
                # bootstrap from the final state of the episode that just ended.
                terminal_value = jax.lax.cond(
                    jnp.any(done & ~absorbing),
                    lambda: value_at(train_state, env_state.final_observation),
                    lambda: jnp.zeros_like(value),
                )

                # GET METRICS
                log_env_state = env_state.find(LogEnvState)
                logged_metrics = log_env_state.metrics

                transition = Transition(
                    done, absorbing, action, value, terminal_value, reward, log_prob, last_obs, info,
                    env_state.additional_carry.traj_state,
                    logged_metrics,
                    style_obs=(jnp.where(done[..., None], env_state.final_observation, obsv)[..., discriminator.input_obs_ind]
                               if cls._post_step_style else None),
                )
                runner_state = (train_state, disc_train_state, env_state, obsv, train_state_buffer, rng)
                return runner_state, (transition, pi.loc, pi.scale_diag)

            def value_at(state, obs):
                variables = {'params': state.params, 'run_stats': state.run_stats}
                if cls._independent_actor_updates:
                    return network.apply(variables, obs, value_only=True)
                return network.apply(variables, obs)[1]

            runner_state, (traj_batch, rollout_mean, rollout_std) = jax.lax.scan(
                _env_step, runner_state, None, config.num_steps
            )

            # CALCULATE ADVANTAGE
            train_state, disc_train_state, env_state, last_obs, train_state_buffer, rng = runner_state
            last_val = value_at(train_state, last_obs)

            def inference_batches(x):
                if cls._independent_actor_updates:
                    return x.reshape((config.num_minibatches, config.minibatch_size) + x.shape[2:])
                return x

            # Evaluate before discriminator updates, then normalize once for
            # the whole PPO rollout, before GAE or minibatch shuffling.
            style_observations = traj_batch.style_obs if cls._post_step_style else traj_batch.obs
            amp_rewards = jax.lax.map(
                lambda obs: cls._predict_rewards(obs, discriminator, disc_train_state),
                inference_batches(style_observations)).reshape(traj_batch.reward.shape)
            task_weighted, amp_weighted = cls._mix_rewards(traj_batch.reward, amp_rewards, config, traj_batch.obs)

            def _calculate_gae(traj_batch, last_val):
                def _get_advantages(gae_and_next_value, transition):
                    gae, next_value = gae_and_next_value
                    done, absorbing, value, reward = (
                        transition.done,
                        transition.absorbing,
                        transition.value,
                        transition.reward,
                    )

                    bootstrap_value = jnp.where(done, transition.terminal_value, next_value)
                    delta = reward + config.gamma * bootstrap_value * (1 - absorbing) - value
                    gae = (
                        delta
                        + config.gamma * config.gae_lambda * (1 - done) * gae
                    )
                    return (gae, value), gae

                _, advantages = jax.lax.scan(
                    _get_advantages,
                    (jnp.zeros_like(last_val), last_val),
                    traj_batch,
                    reverse=True,
                    unroll=16,
                )
                return advantages, advantages + traj_batch.value

            advantages, targets = _calculate_gae(
                traj_batch._replace(reward=task_weighted+amp_weighted), last_val)
            if cls._independent_actor_updates:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            target_kl = float(config.get("target_kl") or 0.0)

            def evaluate_rollout(state):
                def evaluate_batch(inputs):
                    obs, action, mean, std = inputs
                    pi, value = network.apply({'params': state.params, 'run_stats': state.run_stats}, obs)
                    old_pi = distrax.MultivariateNormalDiag(mean, std)
                    return old_pi.kl_divergence(pi), pi.log_prob(action), value

                inputs = (traj_batch.obs, traj_batch.action, rollout_mean, rollout_std)
                kl, log_prob, value = jax.lax.map(evaluate_batch, jax.tree.map(inference_batches, inputs))
                shape = traj_batch.reward.shape
                return jnp.mean(kl) if target_kl > 0 else jnp.nan, log_prob.reshape(shape), value.reshape(shape)

            batch_size = config.minibatch_size * config.num_minibatches
            assert batch_size == config.num_steps * config.num_envs
            batch = jax.tree.map(lambda x: x.reshape((batch_size,) + x.shape[2:]),
                                 (traj_batch, advantages, targets))
            if cls._independent_actor_updates:
                initial_actor_updates = train_state.actor_updates

            def _update_epoch(update_state, unused):
                state, actor_active, rng = update_state
                rng, epoch_key = jax.random.split(rng)

                def _update_minibatch(current, indices):
                    samples, advantage, returns = jax.tree.map(lambda x: x[indices], batch)
                    if not cls._independent_actor_updates:
                        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

                    def value_loss(value):
                        losses = jnp.square(value - returns)
                        clip = config.get("vf_clip_eps", config.clip_eps)
                        if clip is not None and clip > 0:
                            clipped = samples.value + (value - samples.value).clip(-clip, clip)
                            losses = jnp.maximum(losses, jnp.square(clipped - returns))
                        return 0.5 * config.vf_coef * losses.mean()

                    def joint_loss(params):
                        variables = {'params': params, 'run_stats': current.run_stats}
                        pi, value = network.apply(variables, samples.obs)
                        ratio = jnp.exp(pi.log_prob(samples.action) - samples.log_prob)
                        clipped = jnp.clip(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps)
                        policy = -jnp.minimum(ratio * advantage, clipped * advantage).mean()
                        return policy - config.ent_coef * pi.entropy().mean() + value_loss(value)

                    def critic_loss(params):
                        variables = {'params': params, 'run_stats': current.run_stats}
                        return value_loss(network.apply(variables, samples.obs, value_only=True))

                    if cls._independent_actor_updates:
                        grads = jax.lax.cond(actor_active, jax.grad(joint_loss), jax.grad(critic_loss),
                                             current.params)
                    else:
                        grads = jax.grad(joint_loss)(current.params)
                    candidate = cls._apply_policy_gradients(current, grads, actor_active)
                    params = dict(candidate.params)
                    params["log_std"] = jnp.clip(params["log_std"], jnp.log(network.min_action_std),
                                                jnp.log(network.max_action_std))
                    return candidate.replace(params=params), None

                def run_epoch():
                    permutation = jax.random.permutation(epoch_key, batch_size)
                    indices = permutation.reshape(config.num_minibatches, config.minibatch_size)
                    candidate, _ = jax.lax.scan(_update_minibatch, state, indices)
                    if target_kl <= 0:
                        return candidate, actor_active

                    def within_kl_limit():
                        kl = evaluate_rollout(candidate)[0]
                        return jnp.isfinite(kl) & (kl <= target_kl)

                    if cls._independent_actor_updates:
                        # Keep this epoch. KL only stops later actor updates in this rollout.
                        return candidate, jax.lax.cond(actor_active, within_kl_limit, lambda: jnp.asarray(False))

                    accepted = within_kl_limit()
                    return jax.lax.cond(accepted, lambda: candidate, lambda: state), accepted

                if cls._independent_actor_updates:
                    state, actor_active = run_epoch()
                else:
                    state, actor_active = jax.lax.cond(actor_active, run_epoch, lambda: (state, actor_active))
                return (state, actor_active, rng), None

            (train_state, _, rng), _ = jax.lax.scan(
                _update_epoch, (train_state, jnp.asarray(True), rng), None, config.update_epochs
            )

            policy_kl, log_prob, value = evaluate_rollout(train_state)
            actor_fraction = actor_lr = jnp.nan
            if cls._independent_actor_updates:
                per_rollout = config.update_epochs * config.num_minibatches
                actor_steps = train_state.actor_updates - initial_actor_updates
                actor_fraction = actor_steps / per_rollout
                actor_lr = config.lr
            log_ratio = log_prob - traj_batch.log_prob
            approx_kl = jnp.mean(jnp.expm1(log_ratio) - log_ratio)
            clip_fraction = jnp.mean(jnp.abs(jnp.expm1(log_ratio)) > config.clip_eps)
            value_loss = 0.5*jnp.mean(jnp.square(value - targets))
            action_std = jnp.exp(train_state.params["log_std"])

            # Only the next rollout uses the new statistics. Old/new action
            # probabilities above must use identical observation normalization.
            _, updates = network.apply(
                {'params': train_state.params, 'run_stats': train_state.run_stats},
                traj_batch.obs.reshape((-1, traj_batch.obs.shape[-1])), mutable=["run_stats"])
            train_state = train_state.replace(run_stats=updates['run_stats'])

            def _update_discriminator(runner_state, unused):
                disc_train_state, traj_batch, rng = runner_state
                def _get_one_batch(data, batch_size, rng):
                    idx = jax.random.randint(rng, shape=(batch_size,), minval=0, maxval=data.shape[0])
                    return data[idx]

                def _discrim_loss(params, disc_train_state, inputs, targets):
                    logits, updates = discriminator.apply({'params': params,
                                                           'run_stats': disc_train_state.run_stats},
                                                          inputs, features=cls._post_step_style,
                                                          mutable=["run_stats"])

                    # update running statistics
                    disc_train_state = disc_train_state.replace(run_stats=updates["run_stats"])

                    # calculate loss
                    total_loss, discrim_out = cls._discriminator_loss(config, logits, targets)
                    if config.get("disc_grad_penalty_coef", 0.0) > 0:
                        expert_inputs = inputs[config.disc_minibatch_size:]
                        total_loss += config.disc_grad_penalty_coef * cls._discriminator_gradient_penalty(
                            discriminator, params, disc_train_state.run_stats, expert_inputs)

                    # calculate some stats
                    plcy_idxs = jnp.arange(0, config.disc_minibatch_size)
                    exp_idxs = jnp.arange(config.disc_minibatch_size, 2 * config.disc_minibatch_size)
                    discrim_probs_policy = discrim_out[plcy_idxs]
                    discrim_probs_exp = discrim_out[exp_idxs]

                    if config.debug:

                        def callback(discrim_probs_policy, discrim_probs_exp):
                            print(f"Policy Discriminator Output: {jnp.mean(discrim_probs_policy)}")
                            print(f"Expert Discriminator Output: {jnp.mean(discrim_probs_exp)}")

                        jax.debug.callback(callback, discrim_probs_policy, discrim_probs_exp)

                    return total_loss, (disc_train_state, discrim_probs_policy, discrim_probs_exp)

                # Get one batch of policy and expert demonstrations
                rng, _rng1, _rng2 = jax.random.split(rng, 3)
                batch_size = config.disc_minibatch_size

                obs = style_observations.reshape((-1, style_observations.shape[-1]))
                plcy_input = cls._sample_policy_observations(
                    obs, batch_size, _rng1, disc_train_state, discriminator)
                demo_input = _get_one_batch(expert_dataset.observations, batch_size, _rng2)

                plcy_target, demo_target = cls._get_discriminator_targets(
                    plcy_input.shape[0], demo_input.shape[0])

                # concatenate inputs and targets
                inputs = jnp.concatenate([plcy_input, demo_input], axis=0)
                targets = jnp.concatenate([plcy_target, demo_target], axis=0)

                # update discriminator
                grad_fn = jax.value_and_grad(_discrim_loss, has_aux=True)
                (total_loss, (disc_train_state, discrim_probs_policy, discrim_probs_exp)), grads =\
                    grad_fn(disc_train_state.params, disc_train_state, inputs, targets)

                # apply discriminator gradients
                disc_train_state = disc_train_state.apply_gradients(grads=grads)

                runner_state = (disc_train_state, traj_batch, rng)
                return runner_state, (discrim_probs_policy, discrim_probs_exp)

            # Early stopping changes optimizer step counts, not rollout counts.
            counter = unused + 1

            flat_style = style_observations.reshape((-1, style_observations.shape[-1]))
            disc_train_state = cls._prepare_discriminator_state(disc_train_state, flat_style, discriminator)
            disc_steps = int(config.n_disc_epochs)
            if cls._cover_discriminator_rollout:
                disc_steps *= (batch_size + int(config.disc_minibatch_size) - 1) // int(config.disc_minibatch_size)
            (disc_train_state, traj_batch, rng), (discrim_probs_policy, discrim_probs_exp) = jax.lax.scan(
                _update_discriminator, (disc_train_state, traj_batch, rng), xs=None, length=disc_steps
            )

            logged_metrics = traj_batch.metrics
            episode_count = jnp.sum(logged_metrics.done)
            horizon = float(getattr(env.info, "horizon", 0))
            survived = logged_metrics.returned_episode_lengths >= horizon

            def episode_mean(values):
                total = jnp.sum(jnp.where(logged_metrics.done, values, 0.0))
                return jnp.where(episode_count > 0, total / jnp.maximum(episode_count, 1), jnp.nan)

            route_completion_rate = mean_route_fraction = fall_rate = stall_rate = jnp.nan
            mean_route_distance_m = mean_route_progress_m = jnp.nan
            start_attempts, first_step_rate = 0, jnp.nan
            if isinstance(traj_batch.info, dict) and "route_complete" in traj_batch.info:
                complete = traj_batch.info["route_complete"]
                survived = (survived & ~traj_batch.absorbing) | complete
                route_completion_rate = episode_mean(complete)
                mean_route_fraction = episode_mean(traj_batch.info["route_fraction"])
                mean_route_distance_m = episode_mean(traj_batch.info["route_distance_m"])
                mean_route_progress_m = episode_mean(traj_batch.info["route_progress_m"])
                fall_rate = episode_mean(traj_batch.info["fell"])
                stall_rate = episode_mean(traj_batch.info["stalled"])
            if isinstance(traj_batch.info, dict) and "start_attempts" in traj_batch.info:
                start_attempts = jnp.sum(jnp.where(logged_metrics.done, traj_batch.info["start_attempts"], 0))
                first_steps = jnp.sum(jnp.where(logged_metrics.done, traj_batch.info["first_steps"], 0))
                first_step_rate = jnp.where(start_attempts > 0, first_steps / jnp.maximum(start_attempts, 1), jnp.nan)
            mean_speed_error = jnp.nan
            if isinstance(traj_batch.info, dict) and "speed_error" in traj_batch.info:
                speed_error = traj_batch.info["speed_error"]
                if "speed_error_active" in traj_batch.info:
                    active = traj_batch.info["speed_error_active"]
                    mean_speed_error = jnp.where(
                        jnp.sum(active) > 0,
                        jnp.sum(speed_error)/jnp.maximum(jnp.sum(active), 1),
                        jnp.nan)
                else:
                    mean_speed_error = jnp.mean(speed_error)
            walking_metrics = {}
            if isinstance(traj_batch.info, dict):
                for key in ("heading", "step_length", "step_symmetry"):
                    if f"{key}_active" not in traj_batch.info:
                        continue
                    count = jnp.sum(traj_batch.info[f"{key}_active"])
                    total = jnp.sum(traj_batch.info[f"{key}_error"])
                    walking_metrics[f"mean_{key}_error"] = jnp.where(count > 0, total / jnp.maximum(count, 1), jnp.nan)
                    if key != "heading":
                        walking_metrics[f"{key}_count"] = count
            metric = GailSummaryMetrics(
                discriminator_output_policy=jnp.mean(discrim_probs_policy),
                discriminator_output_expert=jnp.mean(discrim_probs_exp),
                mean_episode_return=episode_mean(logged_metrics.returned_episode_returns),
                mean_episode_length=episode_mean(logged_metrics.returned_episode_lengths),
                max_timestep=jnp.max(logged_metrics.timestep * config.num_envs),
                mean_step_reward=jnp.mean(traj_batch.reward),
                mean_amp_reward=jnp.mean(amp_rewards),
                mean_task_reward_weighted=jnp.mean(task_weighted),
                mean_abs_task_reward_weighted=jnp.mean(jnp.abs(task_weighted)),
                mean_amp_reward_weighted=jnp.mean(amp_weighted),
                std_task_reward_weighted=jnp.std(task_weighted),
                std_amp_reward_weighted=jnp.std(amp_weighted),
                policy_kl=policy_kl,
                approx_kl=approx_kl,
                actor_update_fraction=actor_fraction,
                actor_lr=actor_lr,
                clip_fraction=clip_fraction,
                value_loss=value_loss,
                action_std_mean=jnp.mean(action_std),
                action_std_max=jnp.max(action_std),
                completed_episodes=jnp.sum(logged_metrics.done),
                mean_speed_error=mean_speed_error,
                survival_rate=episode_mean(survived),
                route_completion_rate=route_completion_rate,
                mean_route_fraction=mean_route_fraction,
                mean_route_distance_m=mean_route_distance_m,
                mean_route_progress_m=mean_route_progress_m,
                start_attempts=start_attempts,
                first_step_rate=first_step_rate,
                fall_rate=fall_rate,
                stall_rate=stall_rate,
                **walking_metrics,
            )

            def _evaluation_step():

                def _eval_env(runner_state, unused):
                    train_state, disc_train_state, env_state, last_obs, train_state_buffer, rng = runner_state

                    # SELECT ACTION
                    rng, _rng = jax.random.split(rng)
                    pi, _ = train_state.apply_fn({'params': train_state.params,
                                                   'run_stats': train_state.run_stats}, last_obs)
                    action = pi.sample(seed=_rng)

                    # STEP ENV
                    obsv, reward, absorbing, done, info, env_state = env.step(env_state, action)

                    # GET METRICS
                    log_env_state = env_state.find(LogEnvState)
                    logged_metrics = log_env_state.metrics

                    transition = MetricHandlerTransition(env_state, logged_metrics)

                    runner_state = (train_state, disc_train_state, env_state, obsv, train_state_buffer, rng)
                    return runner_state, transition

                rng = runner_state[-1]
                reset_rng = jax.random.split(rng, config.validation.num_envs)
                obsv, env_state = env.reset(reset_rng)
                runner_state_eval = (train_state, disc_train_state, env_state, obsv, train_state_buffer, rng)

                # do evaluation runs
                _, traj_batch_eval = jax.lax.scan(
                    _eval_env, runner_state_eval, None, config.validation.num_steps
                )

                env_states = traj_batch_eval.env_state

                validation_metrics = mh(env_states)

                return validation_metrics

            if mh is None:
                validation_metrics = ValidationSummary()
            else:
                validation_metrics = jax.lax.cond(counter % config.validation_interval == 0, _evaluation_step,
                                                  mh.get_zero_container)

            if config.debug:
                def callback(metrics):
                    return_values = metrics.returned_episode_returns[metrics.done]
                    timesteps = metrics.timestep[metrics.done] * config.num_envs

                    for t in range(len(timesteps)):
                        print(f"global step={timesteps[t]}, episodic return={return_values[t]}")

                jax.debug.callback(callback, env_state.metrics)

            # add train state to buffer if needed
            train_state_buffer = jax.lax.cond(counter % config.validation_interval == 0,
                                              lambda x, y: TrainStateBuffer.add(x, y),
                                              lambda x, y: x, train_state_buffer, train_state)

            runner_state = (train_state, disc_train_state, env_state, last_obs, train_state_buffer, rng)
            if progress_callback is not None:
                jax.debug.callback(progress_callback, unused + 1, metric, ordered=True)
            return runner_state, (metric, validation_metrics)

        if rollout_state is None:
            rng, _rng = jax.random.split(rng)
        else:
            _rng = rng
        runner_state = (train_state, disc_train_state, env_state, obsv, train_state_buffer, _rng)
        runner_state, metrics = jax.lax.scan(
            _update_step, runner_state, jnp.arange(config.num_updates)
        )

        agent_state = cls._agent_state(train_state=runner_state[0], disc_train_state=runner_state[1])

        return {"agent_state": agent_state,
                "rollout_state": RolloutContinuation(runner_state[2], runner_state[3], runner_state[-1]),
                "training_metrics": metrics[0],
                "validation_metrics": metrics[1]}

    @classmethod
    def _predict_rewards(cls, obs, discriminator, disc_train_state):
        logits = discriminator.apply({'params': disc_train_state.params,
                                      'run_stats': disc_train_state.run_stats}, obs)

        plcy_prob = nn.sigmoid(logits)
        reward = jnp.squeeze(-jnp.log(1 - plcy_prob + 1e-6))

        return reward

    @classmethod
    def _discriminator_loss(cls, config, logits, targets):

        # binary cross entropy loss
        log_p = jax.nn.log_sigmoid(logits)
        log_not_p = jax.nn.log_sigmoid(-logits)
        bce_loss = jnp.mean(-targets * log_p - (1. - targets) * log_not_p)

        # bernoulli entropy
        discrim_prob = nn.sigmoid(logits)
        bernoulli_ent = (config.disc_ent_coef *
                         jnp.mean((1. - discrim_prob) * logits - nn.log_sigmoid(logits)))

        total_loss = bce_loss - bernoulli_ent

        return total_loss, discrim_prob

    @classmethod
    def _discriminator_gradient_penalty(cls, discriminator, params, run_stats, expert_inputs):
        # R1 in normalized feature coordinates. Freeze normalization while
        # differentiating, so samples cannot change each other's statistics.
        run_stats = jax.tree.map(jax.lax.stop_gradient, run_stats)
        variables = {"params": params, "run_stats": run_stats}
        def score(observation):
            return jnp.squeeze(discriminator.apply(variables, observation, features=cls._post_step_style))
        gradients = jax.vmap(jax.grad(score))(expert_inputs)
        if discriminator.input_obs_ind is not None and not cls._post_step_style:
            gradients = gradients[..., discriminator.input_obs_ind]
        if discriminator.use_running_mean_stand:
            gradients *= jnp.sqrt(run_stats["RunningMeanStd_0"]["var"]+1e-8)
        return jnp.mean(jnp.sum(jnp.square(gradients), axis=-1))

    @classmethod
    def _get_discriminator_targets(cls, plcy_batch_size, expert_batch_size):
        plcy_target = jnp.zeros(shape=(plcy_batch_size,))
        expert_target = jnp.ones(shape=(expert_batch_size,))
        return plcy_target, expert_target

    @classmethod
    def play_policy(cls, env,
                    agent_conf: GAILAgentConf,
                    agent_state: GAILAgentState,
                    n_envs: int, n_steps=None, render=True,
                    record=False, rng=None, deterministic=False,
                    use_mujoco=False, wrap_env=True,
                    train_state_seed=None):

        if use_mujoco and wrap_env:
            if hasattr(agent_conf.experiment, "len_obs_history"):
                assert agent_conf.experiment.len_obs_history == 1, "len_obs_history must be 1 for mujoco envs."
        if use_mujoco:
            assert n_envs == 1, "Only one mujoco env can be run at a time."

        def sample_actions(ts, obs, _rng):
            pi, _ = agent_conf.network.apply({'params': ts.params, 'run_stats': ts.run_stats}, obs)
            a = pi.mode() if deterministic else pi.sample(seed=_rng)
            return a, ts

        config = agent_conf.config.experiment
        train_state = agent_state.train_state

        if config.n_seeds > 1:
            assert train_state_seed is not None, ("Loaded train state has multiple seeds. Please specify "
                                                  "train_state_seed for replay.")

            # take the seed queried for evaluation
            train_state = jax.tree.map(lambda x: x[train_state_seed], train_state)

        if not render and n_steps is None and not record:
            warnings.warn("No rendering, no record, no n_steps specified. This will run forever with no effect.")

        # create env
        if wrap_env and not use_mujoco:
            env = cls._wrap_env(env, config)

        if rng is None:
            rng = jax.random.key(0)

        keys = jax.random.split(rng, n_envs + 1)
        rng, env_keys = keys[0], keys[1:]

        plcy_call = jax.jit(sample_actions)

        # reset env
        if use_mujoco:
            obs = env.reset()
            env_state = None
        else:
            obs, env_state = env.reset(env_keys)

        if n_steps is None:
            n_steps = np.iinfo(np.int32).max

        for i in range(n_steps):

            # SAMPLE ACTION
            rng, _rng = jax.random.split(rng)
            action, train_state = plcy_call(train_state, obs, _rng)
            action = jnp.atleast_2d(action)

            # STEP ENV
            if use_mujoco:
                obs, reward, absorbing, done, info = env.step(action)
            else:
                obs, reward, absorbing, done, info, env_state = env.step(env_state, action)

            # RENDER
            if use_mujoco:
                env.render(record=True)
            else:
                env.mjx_render(env_state, record=record)

            # RESET MUJOCO ENV (MJX resets by itself)
            if use_mujoco:
                if done:
                    obs = env.reset()

        env.stop()

    @classmethod
    def play_policy_mujoco(cls, env,
                           agent_conf: GAILAgentConf,
                           agent_state: GAILAgentState,
                           n_steps=None, render=True,
                           record=False, rng=None, deterministic=False,
                           train_state_seed=None):

        cls.play_policy(env, agent_conf, agent_state, 1, n_steps, render, record, rng, deterministic,
                        True, False, train_state_seed)

    @staticmethod
    def _wrap_env(env, config):

        if "len_obs_history" in config and config.len_obs_history > 1:
            env = NStepWrapper(env, config.len_obs_history)
        env = LogWrapper(env)
        env = VecEnv(env)
        if config.normalize_env:
            env = NormalizeVecReward(env, config.gamma)
        return env
