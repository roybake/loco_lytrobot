"""SuperMimic physical world fitting and differentiable imagined policy updates."""
from collections import deque
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from flax import struct
import numpy as np
from omegaconf import OmegaConf
import torch
from torch import nn
from torch.nn import functional as F

from loco_mujoco.environments.base import LocoCarry
from .env import MjxLYTRobot
from .supermimic_model import (PhysicalState, ReferenceSensorActor, WalkingObjective,
                               WorldModel, mlp)
from .supermimic_task import command_state
from .contacts import foot_force_ratio
from .checkpoints import (FORMAT, create_run_directory, read_pt, resolve_checkpoint,
                          checkpoint_run_directory, write_onnx, torch_actor_arrays)
from .motion import save_audit
from .tracking import TrainingTracker


@dataclass
class SuperMimicConfig:
    seed: int = 1
    learning_rate: float = 2e-4
    num_steps: int = 1
    gamma: float = 0.99
    gae_lambda: float = 0.95
    max_grad_norm: float = 1.0
    actor_hidden_dims: tuple = (2048, 1024, 512, 256)
    critic_hidden_dims: tuple = (256, 128)
    init_std: float = 0.1
    latent_dim: int = 32
    episode_metric_window: int = 4096
    replay_steps: int = 1000
    world_model_hidden_dims: tuple = (2048, 2048, 2048)
    world_model_learning_rate: float = 2e-4
    world_model_window: int = 8
    world_model_batches: int = 10
    world_model_batch_size: int = 2048
    warmup_steps: int = 40
    world_model_only_updates: int = 0
    updates_per_step: float = 0.4
    imagination_horizon: int = 32
    imagination_batch_size: int = 4096
    critic_epochs: int = 5
    num_minibatches: int = 4
    lr_decay_iterations: int = 250000

    def __post_init__(self):
        for name in ("num_steps", "latent_dim", "replay_steps", "world_model_window",
                     "world_model_batches", "world_model_batch_size", "imagination_horizon",
                     "imagination_batch_size", "critic_epochs", "num_minibatches", "lr_decay_iterations"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.replay_steps < self.world_model_window or self.warmup_steps < self.world_model_window:
            raise ValueError("Replay and warmup must cover a world-model window")
        if not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("Invalid discount or lambda")
        if self.world_model_only_updates < 0 or not self.updates_per_step > 0:
            raise ValueError("Invalid world-model warmup or update frequency")
        if min(self.learning_rate, self.world_model_learning_rate, self.max_grad_norm) <= 0:
            raise ValueError("Learning rates and gradient limit must be positive")


def algorithm_config(config):
    e = config.experiment
    return SuperMimicConfig(seed=int(config.seed), learning_rate=float(e.lr),
        num_steps=int(e.num_steps), gamma=float(e.gamma), gae_lambda=float(e.gae_lambda),
        max_grad_norm=float(e.max_grad_norm), actor_hidden_dims=tuple(e.hidden_layers),
        init_std=float(e.init_std), num_minibatches=int(e.num_minibatches),
        **OmegaConf.to_container(config.supermimic, resolve=True))


def physical_state(data):
    return jnp.concatenate((data.qpos, data.qvel))


def simulation_context(carry):
    random = carry.domain_randomizer_state
    return jnp.concatenate([jnp.asarray(getattr(random, name), dtype=jnp.float32).ravel()
        for name in ("mass", "friction", "damping", "strength", "payload", "gravity",
                     "ground_friction", "tendon_scale", "action_delay")])


@struct.dataclass
class SuperMimicCarry(LocoCarry):
    final_model_state: object
    final_sensor_frame: object
    final_command: object
    final_foot_force_ratio: object
    clean_action: object


class SuperMimicEnv(MjxLYTRobot):
    def _init_additional_carry(self, key, model, data, backend):
        carry = super()._init_additional_carry(key, model, data, backend)
        return SuperMimicCarry(**vars(carry), final_model_state=jnp.zeros(self.model.nq+self.model.nv),
            final_sensor_frame=jnp.zeros(self.obs_container["sensors"].frame_dim),
            final_command=jnp.zeros(11), final_foot_force_ratio=jnp.zeros(2),
            clean_action=jnp.zeros(self.model.nu))

    def _mjx_reward(self, obs, action, next_obs, absorbing, info, model, data, carry):
        reward, carry = super()._mjx_reward(obs, carry.clean_action, next_obs, absorbing, info, model, data, carry)
        force_ratio = foot_force_ratio(self, data, carry, jnp)
        return reward, carry.replace(final_foot_force_ratio=force_ratio)

    def _mjx_reset_in_step(self, state):
        final = physical_state(state.data)
        sensor = state.additional_carry.observation_states.sensors.history[-1]
        command = command_state(state.additional_carry.observation_states.sensors, jnp)
        force_ratio = state.additional_carry.final_foot_force_ratio
        reset = super()._mjx_reset_in_step(state)
        return reset.replace(additional_carry=reset.additional_carry.replace(
            final_model_state=final, final_sensor_frame=sensor, final_command=command,
            final_foot_force_ratio=force_ratio))


class ReplayBuffer:
    def __init__(self, capacity, device):
        self.capacity, self.device = capacity, device
        self.data = {}
        self.size = self.cursor = 0

    @torch.no_grad()
    def add(self, transition):
        if not self.data:
            self.data = {name: torch.empty((self.capacity, *value.shape), dtype=value.dtype,
                                          device=self.device) for name, value in transition.items()}
        for name, value in transition.items():
            self.data[name][self.cursor].copy_(value)
        self.cursor = (self.cursor+1) % self.capacity
        self.size = min(self.size+1, self.capacity)

    def rows(self, ages):
        return (self.cursor-self.size+ages) % self.capacity

    def indices(self, batch, stop):
        return (torch.randint(stop, (batch,), device=self.device),
                torch.randint(self.data["state"].shape[1], (batch,), device=self.device))

    def sample_windows(self, batch, steps):
        age, env = self.indices(batch, self.size-steps+1)
        rows = self.rows(age[:, None]+torch.arange(steps, device=self.device))
        out = {name: value[rows, env[:, None]] for name, value in self.data.items()}
        out["mask"] = torch.cumprod(torch.cat((torch.ones(batch, 1, device=self.device),
                                               1-out["done"][:, :-1]), -1), -1)
        return out

    def sample_starts(self, batch, history_steps):
        age, env = self.indices(batch, self.size)
        rows = self.rows(age)
        out = {name: value[rows, env] for name, value in self.data.items()}
        back = torch.arange(history_steps-1, -1, -1, device=self.device)[None]
        back = torch.minimum(back, out["episode_step"][:, None])
        back = torch.minimum(back, age[:, None])
        out["history"] = self.data["frame"][self.rows(age[:, None]-back), env[:, None]]
        return out


class SuperMimicTrainer:
    def __init__(self, env, config):
        self.env, self.config, self.cfg = env, config, algorithm_config(config)
        self.device = torch.device("cuda", jax.devices()[0].local_hardware_id)
        torch.manual_seed(self.cfg.seed)
        self.rng = jax.random.PRNGKey(self.cfg.seed)
        env.th.to_jax()
        self.reset_env = jax.jit(jax.vmap(env.mjx_reset))
        def step(state, action, clean):
            state = state.replace(additional_carry=state.additional_carry.replace(clean_action=clean))
            return env.mjx_step(state, action)
        self.step_env = jax.jit(jax.vmap(step))
        self.features = jax.jit(jax.vmap(lambda state: physical_state(state.data)))
        self.commands = jax.jit(jax.vmap(lambda state: command_state(state.additional_carry.observation_states.sensors, jnp)))
        self.contexts = jax.jit(jax.vmap(lambda state: simulation_context(state.additional_carry)))
        self.rng, key = jax.random.split(self.rng)
        self.num_envs = int(config.experiment.num_envs)
        self.env_state = self.reset_env(jax.random.split(key, self.num_envs))
        self.actor_indices = env.obs_container.get_obs_ind_by_group("actor").tolist()
        self.actor_dim = len(self.actor_indices)
        self.sensor = env.obs_container["sensors"]
        self.frame_dim, self.history_steps = self.sensor.frame_dim, self.sensor.history_steps
        self.measurement_dim = self.sensor.measurement_dim
        self.imu_dim = len(self.sensor.sensor_ids)
        self.velocity_dim = env.model.nu if self.sensor.include_tendon_velocity else 0
        self.applied_slice = slice(self.measurement_dim+self.velocity_dim,
                                   self.measurement_dim+self.velocity_dim+env.model.nu)
        self.objective = WalkingObjective(env).to(self.device)
        self.spec = PhysicalState(env.model, env.dt).to(self.device)
        self.state_dim = self.spec.state_dim
        self.context_dim = self.contexts(self.env_state).shape[-1]
        self.actor = ReferenceSensorActor(self.actor_dim, env.model.nu, self.cfg.actor_hidden_dims,
            self.objective.goal_dim, self.cfg.latent_dim).to(self.device)
        critic_dim = self.state_dim+len(env._reward_function.body_ids)*9+env.model.nu+self.objective.goal_dim+7
        self.critic = mlp(critic_dim, self.cfg.critic_hidden_dims, 1).to(self.device)
        self.world_model = WorldModel(self.spec, env.model.nu, self.context_dim,
            self.measurement_dim, self.cfg.world_model_hidden_dims, self.objective.thresholds).to(self.device)
        self.optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.learning_rate, betas=(0.9, 0.95))
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.learning_rate)
        self.world_model_optimizer = torch.optim.Adam(self.world_model.parameters(), lr=self.cfg.world_model_learning_rate)
        self.replay = ReplayBuffer(self.cfg.replay_steps, self.device)
        self.low, self.high = self.tensor(env.model.actuator_ctrlrange.T.copy())
        self.mid, self.half = (self.low+self.high)/2, (self.high-self.low)/2
        self.residual_scale = self.tensor(env._control_func.residual_scale)/self.half
        self.training_iteration = self.global_step = self.policy_updates = self.collection_steps = 0
        self.update_accumulator = 0.0
        self.last_learning_metrics = {}
        self.episode_returns = torch.zeros(self.num_envs, device=self.device)
        self.episode_lengths = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.recent_returns = deque(maxlen=self.cfg.episode_metric_window)
        self.recent_lengths = deque(maxlen=self.cfg.episode_metric_window)

    def tensor(self, value):
        if isinstance(value, jax.Array):
            return torch.from_dlpack(value).to(device=self.device, dtype=torch.float32)
        return torch.as_tensor(value, device=self.device, dtype=torch.float32)

    def critic_input(self, state, applied, command):
        position, rotation, _, _ = self.objective.kinematics(state)
        root_rotation = rotation[..., 0, :, :].transpose(-1, -2)
        local_position = (root_rotation[..., None, :, :] @
                          (position-position[..., :1, :])[..., None])[..., 0]
        local_rotation = root_rotation[..., None, :, :] @ rotation
        goal = torch.cat((self.objective.policy_command(state, command), command[..., 4:8],
                          command[..., 8:10]-state[..., :2], command[..., 10:11]), -1)
        return torch.cat((self.spec.canonical(state), local_position.flatten(-2),
                          local_rotation[..., :, :2].flatten(-3), applied, goal), -1)

    def value(self, state, applied, command):
        return self.critic(self.critic_input(state, applied, command)).squeeze(-1)

    def model_step(self, state, action, context, frame, command, next_command=None):
        applied = frame[..., self.applied_slice]
        base = self.objective.policy_command(state, command)[..., 6:]
        requested = (base+action*self.residual_scale).clamp(-1, 1)
        predicted, measurement, force_ratio = self.world_model.step(state, requested, applied, context)
        control = self.env._control_func
        filtered = applied+control.smoothing*(requested-applied)
        maximum = control.max_length_rate*self.env.dt/self.half
        applied = (applied+(filtered-applied).clamp(-maximum, maximum)).clamp(-1, 1)
        parts = [measurement]
        if self.velocity_dim:
            scale = self.sensor.tendon_velocity_scale
            alpha = self.sensor.tendon_velocity_filter_alpha
            previous_length = frame[..., self.imu_dim:self.measurement_dim]*self.half+self.mid
            length = measurement[..., self.imu_dim:]*self.half+self.mid
            derivative = ((length-previous_length)/self.env.dt).clamp(-20*scale, 20*scale)
            previous_velocity = frame[..., self.measurement_dim:self.measurement_dim+self.velocity_dim]*scale
            parts.append((alpha*derivative+(1-alpha)*previous_velocity)/scale)
        transition = self.objective.transition_command(predicted, command)
        if next_command is None:
            next_command = self.objective.advance_command(transition)
        parts.extend((applied, self.objective.policy_command(predicted, next_command)))
        next_frame = torch.cat(parts, -1).clamp(-20, 20)
        return predicted, next_frame, measurement, next_command, transition, force_ratio

    @torch.no_grad()
    def collect_rollout(self):
        returns, lengths, reward_sum = [], [], 0.0
        for _ in range(self.cfg.num_steps):
            state = self.tensor(self.features(self.env_state)).clone()
            context = self.tensor(self.contexts(self.env_state)).clone()
            command = self.tensor(self.commands(self.env_state)).clone()
            observation = self.tensor(self.env_state.observation)[:, self.actor_indices].clone()
            frame = observation[:, -self.frame_dim:]
            previous = self.tensor(self.env_state.additional_carry.reward_state.previous_action).clone()
            clean = self.actor(observation)
            action = (clean+self.cfg.init_std*torch.randn_like(clean)).clamp(-1, 1)
            self.env_state = self.step_env(self.env_state, jax.dlpack.from_dlpack(action.contiguous()),
                                           jax.dlpack.from_dlpack(clean.contiguous()))
            done = self.tensor(self.env_state.done)
            next_state = self.tensor(self.features(self.env_state)).clone()
            next_frame = self.tensor(self.env_state.observation)[:, self.actor_indices][:, -self.frame_dim:].clone()
            next_state = torch.where(done[:, None].bool(),
                self.tensor(self.env_state.additional_carry.final_model_state), next_state)
            next_frame = torch.where(done[:, None].bool(),
                self.tensor(self.env_state.additional_carry.final_sensor_frame), next_frame)
            next_command = self.tensor(self.commands(self.env_state)).clone()
            next_command = torch.where(done[:, None].bool(),
                self.tensor(self.env_state.additional_carry.final_command), next_command)
            reward = self.tensor(self.env_state.reward)
            force_ratio = self.tensor(self.env_state.additional_carry.final_foot_force_ratio).clone()
            terminal = self.tensor(self.env_state.absorbing)
            timeout = (self.episode_lengths+1 >= self.env.info.horizon).float()
            terminal = torch.maximum(terminal, done*(1-timeout))
            if not all(bool(torch.isfinite(value).all()) for value in
                       (state, next_state, frame, next_frame, reward, force_ratio)):
                raise FloatingPointError("Non-finite simulator transition in SuperMimic")
            self.replay.add(dict(state=state, next_state=next_state, frame=frame,
                measurement=next_frame[:, :self.measurement_dim], foot_force_ratio=force_ratio,
                action=action, previous_action=previous,
                context=context, command=command, next_command=next_command, done=done, terminal=terminal, episode_step=self.episode_lengths.clone()))
            self.episode_returns += reward
            self.episode_lengths += 1
            mask = done.bool()
            returns.extend(self.episode_returns[mask].cpu().tolist())
            lengths.extend(self.episode_lengths[mask].cpu().tolist())
            self.episode_returns.masked_fill_(mask, 0)
            self.episode_lengths.masked_fill_(mask, 0)
            reward_sum += float(reward.mean())
            self.global_step += self.num_envs
            self.collection_steps += 1
        self.recent_returns.extend(returns)
        self.recent_lengths.extend(lengths)
        return dict(mean_step_reward=reward_sum/self.cfg.num_steps, completed_episodes=len(returns),
                    mean_episode_return=float(np.mean(returns)) if returns else float("nan"),
                    mean_episode_length=float(np.mean(lengths)) if lengths else float("nan"))

    def update_world_model(self):
        losses, prediction_errors, sensor_errors = [], [], []
        for _ in range(self.cfg.world_model_batches):
            batch = self.replay.sample_windows(self.cfg.world_model_batch_size, self.cfg.world_model_window)
            state, frame = batch["state"][:, 0], batch["frame"][:, 0]
            loss = torch.zeros((), device=self.device)
            denominator = batch["mask"].sum().clamp_min(1)
            for t in range(self.cfg.world_model_window):
                state, frame, measurement, _, transition, force_ratio = self.model_step(
                    state, batch["action"][:, t], batch["context"][:, t], frame,
                    batch["command"][:, t], batch["next_command"][:, t])
                state_error = self.spec.error(state, batch["next_state"][:, t]).square()
                measurement_error = (measurement-batch["measurement"][:, t]).square().mean(-1)
                force_error = (force_ratio-batch["foot_force_ratio"][:, t]).square().mean(-1)
                logits = self.world_model.termination_logits(self.objective.termination_errors(state, transition))
                terminal_error = F.binary_cross_entropy_with_logits(logits, batch["terminal"][:, t], reduction="none")
                mask = batch["mask"][:, t]
                loss = loss+((state_error.sum(-1)+measurement_error+force_error+terminal_error)*mask).sum()/denominator
                prediction_errors.append(float((state_error.mean(-1)*mask).sum().detach()/denominator))
                sensor_errors.append(float((measurement_error*mask).sum().detach()/denominator))
            self.world_model_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.world_model.parameters(), self.cfg.max_grad_norm, error_if_nonfinite=True)
            self.world_model_optimizer.step()
            losses.append(float(loss.detach()))
        return dict(world_model_loss=float(np.mean(losses)),
                    state_prediction_error=float(np.sum(prediction_errors)/self.cfg.world_model_batches),
                    sensor_prediction_error=float(np.sum(sensor_errors)/self.cfg.world_model_batches))

    def update_policy(self):
        starts = self.replay.sample_starts(self.cfg.imagination_batch_size, self.history_steps)
        state, context, history = starts["state"], starts["context"], starts["history"]
        previous, command = starts["previous_action"], starts["command"]
        self.world_model.requires_grad_(False)
        self.critic.requires_grad_(False)
        states, controls, commands, rewards, terminals = [], [], [], [], []
        try:
            for _ in range(self.cfg.imagination_horizon):
                states.append(state.detach())
                commands.append(command.detach())
                controls.append(history[:, -1, self.applied_slice].detach())
                action = self.actor(history.flatten(1))
                state, frame, _, command, transition, force_ratio = self.model_step(
                    state, action, context, history[:, -1], command)
                history = torch.cat((history[:, 1:], frame[:, None]), 1)
                rewards.append(self.objective.reward(state, action, previous, transition, force_ratio))
                terminals.append(self.world_model.termination_logits(self.objective.termination_errors(state, transition)).sigmoid())
                previous = action
            states.append(state.detach())
            commands.append(command.detach())
            controls.append(history[:, -1, self.applied_slice].detach())
            rewards, terminals = torch.stack(rewards), torch.stack(terminals)
            survival = torch.cumprod(1-terminals, 0)
            before = torch.cat((torch.ones_like(survival[:1]), survival[:-1]), 0)
            discount = self.cfg.gamma**torch.arange(self.cfg.imagination_horizon, device=self.device)
            objective = (discount[:, None]*before*rewards).sum(0)
            objective += self.cfg.gamma**self.cfg.imagination_horizon*survival[-1]*self.value(
                state, history[:, -1, self.applied_slice], command)
            policy_loss = -objective.mean()/self.cfg.imagination_horizon
            self.optimizer.zero_grad(set_to_none=True)
            policy_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.max_grad_norm, error_if_nonfinite=True)
            nn.utils.clip_grad_value_(self.actor.parameters(), 0.1)
            self.optimizer.step()
        finally:
            self.world_model.requires_grad_(True)
            self.critic.requires_grad_(True)
        with torch.no_grad():
            states, controls, commands = torch.stack(states), torch.stack(controls), torch.stack(commands)
            inputs = self.critic_input(states, controls, commands)
            values = self.critic(inputs).squeeze(-1)
            target, targets = values[-1], []
            for t in range(self.cfg.imagination_horizon-1, -1, -1):
                target = rewards[t].detach()+self.cfg.gamma*(1-terminals[t].detach())*(
                    (1-self.cfg.gae_lambda)*values[t+1]+self.cfg.gae_lambda*target)
                targets.append(target)
            targets = torch.stack(targets[::-1]).flatten()
        inputs = inputs[:-1].flatten(0, 1)
        losses = []
        for _ in range(self.cfg.critic_epochs):
            for ids in torch.randperm(len(inputs), device=self.device).tensor_split(self.cfg.num_minibatches):
                loss = F.mse_loss(self.critic(inputs[ids]).squeeze(-1), targets[ids])
                self.critic_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.max_grad_norm, error_if_nonfinite=True)
                self.critic_optimizer.step()
                losses.append(float(loss.detach()))
        return dict(policy_loss=float(policy_loss.detach()), value_loss=float(np.mean(losses)),
                    imagined_reward=float(rewards.detach().mean()), imagined_survival=float(survival[-1].detach().mean()))

    def train_iteration(self):
        started = time.monotonic()
        ratio = 0.5*(1+math.cos(math.pi*min(self.training_iteration/self.cfg.lr_decay_iterations, 1)))
        for optimizer, initial in ((self.optimizer, self.cfg.learning_rate),
                                   (self.critic_optimizer, self.cfg.learning_rate),
                                   (self.world_model_optimizer, self.cfg.world_model_learning_rate)):
            for group in optimizer.param_groups:
                group["lr"] = initial*ratio
        metrics = self.collect_rollout()
        if self.collection_steps >= self.cfg.warmup_steps:
            self.update_accumulator += self.cfg.updates_per_step
            while self.update_accumulator+1e-9 >= 1:
                self.update_accumulator = max(0.0, self.update_accumulator-1)
                learning_metrics = self.update_world_model()
                if self.policy_updates >= self.cfg.world_model_only_updates:
                    learning_metrics.update(self.update_policy())
                self.last_learning_metrics = learning_metrics
                self.policy_updates += 1
        metrics.update(self.last_learning_metrics)
        self.training_iteration += 1
        metrics.update(completed_timesteps=self.global_step, iteration=self.training_iteration,
                       learning_rate=self.optimizer.param_groups[0]["lr"],
                       iteration_seconds=time.monotonic()-started)
        return metrics

    def load(self, checkpoint, contract):
        data = read_pt(checkpoint)
        if (data["algorithm"] != "supermimic" or data["observation_contract"] != contract
                or data["actor_config"].get("architecture") != "supermimic_command"):
            raise ValueError("Resume requires a matching physical SuperMimic checkpoint")
        agent = data["agent"]
        if data["config"]["environment"] != OmegaConf.to_container(self.config.environment, resolve=True):
            raise ValueError("SuperMimic resume requires the same commanded walking task and sensor/control settings")
        if agent["supermimic_config"] != asdict(self.cfg):
            raise ValueError("SuperMimic optimizer and network settings differ from the checkpoint")
        self.actor.load_state_dict(data["actor_state_dict"], strict=True)
        for name in ("world_model", "critic", "optimizer", "critic_optimizer", "world_model_optimizer"):
            getattr(self, name).load_state_dict(agent[name])
        self.training_iteration = int(agent["training_iteration"])
        self.policy_updates = int(agent["policy_updates"])
        self.update_accumulator = float(agent["update_accumulator"])
        self.global_step = int(data["metadata"]["completed_timesteps"])
        torch.set_rng_state(agent["torch_rng"].cpu())
        torch.cuda.set_rng_state(agent["cuda_rng"].cpu(), self.device)
        self.rng = jnp.asarray(agent["jax_rng"].numpy())
        self.rng, key = jax.random.split(self.rng)
        self.env_state = self.reset_env(jax.random.split(key, self.num_envs))
        self.recent_returns.extend(agent["recent_returns"])
        self.recent_lengths.extend(agent["recent_lengths"])
        return data["metadata"].get("best_episode_return")

    def actor_export(self):
        actor_config = dict(architecture="supermimic_command", observation_dim=self.actor_dim,
            action_dim=self.env.model.nu, hidden_layers=list(self.cfg.actor_hidden_dims),
            goal_dim=self.objective.goal_dim, latent_dim=self.cfg.latent_dim,
            activation="silu", actor_indices=self.actor_indices)
        arrays = torch_actor_arrays({"actor_config": actor_config, "actor_state_dict": self.actor.state_dict()})
        return actor_config, arrays

    def save(self, output, name, contract, metadata):
        actor_config, arrays = self.actor_export()
        recipe = OmegaConf.to_container(self.config, resolve=True)
        agent = {name: getattr(self, name).state_dict() for name in
                 ("world_model", "critic", "optimizer", "critic_optimizer", "world_model_optimizer")}
        agent.update(training_iteration=self.training_iteration, policy_updates=self.policy_updates,
                     update_accumulator=self.update_accumulator, supermimic_config=asdict(self.cfg),
                     torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(self.device),
                     jax_rng=torch.from_numpy(np.array(self.rng)), recent_returns=list(self.recent_returns),
                     recent_lengths=list(self.recent_lengths))
        data = dict(format=FORMAT, algorithm="supermimic", config=recipe, observation_contract=contract,
                    metadata={**metadata, "checkpoint": str(output/f"{name}.pt")}, actor_config=actor_config,
                    actor_state_dict=self.actor.state_dict(), agent=agent)
        with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=output) as staging:
            staging = Path(staging)
            torch.save(data, staging/f"{name}.pt")
            write_onnx(staging/f"{name}.onnx", arrays, "silu", recipe, contract, self.actor_indices)
            OmegaConf.save(self.config, staging/f"{name}_config.yaml")
            for suffix in (".onnx", "_config.yaml", ".pt"):
                (staging/f"{name}{suffix}").replace(output/f"{name}{suffix}")
        return output/f"{name}.pt"


def run_supermimic(config, output=None, resume=None):
    from .train import observation_contract
    backend = jax.default_backend()
    if backend != "gpu":
        raise RuntimeError(f"JAX 当前后端为 {backend}，SuperMimic 需要 GPU；"
                           "请检查 JAX_PLATFORMS 设置，并在项目目录执行 uv sync 安装 CUDA 依赖")
    if torch.version.cuda is None:
        raise RuntimeError(f"当前 PyTorch {torch.__version__} 是 CPU 构建；"
                           "请在项目目录执行 uv sync 安装项目指定的 CUDA 构建")
    if not torch.cuda.is_available():
        raise RuntimeError(f"PyTorch {torch.__version__}（CUDA {torch.version.cuda}）无法初始化 GPU；"
                           "请检查 NVIDIA 驱动和 CUDA_VISIBLE_DEVICES 设置")
    print(f"[设备] JAX {backend}；PyTorch {torch.__version__}；CUDA {torch.version.cuda}", flush=True)
    output = create_run_directory(config, output)
    OmegaConf.save(config, output/"config.yaml")
    print(f"[训练目录] {output}", flush=True)
    env = SuperMimicEnv(**OmegaConf.to_container(config.environment, resolve=True),
                       headless=True, n_envs=int(config.experiment.num_envs))
    contract = observation_contract(env)
    save_audit(env.reference_audit, output/"reference_audit.json")
    (output/"observation_contract.json").write_text(json.dumps(contract, indent=2)+"\n")
    np.savez(output/"control_reference.npz", commands_m=env.walking_reference_commands,
             standing_commands_m=env.standing_tendon_commands, speeds_m_s=env.reference_speeds)
    print(f"[仿真] MJX-{env.sys.impl.value}；SuperMimic PyTorch 世界模型和想象轨迹优化；"
          f"{config.experiment.num_envs} 个并行环境", flush=True)
    trainer = SuperMimicTrainer(env, config)
    best = None
    resume = resolve_checkpoint(resume) if resume else None
    if resume:
        best = trainer.load(resume, contract)
        old = checkpoint_run_directory(resume)
        for name in ("best.pt", "best.onnx", "best_config.yaml", "wandb_run.json"):
            if (old/name).is_file():
                shutil.copy2(old/name, output/name)
    batch = trainer.num_envs*trainer.cfg.num_steps
    target = int(config.experiment.total_timesteps)
    first_iteration = trainer.training_iteration
    total_iterations = first_iteration+max(0, (target-trainer.global_step)//batch)
    print(f"[计划] 训练轮数 {first_iteration:,}/{total_iterations:,}；每轮采集 {batch:,} 步；"
          f"回放预热 {trainer.cfg.warmup_steps} 个向量步；更新比例 {trainer.cfg.updates_per_step:g}；"
          f"想象长度 {trainer.cfg.imagination_horizon} 步", flush=True)
    started = time.monotonic()
    timestep_offset = trainer.global_step-trainer.training_iteration*batch
    with TrainingTracker(config, output, contract, resume=resume is not None,
                         timestep_offset=timestep_offset) as tracker:
        while trainer.global_step+batch <= target:
            metrics = trainer.train_iteration()
            with (output/"metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(metrics)+"\n")
            tracker.log_updates(SimpleNamespace(**metrics), trainer.training_iteration-1, batch,
                                time.monotonic()-started)
            if tracker.run is not None:
                tracker.run.log({"train/timesteps": trainer.global_step,
                                 **{f"supermimic/{name}": value for name, value in metrics.items()
                                    if name in ("world_model_loss", "state_prediction_error", "sensor_prediction_error",
                                                "policy_loss", "value_loss", "imagined_reward", "imagined_survival", "learning_rate")}})
            if (trainer.training_iteration == first_iteration+1
                    or trainer.training_iteration % int(config.console_interval_updates) == 0
                    or trainer.global_step+batch > target):
                score = float(np.mean(trainer.recent_returns)) if trainer.recent_returns else None
                score_text = f"{score:.3f}" if score is not None else "等待完整回合"
                duration_text = (f"{np.mean(trainer.recent_lengths)*env.dt:.2f}/{env.info.horizon*env.dt:.2f} 秒"
                                 if trainer.recent_lengths else "等待完整回合")
                phase = ("回放预热" if trainer.collection_steps < trainer.cfg.warmup_steps
                         else "世界模型训练" if trainer.policy_updates <= trainer.cfg.world_model_only_updates
                         else "策略训练")
                print(f"[SuperMimic] 第 {trainer.training_iteration:,}/{total_iterations:,} 轮（{phase}）；"
                      f"{trainer.global_step:,}/{target:,} 步；回报 {score_text}；回合时长 {duration_text}；"
                      f"世界模型损失 {metrics.get('world_model_loss', 0):.4f}；"
                      f"策略损失 {metrics.get('policy_loss', 0):.4f}", flush=True)
            if (trainer.training_iteration % int(config.checkpoint_updates) == 0
                    or trainer.global_step+batch > target):
                score = float(np.mean(trainer.recent_returns)) if trainer.recent_returns else None
                is_best = score is not None and (best is None or score > best)
                best_video = None
                if is_best and tracker.run is not None:
                    _, arrays = trainer.actor_export()
                    best_video = tracker.evaluate_best_video(arrays, trainer.actor_indices, trainer.global_step)
                    is_best = best_video is not None
                    if is_best:
                        tracker.log_best_video(best_video, trainer.global_step)
                if is_best:
                    best = score
                metadata = dict(completed_timesteps=trainer.global_step, seed=int(config.seed),
                                episode_return=score, best_episode_return=best,
                                elapsed_seconds=time.monotonic()-started, resume_from=str(resume) if resume else None)
                if best_video is not None:
                    metadata["best_evaluation"] = best_video
                path = trainer.save(output, "latest", contract, metadata)
                if is_best:
                    trainer.save(output, "best", contract, metadata)
                temporary = output/"progress.tmp"
                temporary.write_text(json.dumps({**metadata, "checkpoint": str(path)}, indent=2)+"\n")
                temporary.replace(output/"progress.json")
                tracker.log_checkpoint(path, trainer.global_step)
                print(f"[检查点] {path}", flush=True)
    env.stop()
    return output
