import torch
from mjlab.utils.lab_api.math import quat_apply
from torch.utils.checkpoint import checkpoint

from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.models import Dynamics
from supermimic.replay_buffer import ReplayBuffer
from supermimic.representations import GenCoordRepresentation, _root_loss_blocks
from supermimic.utils.gencoord_helpers import decompose_rep_state

from .amp_reward import STYLE_WEIGHT, TASK_SCALE


class LytReplayBuffer(ReplayBuffer):
  """Store training data on the learner's GPU without duplicating sensor frames."""

  def __init__(self, schema, buffer_size, num_envs, device):
    super().__init__(
      {name: spec for name, spec in schema.items() if name != "actor_obs"},
      buffer_size=buffer_size,
      num_envs=num_envs,
      device=device,
    )

  def insert(self, td):
    super().insert(td.exclude("actor_obs"))

  def sample_causal(self, sequence_length, batch_size):
    window, padded = super().sample_causal(sequence_length, batch_size)
    return (
      window.set("actor_obs", window["state"][..., -84:]),
      padded,
    )


class LytRepresentation(GenCoordRepresentation):
  """Generalized robot state plus the causal IMU/tendon sensor frame."""

  LOSS_WEIGHT_CONFIG = {
    **GenCoordRepresentation.LOSS_WEIGHT_CONFIG,
    "measurement": "nominal_error_sensor",
  }

  def __init__(self, default_joint_pos, full_state_dim, reward_measurement_dim=None):
    super().__init__(len(default_joint_pos), default_joint_pos)
    self.physical_full_dim = self.full_state_dim
    self.physical_rep_dim = self.rep_state_dim
    self.physical_prediction_dim = self.prediction_dim
    self.measurement_dim, self.frame_dim, self.actuators = 56, 84, 14
    self.reward_measurement_dim = reward_measurement_dim or self.num_joints + 10
    self.full_state_dim += self.frame_dim + self.reward_measurement_dim
    self.rep_state_dim += self.frame_dim + self.reward_measurement_dim
    self.prediction_dim += self.measurement_dim + self.reward_measurement_dim
    self.control_history_dim = full_state_dim - self.full_state_dim
    if self.control_history_dim < 0 or self.control_history_dim % self.actuators:
      raise ValueError(f"Invalid LYT state width: {full_state_dim}")
    self.full_state_dim = full_state_dim
    self.rep_state_dim += self.control_history_dim
    self.reward_offset = self.physical_rep_dim + self.control_history_dim
    self.sensor_offset = self.reward_offset + self.reward_measurement_dim

  def bind(self, env, sim_context):
    super().bind(env, sim_context)
    self.command_amp = env.command_manager.get_term("motion").command_amp
    end = self.sensor_offset if self.command_amp else self.sensor_offset - 4
    self.reward_groups = {"reward_measurement": slice(self.reward_offset, end)}
    if not self.command_amp:
      self.reward_groups["contact_speed"] = slice(end, self.sensor_offset)
    self.LOSS_WEIGHT_CONFIG = {
      **type(self).LOSS_WEIGHT_CONFIG,
      **dict.fromkeys(self.reward_groups, "nominal_error_sensor"),
    }
    self.episode = env.command_manager.get_term("motion").episode
    self.reward = env.command_manager.get_term("motion").reward
    self.io = env.action_manager.get_term("tendons").io
    self.sim_context = sim_context
    context = sim_context.find("domain_randomization")
    randomization = env.action_manager.get_term("tendons").randomization
    if self.episode.cfg.terrain is not None:
      self.live_intensity = randomization.episode_intensity
      self.intensity_column = slice(context.start, context.start + 1)
    tendon_offset = sum(
      values.shape[1] for values, _ in randomization.context_fields[:-2]
    )
    self.tendon_columns = slice(
      context.start + tendon_offset, context.start + tendon_offset + self.actuators
    )
    model = env.sim.mj_model
    robot = env.scene["robot"]
    joint_types = model.jnt_type[robot.indexing.joint_ids.cpu().numpy()]
    self.register_buffer(
      "joint_units",
      torch.tensor(
        [0.01 if kind == 2 else 1.0 for kind in joint_types], device=env.device
      ),
    )
    self.register_buffer(
      "joint_pos_errors",
      torch.tensor(
        [0.005 if kind == 2 else 0.1 for kind in joint_types], device=env.device
      ),
    )
    self.register_buffer(
      "joint_vel_errors",
      torch.tensor(
        [0.05 if kind == 2 else 3.14 for kind in joint_types], device=env.device
      ),
    )
    self._proprio_noise_bounds.zero_()

  def represent(self, full_state):
    physical = full_state[..., : self.physical_full_dim]
    # The parent reshape uses full_state_dim; the robot's augmented width
    # belongs only to this adapter, not to the generalized-coordinate layout.
    from supermimic.utils.gencoord_helpers import compute_gencoord_state

    represented = compute_gencoord_state(physical.reshape(-1, self.physical_full_dim))
    represented = represented.reshape(*physical.shape[:-1], self.physical_rep_dim)
    return torch.cat((represented, full_state[..., self.physical_full_dim :]), -1)

  def reconstruct_full_state(self, aux_state, rep_state):
    physical = super().reconstruct_full_state(
      aux_state, rep_state[..., : self.physical_rep_dim]
    )
    return torch.cat((physical, rep_state[..., self.physical_rep_dim :]), -1)

  def apply_prediction(self, aux_state, rep_state, prediction, dt):
    physical = prediction[..., : self.physical_prediction_dim]
    physical = torch.cat((physical[..., :6], physical[..., 6:] * self.joint_units), -1)
    next_aux, next_rep = super().apply_prediction(
      aux_state, rep_state[..., : self.physical_rep_dim], physical, dt
    )
    measured = prediction[
      ...,
      self.physical_prediction_dim : self.physical_prediction_dim
      + self.measurement_dim,
    ]
    reward_measurements = prediction[..., -self.reward_measurement_dim :]
    previous = rep_state[..., self.sensor_offset :]
    frame = self.io.frame(
      measured,
      previous[..., -self.actuators :],
      previous,
      torch.zeros_like(measured[..., 0], dtype=torch.bool),
    )
    history = rep_state[..., self.physical_rep_dim : self.reward_offset]
    return next_aux, torch.cat((next_rep, history, reward_measurements, frame), -1)

  def joint_state(self, rep_state):
    return super().joint_state(rep_state[..., : self.physical_rep_dim])

  def world_frame_bodies(self, aux_state, rep_state):
    return super().world_frame_bodies(
      aux_state, rep_state[..., : self.physical_rep_dim]
    )

  def foot_clearance(self, aux_state, rep_state):
    positions, rotations, *_ = self.world_frame_bodies(aux_state, rep_state)
    feet = self.reward.tracked_feet[::2]
    offsets = self.reward.foot_pads @ rotations[:, feet].transpose(-1, -2)
    pads = positions[:, feet, None, :] + offsets
    ground = self.episode.terrain.height(pads[..., :2])
    # Signed metres, heel then forefoot on the right and then the left.
    return (pads[..., 2] - ground).flatten(1)

  def proprio_term_widths(self, num_actions):
    return [42, 14, 14, 14]

  def proprio_noise_bounds(self, num_actions, device):
    return torch.zeros(self.frame_dim, device=device)

  def add_proprio_noise(self, obs, sim_ctx=None):
    if self.episode.cfg.terrain is None:
      return super().add_proprio_noise(obs)
    # Replay batches mix episodes. Use each sample's stored intensity for
    # both its sensor history and the subsequent world-model rollout.
    intensity = (
      self.live_intensity
      if sim_ctx is None
      else self.sim_context.denormalize(sim_ctx, self.intensity_column)
    )
    if obs.ndim == 3:
      intensity = intensity[:, None]
    bound = intensity * self.episode.cfg.normalized_noise_std
    return obs + (torch.rand_like(obs) * 2 - 1) * bound

  def compute_actor_sensor(
    self,
    rep_state,
    sim_ctx,
    aux_state=None,
    joint_state=None,
    last_action=None,
    sim_actor_obs=None,
    noisy=False,
  ):
    obs = (
      rep_state[..., self.sensor_offset :] if sim_actor_obs is None else sim_actor_obs
    )
    return self.add_proprio_noise(obs, sim_ctx) if noisy else obs

  def compute_wm_obs(self, rep_state, aux_state, joint_state, sim_ctx):
    return rep_state[..., self.sensor_offset :]

  def loss_blocks(self, rep_state, aux_state):
    _, _, _, _, joints, velocities = decompose_rep_state(
      rep_state[..., : self.physical_rep_dim]
    )
    return {
      **_root_loss_blocks(aux_state),
      "joint_pos": joints * (0.1 / self.joint_pos_errors),
      "joint_vel": velocities * (3.14 / self.joint_vel_errors),
      "measurement": rep_state[
        ..., self.sensor_offset : self.sensor_offset + self.measurement_dim
      ],
      **{name: rep_state[..., columns] for name, columns in self.reward_groups.items()},
    }


class LytDynamics(Dynamics):
  def __init__(self, representation, num_actions, sim_ctx_dim, *args, **kwargs):
    has_terrain = representation.episode.cfg.terrain is not None
    clearance_dim = 4 if has_terrain else 0
    super().__init__(
      representation, num_actions, sim_ctx_dim + clearance_dim, *args, **kwargs
    )
    self._foot_clearance = representation.foot_clearance if has_terrain else None
    self.io = representation.io
    self.sim_context = representation.sim_context
    self.tendon_columns = representation.tendon_columns
    self.physical_rep_dim = representation.physical_rep_dim
    self.sensor_offset = representation.sensor_offset
    self.reward_offset = representation.reward_offset
    self.control_history_dim = representation.control_history_dim

  def process_action(self, rep_state, action, tendon_scale=1.0):
    applied = self.io.applied(action, rep_state[..., -self.num_actions :], tendon_scale)
    return self.io.lengths(applied)

  def forward(self, rep_state, action, aux_state, sim_ctx):
    tendon_scale = self.sim_context.denormalize(sim_ctx, self.tendon_columns)
    controls = self.process_action(rep_state, action, tendon_scale)
    applied = self.io.normalize_lengths(controls)
    features = (
      self.state_normalizer(rep_state),
      self.action_normalizer(controls),
      sim_ctx,
    )
    if self._foot_clearance is not None:
      features += (self._foot_clearance(aux_state, rep_state),)
    inputs = torch.cat(features, -1)
    with torch.autocast("cuda", torch.bfloat16, enabled=inputs.is_cuda):
      prediction = (
        checkpoint(self.mlp, inputs, use_reentrant=False)
        if torch.is_grad_enabled()
        else self.mlp(inputs)
      ).float()
    next_aux, next_rep = self._apply_prediction(
      aux_state, rep_state, prediction, self.dt
    )
    history = torch.cat(
      (
        rep_state[..., -self.num_actions :],
        rep_state[..., self.physical_rep_dim : self.reward_offset],
      ),
      -1,
    )
    history = history[..., : self.control_history_dim]
    return next_aux, torch.cat(
      (
        next_rep[..., : self.physical_rep_dim],
        history,
        next_rep[..., self.reward_offset : self.sensor_offset],
        next_rep[..., self.sensor_offset : -self.num_actions],
        applied,
      ),
      -1,
    )


class LytWorldModelEnv(WorldModelEnv):
  def _configure_termination(self, env):
    self.episode = env.unwrapped.command_manager.get_term("motion").episode
    self.reward = self.representation.reward
    self.command_amp = self.representation.command_amp
    if self.command_amp:
      c = self.episode.cfg.reward
      positive = (
        0.05
        + 0.9
        + 1.5
        + c.forward_velocity_reward_coef
        + c.forward_progress_reward_coef
        + c.stance_foot_reward_coef
        + c.step_length_reward_coef
      )
      self.max_step_reward = (1 - STYLE_WEIGHT) * TASK_SCALE * positive + STYLE_WEIGHT

  def reset(self, batch):
    if self.command_amp:
      self.style_history = batch["style_window"].detach()
    self.command_state = batch["command_state"].detach()
    self.reward_state = batch["reward_state"].detach()
    return super().reset(batch)

  def _update_goal(self):
    self.reward_targets = self.episode.reward_targets(self.command_state)
    if self.command_amp:
      self._ref_body_state = (None, None)
    else:
      self._ref_body_state = self.episode.body_state(self.command_state)
      start = self.representation.reward_offset + self.reward.num_joints
      self.previous_contact = (
        self.rep_state[:, start : start + 4].clamp(0, 1).reshape(-1, 2, 2).amax(-1)
      )
    self._wm_goal_obs, _ = self.episode.goal(self.command_state, self.aux_state)
    self._task_goal_obs = {
      "command": self.episode.operator_command(
        self.command_state, self.aux_state[:, 3:7]
      ),
    }

  def get_observations(self):
    obs = super().get_observations()
    return obs.set("critic", torch.cat((obs["critic"], self.reward_state), -1))

  def _compute_reward(self, actions):
    representation = self.representation
    _, _, velocity, angular, joints, joint_velocities = decompose_rep_state(
      self.rep_state[..., : representation.physical_rep_dim]
    )
    positions, rotations, *_ = representation.world_frame_bodies(
      self.aux_state, self.rep_state
    )
    measurements = self.rep_state[
      ..., representation.reward_offset : representation.sensor_offset
    ]
    if self.command_amp:
      r = self.reward
      linear = quat_apply(self.aux_state[:, 3:7], velocity)
      omega = quat_apply(self.aux_state[:, 3:7], angular)
      ids = r.tracked_feet
      world = positions[:, ids] + (rotations[:, ids] @ r.offsets[..., None]).squeeze(-1)
      frame = r.frame(
        self.aux_state,
        joints[:, r.joints],
        joint_velocities[:, r.joints],
        linear,
        omega,
        positions[:, ids[::2]],
      )
      pair = torch.cat((self.style_history[:, 0], frame), -1)
      self.style_history = torch.cat((self.style_history[:, 1:], frame[:, None]), 1)
      # The model predicts contact observations. Use the physical binary values
      # on the forward pass; pass their gradients to the policy through the model.
      forces, regions, load = measurements.split((14, 8, 2), -1)
      soft = regions.clamp(0, 1)
      contacts = (soft >= 0.5).float() + (soft - soft.detach())
      measurements = torch.cat((forces, contacts, load), -1)
      task, style, self.reward_state = r.score(
        self.aux_state,
        linear,
        omega,
        world,
        rotations[:, ids],
        measurements,
        self.rep_state[:, -14:],
        self.reward_state,
        self.reward_targets,
        self.episode.stalled(self.command_state),
        pair,
        torch.isfinite(self.aux_state).all(-1)
        & torch.isfinite(self.rep_state[:, : representation.physical_rep_dim]).all(-1)
        & torch.isfinite(self.rep_state[:, -14:]).all(-1),
      )
      return task + style
    local = self.reward.points(self.aux_state, positions, rotations)
    value, self.reward_state, _ = self.reward(
      self.aux_state,
      joints,
      joint_velocities,
      quat_apply(self.aux_state[..., 3:7], velocity),
      quat_apply(self.aux_state[..., 3:7], angular),
      local,
      measurements,
      self.reward_state,
      actions,
      self.last_actions,
      self.reward_targets,
      self.episode.stalled(self.command_state),
      self.previous_contact,
    )
    return representation.dt * value

  def _compute_commands(self):
    self.command_state = self.episode.advance(self.command_state)
    self._update_goal()

  def _compute_term_prob(self, aux_state, ref_body_pos_w, ref_body_quat_w):
    self.command_state = self.episode.progress(
      self.command_state, aux_state[:, :2], soft=True
    )
    height = aux_state[..., 2]
    if self.episode.cfg.terrain is not None:
      height = height - self.episode.terrain.height(aux_state[..., :2])
    upright = 1 - 2 * aux_state[..., 4:6].square().sum(-1)
    error = torch.maximum(0.45 / height.clamp_min(1e-6), 1.45 - upright)
    error = torch.maximum(error, height / 1.55)
    # Preserve the 50 Hz reference implementation's survival over physical time.
    log_survival = torch.nn.functional.logsigmoid(
      (1 - error) / self._termination_softness
    )
    health = -torch.expm1(log_survival * (self.representation.dt / 0.02))
    if self.command_amp:
      # Use the simulator's failure boundary on the forward pass. Otherwise a
      # healthy, taller stance loses bootstrap value on every imagined step.
      fallen = (height < 0.45) | (height > 1.55) | (upright < 0.45)
      health = health + (fallen.to(health) - health).detach()
    failure = 1 - (1 - health) * (1 - self.episode.stalled(self.command_state))
    timeout = self.episode.finished(self.command_state)
    if self.episode.cfg.terrain is not None:
      xy = aux_state[..., :2]
      timeout = (
        timeout
        | self.episode.terrain.outside(xy)
        | self.episode.route_complete(self.command_state, xy)
      )
    finite = torch.isfinite(aux_state).all(-1) & torch.isfinite(
      self.rep_state[..., : self.representation.physical_rep_dim]
    ).all(-1)
    return torch.where(timeout | ~finite, 1.0, failure)
