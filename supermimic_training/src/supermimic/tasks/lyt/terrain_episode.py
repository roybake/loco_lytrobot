import math

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_inv, quat_mul

from .episode import (
  sample_cycle,
  sin_over_x,
  slew_velocity,
  standing_configuration,
  yaw_rotation,
)
from .motion_episode import AGE, FRAME, ORIGIN_X, ORIGIN_Y, RATE, MotionEpisode
from .policy import heading, walking_command
from .robot import FEET, build_model
from .terrain import TerrainGeometry

YAW, SPEED, TURN, BLEND, TARGET = range(11, 16)
ROUTE = 16


class TerrainEpisode(MotionEpisode):
  """Periodic walking references steered toward a shuffled route through all blue centers."""

  target_index = TARGET

  def __init__(self, cfg, motion):
    super().__init__(cfg, motion)
    self.terrain = TerrainGeometry(cfg.terrain, self.device)
    self.state_dim = ROUTE + 2 * self.terrain.goal_count
    self.state_scale = torch.ones(self.state_dim, device=self.device)
    self.state_scale[FRAME] = motion.time_step_total
    self.state_scale[AGE] = cfg.max_episode_steps
    self.state_scale[3:7] = self.terrain.extent.max()
    self.state_scale[7:9] = (
      cfg.walking_speed[1] * cfg.forward_progress_window_steps * cfg.dt
    )
    self.state_scale[9] = cfg.forward_progress_window_steps
    self.state_scale[YAW] = math.pi
    self.state_scale[SPEED] = cfg.walking_speed[1]
    self.state_scale[TURN] = cfg.yaw_rate
    self.state_scale[TARGET:] = self.terrain.goal_count
    self.state_scale[ROUTE + self.terrain.goal_count :] = cfg.walking_speed[1]

    # Align both recordings at the same right-foot pass before blending their strides.
    cycles = []
    for clip in (self.walk_clip, self.fast_clip):
      first, end = int(self.starts[clip]), int(self.ends[clip])
      feet = self.feet[first:end]
      separation = (feet[:, 0, 0] - feet[:, 2, 0]).cpu().numpy()
      passes = np.flatnonzero((separation[:-1] <= 0) & (separation[1:] > 0))
      if len(passes) < 2:
        raise ValueError(f"{motion.motion_names[clip]} needs a complete walking cycle")
      crossings = passes - separation[passes] / (
        separation[passes + 1] - separation[passes]
      )
      k = (len(crossings) - 2) // 2
      cycles.append((first + crossings[k], crossings[k + 1] - crossings[k]))
    self.cycle_first, slow_period = cycles[0]
    self.period = round(slow_period)
    self.slow_cadence = self.period / (slow_period * self.walk_speed)
    self.fast_cadence = self.period / (cycles[1][1] * self.fast_speed)
    phase = torch.arange(self.period, device=self.device) / self.period
    frames = torch.stack([first + phase * length for first, length in cycles], -1)
    left, right, fraction = self.indices(frames)
    self.cycle_joints = torch.lerp(
      motion.joint_pos[left], motion.joint_pos[right], fraction
    )
    self.cycle_height = torch.lerp(
      motion.root_pos_w[left, 2], motion.root_pos_w[right, 2], fraction[..., 0]
    )
    self.cycle_feet = torch.lerp(self.feet[left], self.feet[right], fraction[..., None])
    self.cycle_contacts = self.contacts[
      torch.where(fraction[..., 0] < 0.5, left, right)
    ]
    self.cycle_lengths = self.lengths_at(frames)
    q0, q1 = motion.root_quat_w[left], motion.root_quat_w[right]
    q1 = torch.where((q0 * q1).sum(-1, keepdim=True) < 0, -q1, q1)
    rotation = torch.nn.functional.normalize(torch.lerp(q0, q1, fraction), dim=-1)
    yaw = self.entry_heading[[self.walk_clip, self.fast_clip]]
    rotation = quat_mul(quat_inv(yaw_rotation(yaw)).expand_as(rotation), rotation)
    self.cycle_rotation = torch.where(rotation[..., :1] < 0, -rotation, rotation)
    model = build_model(cfg)
    data = mujoco.MjData(model)
    pose = standing_configuration(model)
    data.qpos[:] = pose
    mujoco.mj_forward(model, data)
    self.standing = torch.tensor(pose, device=self.device, dtype=torch.float32)
    self.standing_lengths = torch.tensor(
      data.ten_length[model.actuator_trnid[:, 0]],
      device=self.device,
      dtype=torch.float32,
    )
    points = [model.body_geomadr[model.body(name).id] for foot in FEET for name in foot]
    root = model.body("pelvis").id
    self.standing_feet = torch.tensor(
      (data.geom_xpos[points] - data.xpos[root]) @ data.xmat[root].reshape(3, 3),
      device=self.device,
      dtype=torch.float32,
    )

  def goals_reached(self, state, xy):
    target, _ = self.route(state)
    return (state[:, TARGET] + self.terrain.reached(xy, target)).clamp_max(
      self.terrain.goal_count
    )

  def route_complete(self, state, xy):
    return self.goals_reached(state, xy) == self.terrain.goal_count

  def finished(self, state):
    return (self.age(state) + 1 >= self.cfg.max_episode_steps) | (
      state[:, TARGET] >= self.terrain.goal_count
    )

  def stride_weight(self, speed):
    return ((speed - self.walk_speed) / (self.fast_speed - self.walk_speed)).clamp(0, 1)

  def gait(self, table, phase, speed, contacts=False):
    values = (
      table[phase.round().long() % self.period]
      if contacts
      else sample_cycle(table, phase)
    )
    regular, long_stride = values.unbind(phase.ndim)
    weight = self.stride_weight(speed).reshape(
      *speed.shape, *((1,) * (regular.ndim - speed.ndim))
    )
    return torch.lerp(regular, long_stride, weight)

  def route(self, state):
    index = state[:, TARGET].long().clamp_max(self.terrain.goal_count - 1)
    ids = (
      state[:, ROUTE : ROUTE + self.terrain.goal_count]
      .gather(1, index[:, None])[:, 0]
      .long()
    )
    speeds = state[:, ROUTE + self.terrain.goal_count :].gather(1, index[:, None])[:, 0]
    return self.terrain.centers[ids], speeds

  def navigation(self, state, yaw):
    target, speed = self.route(state)
    return self.terrain.navigation(
      state[:, ORIGIN_X : ORIGIN_Y + 1],
      yaw,
      target,
      speed,
      state[:, AGE] * self.cfg.dt >= self.cfg.stand_seconds,
    )

  def synchronize(self, state, aux):
    state = state.detach().clone()
    state[:, ORIGIN_X : ORIGIN_Y + 1] = aux[:, :2].detach()
    state[:, YAW] = heading(aux[:, 3:7]).detach()
    state[:, TARGET] = self.goals_reached(state, aux[:, :2].detach())
    return state

  def sample(self, count, **kwargs):
    state = torch.zeros((count, self.state_dim), device=self.device)
    state[:, FRAME] = self.cycle_first
    state[:, RATE] = self.cfg.walking_speed[0] / self.walk_speed
    state[:, ORIGIN_X : ORIGIN_Y + 1] = self.terrain.sample_start(count)
    state[:, 5:7] = state[:, ORIGIN_X : ORIGIN_Y + 1]
    count_goals = self.terrain.goal_count
    state[:, ROUTE : ROUTE + count_goals] = self.terrain.sample_route(count)
    state[:, ROUTE + count_goals :] = self.sample_walk_speed(
      count * count_goals
    ).reshape(count, count_goals)
    state[:, YAW] = self.navigation(state, state[:, YAW])[0]
    return state

  def advance(self, state):
    cfg = self.cfg
    state = state.detach()
    _, speed, turning, error = self.navigation(state, state[:, YAW])
    speed = torch.where(turning, speed.clamp(max=cfg.max_turn_speed), speed)
    target = torch.stack(
      (speed, torch.zeros_like(speed), torch.where(turning, 2 * error, 0.0)), -1
    )
    velocity = torch.stack(
      (state[:, SPEED], torch.zeros_like(speed), state[:, TURN]), -1
    )
    velocity = slew_velocity(velocity, target, cfg)
    following = state.clone()
    following[:, AGE] += 1
    following[:, SPEED], following[:, TURN] = velocity[:, 0], velocity[:, 2]
    speed = state[:, SPEED].clamp_min(cfg.walking_speed[0])
    rate = speed * (
      self.slow_cadence
      + self.stride_weight(speed) * (self.fast_cadence - self.slow_cadence)
    )
    following[:, RATE] = rate
    following[:, FRAME] = self.cycle_first + (
      state[:, FRAME] - self.cycle_first + rate * state[:, BLEND]
    ).remainder(self.period)
    following[:, BLEND] += ((state[:, SPEED] > 0).float() - state[:, BLEND]).clamp(
      -cfg.dt / cfg.walk_transition_seconds, cfg.dt / cfg.walk_transition_seconds
    )
    angle = state[:, TURN] * cfg.dt
    distance = state[:, SPEED] * cfg.dt * sin_over_x(angle / 2)
    direction = state[:, YAW] + angle / 2
    following[:, ORIGIN_X] += distance * direction.cos()
    following[:, ORIGIN_Y] += distance * direction.sin()
    following[:, YAW] += angle
    return following

  def poses(self, state, ticks):
    time = ticks[None] * self.cfg.dt
    rate = state[:, RATE, None]
    phase = (
      state[:, FRAME, None] - self.cycle_first + rate * state[:, BLEND, None] * ticks
    )
    blend = state[:, BLEND, None].expand_as(phase)
    joints = self.gait(self.cycle_joints, phase, state[:, SPEED])
    joints = torch.lerp(self.standing[7:], joints, blend[..., None])
    tilt = torch.nn.functional.normalize(
      self.gait(self.cycle_rotation, phase, state[:, SPEED]), dim=-1
    )
    base = self.standing[3:7].expand_as(tilt)
    base = torch.where((base * tilt).sum(-1, keepdim=True) < 0, -base, base)
    tilt = torch.nn.functional.normalize(
      torch.lerp(base, tilt, blend[..., None]), dim=-1
    )
    angle = state[:, TURN, None] * time
    distance = state[:, SPEED, None] * time * sin_over_x(angle / 2)
    direction = state[:, YAW, None] + angle / 2
    xy = state[:, None, ORIGIN_X : ORIGIN_Y + 1] + torch.stack(
      (distance * direction.cos(), distance * direction.sin()), -1
    )
    height = self.gait(self.cycle_height, phase, state[:, SPEED])
    height = torch.lerp(self.standing[2], height, blend) + self.terrain.height(xy)
    return (
      torch.cat((xy, height[..., None]), -1),
      quat_mul(yaw_rotation(state[:, YAW, None] + angle), tilt),
      joints,
    )

  def reference(self, state, ticks):
    position, rotation, joints = self.poses(state, ticks)
    next_position, next_rotation, next_joints = self.poses(self.advance(state), ticks)
    delta = quat_mul(next_rotation, quat_inv(rotation))
    delta = torch.where(delta[..., :1] < 0, -delta, delta)
    norm = delta[..., 1:].norm(dim=-1, keepdim=True).clamp_min(1e-8)
    angular = (
      delta[..., 1:] * (2 * torch.atan2(norm, delta[..., :1]) / norm) / self.cfg.dt
    )
    return (
      position,
      rotation,
      joints,
      (next_position - position) / self.cfg.dt,
      angular,
      (next_joints - joints) / self.cfg.dt,
    )

  def reference_lengths(self, state):
    lengths = self.gait(
      self.cycle_lengths, state[:, FRAME] - self.cycle_first, state[:, SPEED]
    )
    return torch.lerp(self.standing_lengths, lengths, state[:, BLEND, None])

  def operator_command(self, state, root_quat):
    yaw = heading(root_quat)
    bearing, speed, turning, _ = self.navigation(state, yaw)
    return walking_command(speed, turning, bearing, yaw)

  def progress_velocity(self, state):
    velocity = self.reference(state, state.new_ones(1))[3][:, 0, :2]
    _, _, turning, _ = self.navigation(state, state[:, YAW])
    return velocity, turning

  def reward_targets(self, state):
    following = self.advance(state)
    phase, blend = following[:, FRAME] - self.cycle_first, following[:, BLEND]
    pos, quat, joints, linear, angular, joint_vel = (
      value[:, 0] for value in self.reference(following, state.new_zeros(1))
    )
    feet = self.gait(self.cycle_feet, phase, following[:, SPEED])
    # Blend from the same standing feet used to initialize the physical robot.
    standing_feet = self.standing_feet.expand_as(feet)
    feet = torch.lerp(standing_feet, feet, blend[:, None, None])
    contacts = self.gait(self.cycle_contacts, phase, following[:, SPEED], contacts=True)
    contacts = torch.lerp(torch.ones_like(contacts), contacts, blend[:, None])
    speed = following[:, SPEED]
    _, _, turning, _ = self.navigation(state, state[:, YAW])
    target, _ = self.route(state)
    distance_before = (target - state[:, ORIGIN_X : ORIGIN_Y + 1]).norm(dim=-1)
    return (
      joints,
      quat,
      pos[:, 2],
      feet,
      contacts,
      speed,
      following[:, YAW],
      following[:, TURN],
      speed,
      joint_vel,
      linear,
      angular,
      turning,
      (speed > 0) & ~turning,
      target,
      distance_before,
      (state[:, TARGET] < self.terrain.goal_count).float()
      + (state[:, TARGET] == self.terrain.goal_count - 1).float(),
    )
