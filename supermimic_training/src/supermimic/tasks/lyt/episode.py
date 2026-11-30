import math

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_inv, quat_mul

from supermimic.representations import NUM_GOAL_FRAMES, _assemble_goal

from .robot import FEET, build_model

SPEED, TURN, INDEX, HOLD, STAND, PHASE, BLEND, HEADING, X, Y, AGE = range(11)
PREVIOUS_X, PREVIOUS_Y, DISTANCE, TARGET_DISTANCE, PROGRESS_STEPS, STALLED = range(
  11, 17
)
SCHEDULE = 17


def yaw_rotation(angle):
  zero = torch.zeros_like(angle)
  return torch.stack(((angle / 2).cos(), zero, zero, (angle / 2).sin()), -1)


def cubic_interpolation(before, current, following, after, fraction):
  squared, cubed = fraction.square(), fraction.pow(3)
  return (
    (2 * cubed - 3 * squared + 1) * current
    + (cubed - 2 * squared + fraction) * (following - before) / 2
    + (-2 * cubed + 3 * squared) * following
    + (cubed - squared) * (after - current) / 2
  )


def sample_cycle(table, phase):
  period = table.shape[0]
  index = phase.floor().long().remainder(period)
  fraction = phase - phase.floor()
  for _ in range(table.ndim - 1):
    fraction = fraction[..., None]
  return cubic_interpolation(
    table[(index - 1) % period],
    table[index],
    table[(index + 1) % period],
    table[(index + 2) % period],
    fraction,
  )


def sin_over_x(angle):
  small = angle.abs() < 1e-4
  denominator = torch.where(small, torch.ones_like(angle), angle)
  return torch.where(small, 1 - angle.square() / 6, angle.sin() / denominator)


def limit_velocity(target, cfg):
  speed, turn = target[..., 0], target[..., 2]
  turn = torch.where(speed > 0, turn, 0.0)
  speed = torch.where(turn != 0, speed.clamp(max=cfg.max_turn_speed), speed)
  limit = cfg.yaw_rate * (speed / cfg.max_turn_speed).clamp(0, 1)
  return torch.stack((speed, torch.zeros_like(speed), turn.clamp(-limit, limit)), -1)


def slew_velocity(current, target, cfg):
  target = limit_velocity(target, cfg)
  speed, turn = current[:, 0], current[:, 2]
  goal_speed, goal_turn = target[:, 0], target[:, 2]
  speed_target = torch.where(
    turn != 0, goal_speed.clamp(max=cfg.max_turn_speed), goal_speed
  )
  speed_delta, turn_delta = cfg.acceleration * cfg.dt, cfg.yaw_acceleration * cfg.dt
  next_speed = speed + (speed_target - speed).clamp(-speed_delta, speed_delta)
  next_speed = torch.where(
    (speed_target - speed).abs() <= speed_delta, speed_target, next_speed
  )
  next_speed = torch.where(
    (speed < cfg.walking_speed[0]) & (goal_speed > 0),
    torch.minimum(goal_speed, torch.full_like(goal_speed, cfg.walking_speed[0])),
    next_speed,
  )
  turn_target = torch.where(next_speed <= cfg.max_turn_speed, goal_turn, 0.0)
  next_turn = turn + (turn_target - turn).clamp(-turn_delta, turn_delta)
  next_turn = torch.where(
    (turn_target - turn).abs() <= turn_delta, turn_target, next_turn
  )
  limit = cfg.yaw_rate * (next_speed / cfg.max_turn_speed).clamp(0, 1)
  return torch.stack(
    (next_speed, torch.zeros_like(speed), next_turn.clamp(-limit, limit)), -1
  )


def ground_height(model, data, pose):
  data.qpos[:] = pose
  mujoco.mj_kinematics(model, data)
  floor = model.geom("floor").id
  distances = [
    mujoco.mj_geomDistance(model, data, floor, model.geom(name).id, 1.0, None)
    for foot in FEET
    for name in foot
  ]
  return pose[2] - min(distances), np.asarray(distances).reshape(2, 2).min(1)


def standing_configuration(model):
  pose = model.qpos0.copy()
  for kind, child, parent, coefficients in zip(
    model.eq_type, model.eq_obj1id, model.eq_obj2id, model.eq_data, strict=True
  ):
    if kind == mujoco.mjtEq.mjEQ_JOINT and parent >= 0:
      pose[model.jnt_qposadr[child]] = np.polynomial.polynomial.polyval(
        pose[model.jnt_qposadr[parent]], coefficients[:5]
      )
  pose[2], _ = ground_height(model, mujoco.MjData(model), pose)
  return pose


class ReferenceEpisode:
  age_index = AGE
  frame_index = PHASE
  stalled_index = STALLED

  def age(self, state):
    return state[:, self.age_index]

  def frames(self, state):
    return state[:, self.frame_index].long()

  def stalled(self, state):
    return state[:, self.stalled_index]

  def finished(self, state):
    return self.age(state) + 1 >= self.cfg.episode_steps

  def body_state(self, state):
    ticks = torch.zeros(1, device=state.device)
    return self.motion.fk(*(value[:, 0] for value in self.reference(state, ticks)))

  def configure_tendons(self, model):
    low, high = model.actuator_ctrlrange.T
    self.tendon_mid = torch.tensor(
      (low + high) / 2, device=self.device, dtype=torch.float32
    )
    self.tendon_half = torch.tensor(
      (high - low) / 2, device=self.device, dtype=torch.float32
    )
    self.velocity_offset = torch.tensor(
      -model.actuator_biasprm[:, 2] / model.actuator_gainprm[:, 0],
      device=self.device,
      dtype=torch.float32,
    )

  def control_baseline(self, state):
    following = self.advance(state)
    after = self.advance(following)
    current_lengths = self.reference_lengths(state)
    next_lengths = self.reference_lengths(following)
    velocity = (self.reference_lengths(after) - current_lengths) / (2 * self.cfg.dt)
    return (
      next_lengths + self.velocity_offset * velocity - self.tendon_mid
    ) / self.tendon_half

  def goal(self, state, aux_state):
    ticks = torch.arange(NUM_GOAL_FRAMES, device=state.device) * max(
      1, round(0.1 / self.cfg.dt)
    )
    position, rotation, joints, _, _, velocity = self.reference(state, ticks)
    content = torch.cat((joints, velocity), -1).flatten(1)
    wm_goal, actor_goal = _assemble_goal(
      content, aux_state[:, :3], aux_state[:, 3:7], position, rotation
    )
    baseline = self.control_baseline(state)
    return (
      torch.cat(
        (wm_goal, baseline, state[:, : self.state_scale.numel()] / self.state_scale), -1
      ),
      torch.cat((actor_goal, baseline), -1),
    )


class WalkingEpisode(ReferenceEpisode):
  """One reference gait driven by independent speed and turning commands."""

  def __init__(self, cfg, motion):
    self.cfg, self.motion = cfg, motion
    self.device = motion.joint_pos.device
    if len(motion.motion_ends) != 1:
      raise ValueError("Residual walking requires a single looping reference clip")
    self.schedule_length = (
      math.ceil(cfg.episode_steps * cfg.dt / cfg.command_hold_seconds[0]) + 1
    )
    self.state_dim = SCHEDULE + 3 * self.schedule_length
    # The looping source repeats its first pose at the final frame.
    self.cycle_joints = motion.joint_pos[:-1]
    rotation = motion.root_quat_w[:-1]
    translation = motion.root_pos_w[-1] - motion.root_pos_w[0]
    initial_heading = yaw_rotation(
      torch.atan2(translation[1], translation[0]).reshape(1)
    )
    self.cycle_quat = quat_mul(quat_inv(initial_heading).expand_as(rotation), rotation)
    self.cycle_quat = torch.where(
      self.cycle_quat[:, :1] < 0, -self.cycle_quat, self.cycle_quat
    )
    self.period = len(self.cycle_joints)
    root = quat_apply_inverse(
      initial_heading.expand(len(motion.root_pos_w), -1),
      motion.root_pos_w - motion.root_pos_w[:1],
    )
    self.reference_speed = float(root[-1, 0] / (self.period * cfg.dt))
    fraction = torch.arange(self.period, device=self.device) / self.period
    self.root_offsets = root[:-1, :2] - fraction[:, None] * root[-1:, :2]
    if not math.isfinite(self.reference_speed) or self.reference_speed <= 0:
      raise ValueError("Walking reference requires positive mean horizontal speed")
    route = cfg.walking_speed[1] * cfg.episode_steps * cfg.dt
    progress_distance = (
      cfg.walking_speed[1] * cfg.forward_progress_window_steps * cfg.dt
    )
    self.state_scale = torch.tensor(
      [
        cfg.walking_speed[1],
        cfg.yaw_rate,
        self.schedule_length,
        cfg.command_hold_seconds[1],
        max(1, math.ceil(cfg.stand_seconds / cfg.dt)),
        self.period,
        1,
        math.pi + cfg.yaw_rate * cfg.episode_steps * cfg.dt,
        route,
        route,
        cfg.episode_steps,
        route,
        route,
        progress_distance,
        progress_distance,
        cfg.forward_progress_window_steps,
        1,
      ]
      + [cfg.walking_speed[1], cfg.yaw_rate, cfg.command_hold_seconds[1]]
      * self.schedule_length,
      device=self.device,
      dtype=torch.float32,
    )
    model = build_model(cfg)
    self.configure_tendons(model)
    standing = standing_configuration(model)
    self.standing = torch.tensor(standing, device=self.device, dtype=torch.float32)
    data = mujoco.MjData(model)
    root = model.body("pelvis").id
    foot_bodies = [model.body(name).id for foot in FEET for name in foot]
    points = model.body_geomadr[foot_bodies]
    joints, rotations = self.cycle_joints.cpu().numpy(), self.cycle_quat.cpu().numpy()
    heights, feet, contacts, tendon_lengths = [], [], [], []
    for blend in np.linspace(0, 1, 61):
      row, local_feet, support, lengths = [], [], [], []
      for joint, rotation in zip(joints, rotations, strict=True):
        pose = standing.copy()
        pose[7:] += blend * (joint - standing[7:])
        base = standing[3:7]
        if np.dot(base, rotation) < 0:
          base = -base
        pose[3:7] = (1 - blend) * base + blend * rotation
        pose[3:7] /= np.linalg.norm(pose[3:7])
        height, distances = ground_height(model, data, pose)
        row.append(height)
        local_feet.append(
          (data.geom_xpos[points] - data.xpos[root]) @ data.xmat[root].reshape(3, 3)
        )
        support.append(distances - distances.min() <= 0.002)
        mujoco.mj_tendon(model, data)
        lengths.append(data.ten_length[model.actuator_trnid[:, 0]].copy())
      heights.append(row)
      feet.append(local_feet)
      contacts.append(support)
      tendon_lengths.append(lengths)
    self.tendon_lengths = torch.tensor(
      np.asarray(tendon_lengths), device=self.device, dtype=torch.float32
    )
    self.heights = torch.tensor(
      np.asarray(heights), device=self.device, dtype=torch.float32
    )
    self.feet = torch.tensor(np.asarray(feet), device=self.device, dtype=torch.float32)
    self.contacts = torch.tensor(
      np.asarray(contacts), device=self.device, dtype=torch.float32
    )
    both = np.asarray(contacts[-1]).all(-1)
    centers = []
    for start in np.flatnonzero(both & ~np.roll(both, 1)):
      length = 1
      while length < self.period and both[(start + length) % self.period]:
        length += 1
      centers.append((start + (length - 1) / 2) % self.period)
    if not centers:
      raise ValueError(
        "Walking reference requires alternating single and double support"
      )
    self.stop_phases = torch.tensor(centers, device=self.device, dtype=torch.float32)
    self.start_phase = float(round(centers[0]) % self.period)
    data.qpos[:] = standing
    mujoco.mj_kinematics(model, data)
    local_feet = (data.geom_xpos[points] - data.xpos[root]) @ data.xmat[root].reshape(
      3, 3
    )
    self.turn_radius = float(np.linalg.norm(local_feet[:, :2], axis=-1).max())
    for name in ("advance", "progress", "body_state", "goal", "reward_targets"):
      setattr(
        self,
        name,
        torch.compile(
          getattr(self, name), dynamic=True, disable=self.device.type != "cuda"
        ),
      )

  def sample(self, count):
    cfg = self.cfg
    shape = (count, self.schedule_length)
    speed = torch.empty(shape, device=self.device).uniform_(*cfg.walking_speed)
    choice = torch.rand(shape, device=self.device)
    speed = torch.where(choice < 0.125, cfg.walking_speed[0], speed)
    speed = torch.where(
      (choice >= 0.125) & (choice < 0.25), cfg.walking_speed[1], speed
    )
    # Match AMP: every walking hold is followed by braking and a standing hold.
    first_walk = torch.rand((count, 1), device=self.device) >= 0.2
    moving = (
      torch.arange(self.schedule_length, device=self.device) % 2 == 0
    ) == first_walk
    speed = torch.where(moving, speed, 0.0)
    turn = torch.empty(shape, device=self.device).uniform_(-cfg.yaw_rate, cfg.yaw_rate)
    choice = torch.rand(shape, device=self.device)
    turn = torch.where(choice < 0.4, 0.0, turn)
    turn = torch.where((choice >= 0.4) & (choice < 0.5), -cfg.yaw_rate, turn)
    turn = torch.where((choice >= 0.5) & (choice < 0.6), cfg.yaw_rate, turn)
    targets = limit_velocity(
      torch.stack((speed, torch.zeros_like(speed), turn), -1), cfg
    )
    hold = torch.empty(shape, device=self.device).uniform_(*cfg.command_hold_seconds)
    state = torch.zeros((count, self.state_dim), device=self.device)
    state[:, SCHEDULE:] = torch.stack(
      (targets[..., 0], targets[..., 2], hold), -1
    ).flatten(1)
    state[:, HOLD] = hold[:, 0]
    state[:, STAND] = math.ceil(cfg.stand_seconds / cfg.dt)
    state[:, PHASE] = self.start_phase
    state[:, HEADING].uniform_(-math.pi, math.pi)
    return state

  def target(self, state):
    return self.target_at(state, state[:, INDEX])

  def target_at(self, state, index):
    schedule = state[:, SCHEDULE:].reshape(-1, self.schedule_length, 3)
    index = index.long()[:, None, None].expand(-1, 1, 3)
    return schedule.gather(1, index)[:, 0]

  def command(self, state):
    return torch.stack(
      (state[:, SPEED], torch.zeros_like(state[:, SPEED]), state[:, TURN]), -1
    )

  def set_velocity(self, state, velocity, target):
    target = limit_velocity(target, self.cfg)
    starting = (state[:, SPEED] <= 0) & (velocity[:, 0] > 0)
    phase = torch.where(starting, self.start_phase, state[:, PHASE])
    zero = torch.zeros_like(phase)
    hold = torch.full_like(phase, 1e9)
    prefix = torch.cat(
      (
        torch.stack(
          (velocity[:, 0], velocity[:, 2], zero, hold, state[:, STAND], phase), -1
        ),
        state[:, BLEND:SCHEDULE],
      ),
      -1,
    )
    schedule = torch.stack((target[:, 0], target[:, 2], hold), -1)
    schedule = schedule[:, None].expand(-1, self.schedule_length, -1).flatten(1)
    return torch.cat((prefix, schedule), -1)

  def gait_rate(self, state):
    speed, turn = state[:, SPEED], state[:, TURN]
    gait = (speed.square() + (turn * self.turn_radius).square()).sqrt()
    return (
      torch.where(gait > 0, gait.clamp(min=0.6) / self.reference_speed, 0.0)
      * state[:, BLEND]
    )

  def phase_step(self, state):
    speed, blend = state[:, SPEED], state[:, BLEND]
    rate = self.gait_rate(state)
    delta = self.cfg.acceleration * self.cfg.dt
    ticks = (speed / delta).ceil()
    fast = ((speed - 0.6).clamp_min(0) / delta).ceil()
    distance = (
      (fast * speed - delta * fast * (fast - 1) / 2 + (ticks - fast) * 0.6)
      / self.reference_speed
      * blend
    )
    projected = state[:, PHASE] + distance
    errors = (
      self.stop_phases[None] - projected[:, None] + self.period / 2
    ) % self.period - self.period / 2
    correction = errors.gather(1, errors.abs().argmin(-1, keepdim=True))[:, 0]
    stopping = (self.target(state)[:, 0] <= 0) & (speed > 0) & (speed <= 0.6)
    return torch.where(
      stopping, rate * (1 + correction / distance.clamp_min(1e-6)).clamp_min(0), rate
    )

  def advance(self, state):
    cfg, dt = self.cfg, self.cfg.dt
    state = state.detach()
    speed, turn = state[:, SPEED], state[:, TURN]
    starting = state[:, STAND] > 1
    due = (state[:, HOLD] <= 0) & ~starting
    index = (state[:, INDEX] + due).clamp(max=self.schedule_length - 1)
    goal_speed, goal_turn, duration = self.target_at(state, index).unbind(-1)
    target = torch.stack((goal_speed, torch.zeros_like(goal_speed), goal_turn), -1)
    velocity = slew_velocity(self.command(state), target, cfg)
    next_speed = torch.where(starting, 0.0, velocity[:, 0])
    next_turn = torch.where(starting, 0.0, velocity[:, 2])
    reached = (next_speed == goal_speed) & (next_turn == goal_turn)
    hold = torch.where(due, duration, state[:, HOLD]) - (reached & ~starting) * dt
    stand = (state[:, STAND] - 1).clamp_min(0)
    direction = state[:, HEADING] + 0.5 * turn * dt
    distance = speed * dt * sin_over_x(turn * dt / 2)
    x, y = (
      state[:, X] + distance * direction.cos(),
      state[:, Y] + distance * direction.sin(),
    )
    heading = state[:, HEADING] + turn * dt
    phase = (state[:, PHASE] + self.phase_step(state)) % self.period
    blend_delta = dt / cfg.walk_transition_seconds
    blend = state[:, BLEND] + ((speed > 0).float() - state[:, BLEND]).clamp(
      -blend_delta, blend_delta
    )
    phase = torch.where(
      (state[:, BLEND] <= 0) & (next_speed > 0), self.start_phase, phase
    )
    commands = torch.stack(
      (
        next_speed,
        next_turn,
        index,
        hold,
        stand,
        phase,
        blend,
        heading,
        x,
        y,
        state[:, AGE] + 1,
      ),
      -1,
    )
    return torch.cat((commands, state[:, PREVIOUS_X:]), -1)

  def progress(self, state, position, soft=False):
    cfg = self.cfg
    speed, turn = state[:, SPEED], state[:, TURN]
    goal = self.target(state)[:, 0]
    active = (
      (state[:, STAND] <= 0)
      & (goal > 0)
      & (speed > 0)
      & ((speed >= goal) | (speed >= 0.6))
      & (state[:, BLEND] >= 1)
    )
    heading = state[:, HEADING] + 0.5 * turn * cfg.dt
    direction = torch.stack((heading.cos(), heading.sin()), -1)
    previous = state[:, PREVIOUS_X : PREVIOUS_Y + 1]
    distance = torch.where(
      active, state[:, DISTANCE] + ((position - previous) * direction).sum(-1), 0.0
    )
    commanded = torch.where(active, state[:, TARGET_DISTANCE] + speed * cfg.dt, 0.0)
    steps = torch.where(active, state[:, PROGRESS_STEPS] + 1, 0.0)
    complete = steps >= cfg.forward_progress_window_steps
    elapsed = steps.clamp_min(1) * cfg.dt
    minimum = (0.5 * commanded / elapsed).clamp(max=cfg.min_forward_progress_speed)
    error = minimum - distance / elapsed
    failure = torch.sigmoid(error / 0.01) if soft else (error > 0).float()
    progress = torch.stack(
      (
        torch.where(complete, 0.0, distance),
        torch.where(complete, 0.0, commanded),
        torch.where(complete, 0.0, steps),
        torch.where(complete, failure, 0.0),
      ),
      -1,
    )
    return torch.cat(
      (state[:, :PREVIOUS_X], position, progress, state[:, SCHEDULE:]), -1
    )

  def sample_table(self, table, amplitude, phase, smooth=True):
    row = amplitude * (table.shape[0] - 1)
    lower, frame = row.long(), phase.long().remainder(self.period)
    upper, following = (
      (lower + 1).clamp(max=table.shape[0] - 1),
      (frame + 1) % self.period,
    )
    row_fraction, phase_fraction = row - lower, phase - phase.floor()
    for _ in range(table.ndim - 2):
      row_fraction, phase_fraction = row_fraction[..., None], phase_fraction[..., None]

    def sample(row):
      if not smooth:
        return torch.lerp(table[row, frame], table[row, following], phase_fraction)
      return cubic_interpolation(
        table[row, (frame - 1) % self.period],
        table[row, frame],
        table[row, following],
        table[row, (frame + 2) % self.period],
        phase_fraction,
      )

    low, high = sample(lower), sample(upper)
    return torch.lerp(low, high, row_fraction)

  def gait_pose(self, phase, amplitude):
    joints = sample_cycle(self.cycle_joints, phase)
    joints = torch.lerp(self.standing[7:], joints, amplitude[..., None])
    rotation = sample_cycle(self.cycle_quat, phase)
    base = self.standing[3:7].expand_as(rotation)
    base = torch.where((base * rotation).sum(-1, keepdim=True) < 0, -base, base)
    rotation = torch.nn.functional.normalize(
      torch.lerp(base, rotation, amplitude[..., None]), dim=-1
    )
    return joints, rotation, self.sample_table(self.heights, amplitude, phase)

  def reference_lengths(self, state):
    gait = (
      state[:, SPEED].square() + (state[:, TURN] * self.turn_radius).square()
    ).sqrt()
    amplitude = (gait / 0.6).clamp(0, 1) * state[:, BLEND]
    return self.sample_table(self.tendon_lengths, amplitude, state[:, PHASE])

  def poses(self, state, ticks):
    state = state.detach()
    speed, turn = state[:, SPEED, None], state[:, TURN, None]
    time = ticks[None] * self.cfg.dt
    phase = (
      state[:, PHASE, None] + self.phase_step(state)[:, None] * ticks[None]
    ) % self.period
    blend_delta = time / self.cfg.walk_transition_seconds
    blend = state[:, BLEND, None] + ((speed > 0).float() - state[:, BLEND, None]).clamp(
      -blend_delta, blend_delta
    )
    gait = (speed.square() + (turn * self.turn_radius).square()).sqrt()
    amplitude = (gait / 0.6).clamp(0, 1) * blend
    joints, tilt, height = self.gait_pose(phase, amplitude)
    angle = turn * time
    distance = speed * time * sin_over_x(angle / 2)
    direction = state[:, HEADING, None] + angle / 2
    position = torch.stack(
      (
        state[:, X, None] + distance * direction.cos(),
        state[:, Y, None] + distance * direction.sin(),
        height,
      ),
      -1,
    )
    offset = sample_cycle(self.root_offsets, phase) * amplitude[..., None]
    heading = state[:, HEADING, None] + angle
    position = position + torch.stack(
      (
        heading.cos() * offset[..., 0] - heading.sin() * offset[..., 1],
        heading.sin() * offset[..., 0] + heading.cos() * offset[..., 1],
        torch.zeros_like(heading),
      ),
      -1,
    )
    rotation = quat_mul(yaw_rotation(state[:, HEADING, None] + angle), tilt)
    return position, rotation, joints

  def reward_targets(self, state):
    following = self.advance(state)
    speed, turn, blend = following[:, SPEED], following[:, TURN], following[:, BLEND]
    gait = (speed.square() + (turn * self.turn_radius).square()).sqrt()
    amplitude = (gait / 0.6).clamp(0, 1) * blend
    position, rotation, joints, linear, angular, joint_vel = (
      value[:, 0]
      for value in self.reference(following, torch.zeros(1, device=self.device))
    )
    heading = following[:, HEADING]
    direction = torch.stack((heading.cos(), heading.sin()), -1)
    return (
      joints,
      rotation,
      position[:, 2],
      self.sample_table(self.feet, amplitude, following[:, PHASE]),
      self.sample_table(self.contacts, amplitude, following[:, PHASE], smooth=False),
      (linear[:, :2] * direction).sum(-1),
      heading,
      turn,
      speed,
      joint_vel,
      linear,
      angular,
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
