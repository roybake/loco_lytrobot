"""Flat-ground walking commands. Demonstrations supply reset poses, not reward clocks."""

import math

import torch

from .episode import ReferenceEpisode, launch_steps, slew_velocity
from .policy import flat_policy_command, heading

FRAME, AGE, SPEED, TURN, COURSE, GOAL, INDEX, HOLD, WAIT = range(9)
X, Y, DISTANCE, REQUIRED, TICKS, STALLED = range(9, 15)
PLAN = 15


def wrap(value):
  return torch.atan2(value.sin(), value.cos())


def steer_velocity(speed, turn, course, target, goal, cfg):
  error = wrap(goal - course)
  desired = torch.where(target > 0, (2 * error).clamp(-cfg.yaw_rate, cfg.yaw_rate), 0.0)
  zero = torch.zeros_like(speed)
  return slew_velocity(
    torch.stack((speed, zero, turn), -1),
    torch.stack((target, zero, desired), -1),
    cfg,
  )


class FlatCommandEpisode(ReferenceEpisode):
  age_index, frame_index, stalled_index = AGE, FRAME, STALLED

  def __init__(self, cfg, motion):
    self.cfg, self.motion = cfg, motion
    self.device = motion.joint_pos.device
    self.starts = torch.cat(
      (motion.motion_ends.new_zeros((1,)), motion.motion_ends[:-1])
    )
    self.start_clip = motion.motion_names.index("B1_stand_to_walk")
    walk = motion.motion_names.index("B3_walk")
    start, end = int(self.starts[walk]), int(motion.motion_ends[walk]) - 1
    self.walk_frames = (start, end)
    self.reference_speed = (
      motion.root_pos_w[end, :2] - motion.root_pos_w[start, :2]
    ).norm() / ((end - start) * cfg.dt)
    self.count = 1 + math.ceil(cfg.episode_steps * cfg.dt / cfg.command_hold_seconds[0])
    self.state_dim = PLAN + 3 * self.count

  def sample(self, count, clip=None, random_start=True, walk_speed=None):
    cfg = self.cfg
    shape = (count, self.count)

    def uniform(bounds):
      return torch.empty(shape, device=self.device).uniform_(*bounds)

    speeds = uniform(cfg.walking_speed)
    kind = torch.rand_like(speeds)
    standing = kind < 0.2
    # Uniform sampling almost never holds the minimum speed on a straight course.
    slow_straight = (kind >= 0.2) & (kind < 0.4)
    speeds = torch.where(slow_straight, cfg.walking_speed[0], speeds)
    angles = uniform(cfg.turn_angle_range).deg2rad()
    holds = uniform(cfg.command_hold_seconds)
    s, moving = self.sample_start(speeds[:, 0])
    standing[:, 0] &= ~moving
    speeds = torch.where(standing, 0.0, speeds)
    angles = torch.where(standing | slow_straight, 0.0, angles)
    angles[:, 0] = torch.where(moving, 0.0, angles[:, 0])
    s[:, GOAL] = wrap(s[:, COURSE] + angles[:, 0])
    s[:, HOLD] = holds[:, 0]
    s[:, PLAN:] = torch.stack((speeds, angles, holds), -1).flatten(1)
    return s

  def sample_start(self, speed):
    count = len(speed)
    s = speed.new_zeros((count, self.state_dim))
    frame = torch.randint(*self.walk_frames, (count,), device=self.device)
    moving = torch.rand(count, device=self.device) < 0.5
    frame = torch.where(moving, frame, self.starts[self.start_clip])
    s[:, FRAME] = frame
    s[:, SPEED] = torch.where(moving, speed, 0.0)
    s[:, WAIT] = (~moving) * round(self.cfg.stand_seconds / self.cfg.dt)
    s[:, COURSE] = torch.where(moving, heading(self.motion.root_quat_w[frame]), 0.0)
    return s, moving

  def target(self, s, index):
    schedule = s[:, PLAN:].reshape(-1, self.count, 3)
    return schedule.gather(1, index.long()[:, None, None].expand(-1, 1, 3))[:, 0]

  def requested_speed(self, s):
    return self.target(s, s[:, INDEX])[:, 0]

  def command_target(self, s):
    speed = self.requested_speed(s)
    return torch.where(s[:, WAIT] > 0, 0.0, speed), s[:, TURN] != 0, s[:, GOAL]

  def operator_command(self, s, quat):
    speed, _, goal = self.command_target(s)
    return flat_policy_command(s[:, SPEED], speed, goal - heading(quat))

  def reward_targets(self, s):
    return s[:, SPEED], wrap(s[:, COURSE] + s[:, TURN] * self.cfg.dt), s[:, TURN]

  def goal(self, s, aux):
    target = self.requested_speed(s)[:, None]
    remaining = (1 - s[:, AGE : AGE + 1] / self.cfg.max_episode_steps).clamp_min(0)
    return torch.cat(
      (self.operator_command(s, aux[:, 3:7]), target, s[:, TURN : WAIT + 1], remaining),
      -1,
    ), None

  def next_command(self, s, course, wait):
    due = (s[:, HOLD] <= 0) & (wait == 0)
    index = (s[:, INDEX] + due).clamp_max(self.count - 1)
    target, angle, duration = self.target(s, index).unbind(-1)
    goal = torch.where(due, wrap(course + angle), s[:, GOAL])
    return index, target, goal, torch.where(due, duration, s[:, HOLD])

  def advance(self, s):
    cfg = self.cfg
    speed, course, turn = self.reward_targets(s)
    wait = (s[:, WAIT] - 1).clamp_min(0)
    index, target, goal, hold = self.next_command(s, course, wait)
    velocity = steer_velocity(speed, turn, course, target, goal, cfg)
    speed = torch.where(wait > 0, 0.0, velocity[:, 0])
    turn = torch.where(wait > 0, 0.0, velocity[:, 2])
    if hold is None:
      hold = s[:, HOLD]
    else:
      reached = ((speed - target).abs() < 1e-5) & (
        (target == 0) | (wrap(goal - course).abs() < math.radians(3))
      )
      hold = hold - cfg.dt * (reached & (wait == 0))
    return torch.cat(
      (
        s[:, :1],
        torch.stack((s[:, AGE] + 1, speed, turn, course, goal, index, hold, wait), -1),
        s[:, X:],
      ),
      -1,
    )

  def progress(self, s, xy, soft=False):
    cfg = self.cfg
    speed = s[:, SPEED]
    target = self.requested_speed(s)
    active = (s[:, WAIT] <= 0) & (target > 0) & (speed > 0)
    if cfg.terrain is None:
      active &= speed >= cfg.walking_speed[0]
    angle = s[:, COURSE] + 0.5 * s[:, TURN] * cfg.dt
    direction = torch.stack((angle.cos(), angle.sin()), -1)
    distance = torch.where(
      active, s[:, DISTANCE] + ((xy - s[:, X : Y + 1]) * direction).sum(-1), 0.0
    )
    required = torch.where(active, s[:, REQUIRED] + speed * cfg.dt, 0.0)
    ticks = torch.where(active, s[:, TICKS] + 1, 0.0)
    elapsed = ticks.clamp_min(1) * cfg.dt
    complete = ticks >= cfg.forward_progress_window_steps
    if cfg.terrain is not None:
      complete &= (speed >= cfg.walking_speed[0]) | (ticks >= launch_steps(cfg))
    err = (0.5 * required / elapsed).clamp_max(
      cfg.min_forward_progress_speed
    ) - distance / elapsed
    stalled = (complete & (err > 0)).float()
    if soft:
      prob = complete * torch.sigmoid(err / 0.01)
      stalled = prob + (stalled - prob).detach()
    return torch.cat(
      (
        s[:, :X],
        xy,
        torch.stack(
          (distance * ~complete, required * ~complete, ticks * ~complete, stalled), -1
        ),
        s[:, PLAN:],
      ),
      -1,
    )

  def reference(self, s, ticks):
    frame = self.frames(s)
    values = (
      self.motion.root_pos_w,
      self.motion.root_quat_w,
      self.motion.joint_pos,
      self.motion.root_lin_vel_w,
      self.motion.root_ang_vel_w,
      self.motion.joint_vel,
    )
    pos, *rest = (v[frame, None] for v in values)
    pos = torch.cat((torch.zeros_like(pos[..., :2]), pos[..., 2:]), -1)
    rotation, joints, linear, angular, joint_vel = rest
    rate = s[:, SPEED, None, None] / self.reference_speed
    return pos, rotation, joints, linear * rate, angular * rate, joint_vel * rate
