import math

import torch

from supermimic.representations import NUM_GOAL_FRAMES

from .motion_episode import (
  AGE,
  FRAME,
  ORIGIN_X,
  ORIGIN_Y,
  PREVIOUS_X,
  PREVIOUS_Y,
  RATE,
  STOP_WALKS,
  TURN_ANGLES,
)
from .motion_sequence import MotionSequence, rotate_xy
from .policy import heading
from .terrain import TerrainGeometry

YAW, POSITION_X, POSITION_Y, HEADING, START_TICK, PLAYBACK, TARGET = range(11, 18)
ROUTE = 18


class TerrainEpisode(MotionSequence):
  """Recorded motion sequences directed through the six terrain targets."""

  target_index = TARGET

  def __init__(self, cfg, motion):
    super().__init__(cfg, motion)
    self.terrain = TerrainGeometry(cfg.terrain, self.device)
    self.state_dim = ROUTE + 2 * self.terrain.goal_count
    scale = torch.ones(self.state_dim, device=self.device)
    scale[: len(self.state_scale)] = self.state_scale
    scale[YAW] = math.pi + cfg.yaw_rate * cfg.episode_steps * cfg.dt
    scale[POSITION_X : POSITION_Y + 1] = self.terrain.extent.max()
    scale[HEADING] = math.pi
    scale[START_TICK] = cfg.episode_steps
    scale[PLAYBACK] = cfg.walking_speed[1] / self.clip_speed[self.straight_clips].min()
    scale[TARGET : ROUTE + self.terrain.goal_count] = self.terrain.goal_count
    scale[ROUTE + self.terrain.goal_count :] = cfg.walking_speed[1]
    self.state_scale = scale
    self.navigation_clips = self.starts.new_tensor(
      [self.walk_clip, *[motion.motion_names.index(name) for name in TURN_ANGLES]]
    )
    self.stop_clips = self.starts.new_tensor(
      [motion.motion_names.index(name) for name in STOP_WALKS]
    )
    horizon = (NUM_GOAL_FRAMES - 1) * max(1, round(0.1 / cfg.dt))
    self.lookahead_segments = 1 + math.ceil(horizon / self.shortest_segment)

  def entry_clips(self, allowed):
    return [
      clip
      for clip, name in enumerate(self.motion.motion_names)
      if name in TURN_ANGLES or bool(self.straight_clips[clip])
    ]

  def route(self, state):
    index = state[:, TARGET].long().clamp_max(self.terrain.goal_count - 1)
    ids = state[:, ROUTE : ROUTE + self.terrain.goal_count].gather(1, index[:, None])
    speeds = state[:, ROUTE + self.terrain.goal_count :].gather(1, index[:, None])
    return self.terrain.centers[ids[:, 0].long()], speeds[:, 0]

  def goals_reached(self, state, xy):
    target, _ = self.route(state)
    return (state[:, TARGET] + self.terrain.reached(xy, target)).clamp_max(
      self.terrain.goal_count
    )

  def route_complete(self, state, xy):
    return self.goals_reached(state, xy) == self.terrain.goal_count

  def finished(self, state):
    return super().finished(state) | (state[:, TARGET] >= self.terrain.goal_count)

  def synchronize(self, state, aux):
    state = state.detach().clone()
    state[:, POSITION_X : POSITION_Y + 1] = aux[:, :2].detach()
    state[:, HEADING] = heading(aux[:, 3:7]).detach()
    state[:, TARGET] = self.goals_reached(state, aux[:, :2].detach())
    return state

  def sample(self, count, clip=None, random_start=True, walk_speed=None):
    state, current, first, speed, tick, _, _ = self.sample_start(
      count, clip, walk_speed
    )
    goals = self.terrain.goal_count
    state[:, ROUTE : ROUTE + goals] = self.terrain.sample_route(count)
    state[:, ROUTE + goals :] = self.sample_walk_speed(count * goals).reshape(
      count, goals
    )
    state[:, ROUTE + goals] = speed
    xy = self.terrain.sample_start(count)
    target, _ = self.route(state)
    delta = target - xy
    yaw = torch.atan2(delta[:, 1], delta[:, 0]) - self.entry_heading[current]
    state[:, YAW] = yaw
    state[:, HEADING] = self.entry_heading[current] + yaw
    state[:, POSITION_X : POSITION_Y + 1] = xy
    state[:, PREVIOUS_X : PREVIOUS_Y + 1] = xy
    state[:, ORIGIN_X : ORIGIN_Y + 1] = (
      rotate_xy(self.motion.root_pos_w[first, :2], yaw) - xy
    )
    state[:, START_TICK] = tick
    state[:, PLAYBACK] = self.playback_rate(current, speed)
    state[:, RATE] = torch.where(tick > 0, 0.0, state[:, PLAYBACK])
    return state

  def next_clip(self, current, xy, yaw, target, speed):
    delta = target - xy
    error = torch.atan2(delta[..., 1], delta[..., 0]) - yaw
    error = torch.atan2(error.sin(), error.cos())
    angles = self.turn_angles[self.navigation_clips]
    nearest = (error[..., None] - angles).abs().argmin(-1)
    following = self.select_walk(self.navigation_clips[nearest], speed)
    walk = self.select_walk(torch.full_like(current, self.walk_clip), speed)
    following = torch.where(current == self.start_clip, walk, following)
    stopped = (current[..., None] == self.stop_clips).any(-1)
    return torch.where(stopped, self.start_clip, following)

  def cursor(self, state, ticks):
    time = state[:, AGE, None] + ticks
    first = state[:, FRAME, None].expand_as(time)
    current = torch.searchsorted(self.ends, first.long().contiguous(), right=True)
    rate = state[:, PLAYBACK, None].expand_as(time)
    yaw = state[:, YAW, None].expand_as(time)
    origin = state[:, None, ORIGIN_X : ORIGIN_Y + 1].expand(*time.shape, 2)
    start = torch.maximum(state[:, AGE], state[:, START_TICK])[:, None]
    last = self.ends[current] - 1
    end = start + ((last - first) / rate).ceil() + 1
    frame = (first + (time - start).clamp_min(0) * rate).minimum(last)

    left, right, fraction = self.indices(state[:, FRAME])
    position = torch.lerp(
      self.motion.root_pos_w[left, :2], self.motion.root_pos_w[right, :2], fraction
    )
    # Use measured tracking error when steering from a predicted clip endpoint.
    offset = state[:, POSITION_X : POSITION_Y + 1] - (
      rotate_xy(position, state[:, YAW]) - state[:, ORIGIN_X : ORIGIN_Y + 1]
    )
    heading_offset = state[:, HEADING] - self.heading[left] - state[:, YAW]
    target, speed = self.route(state)
    # Future goals cross clip boundaries with the same entry poses and alignment.
    for _ in range(self.lookahead_segments):
      endpoint = rotate_xy(self.motion.root_pos_w[last, :2], yaw) - origin
      following = self.next_clip(
        current,
        endpoint + offset[:, None],
        self.heading[last] + yaw + heading_offset[:, None],
        target[:, None],
        speed[:, None],
      )
      next_first, next_yaw, next_origin = self.join_clips(
        current, following, yaw, origin
      )
      next_rate = self.playback_rate(following, speed[:, None])
      next_last = self.ends[following] - 1
      switch = time >= end
      next_frame = (next_first + (time - end).clamp_min(0) * next_rate).minimum(
        next_last
      )
      frame = torch.where(switch, next_frame, frame)
      yaw = torch.where(switch, next_yaw, yaw)
      origin = torch.where(switch[..., None], next_origin, origin)
      rate = torch.where(switch, next_rate, rate)
      current = torch.where(switch, following, current)
      last = torch.where(switch, next_last, last)
      end = torch.where(
        switch, end + ((next_last - next_first) / next_rate).ceil() + 1, end
      )
    rate = torch.where(time < state[:, START_TICK, None], 0.0, rate)
    return frame, rate, origin, yaw

  def advance(self, state):
    frame, rate, origin, yaw = self.cursor(state, state.new_ones(1))
    following = state.detach().clone()
    following[:, AGE] += 1
    following[:, FRAME], following[:, RATE] = frame[:, 0], rate[:, 0]
    following[:, ORIGIN_X : ORIGIN_Y + 1] = origin[:, 0]
    following[:, YAW] = yaw[:, 0]
    following[:, PLAYBACK] = torch.where(rate[:, 0] > 0, rate[:, 0], state[:, PLAYBACK])
    return following

  def reference(self, state, ticks):
    pos, quat, joints, linear, angular, joint_vel = super().reference(state, ticks)
    height = self.terrain.height(pos[..., :2])
    next_height = self.terrain.height(pos[..., :2] + linear[..., :2] * self.cfg.dt)
    pos = torch.cat((pos[..., :2], pos[..., 2:] + height[..., None]), -1)
    vertical = linear[..., 2:] + ((next_height - height) / self.cfg.dt)[..., None]
    linear = torch.cat((linear[..., :2], vertical), -1)
    return pos, quat, joints, linear, angular, joint_vel
