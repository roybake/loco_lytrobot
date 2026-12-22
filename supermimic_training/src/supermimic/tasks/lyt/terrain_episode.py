import math

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_mul

from .episode import yaw_rotation
from .flat_command import (
  AGE,
  COURSE,
  GOAL,
  HOLD,
  INDEX,
  PLAN,
  WAIT,
  FlatCommandEpisode,
  X,
  Y,
)
from .policy import heading
from .robot import build_model
from .terrain import TerrainGeometry


class TerrainEpisode(FlatCommandEpisode):
  target_index = INDEX

  def __init__(self, cfg, motion):
    super().__init__(cfg, motion)
    self.terrain = TerrainGeometry(cfg.terrain, self.device, build_model(cfg))
    self.speed_offset = PLAN + self.terrain.goal_count
    self.state_dim = self.speed_offset + self.terrain.goal_count
    self.stop_ticks = math.ceil(
      cfg.walking_speed[1] / (cfg.acceleration * cfg.dt)
    ) + math.ceil(cfg.command_hold_seconds[0] / cfg.dt)

  def sample(self, count, clip=None, random_start=True, walk_speed=None):
    goals = self.terrain.goal_count
    speeds = torch.empty((count, goals), device=self.device).uniform_(
      *self.cfg.walking_speed
    )
    # Include the exact speed selected by the keyboard on a fresh start.
    slow = torch.rand_like(speeds[:, 0]) < 0.25
    speeds[:, 0] = torch.where(slow, self.cfg.walking_speed[0], speeds[:, 0])
    state, moving = self.sample_start(speeds[:, 0])
    # Practice both immediate commands after settling and longer stationary holds.
    hold = torch.empty_like(speeds[:, 0]).uniform_(
      self.cfg.stand_seconds, max(self.cfg.stand_seconds, self.cfg.command_hold_seconds[0])
    )
    state[:, WAIT] = (~moving) * (hold / self.cfg.dt).round()
    # Balance uninterrupted routes with braking, holding zero speed, and restarting.
    practice_stop = torch.rand_like(speeds[:, 0]) < 0.5
    stop_at = torch.empty_like(speeds[:, 0]).uniform_(*self.cfg.command_hold_seconds)
    state[:, HOLD] = torch.where(
      practice_stop, state[:, WAIT] * self.cfg.dt + stop_at, -1.0
    )
    state[:, PLAN : self.speed_offset] = self.terrain.sample_route(count)
    state[:, self.speed_offset :] = speeds
    xy = self.terrain.sample_start(count, moving)
    target, _ = self.route(state)
    bearing = self.terrain.bearing(xy, target)
    state[:, X : Y + 1] = xy
    state[:, COURSE] = bearing
    state[:, GOAL] = bearing
    return state

  def route(self, state, index=None):
    if index is None:
      index = state[:, INDEX]
    index = index.long().clamp_max(self.terrain.goal_count - 1)[:, None]
    ids = state[:, PLAN : self.speed_offset].gather(1, index)[:, 0].long()
    speed = state[:, self.speed_offset :].gather(1, index)[:, 0]
    return self.terrain.centers[ids], speed

  def speed_at(self, state, tick, route_speed):
    since_stop = tick - (state[:, HOLD] / self.cfg.dt).round()
    stopping = (
      (state[:, HOLD] >= 0) & (since_stop >= 0) & (since_stop < self.stop_ticks)
    )
    return torch.where(stopping, 0.0, route_speed)

  def requested_speed(self, state):
    return self.speed_at(state, state[:, AGE], self.route(state)[1])

  def goals_reached(self, state, xy):
    index = state[:, INDEX]
    target, _ = self.route(state)
    return (index + self.terrain.reached(xy, target)).clamp_max(self.terrain.goal_count)

  def route_complete(self, state, xy):
    return self.goals_reached(state, xy) == self.terrain.goal_count

  def next_command(self, state, course, wait):
    xy = state[:, X : Y + 1].detach()
    index = self.goals_reached(state, xy)
    target, speed = self.route(state, index)
    speed = self.speed_at(state, state[:, AGE] + 1, speed)
    return index, speed, self.terrain.bearing(xy, target), None

  def reference(self, state, ticks):
    pos, quat, joints, linear, angular, joint_vel = super().reference(state, ticks)
    xy = state[:, None, X : Y + 1]
    pos = torch.cat((xy, pos[..., 2:] + self.terrain.height(xy)[..., None]), -1)
    rotation = yaw_rotation(state[:, None, COURSE] - heading(quat))
    return (
      pos,
      quat_mul(rotation, quat),
      joints,
      quat_apply(rotation, linear),
      quat_apply(rotation, angular),
      joint_vel,
    )
