import math

import torch

from .episode import ReferenceEpisode
from .motion_episode import (
  AGE,
  FRAME,
  ORIGIN_X,
  ORIGIN_Y,
  RATE,
  STALLED,
  START_WALK,
  STOP_WALKS,
  STRAIGHT_WALK,
  TURN_ANGLES,
  MotionEpisode,
)

# The replay state carries the route chosen at reset. Each segment stores its
# first control tick, entry frame, frame rate, yaw and horizontal origin.
PLAN = STALLED + 1
SEGMENT_WIDTH = 6


def rotate_xy(xy, yaw):
  c, s = yaw.cos(), yaw.sin()
  x, y = xy.unbind(-1)
  return torch.stack((c * x - s * y, s * x + c * y), -1)


class MotionSequence(MotionEpisode):
  """One physical episode following successive recorded Bwalk commands."""

  def __init__(self, cfg, motion):
    super().__init__(cfg, motion)
    names = motion.motion_names
    choices = []
    self.entries = self.starts.expand(len(names), -1).clone()
    # A stopped robot starts from the recorded first pose. When already
    # walking, match the entry phase in the first stride for a continuous training reference.
    for src, name in enumerate(names):
      if name in STOP_WALKS:
        commands = (START_WALK, *TURN_ANGLES)
      else:
        commands = (STRAIGHT_WALK, *STOP_WALKS, *TURN_ANGLES)
      command = STRAIGHT_WALK if bool(self.straight_clips[src]) else name
      allowed = [
        dst for dst, other in enumerate(names) if other in commands and other != command
      ]
      choices.append(allowed)
      if name in STOP_WALKS:
        continue
      end = self.ends[src] - 1
      entries = (
        [*allowed, self.fast_clip, *self.stride_clips.tolist()]
        if self.walk_clip in allowed
        else allowed
      )
      for dst in entries:
        first = int(self.starts[dst])
        stop = min(int(self.ends[dst]) - 1, first + round(motion.fps))
        pose_error = motion.joint_pos[first:stop] - motion.joint_pos[end]
        vel_error = motion.joint_vel[first:stop] - motion.joint_vel[end]
        error = (pose_error.square() + (0.1 * vel_error).square()).sum(-1)
        self.entries[src, dst] = first + error.argmin()

    self.choice_count = self.starts.new_tensor([len(row) for row in choices])
    width = max(map(len, choices))
    self.choices = self.starts.new_tensor(
      [row + [row[-1]] * (width - len(row)) for row in choices]
    )
    w, x, y, z = motion.root_quat_w.unbind(-1)
    self.heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    fastest = torch.where(
      self.straight_clips, cfg.walking_speed[1] / self.clip_speed.clamp_min(1e-6), 1.0
    )
    # Playback only enters the speed-indexed strides, which run within half a
    # speed bin of their recorded rate; the slow and fast pair is never played.
    fastest[[self.walk_clip, self.fast_clip]] = 1.0
    fastest[self.stride_clips] = 1.1
    shortest = ((self.ends - 1 - self.entries) / fastest).ceil().amin().item() + 1
    self.segments = 1 + math.ceil(cfg.episode_steps / shortest)
    self.state_dim = PLAN + SEGMENT_WIDTH * self.segments

  def select_stride(self, clip, speed):
    # Each straight walk carries its own step length and cadence, so the nearest
    # speed bin sets the stride and the playback rate only trims the remainder.
    nearest = (speed[..., None] - self.stride_speeds).abs().argmin(-1)
    return torch.where(self.straight_clips[clip], self.stride_clips[nearest], clip)

  def sample(self, count, clip=None, random_start=True, walk_speed=None):
    # Randomize the initial command, but play it from the beginning.
    state = super().sample(count, clip, random_start=False, walk_speed=walk_speed)
    first = state[:, FRAME].long()
    current = torch.searchsorted(self.ends, first.contiguous(), right=True)
    # Include deployment starts as well as reference starts for later gait phases.
    if clip is None:
      current = torch.where(
        torch.rand(count, device=self.device) < 0.5, self.start_clip, current
      )
    speed = (
      self.sample_walk_speed(count)
      if walk_speed is None
      else torch.as_tensor(walk_speed, device=self.device)
    )
    current = self.select_stride(current, speed)
    first = self.starts[current]
    state[:, FRAME] = first
    launch = current == self.start_clip
    hold = torch.randint(
      0,
      1 + round(2 * self.cfg.stand_seconds / self.cfg.dt),
      (count,),
      device=self.device,
    )
    extended = torch.rand(count, device=self.device) < 0.15
    hold = torch.where(
      extended,
      torch.randint(
        0, max(1, self.cfg.episode_steps // 2), (count,), device=self.device
      ),
      hold,
    )
    tick = torch.where(launch & (torch.rand(count, device=self.device) < 0.75), hold, 0)
    yaw = torch.where(launch, -self.entry_heading[current], 0.0)
    origin = rotate_xy(self.motion.root_pos_w[first, :2], yaw)
    state[:, ORIGIN_X : ORIGIN_Y + 1] = origin
    slots = state[:, PLAN:].reshape(count, self.segments, SEGMENT_WIDTH)
    for i in range(self.segments):
      rate = torch.where(
        self.straight_clips[current],
        speed / self.clip_speed[current].clamp_min(1e-6),
        1.0,
      )
      # Launch at most at recorded cadence before entering the requested stride.
      rate = torch.where(
        current == self.start_clip, (speed / self.walk_speed).clamp_max(1), rate
      )
      slots[:, i] = torch.cat((torch.stack((tick, first, rate, yaw), -1), origin), -1)
      if i == 0:
        state[:, RATE] = torch.where(tick > 0, 0.0, rate)
      if i + 1 == self.segments:
        break
      last = self.ends[current] - 1
      tick = tick + ((last - first) / rate).ceil().long() + 1
      pick = (torch.rand(count, device=self.device) * self.choice_count[current]).long()
      following = torch.where(
        current == self.start_clip, self.walk_clip, self.choices[current, pick]
      )
      if walk_speed is None:
        speed = torch.where(
          current == self.start_clip, speed, self.sample_walk_speed(count)
        )
      following = self.select_stride(following, speed)
      first = self.entries[current, following]
      # Align the incoming reference's position and heading to the outgoing
      # endpoint. The simulator's physical state is never written here.
      xy = rotate_xy(self.motion.root_pos_w[last, :2], yaw) - origin
      yaw = yaw + self.heading[last] - self.heading[first]
      origin = rotate_xy(self.motion.root_pos_w[first, :2], yaw) - xy
      current = following
    return state

  def cursor(self, state, ticks):
    slots = state[:, PLAN:].reshape(-1, self.segments, SEGMENT_WIDTH)
    time = state[:, AGE, None] + ticks
    index = (time[..., None] >= slots[:, None, :, 0]).sum(-1) - 1
    segment = slots.gather(
      1, index.clamp_min(0)[..., None].expand(-1, -1, SEGMENT_WIDTH)
    )
    start, first, rate, yaw = segment[..., :4].unbind(-1)
    frame = (first + (time - start).clamp_min(0) * rate).minimum(
      self.frame_ends[first.long()]
    )
    return frame, torch.where(time < start, 0.0, rate), segment[..., 4:6], yaw

  def advance(self, state):
    frame, rate, origin, _ = self.cursor(state, state.new_ones(1))
    state = state.detach().clone()
    state[:, AGE] += 1
    state[:, FRAME], state[:, RATE] = frame[:, 0], rate[:, 0]
    state[:, ORIGIN_X : ORIGIN_Y + 1] = origin[:, 0]
    return state

  def control_baseline(self, state):
    # Feed forward tendon velocity *within* the selected motion. A pose
    # difference between recordings is not a physical velocity over 10 ms.
    frame, rate, _, _ = self.cursor(state, state.new_ones(1))
    clip = torch.searchsorted(self.ends, frame[:, 0].long().contiguous(), right=True)
    before = (frame - rate).maximum(self.starts[clip, None])
    after = (frame + rate).minimum(self.ends[clip, None] - 1)
    previous, lengths, following = self.lengths_at(
      torch.cat((before, frame, after), 1)
    ).unbind(1)
    velocity = (following - previous) / (2 * self.cfg.dt)
    return (
      lengths + self.velocity_offset * velocity - self.tendon_mid
    ) / self.tendon_half

  finished = ReferenceEpisode.finished
