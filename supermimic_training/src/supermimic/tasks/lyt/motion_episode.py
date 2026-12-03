import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply, quat_mul

from .config import FAST_WALK_REFERENCE, STRIDE_SPEEDS, stride_reference
from .episode import ReferenceEpisode, ground_height, yaw_rotation
from .policy import heading, walking_command
from .robot import FEET, build_model

START_WALK = "B1_stand_to_walk"
STRAIGHT_WALK = "B3_walk"
STOP_WALKS = ("B2_walk_to_stand", "B2_t2_walk_to_stand")
TURN_ANGLES = {
  "B10_walk_turn_left_45": 45,
  "B9_walk_turn_left_90": 90,
  "B13_walk_turn_right_45": -45,
  "B12_walk_turn_right_90": -90,
}

FRAME, RATE, AGE, ORIGIN_X, ORIGIN_Y = range(5)
PREVIOUS_X, PREVIOUS_Y, DISTANCE, TARGET_DISTANCE, PROGRESS_STEPS, STALLED = range(
  5, 11
)


class MotionEpisode(ReferenceEpisode):
  age_index, frame_index, stalled_index = AGE, FRAME, STALLED

  def __init__(self, cfg, motion):
    self.cfg, self.motion = cfg, motion
    self.device = motion.joint_pos.device
    self.starts = torch.cat((motion.motion_ends.new_zeros(1), motion.motion_ends[:-1]))
    self.ends = motion.motion_ends
    self.frame_ends = (self.ends - 1).repeat_interleave(self.ends - self.starts)
    self.turn_frames = torch.tensor(
      [name in TURN_ANGLES for name in motion.motion_names], device=self.device
    ).repeat_interleave(self.ends - self.starts)
    self.walk_clip = motion.motion_names.index(STRAIGHT_WALK)
    self.start_clip = motion.motion_names.index(START_WALK)
    # Speed-indexed straight walks: each carries its own step length and cadence.
    stride_names = [stride_reference(speed).stem for speed in STRIDE_SPEEDS]
    self.stride_clips = torch.tensor(
      [motion.motion_names.index(name) for name in stride_names], device=self.device
    )
    self.stride_speeds = torch.tensor(STRIDE_SPEEDS, device=self.device)
    self.straight_clips = torch.tensor(
      [
        name in (STRAIGHT_WALK, FAST_WALK_REFERENCE.stem, *stride_names)
        for name in motion.motion_names
      ],
      device=self.device,
    )
    travel = motion.root_pos_w[self.ends - 1, :2] - motion.root_pos_w[self.starts, :2]
    duration = (self.ends - self.starts - 1) * cfg.dt
    self.clip_speed = torch.where(
      self.straight_clips, travel.norm(dim=-1) / duration, 0.0
    )
    self.walk_speed = float(self.clip_speed[self.walk_clip])
    self.fast_clip = motion.motion_names.index(FAST_WALK_REFERENCE.stem)
    self.fast_speed = float(self.clip_speed[self.fast_clip])
    self.fast_threshold = (self.walk_speed + self.fast_speed) / 2
    self.clip_speed[self.start_clip] = self.walk_speed
    # One operator command per recording, never the instantaneous reference velocity.
    angles = [TURN_ANGLES.get(name, 0) for name in motion.motion_names]
    self.turn_angles = self.starts.new_tensor(angles).float().deg2rad()
    self.entry_heading = heading(motion.root_quat_w[self.starts])
    self.state_dim = 11
    route = max(1.0, float(motion.root_pos_w[:, :2].abs().max()))
    self.state_scale = torch.tensor(
      [
        motion.time_step_total,
        cfg.walking_speed[1] / self.walk_speed,
        cfg.episode_steps,
        route,
        route,
        route,
        route,
        cfg.walking_speed[1] * cfg.forward_progress_window_steps * cfg.dt,
        cfg.walking_speed[1] * cfg.forward_progress_window_steps * cfg.dt,
        cfg.forward_progress_window_steps,
        1,
      ],
      device=self.device,
    )
    model = build_model(cfg)
    self.configure_tendons(model)
    data = mujoco.MjData(model)
    points = [model.body_geomadr[model.body(name).id] for foot in FEET for name in foot]
    feet, contacts, lengths = [], [], []
    poses = (
      torch.cat((motion.root_pos_w, motion.root_quat_w, motion.joint_pos), -1)
      .cpu()
      .numpy()
    )
    for pose in poses:
      _, distances = ground_height(model, data, pose)
      root = model.body("pelvis").id
      feet.append(
        (data.geom_xpos[points] - data.xpos[root]) @ data.xmat[root].reshape(3, 3)
      )
      contacts.append(distances <= 0.002)
      mujoco.mj_tendon(model, data)
      lengths.append(data.ten_length[model.actuator_trnid[:, 0]].copy())
    self.tendon_lengths = torch.tensor(
      np.asarray(lengths), device=self.device, dtype=torch.float32
    )
    self.feet = torch.tensor(np.asarray(feet), device=self.device, dtype=torch.float32)
    self.contacts = torch.tensor(
      np.asarray(contacts), device=self.device, dtype=torch.float32
    )
    for name in ("advance", "progress", "body_state", "goal", "reward_targets"):
      setattr(
        self,
        name,
        torch.compile(
          getattr(self, name), dynamic=True, disable=self.device.type != "cuda"
        ),
      )

  def sample_walk_speed(self, count):
    low, high = self.cfg.walking_speed
    speeds = torch.empty(count, device=self.device).uniform_(low, high)
    kind = torch.randint(3, (count,), device=self.device)
    return torch.where(kind == 0, low, torch.where(kind == 1, high, speeds))

  def sample(self, count, clip=None, random_start=True, walk_speed=None):
    clips = (
      torch.randint(len(self.ends), (count,), device=self.device)
      if clip is None
      else torch.full((count,), clip, device=self.device, dtype=torch.long)
    )
    first, end = self.starts[clips], self.ends[clips]
    frames = first
    if random_start:
      # The final frame is a transition target, not a reset without a successor.
      frames = (
        first + (torch.rand(count, device=self.device) * (end - first - 1)).long()
      )
    state = torch.zeros((count, self.state_dim), device=self.device)
    if walk_speed is None:
      walk_speed = self.sample_walk_speed(count) if random_start else self.walk_speed
    state[:, FRAME] = frames
    state[:, RATE] = torch.where(
      self.straight_clips[clips],
      walk_speed / self.clip_speed[clips].clamp_min(1e-6),
      1.0,
    )
    state[:, ORIGIN_X : ORIGIN_Y + 1] = self.motion.root_pos_w[frames, :2]
    return state

  def last_frame(self, state):
    # The frame uniquely identifies its clip, including at either boundary.
    return self.frame_ends[self.frames(state)]

  def cursor(self, state, ticks):
    last = self.last_frame(state)[:, None]
    frame = (state[:, FRAME, None] + state[:, RATE, None] * ticks).minimum(last)
    return frame, state[:, RATE, None], state[:, None, ORIGIN_X : ORIGIN_Y + 1], None

  def indices(self, frame):
    left = frame.long()
    return left, (left + 1).minimum(self.frame_ends[left]), (frame - left)[..., None]

  def reference(self, state, ticks):
    frame, rate, origin, yaw = self.cursor(state, ticks)
    left, right, fraction = self.indices(frame)

    def interpolate(table):
      return torch.lerp(table[left], table[right], fraction)

    q0, q1 = self.motion.root_quat_w[left], self.motion.root_quat_w[right]
    q1 = torch.where((q0 * q1).sum(-1, keepdim=True) < 0, -q1, q1)
    quat = torch.nn.functional.normalize(torch.lerp(q0, q1, fraction), dim=-1)
    position = interpolate(self.motion.root_pos_w)
    linear = interpolate(self.motion.root_lin_vel_w) * rate[..., None]
    angular = interpolate(self.motion.root_ang_vel_w) * rate[..., None]
    if yaw is not None:
      rotation = yaw_rotation(yaw)
      position = quat_apply(rotation, position)
      quat = quat_mul(rotation, quat)
      linear = quat_apply(rotation, linear)
      angular = quat_apply(rotation, angular)
    position[..., :2] -= origin
    return (
      position,
      quat,
      interpolate(self.motion.joint_pos),
      linear,
      angular,
      interpolate(self.motion.joint_vel) * rate[..., None],
    )

  def operator_command(self, state, root_quat):
    frame, rate, _, yaw = self.cursor(state, state.new_zeros(1))
    clip = torch.searchsorted(self.ends, frame[:, 0].long().contiguous(), right=True)
    turn = self.turn_angles[clip]
    target = self.entry_heading[clip] + turn
    if yaw is not None:
      target = target + yaw[:, 0]
    speed = rate[:, 0] * self.clip_speed[clip]
    return walking_command(speed, turn != 0, target, heading(root_quat))

  def lengths_at(self, frame):
    left, right, fraction = self.indices(frame)
    return torch.lerp(self.tendon_lengths[left], self.tendon_lengths[right], fraction)

  def reference_lengths(self, state):
    return self.lengths_at(state[:, FRAME])

  def advance(self, state):
    state = state.detach().clone()
    state[:, FRAME] = (state[:, FRAME] + state[:, RATE]).minimum(self.last_frame(state))
    state[:, AGE] += 1
    return state

  def clip_finished(self, state):
    return state[:, FRAME] + state[:, RATE] >= self.last_frame(state)

  def finished(self, state):
    return self.clip_finished(state) | super().finished(state)

  def progress_velocity(self, state):
    next_tick = state.new_ones(1)
    velocity = self.reference(state, next_tick)[3][:, 0, :2]
    frame = self.cursor(state, next_tick)[0][:, 0].long()
    return velocity, self.turn_frames[frame]

  def progress(self, state, position, soft=False):
    velocity, turning = self.progress_velocity(state)
    speed = velocity.norm(dim=-1)
    active = (speed >= self.cfg.min_forward_progress_speed) & ~turning
    direction = velocity / speed[:, None].clamp_min(1e-6)
    previous = state[:, PREVIOUS_X : PREVIOUS_Y + 1]
    distance = torch.where(
      active, state[:, DISTANCE] + ((position - previous) * direction).sum(-1), 0.0
    )
    commanded = torch.where(
      active, state[:, TARGET_DISTANCE] + speed * self.cfg.dt, 0.0
    )
    steps = torch.where(active, state[:, PROGRESS_STEPS] + 1, 0.0)
    complete = steps >= self.cfg.forward_progress_window_steps
    elapsed = steps.clamp_min(1) * self.cfg.dt
    minimum = (0.5 * commanded / elapsed).clamp(max=self.cfg.min_forward_progress_speed)
    error = minimum - distance / elapsed
    failure = torch.sigmoid(error / 0.01) if soft else (error > 0).float()
    state = state.clone()
    state[:, PREVIOUS_X : PREVIOUS_Y + 1] = position
    state[:, DISTANCE] = torch.where(complete, 0.0, distance)
    state[:, TARGET_DISTANCE] = torch.where(complete, 0.0, commanded)
    state[:, PROGRESS_STEPS] = torch.where(complete, 0.0, steps)
    state[:, STALLED] = torch.where(complete, failure, 0.0)
    return state

  def reward_targets(self, state):
    next_tick = state.new_ones(1)
    targets = self.reference(state, next_tick)
    pos, quat, joints, linear, angular, joint_vel = (value[:, 0] for value in targets)
    frame, rate, _, yaw = self.cursor(state, next_tick)
    left, right, fraction = self.indices(frame)
    feet = torch.lerp(self.feet[left], self.feet[right], fraction[..., None])[:, 0]
    contacts = self.contacts[torch.where(fraction[..., 0] < 0.5, left, right)[:, 0]]
    clip = torch.searchsorted(self.ends, left[:, 0].contiguous(), right=True)
    straight = self.straight_clips[clip]
    route_heading = self.entry_heading[clip]
    if yaw is not None:
      route_heading = route_heading + yaw[:, 0]
    heading = torch.where(
      straight, route_heading, torch.atan2(linear[:, 1], linear[:, 0])
    )
    # Track the operator's speed on straight clips, while keeping recorded root/foot motion for imitation.
    speed = torch.where(
      straight, rate[:, 0] * self.clip_speed[clip], linear[:, :2].norm(dim=-1)
    )
    return (
      joints,
      quat,
      pos[:, 2],
      feet,
      contacts,
      speed,
      heading,
      angular[:, 2],
      speed,
      joint_vel,
      linear,
      angular,
      self.turn_frames[left[:, 0]],
      straight,
    )
