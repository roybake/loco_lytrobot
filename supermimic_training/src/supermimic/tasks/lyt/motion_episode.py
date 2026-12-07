import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply, quat_mul

from supermimic.representations import NUM_GOAL_FRAMES, _assemble_goal

from .config import FAST_WALK_REFERENCE, STRAIGHT_WALK, STRAIGHT_WALKS
from .episode import ReferenceEpisode, ground_height, yaw_rotation
from .policy import heading, walking_command
from .robot import FEET, build_model

START_WALK = "B1_stand_to_walk"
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
    self.straight_clips = torch.tensor(
      [name in STRAIGHT_WALKS for name in motion.motion_names],
      device=self.device,
    )
    self.braking_clips = torch.tensor(
      [name in STOP_WALKS for name in motion.motion_names], device=self.device
    )
    self.recorded_speed = motion.root_lin_vel_w[:, :2].norm(dim=-1)
    self.start_frames = self.frame_ends == self.ends[self.start_clip] - 1
    travel = motion.root_pos_w[self.ends - 1, :2] - motion.root_pos_w[self.starts, :2]
    duration = (self.ends - self.starts - 1) * cfg.dt
    self.clip_speed = torch.where(
      self.straight_clips, travel.norm(dim=-1) / duration, 0.0
    )
    turning = self.turn_frames[self.starts]
    for clip in range(len(self.ends)):
      if bool(turning[clip]):
        xy = motion.root_pos_w[self.starts[clip] : self.ends[clip], :2]
        self.clip_speed[clip] = (xy[1:] - xy[:-1]).norm(dim=-1).sum() / duration[clip]
    self.walk_speed = float(self.clip_speed[self.walk_clip])
    if FAST_WALK_REFERENCE.stem in motion.motion_names:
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
    data = mujoco.MjData(model)
    points = [model.body_geomadr[model.body(name).id] for foot in FEET for name in foot]
    feet, contacts, marker_heights = [], [], []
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
      marker_heights.append(data.geom_xpos[points, 2].copy())
    self.feet = torch.tensor(np.asarray(feet), device=self.device, dtype=torch.float32)
    frames = torch.arange(len(self.feet), device=self.device)
    first = self.starts.repeat_interleave(self.ends - self.starts)
    before = (frames - 1).maximum(first)
    after = (frames + 1).minimum(self.frame_ends)
    # Differentiate within each recording, including its first and last frames.
    elapsed = ((after - before) * cfg.dt)[:, None, None]
    self.foot_velocities = (self.feet[after] - self.feet[before]) / elapsed
    self.contacts = torch.tensor(
      np.asarray(contacts), device=self.device, dtype=torch.float32
    )
    self.marker_heights = self.feet.new_tensor(np.asarray(marker_heights))
    # The swing and its following stance share one recorded touchdown.
    # Unfinished swings and initial stances have no measurable step in this clip.
    contacts = np.asarray(contacts)
    landing_frame = np.full(contacts.shape, -1, dtype=np.int64)
    for start, end in zip(self.starts.tolist(), self.ends.tolist(), strict=True):
      ticks = np.arange(start, end)
      for side in range(2):
        down = contacts[start:end, side]
        landings = ticks[1:][down[1:] & ~down[:-1]]
        if landings.size:
          step = np.searchsorted(landings, ticks, side="right") - down.astype(int)
          valid = (step >= 0) & (step < len(landings))
          landing_frame[ticks[valid], side] = landings[step[valid]]
    self.landing_frame = torch.as_tensor(landing_frame, device=self.device)
    yaw = heading(motion.root_quat_w)
    forward = torch.stack((yaw.cos(), yaw.sin()), -1)
    delta = quat_apply(motion.root_quat_w, self.feet[:, 0] - self.feet[:, 2])
    right_lead = (delta[:, :2] * forward).sum(-1)
    leads = torch.stack((right_lead, -right_lead), -1)
    self.landing_leads = leads.gather(0, self.landing_frame.clamp_min(0))
    self.recorded_heading = heading(motion.root_quat_w).clone()
    for start, end in zip(self.starts.tolist(), self.ends.tolist(), strict=True):
      angles = self.recorded_heading[start:end]
      delta = angles[1:] - angles[:-1]
      self.recorded_heading[start:end] = torch.cat(
        (angles[:1], angles[0] + torch.atan2(delta.sin(), delta.cos()).cumsum(0))
      )
    measured_turn = self.recorded_heading[self.ends - 1] - self.entry_heading
    self.turn_angles = torch.where(
      self.turn_angles != 0, measured_turn, self.turn_angles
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
    return speeds

  def turn_fraction(self, state, ticks):
    return state.new_ones((len(state), len(ticks)))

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

  def command_target(self, state):
    ticks = state.new_zeros(1)
    frame, rate, _, yaw = self.cursor(state, ticks)
    left, right, fraction = self.indices(frame[:, 0])
    clip = torch.searchsorted(self.ends, left.contiguous(), right=True)
    turn = self.turn_angles[clip] * self.turn_fraction(state, ticks)[:, 0]
    target = self.entry_heading[clip] + turn
    if yaw is not None:
      target = target + yaw[:, 0]
    speed = rate[:, 0] * self.clip_speed[clip]
    braking_speed = torch.lerp(
      self.recorded_speed[left], self.recorded_speed[right], fraction[:, 0]
    ) * rate[:, 0]
    braking_speed = torch.where(
      frame[:, 0] >= self.ends[clip] - 1,
      0.0,
      braking_speed.clamp(max=self.cfg.walking_speed[1]),
    )
    speed = torch.where(self.braking_clips[clip], braking_speed, speed)
    return speed, turn != 0, target

  def operator_command(self, state, root_quat):
    speed, turning, target = self.command_target(state)
    measured = heading(root_quat)
    error = target - measured
    turning = turning & (torch.atan2(error.sin(), error.cos()).abs() > np.deg2rad(3))
    return walking_command(speed, turning, target, measured)

  def goal(self, state, aux_state):
    ticks = torch.arange(NUM_GOAL_FRAMES, device=self.device) * max(
      1, round(0.1 / self.cfg.dt)
    )
    position, rotation, joints, _, _, velocity = self.reference(state, ticks)
    content = torch.cat((joints, velocity), -1).flatten(1)
    wm_goal, actor_goal = _assemble_goal(
      content, aux_state[:, :3], aux_state[:, 3:7], position, rotation
    )
    return torch.cat(
      (wm_goal, state[:, : self.state_scale.numel()] / self.state_scale), -1
    ), actor_goal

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
    if self.cfg.terrain is None:
      speed, turning, heading = self.command_target(state)
      frame = self.frames(state)
      launch_speed = self.recorded_speed[frame] * state[:, RATE]
      speed = torch.where(self.start_frames[frame], speed.minimum(launch_speed), speed)
      return speed[:, None] * torch.stack((heading.cos(), heading.sin()), -1), turning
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
    foot_vel = (
      torch.lerp(
        self.foot_velocities[left], self.foot_velocities[right], fraction[..., None]
      )[:, 0]
      * rate[:, 0, None, None]
    )
    index = torch.where(fraction[..., 0] < 0.5, left, right)[:, 0]
    contacts = self.contacts[index]
    previous = (
      (state[:, FRAME] + 0.5).long().minimum(self.frame_ends[state[:, FRAME].long()])
    )
    landing = self.landing_frame[index]
    marker_height = torch.lerp(
      self.marker_heights[left], self.marker_heights[right], fraction
    )[:, 0]
    clip = torch.searchsorted(self.ends, left[:, 0].contiguous(), right=True)
    straight = self.straight_clips[clip]
    route_heading = self.entry_heading[clip]
    if yaw is not None:
      route_heading = route_heading + yaw[:, 0]
    if self.cfg.terrain is None:
      speed, turning, heading = self.command_target(state)
      # The operator requests the walking speed immediately, but the recorded
      # launch gives the policy time to build up to it.
      speed = torch.where(
        clip == self.start_clip, speed.minimum(linear[:, :2].norm(dim=-1)), speed
      )
    else:
      turning = self.turn_frames[left[:, 0]]
      heading = torch.where(
        straight, route_heading, torch.atan2(linear[:, 1], linear[:, 0])
      )
      speed = torch.where(
        straight | turning, rate[:, 0] * self.clip_speed[clip], linear[:, :2].norm(dim=-1)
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
      turning,
      straight,
      foot_vel,
      marker_height,
      self.landing_leads[index],
      (landing >= 0) & (rate[:, :1] > 0),
      landing == self.landing_frame[previous],
    )
