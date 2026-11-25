import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

from .episode import ReferenceEpisode, ground_height
from .robot import FEET, build_model

FRAME, CLIP, AGE, ORIGIN_X, ORIGIN_Y = range(5)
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
    self.state_dim = 11
    route = max(1.0, float(motion.root_pos_w[:, :2].abs().max()))
    self.state_scale = torch.tensor(
      [
        motion.time_step_total,
        len(self.ends),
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

  def sample(self, count, clip=None, random_start=True):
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
    state[:, FRAME], state[:, CLIP] = frames, clips
    state[:, ORIGIN_X : ORIGIN_Y + 1] = self.motion.root_pos_w[frames, :2]
    return state

  def reference(self, state, ticks):
    end = self.ends[state[:, CLIP].long(), None] - 1
    frames = torch.minimum(self.frames(state)[:, None] + ticks[None].long(), end)
    position = self.motion.root_pos_w[frames].clone()
    position[..., :2] -= state[:, None, ORIGIN_X : ORIGIN_Y + 1]
    return (
      position,
      self.motion.root_quat_w[frames],
      self.motion.joint_pos[frames],
      self.motion.root_lin_vel_w[frames],
      self.motion.root_ang_vel_w[frames],
      self.motion.joint_vel[frames],
    )

  def command(self, state):
    frames = self.frames(state)
    local = quat_apply_inverse(
      yaw_quat(self.motion.root_quat_w[frames]), self.motion.root_lin_vel_w[frames]
    )
    return torch.cat((local[:, :2], self.motion.root_ang_vel_w[frames, 2:3]), -1)

  def reference_lengths(self, state):
    return self.tendon_lengths[self.frames(state)]

  def advance(self, state):
    state = state.detach().clone()
    state[:, FRAME] = torch.minimum(
      state[:, FRAME] + 1, self.ends[state[:, CLIP].long()] - 1
    )
    state[:, AGE] += 1
    return state

  def clip_finished(self, state):
    end = self.ends[state[:, CLIP].long()] - 1
    return self.frames(state) + 1 >= end

  def finished(self, state):
    return self.clip_finished(state) | super().finished(state)

  def progress(self, state, position, soft=False):
    velocity = self.motion.root_lin_vel_w[self.frames(state), :2]
    speed = velocity.norm(dim=-1)
    active = speed >= self.cfg.min_forward_progress_speed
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
    frames = self.frames(self.advance(state))
    quat = self.motion.root_quat_w[frames]
    w, x, y, z = quat.unbind(-1)
    heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    linear, angular = (
      self.motion.root_lin_vel_w[frames],
      self.motion.root_ang_vel_w[frames],
    )
    speed = linear[:, :2].norm(dim=-1)
    return (
      self.motion.joint_pos[frames],
      quat,
      self.motion.root_pos_w[frames, 2],
      self.feet[frames],
      self.contacts[frames],
      speed,
      heading,
      angular[:, 2],
      speed,
      self.motion.joint_vel[frames],
      linear,
      angular,
    )
