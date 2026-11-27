import torch
from mjlab.utils.lab_api.math import quat_apply, quat_inv, quat_mul, yaw_quat

from .motion_episode import CLIP, FRAME, ORIGIN_X, ORIGIN_Y, PREVIOUS_X, PREVIOUS_Y


class BwalkDrive:
  """Select recorded gait phases while keeping the physical robot continuous."""

  start = "B1_stand_to_walk"
  walk = "B3_walk"
  stops = ("B2_walk_to_stand", "B2_t2_walk_to_stand")
  turns = {
    (1, 45): "B10_walk_turn_left_45",
    (1, 90): "B9_walk_turn_left_90",
    (-1, 45): "B13_walk_turn_right_45",
    (-1, 90): "B12_walk_turn_right_90",
  }

  def __init__(self, motion):
    self.motion = motion
    episode = motion.episode
    self.clips = {
      name: (clip, start, end - 1)
      for clip, (name, start, end) in enumerate(
        zip(
          motion.motion.motion_names,
          episode.starts.tolist(),
          episode.ends.tolist(),
          strict=True,
        )
      )
    }
    self.reset()

  def reset(self):
    self.name = self.start
    self.waiting = True
    self.to_clip = self.motion.state.new_tensor([[1, 0, 0, 0]])

  def local_root(self, root):
    return torch.cat(
      (quat_apply(self.to_clip, root[:, :3]), quat_mul(self.to_clip, root[:, 3:7])), -1
    )

  def local_xy(self, xy):
    xyz = torch.cat((xy, torch.zeros_like(xy[:, :1])), -1)
    return quat_apply(self.to_clip, xyz)[:, :2]

  def _enter(self, names, root, joints, velocities):
    data = self.motion.motion
    # Match an entry within the first stride. Include angular velocity so a
    # planted leg is not matched to the same joint angles in the swing phase.
    frames = torch.cat(
      [
        torch.arange(first, min(last, first + round(data.fps)), device=joints.device)
        for _, first, last in (self.clips[name] for name in names)
      ]
    )
    error = (data.joint_pos[frames] - joints).square() + (
      0.1 * (data.joint_vel[frames] - velocities)
    ).square()
    frame = int(frames[error.sum(-1).argmin()])
    self.name = next(
      name for name in names if self.clips[name][1] <= frame <= self.clips[name][2]
    )
    self.to_clip = quat_mul(
      yaw_quat(data.root_quat_w[frame : frame + 1]), quat_inv(yaw_quat(root[:, 3:7]))
    )
    state = self.motion.state
    state[:, CLIP], state[:, FRAME] = self.clips[self.name][0], frame
    local = self.local_root(root)
    state[:, ORIGIN_X : ORIGIN_Y + 1] = data.root_pos_w[frame, :2] - local[:, :2]
    state[:, PREVIOUS_X:] = 0
    state[:, PREVIOUS_X : PREVIOUS_Y + 1] = local[:, :2]

  def update(self, desired, root, robot):
    state = self.motion.state
    _, first, last = self.clips[self.name]
    ended = int(state[0, FRAME]) >= last
    if self.waiting:
      state[:, FRAME] = first
      if desired is None:
        return
      self.waiting = False
    elif desired is None and self.name not in self.stops:
      self._enter(self.stops, root, robot.joint_pos, robot.joint_vel)
    elif desired is not None:
      if self.name in self.stops and ended:
        self._enter((self.start,), root, robot.joint_pos, robot.joint_vel)
      elif ended or (self.name != self.start and self.name != desired):
        self._enter((desired,), root, robot.joint_pos, robot.joint_vel)
