import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from supermimic.models import _CudaGraphNormalization, build_mlp

V18_FORMAT = "supermimic_lyt_v18_tension_command"
V19_FORMAT = "supermimic_lyt_v19_continuous_command"
V20_FORMAT = "supermimic_lyt_v20_command_amp"
FORMAT = "supermimic_lyt_v21_ramped_command"


def uses_free_turn_speed(policy_format):
  if policy_format not in (V18_FORMAT, V19_FORMAT, V20_FORMAT, FORMAT):
    raise ValueError(f"Unsupported LYT policy format: {policy_format!r}")
  return policy_format == V18_FORMAT


def policy_command(command, free_turn_speed):
  if not free_turn_speed:
    return command
  # v18 was trained with zero in the speed channel during turns.
  speed, turning, error = command.unbind(-1)
  return torch.stack((torch.where(turning.bool(), 0.0, speed), turning, error), -1)


def heading(quat):
  w, x, y, z = quat.unbind(-1)
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))


def walking_command(speed, turning, target_heading, measured_heading):
  """Walking speed, turn mode, and signed remaining yaw in radians."""
  error = target_heading - measured_heading
  moving = (speed > 0) | turning
  error = torch.where(moving, torch.atan2(error.sin(), error.cos()), 0.0)
  return torch.stack((speed, turning.to(speed), error), -1)


def flat_policy_command(speed, requested, heading_error):
  error = torch.where(
    requested > 0, torch.atan2(heading_error.sin(), heading_error.cos()), 0.0
  )
  return torch.stack((speed, (error.abs() > math.radians(3)).to(speed), error), -1)


class WalkingPolicy(nn.Module):
  def __init__(
    self,
    obs_dim,
    action_dim,
    history_length,
    hidden_dims,
    rest_length,
    pull_range,
    damping_offset,
    policy_format=FORMAT,
  ):
    super().__init__()
    self.obs_dim, self.action_dim = obs_dim, action_dim
    self.policy_format = policy_format
    self.free_turn_speed = uses_free_turn_speed(policy_format)
    self.register_buffer("rest_length", rest_length.detach().clone())
    self.register_buffer("pull_range", pull_range.detach().clone())
    self.register_buffer("damping_offset", damping_offset.detach().clone())
    # Command AMP already expresses IMU and tendon inputs in fixed physical scales.
    self.obs_normalizer = (
      nn.Identity()
      if policy_format in (V20_FORMAT, FORMAT)
      else _CudaGraphNormalization(obs_dim)
    )
    self.mlp = build_mlp(history_length * obs_dim + 3, hidden_dims, action_dim)
    if policy_format in (V20_FORMAT, FORMAT):
      nn.init.orthogonal_(self.mlp[-1].weight, gain=0.01)
    else:
      nn.init.zeros_(self.mlp[-1].weight)
    nn.init.zeros_(self.mlp[-1].bias)

  def act(self, sensor_history, command, exploration_std=None):
    command = policy_command(command, self.free_turn_speed)
    history = self.obs_normalizer(sensor_history).flatten(1)
    inputs = torch.cat((history, command), -1)
    logits = (
      checkpoint(self.mlp, inputs, use_reentrant=False)
      if torch.is_grad_enabled()
      else self.mlp(inputs)
    )
    if self.policy_format in (V20_FORMAT, FORMAT):
      rest = self.rest_length.clamp(-1, 1)
      offset = logits.tanh()
      if exploration_std is not None:
        offset = (offset + torch.randn_like(offset) * exploration_std).clamp(-1, 1)
      return rest + offset * torch.where(offset > 0, 1 - rest, 1 + rest)
    n = self.action_dim
    length = sensor_history[:, -1, -3 * n : -2 * n]
    velocity = sensor_history[:, -1, -2 * n : -n]
    # The position actuators pull only. A stretched tendon starts under tension;
    # learn a bounded fraction of each actuator's actual force capacity.
    bias = ((length - self.rest_length) / self.pull_range + 0.15).clamp(0.05, 0.95)
    tension = torch.sigmoid(logits + torch.logit(bias))
    return (length + self.damping_offset * velocity - self.pull_range * tension).clamp(
      -1, 1
    )

  def collect(self, obs):
    return self.act(
      obs["history"], obs["goal_command"], exploration_std=0.075 * obs["explore"]
    )

  def forward(self, obs):
    return self.act(obs["history"], obs["goal_command"])

  @torch.jit.unused
  def update_normalization(self, obs):
    if self.policy_format not in (V20_FORMAT, FORMAT):
      self.obs_normalizer.update(obs["history"][:, -1])
