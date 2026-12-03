import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from supermimic.models import _CudaGraphNormalization, build_mlp

FORMAT = "supermimic_lyt_v18_tension_command"


def heading(quat):
  w, x, y, z = quat.unbind(-1)
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))


def walking_command(speed, turning, target_heading, measured_heading):
  """Straight speed, turn mode (free speed), and signed remaining yaw in radians."""
  error = target_heading - measured_heading
  moving = (speed > 0) | turning
  error = torch.where(moving, torch.atan2(error.sin(), error.cos()), 0.0)
  return torch.stack((torch.where(turning, 0.0, speed), turning.to(speed), error), -1)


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
  ):
    super().__init__()
    self.obs_dim, self.action_dim = obs_dim, action_dim
    self.register_buffer("rest_length", rest_length.detach().clone())
    self.register_buffer("pull_range", pull_range.detach().clone())
    self.register_buffer("damping_offset", damping_offset.detach().clone())
    self.obs_normalizer = _CudaGraphNormalization(obs_dim)
    self.mlp = build_mlp(history_length * obs_dim + 3, hidden_dims, action_dim)
    nn.init.zeros_(self.mlp[-1].weight)
    nn.init.zeros_(self.mlp[-1].bias)

  def act(self, sensor_history, command):
    history = self.obs_normalizer(sensor_history).flatten(1)
    inputs = torch.cat((history, command), -1)
    logits = (
      checkpoint(self.mlp, inputs, use_reentrant=False)
      if torch.is_grad_enabled()
      else self.mlp(inputs)
    )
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

  def forward(self, obs):
    return self.act(obs["history"], obs["goal_command"])

  @torch.jit.unused
  def update_normalization(self, obs):
    self.obs_normalizer.update(obs["history"][:, -1])
