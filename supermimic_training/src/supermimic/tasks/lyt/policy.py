import torch
from torch import nn

from supermimic.models import _CudaGraphNormalization, build_mlp


class WalkingPolicy(nn.Module):
  def __init__(
    self,
    obs_dim,
    motion_goal_dim,
    action_dim,
    history_length,
    hidden_dims,
    residual_gain,
  ):
    super().__init__()
    self.obs_dim = obs_dim
    self.motion_goal_dim = motion_goal_dim
    self.register_buffer("residual_gain", torch.as_tensor(residual_gain).clone())
    self.obs_normalizer = _CudaGraphNormalization(obs_dim)
    self.goal_normalizer = _CudaGraphNormalization(motion_goal_dim + 3)
    self.mlp = build_mlp(
      history_length * obs_dim + motion_goal_dim + 3, hidden_dims, action_dim
    )
    nn.init.zeros_(self.mlp[-1].weight)
    nn.init.zeros_(self.mlp[-1].bias)
    self.mlp.append(nn.Tanh())

  def act(self, sensor_history, motion_goal, velocity_goal):
    history = self.obs_normalizer(sensor_history).flatten(1)
    goal = self.goal_normalizer(torch.cat((motion_goal, velocity_goal), -1))
    residual = self.mlp(torch.cat((history, goal), -1))
    reference = motion_goal[..., -self.residual_gain.numel() :]
    return (reference + residual * self.residual_gain).clamp(-1, 1)

  def forward(self, obs):
    return self.act(obs["history"], obs["goal_motion"], obs["goal_velocity"])

  @torch.jit.unused
  def update_normalization(self, obs):
    self.obs_normalizer.update(obs["history"][:, -1])
    self.goal_normalizer.update(
      torch.cat((obs["goal_motion"], obs["goal_velocity"]), -1)
    )
