from __future__ import annotations

import torch
from torch import nn


class GradientStartSampler(nn.Module):
  """Predict rollout gradient norms from 32 quantiles of the critic's value."""

  def __init__(self, device: str):
    super().__init__()
    self.register_buffer("norms", torch.ones(32, device=device))

  @torch.no_grad()
  def sample(
    self, values: torch.Tensor, batch_size: int
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    count = values.numel()
    order = values.argsort()
    quantiles = torch.empty_like(order)
    quantiles[order] = torch.arange(count, device=values.device) * 32 // count
    middle = self.norms[16].clamp_min(1e-12)
    rates = self.norms.clamp(min=middle / 30, max=middle * 30)[quantiles]
    probabilities = rates / rates.sum()
    indices = torch.multinomial(probabilities, batch_size, replacement=True)
    # Inverse rate relative to a uniform draw from the candidate pool.
    weights = 1.0 / (count * probabilities[indices])
    return indices, weights, quantiles[indices]

  @torch.no_grad()
  def update(self, quantiles: torch.Tensor, norms: torch.Tensor) -> None:
    clipped = norms.clamp(max=30 * norms.median())
    totals = torch.zeros_like(self.norms).scatter_add_(0, quantiles, clipped)
    counts = torch.zeros_like(self.norms).scatter_add_(
      0, quantiles, torch.ones_like(clipped)
    )
    means = totals / counts.clamp_min(1)
    self.norms.add_(torch.where(counts > 0, (means - self.norms) / 200, 0.0))
