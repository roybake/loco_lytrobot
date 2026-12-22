"""Straight-walk reference indexed by the phase of both legs, not world heading."""

import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss

from .config import step_length

# Both training and playback use twelve leg joint angles, velocities, then
# the two foot positions in the pelvis frame (radians, rad/s, metres).
JOINTS = slice(0, 12)
VELOCITIES = slice(12, 24)
FEET = slice(24, 30)
PHASE_BINS = 100
MIDSTANCE_WIDTH = 0.05  # metres fore/aft of the pelvis
MIDSTANCE_KNEE_TOL_DEG = 3.0
KNEE_RATE_WINDOW_S = 0.1
START_FOOT_TOLERANCE_M = 0.01


def first_step_distance(cfg):
  return 0.25 * step_length(cfg.walking_speed[0])


def midstance_weight(foot_x, support):
  return (support * (1 - (foot_x / MIDSTANCE_WIDTH).square()).clamp_min(0)).detach()


def transition_knee_cost(angle, velocity, load, fraction, standing, midstance):
  """Excess loaded flexion in units of the knee tolerance; flexion is negative."""
  tolerance = np.deg2rad(MIDSTANCE_KNEE_TOL_DEG)
  reference = standing + fraction * (midstance - standing)
  depth = ((reference - angle) / tolerance - 1).clip(0, None)
  rate = (-velocity * KNEE_RATE_WINDOW_S / tolerance - 1).clip(0, None)
  return ((1 - fraction) * load.clip(0, 1) * (depth + rate)).sum(axis=-1)


def cycle_boundaries(lead):
  """Right foot passes the left going forward, once per complete stride."""
  return np.flatnonzero((lead[:-1] <= 0) & (lead[1:] > 0)) + 1


def complete_cycles(features):
  boundaries = cycle_boundaries(features[:, 24] - features[:, 27])
  lengths = np.diff(boundaries)
  t = boundaries[:-1, None] + lengths[:, None] * np.arange(PHASE_BINS) / PHASE_BINS
  left = t.astype(int)
  frac = (t - left)[..., None]
  return features[left] * (1 - frac) + features[left + 1] * frac, lengths


def forward_reach(cycles):
  """Peak right and left foot lead in the pelvis frame over each whole stride."""
  lead = cycles[..., 24] - cycles[..., 27]
  return np.stack((lead.max(axis=-1), -lead.min(axis=-1)), axis=-1)


def gait_features(frame):
  return torch.cat((frame[..., 5:17], frame[..., 23:35], frame[..., 35:41]), -1)


class StraightGait:
  def __init__(self, features, standing, speed, dt, device):
    cycles, periods = complete_cycles(features)
    if len(periods) == 0:
      raise ValueError("B3_walk has no complete right-to-right stride")
    self.template = cycles.mean(0)
    self.seconds = float(np.median(periods)) * dt
    self.speed = speed
    self.table = torch.as_tensor(self.template, device=device, dtype=torch.float32)
    self.standing = standing.to(self.table)
    self.reach = self.table.new_tensor(forward_reach(self.template))
    # Give joint and foot trajectories comparable influence when locating phase.
    self.scale = self.table.new_tensor([np.deg2rad(10)] * 12 + [1.0] * 12 + [0.05] * 6)
    keys = self.table / self.scale
    self.keys = keys.T.contiguous()
    self.key_norm = keys.square().sum(-1)

  def stride_scale(self, speed):
    # Preserve the measured B3 stride at its recorded speed.
    return step_length(speed) / step_length(self.speed)

  def similarity(
    self, pair, speed, interval, support, knee_target, walking_min, stride_scale
  ):
    past, present = (gait_features(frame) for frame in pair.chunk(2, dim=-1))
    fraction = (speed / walking_min).clamp(0, 1)[:, None]
    amplitude = fraction * stride_scale[:, None]
    rate = speed.clamp_min(walking_min) / (self.speed * stride_scale)
    # Phase comes only from the earlier physical pose. The policy must produce
    # its successor after the elapsed 100 ms, including the correct swing leg.
    with torch.no_grad():
      query = torch.cat(
        (past[:, JOINTS], past[:, VELOCITIES] / rate[:, None], past[:, FEET]), -1
      )
      # Match the scaled template without dividing by stride amplitude at rest.
      query = (query - (1 - amplitude) * self.standing) / self.scale
      nearest = (amplitude * self.key_norm - 2 * (query @ self.keys)).argmin(-1)
      phase = nearest + interval * rate * PHASE_BINS / self.seconds
      index = phase.floor().long()
      target = torch.lerp(
        self.table[index % PHASE_BINS],
        self.table[(index + 1) % PHASE_BINS],
        (phase - index)[:, None],
      )
      full_span = target[:, 24] - target[:, 27]
      target = torch.lerp(self.standing, target, amplitude)
      target[:, VELOCITIES] *= rate[:, None]
    residual = (present - target) / self.scale
    mse = (
      sum(residual[:, group].square().mean(-1) for group in (JOINTS, VELOCITIES, FEET))
      / 3
    )
    # The full-pose average dilutes one loaded knee among twelve joints.
    # Use contact and the measured foot position, so a swing knee stays free.
    foot_x = present[:, 24:30:3]
    midstance = midstance_weight(foot_x, support)
    knee_target = torch.lerp(self.standing[3:12:6], knee_target, fraction)
    knee_error = (present[:, 3:12:6] - knee_target) / np.deg2rad(MIDSTANCE_KNEE_TOL_DEG)
    knee_cost = (
      midstance
      * smooth_l1_loss(knee_error, torch.zeros_like(knee_error), reduction="none")
    ).sum(-1)

    # Locate each peak in B3, then score the foot separation at the requested amplitude.
    span = foot_x[:, 0] - foot_x[:, 1]
    reference_span = target[:, 24] - target[:, 27]
    peak = torch.where(full_span > 0, self.reach[0], self.reach[1])
    extension = (full_span.abs() / peak).pow(4)
    reach_cost = extension * smooth_l1_loss(
      span / 0.05, reference_span / 0.05, reduction="none"
    )
    return 1 / (1 + mse) - 0.5 * (knee_cost + reach_cost)
