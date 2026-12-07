"""Straight-walk reference indexed by the phase of both legs, not world heading."""

import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss

# Both training and playback use twelve leg joint angles, velocities, then
# the two foot positions in the pelvis frame (radians, rad/s, metres).
JOINTS = slice(0, 12)
VELOCITIES = slice(12, 24)
FEET = slice(24, 30)
PHASE_BINS = 100
MIDSTANCE_WIDTH = 0.05  # metres fore/aft of the pelvis
MIDSTANCE_KNEE_TOL_DEG = 3.0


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
  def __init__(self, features, speed, dt, device):
    cycles, periods = complete_cycles(features)
    if len(periods) == 0:
      raise ValueError("B3_walk has no complete right-to-right stride")
    self.template = cycles.mean(0)
    self.seconds = float(np.median(periods)) * dt
    self.speed = speed
    self.table = torch.as_tensor(self.template, device=device, dtype=torch.float32)
    self.reach = self.table.new_tensor(forward_reach(self.template))
    # Give joint and foot trajectories comparable influence when locating phase.
    self.scale = self.table.new_tensor([np.deg2rad(10)] * 12 + [1.0] * 12 + [0.05] * 6)
    keys = self.table / self.scale
    self.keys = keys.T.contiguous()
    self.key_norm = keys.square().sum(-1)

  def similarity(self, pair, speed, interval, support, knee_target, walking_min):
    past, present = (gait_features(frame) for frame in pair.chunk(2, dim=-1))
    rate = speed / self.speed
    # Phase comes only from the earlier physical pose. The policy must produce
    # its successor after the elapsed 100 ms, including the correct swing leg.
    with torch.no_grad():
      query = (
        torch.cat(
          (
            past[:, JOINTS],
            past[:, VELOCITIES] / rate[:, None].clamp_min(0.1),
            past[:, FEET],
          ),
          -1,
        )
        / self.scale
      )
      nearest = (self.key_norm - 2 * (query @ self.keys)).argmin(-1)
      phase = nearest + interval * rate * PHASE_BINS / self.seconds
      index = phase.floor().long()
      target = torch.lerp(
        self.table[index % PHASE_BINS],
        self.table[(index + 1) % PHASE_BINS],
        (phase - index)[:, None],
      )
      target[:, VELOCITIES] *= rate[:, None]
    residual = (present - target) / self.scale
    mse = (
      sum(residual[:, group].square().mean(-1) for group in (JOINTS, VELOCITIES, FEET))
      / 3
    )
    # The full-pose average dilutes one loaded knee among twelve joints.
    # Use contact and the measured foot position, so a swing knee stays free.
    foot_x = present[:, 24:30:3]
    midstance = (
      support * (1 - (foot_x / MIDSTANCE_WIDTH).square()).clamp_min(0)
    ).detach()
    knee_error = (present[:, 3:12:6] - knee_target) / np.deg2rad(MIDSTANCE_KNEE_TOL_DEG)
    knee_cost = (
      midstance
      * smooth_l1_loss(knee_error, torch.zeros_like(knee_error), reduction="none")
    ).sum(-1)

    # A slower replay of B3 changes the time to reach full stride, not its span.
    # Near either leg's peak, compare signed inter-foot distance directly in metres.
    span = foot_x[:, 0] - foot_x[:, 1]
    reference_span = target[:, 24] - target[:, 27]
    peak = torch.where(reference_span > 0, self.reach[0], self.reach[1])
    extension = (reference_span.abs() / peak).pow(4)
    reach_cost = extension * smooth_l1_loss(
      span / 0.05, reference_span / 0.05, reduction="none"
    )
    walking = (speed >= walking_min - 1e-6).to(speed)
    return 1 / (1 + mse) - 0.5 * walking * (knee_cost + reach_cost)
