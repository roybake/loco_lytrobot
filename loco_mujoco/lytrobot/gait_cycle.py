import numpy as np

from .command_config import STRIDE_SPEEDS, step_length


KNEES = np.array([8, 14])
KNEE_RATES = KNEES + 18
FOOT_X = np.array([35, 38])
KNEE_TOLERANCE = np.deg2rad(3)
PHASE_BINS = 100
START_FOOT_TOLERANCE_M = 0.01


def first_step_distance(min_speed):
    return 0.25 * step_length(min_speed)


def first_landing(planted, feet, air, travel, direction, min_speed, xp):
    planted = planted & feet & (xp.linalg.norm(travel, axis=-1) <= START_FOOT_TOLERANCE_M)
    landed = feet & (air >= 0.04)
    forward = travel @ direction >= first_step_distance(min_speed)
    # Once either foot lands, later steps cannot repair a missed first step.
    return planted & ~xp.any(landed), xp.any(landed & planted[::-1] & forward)


def gait_features(frame, xp):
    return xp.concatenate((frame[..., 5:17], frame[..., 23:41]), axis=-1)


def complete_cycles(features):
    """Interpolate complete right-to-right stride cycles from gait features."""
    features = np.asarray(features)
    lead = features[:, 24] - features[:, 27]
    boundaries = np.flatnonzero((lead[:-1] <= 0) & (lead[1:] > 0)) + 1
    lengths = np.diff(boundaries)
    if not len(lengths):
        return np.empty((0, PHASE_BINS, features.shape[-1]), dtype=features.dtype), lengths
    t = boundaries[:-1, None] + lengths[:, None] * np.arange(PHASE_BINS) / PHASE_BINS
    left = t.astype(int)
    frac = (t - left)[..., None]
    return features[left] * (1 - frac) + features[left + 1] * frac, lengths


def forward_reach(cycles):
    """Peak right and left foot lead in the pelvis frame over each whole stride."""
    lead = cycles[..., 24] - cycles[..., 27]
    return np.stack((lead.max(axis=-1), -lead.min(axis=-1)), axis=-1)


class StraightGait:
    def __init__(self, walk, standing, contacts, speed, preferred, dt, first_step):
        cycles, periods = complete_cycles(gait_features(walk, np))
        middle = contacts & (np.abs(walk[:, FOOT_X]) < 0.05)
        if not len(periods) or not middle.any(0).all():
            raise ValueError("B3_walk requires a complete stride and midstance samples on both legs")
        self.knee = np.array([np.median(walk[mask, col]) for mask, col in zip(middle.T, KNEES)])
        self.table = cycles.mean(0).astype(np.float32)
        self.standing = gait_features(standing, np)
        self.speed, self.seconds, self.preferred = speed, np.median(periods)*dt, preferred
        self.swing, self.start, self.travel = first_step
        self.scale = np.asarray([np.deg2rad(10)]*12 + [1.0]*12 + [0.05]*6, dtype=np.float32)
        keys = (self.table - self.standing) / self.scale
        self.keys, self.key_norm = keys.T, (keys**2).sum(-1)

    def stride_scale(self, speed, xp):
        low, high = STRIDE_SPEEDS[0], STRIDE_SPEEDS[-1]
        fraction = xp.clip((speed-low)/(high-low), 0, 1)
        return (step_length(low) + fraction*(step_length(high)-step_length(low))) / step_length(self.speed)

    def start_score(self, tick, frame, travel, direction, support, xp):
        index = xp.minimum(tick, len(self.start) - 1)
        target = xp.asarray(self.start)[index]
        stance = 1 - self.swing
        drift = travel[stance] / START_FOOT_TOLERANCE_M
        planted = support[stance] / (1 + xp.sum(drift**2))
        reach = travel[self.swing] @ direction
        reach_error = (reach - xp.asarray(self.travel)[index]) / 0.05
        knees = (frame[KNEES] - target[KNEES]) / np.deg2rad(10)
        lateral = (frame[18] - target[18]) / 0.10
        score = planted / (1 + (lateral**2 + xp.mean(knees**2) + reach_error**2) / 3)
        return score, target[18]

    def cycle_score(self, history, speed, minimum, stride, dt, xp):
        # Locate the phase from the older pose only, then score its physical successor.
        past = gait_features(history[0], xp)
        current = gait_features(history[-1], xp)
        amplitude = stride * xp.clip(speed / minimum, 0.0, 1.0)
        rate = xp.maximum(speed, minimum) / (self.speed * stride)
        scale = xp.asarray(self.scale)
        standing = xp.asarray(self.standing)
        query = xp.concatenate((past[:12], past[12:24] / rate, past[24:]))
        projection = ((query - standing) / scale) @ xp.asarray(self.keys)
        nearest = xp.argmin(amplitude * xp.asarray(self.key_norm) - 2 * projection)
        phase = nearest + (len(history) - 1) * dt * rate * PHASE_BINS / self.seconds
        index = xp.floor(phase).astype(int)
        table = xp.asarray(self.table)
        pose = table[index % PHASE_BINS]
        pose = pose + (phase - index) * (table[(index + 1) % PHASE_BINS] - pose)
        target = standing + amplitude * (pose - standing)
        target = xp.concatenate((target[:12], target[12:24] * rate, target[24:]))
        errors = ((current - target) / scale)**2
        return 1 / (1 + (errors[:12].mean() + errors[12:24].mean() + errors[24:].mean()) / 3)


def transition_cost(frame, load, fraction, standing, knee, xp):
    reference = standing + fraction*(knee-standing)
    depth = xp.maximum((reference-frame[KNEES])/KNEE_TOLERANCE - 1, 0)
    rate = xp.maximum(-frame[KNEE_RATES]*0.1/KNEE_TOLERANCE - 1, 0)
    return ((1-fraction)*load*(depth+rate)).sum()
