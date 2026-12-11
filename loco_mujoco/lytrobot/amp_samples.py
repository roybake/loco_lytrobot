import numpy as np


def expert_windows(
  recordings, standing, maximum, offset, velocity_slice, count_total, rng
):
  observations, speeds = [], []
  for table, speed in recordings:
    frames = np.linspace(
      offset, len(table) - 2, min(count_total, len(table) - offset - 1)
    )
    rate = (
      rng.uniform(*(np.asarray(maximum) / speed), len(frames))
      if speed is not None
      else np.ones(len(frames))
    )
    past = np.maximum(frames - offset * rate, 0.0)
    pair = []
    for time in (past, frames):
      left = time.astype(int)
      right = np.minimum(left + 1, len(table) - 1)
      fraction = (time - left)[:, None]
      before, after = table[left], table[right].copy()
      sign = np.where((before[:, 1:5] * after[:, 1:5]).sum(-1) < 0, -1, 1)
      after[:, 1:5] *= sign[:, None]
      value = before * (1 - fraction) + after * fraction
      value[:, 1:5] /= np.linalg.norm(value[:, 1:5], axis=-1, keepdims=True)
      value[:, velocity_slice] *= rate[:, None]
      pair.append(value)
    observations.append(np.concatenate(pair, axis=-1))
    start = velocity_slice.start
    speeds.append(np.linalg.norm(pair[1][:, start : start + 2], axis=-1))
  observations = np.concatenate(observations).astype(np.float32)
  speeds = np.concatenate(speeds)
  # Keep complete static holds distinct from moving startup/braking frames.
  stationary = np.concatenate((standing, standing), axis=-1)
  selections = [stationary[rng.integers(len(stationary), size=count_total // 5)]]
  for mask, count in (
    ((speeds >= 0.01) & (speeds < maximum[0]), count_total // 5),
    (speeds >= maximum[0], count_total - 2 * (count_total // 5)),
  ):
    candidates = np.flatnonzero(mask)
    if not len(candidates):
      raise ValueError("Reference data must include startup/braking and steady walking")
    selections.append(
      observations[rng.choice(candidates, count, replace=len(candidates) < count)]
    )
  return np.concatenate(selections)
