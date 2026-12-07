"""Generate the 20x20 m rough ground height field for scene_terrain.xml.

The six blue goal frusta occupy six 4x4 m tiles.  Those tiles stay flat so the
6 degree entry ramps meet level ground.  Of the remaining 19 tiles, 13 carry
dense multi-scale rough terrain with the feature scale of rough.xml and the
5 cm amplitude used by scene_terrain.xml.  The rough/flat boundaries are
blended with a 0.5 m smoothstep to avoid vertical steps.
"""

import argparse
import struct
from pathlib import Path

import numpy as np
from scipy import ndimage

RES = 401
EXTENT = 20.0
CELL = EXTENT / (RES - 1)
TILE = 4.0
TAPER = 0.5
AMPLITUDE = 0.05
BASE_HEIGHT = -0.05
DEFAULT_SEED = 0

# (feature width in metres, relative weight) for the rough texture.
GAUSSIAN_COMPONENTS = (
  (1.0, 0.8),
  (0.5, 0.8),
  (0.25, 1.0),
  (0.12, 1.0),
  (0.06, 0.6),
)
SIGMOID = 1.5

# (row, col) on the 5x5 tile grid; row 0 is y=-10..-6 m, col 0 is x=-10..-6 m.
GOAL_TILES = {
  (1, 2),
  (1, 4),
  (3, 1),
  (3, 2),
  (3, 4),
  (4, 0),
}
# 13 of the 19 non-goal tiles, balanced across the four quadrants (3/3/3/4).
ROUGH_TILES = {
  (0, 1),
  (0, 2),
  (0, 3),
  (0, 4),
  (1, 0),
  (1, 1),
  (2, 0),
  (2, 2),
  (3, 0),
  (3, 3),
  (4, 1),
  (4, 2),
  (4, 4),
}


def gaussian_noise(rng, sigma):
  """Periodic, unit-variance noise smoothed at the given metre scale."""
  field = ndimage.gaussian_filter(
    rng.standard_normal((RES, RES)), sigma / CELL, mode="wrap", truncate=4
  )
  return (field - field.mean()) / field.std()


def build_field(rng):
  """Sum several scales and map the result to 0..1."""
  field = np.zeros((RES, RES), dtype=float)
  for sigma, weight in GAUSSIAN_COMPONENTS:
    field += weight * gaussian_noise(rng, sigma)
  field = (field - field.mean()) / field.std()
  return 1.0 / (1.0 + np.exp(-SIGMOID * field))


def build_mask():
  """Rough-tile coverage mask with smooth tile boundaries."""
  mask = np.zeros((RES, RES), dtype=float)
  for row, col in ROUGH_TILES:
    r0 = int(round(row * TILE / EXTENT * (RES - 1)))
    r1 = int(round((row + 1) * TILE / EXTENT * (RES - 1)))
    c0 = int(round(col * TILE / EXTENT * (RES - 1)))
    c1 = int(round((col + 1) * TILE / EXTENT * (RES - 1)))
    mask[r0:r1, c0:c1] = 1.0
  distance = ndimage.distance_transform_edt(mask) * CELL
  blend = np.clip(distance / TAPER, 0, 1)
  return blend * blend * (3 - 2 * blend)


def build_heightfield(rng):
  field = build_field(rng) * build_mask() * AMPLITUDE
  field = np.clip(field, 0, AMPLITUDE)
  peak = float(field.max())
  if peak <= 0:
    raise ValueError("Generated height field is flat")
  field = field / peak * AMPLITUDE
  indices = np.arange(RES)
  distance = np.minimum(indices, RES - 1 - indices) * CELL
  blend = np.clip(distance / TAPER, 0, 1)
  blend = blend * blend * (3 - 2 * blend)
  return BASE_HEIGHT + (field - BASE_HEIGHT) * np.outer(blend, blend)


def write_bin(path, field):
  data = ((field - BASE_HEIGHT) / (AMPLITUDE - BASE_HEIGHT)).astype("<f4")
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("wb") as stream:
    stream.write(struct.pack("<ii", RES, RES))
    stream.write(data.tobytes())


def main():
  base = Path(__file__).resolve().parent
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, help="write only this path")
  args = parser.parse_args()

  field = build_heightfield(np.random.default_rng(DEFAULT_SEED))
  outputs = (
    [args.output]
    if args.output
    else [
      base / "robot/terrains/rough_ground.bin",
      base.parent / "robot/terrains/rough_ground.bin",
    ]
  )
  for path in outputs:
    write_bin(path, field)
    print(f"wrote {path}")

  print(
    f"height {field.min() * 100:.2f}..{field.max() * 100:.2f} cm, "
    f"rough coverage {100 * (field > 0.001).mean():.1f}%"
  )
  for row, col in sorted(GOAL_TILES):
    r0 = int(round(row * TILE / EXTENT * (RES - 1)))
    r1 = int(round((row + 1) * TILE / EXTENT * (RES - 1)))
    c0 = int(round(col * TILE / EXTENT * (RES - 1)))
    c1 = int(round((col + 1) * TILE / EXTENT * (RES - 1)))
    peak = float(field[r0:r1, c0:c1].max())
    if peak > 0:
      raise ValueError(f"Goal tile {(row, col)} is not flat: {peak:.4f} m")


if __name__ == "__main__":
  main()
