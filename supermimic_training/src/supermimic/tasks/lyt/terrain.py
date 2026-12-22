import mujoco
import numpy as np
import torch
import torch.nn.functional as F
from mjlab.utils.lab_api.math import quat_apply, quat_mul
from torch import nn

from .config import ROOT
from .episode import standing_configuration, yaw_rotation
from .robot import FEET


def standing_sole(model, spacing):
  """Footprint radius and lowest mesh samples in the XML standing pose."""
  data = mujoco.MjData(model)
  data.qpos[:] = standing_configuration(model)
  mujoco.mj_forward(model, data)
  points = []
  for name in sum(FEET, ()):
    geom = model.geom(name).id
    mesh = model.geom_dataid[geom]
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    vertices = model.mesh_vert[start : start + count]
    rotation = data.geom_xmat[geom].reshape(3, 3)
    points.append(vertices @ rotation.T + data.geom_xpos[geom])
  points = np.concatenate(points)
  points[:, :2] -= data.qpos[:2]
  points[:, 2] -= points[:, 2].min()
  radius = np.linalg.norm(points[:, :2], axis=1).max()
  points = points[points[:, 2].argsort()]
  cells = np.floor(points[:, :2] / spacing).astype(int)
  return radius, points[np.unique(cells, axis=0, return_index=True)[1]]


class TerrainGeometry(nn.Module):
  """The XML's heightfield and six frusta, shared by independent physics worlds."""

  def __init__(self, cfg, device, robot_model):
    super().__init__()
    model = mujoco.MjModel.from_xml_path(str(ROOT / cfg.scene_path))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    floor = model.geom("floor").id
    field = int(model.geom_dataid[floor])
    rows, cols = int(model.hfield_nrow[field]), int(model.hfield_ncol[field])
    start = int(model.hfield_adr[field])
    size = model.hfield_size[field]
    self.rows, self.cols = rows, cols
    self.inset, self.goal_radius = cfg.spawn_inset, cfg.goal_radius
    centers, bottoms, tops, heights = [], [], [], []
    for i in range(model.ngeom):
      if not model.geom(i).name.startswith("terrain_frustum_"):
        continue
      mesh = int(model.geom_dataid[i])
      adr, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
      vertices = (
        model.mesh_vert[adr : adr + count] @ data.geom_xmat[i].reshape(3, 3).T
        + data.geom_xpos[i]
      )
      low, high = vertices.min(0), vertices.max(0)
      upper = vertices[np.isclose(vertices[:, 2], high[2], atol=1e-6)]
      centers.append((low[:2] + high[:2]) / 2)
      bottoms.append((high[:2] - low[:2]) / 2)
      tops.append(np.ptp(upper[:, :2], axis=0) / 2)
      heights.append((low[2], high[2]))
    if len(centers) != 6:
      raise ValueError("scene_terrain.xml must contain the six blue target frusta")
    self.goal_count = len(centers)
    spacing = 2 * size[:2] / np.array([cols - 1, rows - 1])
    radius, sole = standing_sole(robot_model, spacing / 2)
    for name, value in (
      ("sole", sole),
      ("origin", model.geom_pos[floor]),
      ("extent", size[:2]),
      (
        "elevation",
        model.hfield_data[start : start + rows * cols].reshape(rows, cols) * size[2],
      ),
      ("centers", np.asarray(centers)),
      ("bottoms", np.asarray(bottoms)),
      ("tops", np.asarray(tops)),
      ("heights", np.asarray(heights)),
      ("plane_height", model.geom_pos[model.geom("terrain_infinite_ground").id, 2]),
    ):
      self.register_buffer(
        name, torch.as_tensor(value, device=device, dtype=torch.float32)
      )
    if cfg.spawn_inset >= float(size[:2].min()):
      raise ValueError("Terrain spawn inset must fit inside the green rectangle")
    # A level patch covering both feet permits any initial route heading.
    x = torch.linspace(-1, 1, cols, device=device)
    y = torch.linspace(-1, 1, rows, device=device)
    local = torch.stack(torch.meshgrid(x, y, indexing="xy"), -1) * self.extent
    xy = self.origin[:2] + local
    height = self.height(xy)[None, None]
    pad = tuple(np.ceil(radius / spacing[::-1]).astype(int).tolist())
    kernel = tuple(2 * p + 1 for p in pad)
    high = F.max_pool2d(height, kernel, stride=1, padding=pad)
    low = -F.max_pool2d(-height, kernel, stride=1, padding=pad)
    inside = (local.abs() <= self.extent - max(self.inset, radius)).all(-1)
    starts = xy[inside & (high == low)[0, 0]]
    if not len(starts):
      raise ValueError("No level terrain patch fits the feet_down footprint")
    self.register_buffer("standing_starts", starts)

  def _surfaces(self, xy):
    xy = torch.nan_to_num(xy, nan=0.0, posinf=1e6, neginf=-1e6)
    local = xy - self.origin[:2]
    grid = (local / self.extent + 1) * 0.5
    x = (grid[..., 0] * (self.cols - 1)).clamp(0, self.cols - 1)
    y = (grid[..., 1] * (self.rows - 1)).clamp(0, self.rows - 1)
    col, row = x.long().clamp(max=self.cols - 2), y.long().clamp(max=self.rows - 2)
    fx, fy = x - col, y - row
    z00, z10 = self.elevation[row, col], self.elevation[row, col + 1]
    z01, z11 = self.elevation[row + 1, col], self.elevation[row + 1, col + 1]
    # MuJoCo splits each cell from (0, 0) to (1, 1).
    ground = (
      torch.where(
        fx <= fy,
        z00 + fy * (z01 - z00) + fx * (z11 - z01),
        z00 + fx * (z10 - z00) + fy * (z11 - z10),
      )
      + self.origin[2]
    )
    ground = torch.where(
      (local.abs() <= self.extent).all(-1), ground, self.plane_height
    )
    offset = xy[..., None, :] - self.centers
    sides = (self.bottoms - offset.abs()) / (self.bottoms - self.tops)
    slope = sides.amin(-1).clamp(0, 1)
    frusta = self.heights[:, 0] + slope * (self.heights[:, 1] - self.heights[:, 0])
    frusta = torch.where(
      (offset.abs() <= self.bottoms).all(-1), frusta, self.plane_height
    )
    return ground, frusta, sides, offset

  def height(self, xy):
    ground, frusta, _, _ = self._surfaces(xy)
    return torch.maximum(ground, frusta.amax(-1))

  def ramp_surface(self, xy):
    """Surface height and exposed ramp face ID (-1 on ground or platform tops)."""
    ground, frusta, sides, offset = self._surfaces(xy)
    z, platform = frusta.max(-1)
    index = platform[..., None, None].expand(*platform.shape, 1, 2)
    fraction, axis = sides.gather(-2, index).squeeze(-2).min(-1)
    offset = offset.gather(-2, index).squeeze(-2)
    positive = offset.gather(-1, axis[..., None]).squeeze(-1) > 0
    face = 4 * platform + 2 * axis + positive.long()
    exposed = (z > ground) & (fraction > 0) & (fraction < 1)
    return torch.maximum(ground, z), torch.where(exposed, face, -1)

  def outside(self, xy):
    return ((xy - self.origin[:2]).abs() > self.extent).any(-1)

  def sample_start(self, count, moving=None):
    starts = self.standing_starts
    standing = starts[torch.randint(len(starts), (count,), device=starts.device)]
    if moving is None:
      return standing
    xy = 2 * torch.rand((count, 2), device=self.centers.device) - 1
    walking = self.origin[:2] + xy * (self.extent - self.inset)
    return torch.where(moving[:, None], walking, standing)

  def sample_route(self, count):
    return torch.rand((count, self.goal_count), device=self.centers.device).argsort(-1)

  def reached(self, xy, target):
    return (target - xy).norm(dim=-1) <= self.goal_radius

  def bearing(self, xy, target):
    delta = target - xy
    return torch.atan2(delta[..., 1], delta[..., 0])

  def spawn_pose(self, standing, xy, target):
    pose = standing.expand(len(xy), -1).clone()
    rotation = yaw_rotation(self.bearing(xy, target))
    feet = self.sole.expand(len(xy), -1, -1)
    feet = quat_apply(rotation[:, None].expand(-1, feet.shape[1], -1), feet)
    pose[:, :2] = xy
    lift = self.height(xy[:, None] + feet[..., :2]) - feet[..., 2]
    pose[:, 2] += lift.amax(-1)
    pose[:, 3:7] = quat_mul(rotation, pose[:, 3:7])
    return pose
