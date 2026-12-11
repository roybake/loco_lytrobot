import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_mul
from torch import nn

from .config import ROOT
from .episode import yaw_rotation


class TerrainGeometry(nn.Module):
  """The XML's heightfield and six frusta, shared by independent physics worlds."""

  def __init__(self, cfg, device):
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
    for name, value in (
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

  def sample_start(self, count):
    xy = 2 * torch.rand((count, 2), device=self.centers.device) - 1
    return self.origin[:2] + xy * (self.extent - self.inset)

  def sample_route(self, count):
    return torch.rand((count, self.goal_count), device=self.centers.device).argsort(-1)

  def reached(self, xy, target):
    return (target - xy).norm(dim=-1) <= self.goal_radius

  def bearing(self, xy, target):
    delta = target - xy
    return torch.atan2(delta[..., 1], delta[..., 0])

  def spawn_pose(self, standing, xy, target):
    pose = standing.expand(len(xy), -1).clone()
    yaw = self.bearing(xy, target)
    pose[:, :2] = xy
    pose[:, 2] += self.height(xy)
    pose[:, 3:7] = quat_mul(yaw_rotation(yaw), pose[:, 3:7])
    return pose
