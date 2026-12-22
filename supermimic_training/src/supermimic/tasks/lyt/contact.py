import math

import numpy as np
import torch
import warp as wp

# The world model learns normalized RMS material-point speed in m/s.
CONTACT_SPEED_SCALE = 0.1
# Foot-local x coordinate separating the heel and forefoot pads, in metres.
FOOT_ARCH_X = wp.constant(0.04)


def material_velocity(spatial, offset):
  return spatial[..., 3:] + torch.cross(spatial[..., :3], offset, dim=-1)


@wp.kernel
def _sole_contacts(
  count: wp.array[int], worlds: wp.array[int], pairs: wp.array[wp.vec2i],
  dist: wp.array[float], margin: wp.array[float], dim: wp.array[int], point: wp.array[wp.vec3],
  frame: wp.array[wp.mat33], body_id: wp.array[int], region_id: wp.array[int],
  xpos: wp.array2d[wp.vec3], xmat: wp.array2d[wp.mat33],
  flat_normal_z: float, result: wp.array2d[float],
):
  i = wp.tid()
  if i >= count[0] or dist[i] >= margin[i] or dim[i] <= 0:
    return
  world = worlds[i]
  a, b = pairs[i][0], pairs[i][1]
  if world < 0 or a < 0 or b < 0:
    return
  foot = a
  if body_id[a] == 0:
    foot = b
  elif body_id[b] != 0:
    return
  region = region_id[foot]
  if region < 0:
    return
  side = region // 4
  if region % 4 == 0:
    body = body_id[foot]
    local = wp.transpose(xmat[world, body]) * (point[i] - xpos[world, body])
    if local[0] >= FOOT_ARCH_X:
      region += 1
  wp.atomic_max(result, world, region, 1.0)
  if wp.abs(frame[i][0, 2]) < flat_normal_z:
    wp.atomic_max(result, world, 4 * side + 3, 1.0)


class SoleContacts:
  """Per foot: heel, forefoot, toes, and whether any ground contact is inclined."""

  def __init__(self, env, geoms):
    model, self.data = env.sim.mj_model, env.sim.wp_data
    self.device, self.num_envs = env.device, env.num_envs
    region = np.full(model.ngeom, -1, dtype=np.int32)
    region[geoms] = [0, 2, 4, 6]  # Right foot/toes, then left foot/toes.
    self.region = wp.array(region, device=str(env.device))
    self.body = env.sim.wp_model.geom_bodyid

  def __call__(self):
    d, c = self.data, self.data.contact
    result = torch.zeros((self.num_envs, 8), device=self.device)
    wp.launch(
      _sole_contacts, dim=c.worldid.shape[0],
      inputs=[d.nacon, c.worldid, c.geom, c.dist, c.includemargin, c.dim, c.pos, c.frame,
              self.body, self.region, d.xpos, d.xmat, math.cos(math.radians(1))],
      outputs=[wp.from_torch(result)], device=self.region.device,
      stream=(wp.stream_from_torch(torch.cuda.current_stream(self.device))
              if result.is_cuda else None),
    )
    return result


class ContactSlip:
  def __init__(self, env, geoms, terrain=False):
    model, data = env.sim.mj_model, env.sim.wp_data
    self.num_envs, self.device = env.num_envs, env.device
    self.floor = None if terrain else model.geom("robot/floor").id
    self.ground = None
    if terrain:
      self.ground = torch.as_tensor(
        model.geom_bodyid == 0, device=env.device, dtype=torch.bool
      )
    self.geoms = tuple(
      (int(g), int(model.geom_bodyid[g]), int(model.body_rootid[model.geom_bodyid[g]]))
      for g in geoms
    )
    self.position = wp.to_torch(data.contact.pos)
    self.geom = wp.to_torch(data.contact.geom)
    self.world = wp.to_torch(data.contact.worldid)
    self.dimension = wp.to_torch(data.contact.dim)
    self.distance = wp.to_torch(data.contact.dist)
    self.margin = wp.to_torch(data.contact.includemargin)
    self.count = wp.to_torch(data.nacon)
    self.spatial = wp.to_torch(data.cvel)
    self.subtree_com = wp.to_torch(data.subtree_com)
    self.slots = torch.arange(len(self.world), device=env.device)

  def __call__(self):
    world = self.world.clamp(0, self.num_envs - 1).long()
    valid = (
      (self.slots < self.count[0])
      & (self.dimension > 0)
      & (self.distance < self.margin)
      & (self.world >= 0)
      & (self.world < self.num_envs)
    )
    if self.ground is None:
      floor0, floor1 = (self.geom == self.floor).unbind(-1)
    else:
      floor0, floor1 = self.ground[self.geom.clamp(0, len(self.ground) - 1)].unbind(-1)
    speeds = []
    for geom, body, root in self.geoms:
      matched = valid & (
        (floor0 & (self.geom[:, 1] == geom)) | (floor1 & (self.geom[:, 0] == geom))
      )
      velocity = material_velocity(
        self.spatial[world, body], self.position - self.subtree_com[world, root]
      )
      squared = velocity[..., :2].square().sum(-1)
      total = torch.zeros(self.num_envs, device=self.device)
      count = torch.zeros_like(total)
      total.scatter_add_(0, world, torch.where(matched, squared, 0.0))
      count.scatter_add_(0, world, matched.float())
      speeds.append((total / count.clamp_min(1)).sqrt())
    return torch.stack(speeds, -1)


def support_score(speed, contacts, expected, scale):
  contacts = contacts.clamp(0, 1).reshape(-1, 2, 2)
  cost = (1 + (speed / scale).square()).sqrt() - 1
  scores = ((1 - cost.reshape(-1, 2, 2)) * contacts).sum(-1)
  scores = scores / contacts.sum(-1).clamp_min(1e-6)
  weights = torch.maximum(contacts.amax(-1), expected.clamp(0, 1))
  count = weights.sum(-1)
  return torch.where(
    count > 1e-6,
    (scores * weights).sum(-1) / count.clamp_min(1e-6),
    1.0,
  )
