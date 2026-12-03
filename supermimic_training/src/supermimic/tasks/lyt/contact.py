import torch
import warp as wp

# The world model learns normalized RMS material-point speed in m/s.
CONTACT_SPEED_SCALE = 0.1


def material_velocity(spatial, offset):
  return spatial[..., 3:] + torch.cross(spatial[..., :3], offset, dim=-1)


class ContactSlip:
  def __init__(self, env, geoms, terrain=False):
    model, data = env.sim.mj_model, env.sim.wp_data
    self.num_envs, self.device = env.num_envs, env.device
    self.floor = model.geom("robot/floor").id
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
    self.count = wp.to_torch(data.nacon)
    self.spatial = wp.to_torch(data.cvel)
    self.subtree_com = wp.to_torch(data.subtree_com)
    self.slots = torch.arange(len(self.world), device=env.device)

  def __call__(self):
    world = self.world.clamp(0, self.num_envs - 1).long()
    valid = (
      (self.slots < self.count[0])
      & (self.dimension > 0)
      & (self.distance <= 0)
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
