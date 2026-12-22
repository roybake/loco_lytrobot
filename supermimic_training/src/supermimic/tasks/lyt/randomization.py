import math

import torch
import warp as wp
from mjlab.managers.event_manager import requires_model_fields

from supermimic.sim_context import SimContextSpec
from supermimic.tasks.lyt.robot import TERRAIN_PREFIX
from supermimic.tasks.lyt.sheath import SheathFriction

MODEL_FIELDS = (
  "body_mass",
  "body_inertia",
  "geom_friction",
  "dof_damping",
  "actuator_gainprm",
  "actuator_biasprm",
)


@requires_model_fields(*MODEL_FIELDS, "tendon_frictionloss")
def reset_randomization(env, env_ids):
  env.action_manager.get_term("tendons").randomization.reset(env_ids)


class LytRandomization:
  def __init__(self, env, cfg, enabled):
    self.env, self.cfg, self.enabled = env, cfg, enabled and cfg.enabled
    self.intensity = 0.0
    model = env.sim.mj_model
    self.baseline = {name: env.sim.get_default_field(name) for name in MODEL_FIELDS}
    self.root = model.body("robot/pelvis").id
    terrain = env.cfg.commands["motion"].robot.terrain
    prefix = TERRAIN_PREFIX if terrain is not None else ""
    self.floor = model.geom(f"robot/{prefix}floor").id
    self.ground = None
    if terrain is not None:
      self.ground = torch.tensor(
        [
          i
          for i in range(model.ngeom)
          if model.geom_bodyid[i] == 0
          and (model.geom_contype[i] or model.geom_conaffinity[i])
        ],
        device=env.device,
        dtype=torch.long,
      )
    self.push_bodies = torch.tensor(
      [i for i in range(1, model.nbody) if model.body_mass[i] > 0],
      device=env.device,
    )
    self.env_ids = torch.arange(env.num_envs, device=env.device)
    # Replay samples environments uniformly. Keep one quarter nominal, one
    # randomized without pushes, and half exposed to the full disturbance set.
    group = self.env_ids % 4 if terrain is not None else torch.zeros_like(self.env_ids)
    self.nominal = group == 3
    self.allow_push = group < 2
    self.mass = torch.ones((env.num_envs, model.nbody), device=env.device)
    self.damping = torch.ones((env.num_envs, model.nv), device=env.device)
    self.strength = torch.ones((env.num_envs, model.nu), device=env.device)
    self.tendon_scale = torch.ones_like(self.strength)
    self.sheath_mu = torch.zeros_like(self.strength)
    if self.enabled and cfg.sheath_friction_limit_n > 0 and cfg.sheath_mu_range[1] > 0:
      sheath = SheathFriction(
        model, env.sim.wp_data, self.sheath_mu, cfg.sheath_friction_limit_n
      )
      env.sim.wp_model.callback.act_bias = sheath.update_solver
    self.friction = torch.ones((env.num_envs, 1), device=env.device)
    self.payload = torch.zeros_like(self.friction)
    self.ground_friction = torch.full_like(
      self.friction, model.geom_friction[self.floor, 0]
    )
    self.gravity = torch.full_like(self.friction, -model.opt.gravity[2])
    self.delay_ms = torch.zeros_like(self.friction)
    self.delay_range = cfg.action_delay_ticks(env.physics_dt)
    self.episode_intensity = torch.zeros_like(self.friction)
    self.push_wait = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    self.push_remaining = torch.zeros_like(self.push_wait)
    self.push_body = torch.full_like(self.push_wait, self.root)
    self.push_vector = torch.zeros((env.num_envs, 3), device=env.device)
    # MuJoCo Warp options support per-world arrays, outside model-field events.
    env.sim.wp_model.opt.gravity = wp.array(
      [tuple(model.opt.gravity)] * env.num_envs, dtype=wp.vec3, device=env.device
    )
    self.gravity_vector = wp.to_torch(env.sim.wp_model.opt.gravity)
    substeps = env.cfg.decimation
    self.history_size = math.ceil(self.delay_range[1] / substeps) + 1
    self.history_offsets = torch.arange(
      1, self.control_history_steps + 1, device=env.device
    )
    self.remaining_ticks = torch.arange(substeps - 1, -1, -1, device=env.device)[:, None]
    self.delay_offsets = torch.zeros(
      (substeps, env.num_envs), dtype=torch.long, device=env.device
    )
    self.control_history = torch.zeros(
      (self.history_size, env.num_envs, model.nu), device=env.device
    )
    self.history_index = 0
    self.context_fields = (
      (self.mass, cfg.mass_range),
      (self.damping, cfg.damping_range),
      (self.strength, cfg.strength_range),
      (self.friction, cfg.friction_range),
      (self.payload, cfg.payload_mass_range),
      (self.ground_friction, cfg.ground_friction_range),
      (self.gravity, cfg.gravity_range),
      (self.sheath_mu, (0.0, cfg.sheath_mu_range[1])),
      (self.tendon_scale, cfg.tendon_length_scale_range),
      (self.delay_ms, (0.0, cfg.action_delay_ms_range[1])),
    )
    if terrain is not None:
      self.context_fields = ((self.episode_intensity, (0.0, 1.0)), *self.context_fields)

  def uniform(self, bounds, shape):
    return (
      torch.rand(shape, device=self.env.device) * (bounds[1] - bounds[0]) + bounds[0]
    )

  def integer(self, bounds, count):
    return torch.randint(bounds[0], bounds[1] + 1, (count,), device=self.env.device)

  def reset(self, env_ids):
    n = len(env_ids)
    level = self.intensity if self.enabled else 0.0
    intensity = level * ~self.nominal[env_ids, None]
    self.episode_intensity[env_ids] = intensity
    for values, bounds, nominal in (
      (self.mass, self.cfg.mass_range, 1.0),
      (self.damping, self.cfg.damping_range, 1.0),
      (self.strength, self.cfg.strength_range, 1.0),
      (self.friction, self.cfg.friction_range, 1.0),
      (self.payload, self.cfg.payload_mass_range, 0.0),
      (
        self.ground_friction,
        self.cfg.ground_friction_range,
        self.baseline["geom_friction"][self.floor, 0],
      ),
      (self.gravity, self.cfg.gravity_range, -self.env.sim.mj_model.opt.gravity[2]),
      (self.tendon_scale, self.cfg.tendon_length_scale_range, 1.0),
      (self.sheath_mu, self.cfg.sheath_mu_range, 0.0),
    ):
      values[env_ids] = nominal + intensity * (
        self.uniform(bounds, (n, values.shape[1])) - nominal
      )
    ticks = (self.integer(self.delay_range, n) * intensity[:, 0]).round().long()
    # At tick s of a D-tick command, read ceil((delay - s) / D) commands back.
    self.delay_offsets[:, env_ids] = (
      ticks + self.remaining_ticks
    ) // self.env.cfg.decimation
    self.delay_ms[env_ids, 0] = ticks * (1000 * self.env.physics_dt)
    model = self.env.sim.model
    # A positive limit allocates the solver rows. The callback tightens each row
    # to its current path- and load-dependent bound before the solve.
    model.tendon_frictionloss[env_ids] = (
      (intensity > 0) * self.cfg.sheath_friction_limit_n
      if self.cfg.sheath_mu_range[1] > 0 else 0.0
    )
    model.body_mass[env_ids] = self.baseline["body_mass"] * self.mass[env_ids]
    model.body_mass[env_ids, self.root] += self.payload[env_ids, 0]
    model.body_inertia[env_ids] = (
      self.baseline["body_inertia"] * self.mass[env_ids, :, None]
    )
    model.dof_damping[env_ids] = self.baseline["dof_damping"] * self.damping[env_ids]
    model.geom_friction[env_ids] = (
      self.baseline["geom_friction"] * self.friction[env_ids, :, None]
    )
    if self.ground is None:
      model.geom_friction[env_ids, self.floor, 0] = self.ground_friction[env_ids, 0]
    else:
      model.geom_friction[env_ids[:, None], self.ground[None], 0] = (
        self.ground_friction[env_ids]
      )
    for name in ("actuator_gainprm", "actuator_biasprm"):
      getattr(model, name)[env_ids] = (
        self.baseline[name] * self.strength[env_ids, :, None]
      )
    self.gravity_vector[env_ids, 2] = -self.gravity[env_ids, 0]
    self.push_wait[env_ids] = self.integer(self.cfg.push_interval_range, n)
    self.push_remaining[env_ids] = 0
    self.push_vector[env_ids] = 0
    self.env.sim.data.xfrc_applied[env_ids] = 0

  def seed(self, env_ids, controls):
    self.control_history[:, env_ids] = controls

  def substep_controls(self, controls):
    index = self.history_index
    self.control_history[index] = controls
    self.history_index = (index + 1) % self.history_size
    if not self.enabled or self.intensity == 0:
      return None
    indices = (index - self.delay_offsets) % self.history_size
    return self.control_history[indices, self.env_ids]

  @property
  def control_history_steps(self):
    # The latest command already occupies the sensor frame's final channels.
    return max(
      0, math.ceil(self.cfg.action_delay_ms_range[1] / 1000 / self.env.step_dt) - 1
    )

  def previous_controls(self):
    indices = (self.history_index - 1 - self.history_offsets) % self.history_size
    return self.control_history[indices].transpose(0, 1).flatten(1)

  def push(self):
    if not self.enabled or self.intensity == 0:
      return
    active = self.push_remaining > 0
    ready = self.allow_push & ~active
    if self.ground is not None:
      ready &= self.episode_intensity[:, 0] > 0
    start = ready & (self.push_wait <= 1)
    ids = start.nonzero().flatten()
    n = len(ids)
    direction = torch.randn((n, 3), device=self.env.device)
    direction /= direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    magnitude = self.integer(self.cfg.push_force_range, n)
    intensity = self.intensity if self.ground is None else self.episode_intensity[ids]
    self.push_vector[ids] = direction * magnitude[:, None] * intensity
    self.push_body[ids] = self.push_bodies[
      torch.randint(len(self.push_bodies), (n,), device=self.env.device)
    ]
    self.push_remaining[ids] = self.integer(self.cfg.push_duration_range, n)
    self.push_wait[ids] = self.integer(self.cfg.push_interval_range, n)
    forces = self.env.sim.data.xfrc_applied
    forces.zero_()
    forces[self.env_ids, self.push_body, :3] = torch.where(
      (active | start)[:, None], self.push_vector, 0.0
    )
    self.push_remaining.sub_(1).clamp_min_(0)
    self.push_wait -= (ready & ~start).long()


class LytRandomizationSpec(SimContextSpec):
  name = "domain_randomization"

  def bind(self, env):
    randomization = env.action_manager.get_term("tendons").randomization
    ranges = [
      bounds
      for values, bounds in randomization.context_fields
      for _ in range(values.shape[1])
    ]
    self.dim = len(ranges)
    return ranges

  def read(self, env):
    randomization = env.action_manager.get_term("tendons").randomization
    return torch.cat([values for values, _ in randomization.context_fields], -1)
