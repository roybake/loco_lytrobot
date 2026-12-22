from itertools import pairwise

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_mul
from torch import nn

from .amp_equations import reward_components, style_reward, task_reward
from .amp_samples import expert_windows
from .contact import FOOT_ARCH_X, SoleContacts
from .episode import ground_height, launch_steps, yaw_rotation
from .gait_cycle import (
  MIDSTANCE_WIDTH,
  START_FOOT_TOLERANCE_M,
  StraightGait,
  first_step_distance,
  gait_features,
  midstance_weight,
  transition_knee_cost,
)
from .policy import heading
from .robot import FEET, TRACKED, build_model

JOINTS = [
  f"{joint}_{side}"
  for side in ("r", "l")
  for joint in (
    "hip_flexion",
    "hip_adduction",
    "hip_rotation",
    "knee_angle",
    "ankle_angle",
    "subtalar_angle",
  )
]
FRAME_DIM = 41
TASK_SCALE, STYLE_WEIGHT = 0.125, 0.3
# Foot within 5 cm of the pelvis along its forward axis: middle of stance in B3.
KNEE_COLUMNS = [5 + JOINTS.index(f"knee_angle_{side}") for side in ("r", "l")]
KNEE_RATE_COLUMNS = [i + len(JOINTS) + 6 for i in KNEE_COLUMNS]
FOOT_X_COLUMNS = [FRAME_DIM - 6, FRAME_DIM - 3]


def motion_frame(pose, joints, velocities, linear, angular, foot_positions, height):
  quat = pose[:, 3:7]
  tilt = quat_mul(yaw_rotation(-heading(quat)), quat)
  tilt = torch.where(tilt[:, :1] < 0, -tilt, tilt)
  feet = quat_apply_inverse(
    quat[:, None].expand(-1, 2, -1), foot_positions - pose[:, None, :3]
  )
  planar_angular = torch.cat((angular[:, :2], torch.zeros_like(angular[:, 2:])), -1)
  return torch.cat(
    (
      height[:, None],
      tilt,
      joints,
      quat_apply_inverse(quat, linear),
      quat_apply_inverse(quat, planar_angular),
      velocities,
      feet.flatten(1),
    ),
    -1,
  )


class MotionPrior(nn.Module):
  def __init__(self):
    super().__init__()
    dims = (2 * FRAME_DIM, 512, 256, 128, 1)
    layers = []
    for left, right in pairwise(dims):
      layer = nn.Linear(left, right)
      nn.init.orthogonal_(layer.weight, gain=0.01 if right == 1 else 2**0.5)
      nn.init.zeros_(layer.bias)
      layers.append(layer)
      if right != 1:
        layers.append(nn.LeakyReLU(0.01))
    self.net = nn.Sequential(*layers)
    self.register_buffer("mean", torch.zeros(dims[0]))
    self.register_buffer("var", torch.ones(dims[0]))
    self.register_buffer("count", torch.tensor(1e-6))

  @torch.no_grad()
  def normalize_batch(self, x):
    var, mean = torch.var_mean(x, dim=0, unbiased=False)
    delta = mean - self.mean
    self.count.add_(len(x))
    ratio = len(x) / self.count
    self.var.lerp_(var + 1e-6, ratio).add_(delta.square() * ratio * (1 - ratio))
    self.mean.add_(ratio * delta)

  def normalize(self, x):
    return (x - self.mean) * (self.var + 1e-8).rsqrt()

  def forward(self, pair):
    return style_reward(self.net(self.normalize(pair)).squeeze(-1), torch)


class StyleLearner:
  """Fit only to physical rollouts and demonstrations; imagined states never enter replay."""

  def __init__(self, reward):
    self.prior = reward.prior
    self.expert = reward.expert
    self.replay = self.expert.new_empty((1_000_000, 2 * FRAME_DIM))
    self.cursor = self.size = self.fresh = 0
    self.optimizer = torch.optim.AdamW(
      self.prior.parameters(), lr=1e-4, eps=1e-5, weight_decay=1e-5
    )

  @torch.no_grad()
  def record(self, pairs):
    n = len(pairs)
    end = min(n, len(self.replay) - self.cursor)
    self.replay[self.cursor : self.cursor + end].copy_(pairs[:end])
    if end < n:
      self.replay[: n - end].copy_(pairs[end:])
    self.cursor = (self.cursor + n) % len(self.replay)
    self.size = min(self.size + n, len(self.replay))
    self.fresh = min(self.size, self.fresh + n)

  def update(self):
    # One discriminator epoch per block, as in the command AMP run.
    steps = (self.fresh + 4095) // 4096
    losses = [self.minibatch() for _ in range(steps)]
    self.fresh = 0
    return torch.stack(losses).mean()

  def minibatch(self):
    n = 4096

    def index(size, count):
      return torch.randint(size, (count,), device=self.replay.device)

    current = (self.cursor - 1 - index(self.fresh, n // 2)) % len(self.replay)
    policy = torch.cat((self.replay[current], self.replay[index(self.size, n // 2)]))
    expert = self.expert[index(len(self.expert), n)]
    self.prior.normalize_batch(torch.cat((policy, expert)))
    self.prior.requires_grad_(True)
    pos = self.prior.normalize(expert).detach().requires_grad_()
    real = self.prior.net(pos)
    fake = self.prior.net(self.prior.normalize(policy))
    grad = torch.autograd.grad(real.sum(), pos, create_graph=True)[0]
    loss = (
      0.5 * ((real - 1).square().mean() + (fake + 1).square().mean())
      + 5 * grad.square().sum(-1).mean()
    )
    self.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(self.prior.parameters(), 0.75)
    self.optimizer.step()
    self.prior.requires_grad_(False)
    return loss.detach()


class CommandReward:
  """Inputs used by both MuJoCo transitions and differentiable world-model transitions."""

  base_state_dim = 12 + 14 + 12
  measurement_dim = 14 + 8 + 2

  def __init__(self, cfg, env, motion, terrain=None):
    self.cfg, self.dt = cfg, cfg.dt
    self.terrain = terrain
    # Terrain starts also track elapsed ticks and both feet's horizontal travel.
    self.state_dim = self.base_state_dim + (5 if terrain is not None else 0)
    model, device = env.sim.mj_model, env.device
    foot_names = sum(FEET, ())
    self.joints = torch.tensor(
      [motion.fk.joint_names.index(name) for name in JOINTS], device=device
    )
    self.tracked_feet = [TRACKED.index(name) for name in foot_names]
    bodies = [model.body(f"robot/{name}").id for name in foot_names]
    geoms = [model.geom(f"robot/{name}").id for name in foot_names]
    self.bodies = torch.tensor(bodies, device=device)
    self.geoms = torch.tensor(geoms, device=device)
    self.offsets = torch.as_tensor(
      model.geom_pos[geoms], device=device, dtype=torch.float32
    )
    # Select contact points by standing height and store them in the body axes.
    standing = mujoco.MjData(model)
    standing.qpos[:] = model.key("init_state").qpos
    mujoco.mj_kinematics(model, standing)
    sole_from_geom = []
    foot_pads = []
    for i, geom in enumerate(geoms):
      mesh = model.geom_dataid[geom]
      start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
      rotation = np.empty(9)
      mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
      vertices = model.mesh_vert[start : start + count] @ rotation.reshape(3, 3).T
      up = standing.xmat[bodies[i]].reshape(3, 3)[2]
      sole_from_geom.append(vertices[(vertices @ up).argmin()])
      if terrain is not None and i % 2 == 0:  # Skip the separate toe meshes.
        local = vertices + model.geom_pos[geom]
        heel = local[:, 0] < FOOT_ARCH_X
        for pad in (local[heel], local[~heel]):
          foot_pads.append(pad[(pad @ up).argmin()])
    if terrain is not None:
      self.foot_pads = self.offsets.new_tensor(np.stack(foot_pads).reshape(2, 2, 3))
    self.sole_from_geom = self.offsets.new_tensor(np.stack(sole_from_geom))
    self.distal = [i for i in range(model.nu) if "ankle" in model.actuator(i).name]
    self.limits = torch.as_tensor(
      np.maximum(abs(model.actuator_forcerange).max(axis=1), 1),
      device=device,
      dtype=torch.float32,
    )
    self.mass = torch.as_tensor(
      model.body_mass.copy(), device=device, dtype=torch.float32
    )
    joints = [model.joint(f"robot/knee_angle_{side}") for side in ("r", "l")]
    self.standing_knee = self.mass.new_tensor(
      standing.qpos[[joint.qposadr.item() for joint in joints]]
    )

    self.sole_contacts = SoleContacts(env, geoms)
    forces = []
    for name in foot_names:
      sensor = model.sensor(f"robot/walking_force_{name}")
      forces.extend(range(int(sensor.adr[0]), int(sensor.adr[0] + sensor.dim[0])))
    self.forces = torch.tensor(forces, device=device)
    self.offset = max(1, round(0.1 / cfg.dt))
    self.prior = MotionPrior().to(device).requires_grad_(False)
    self.expert, self.preferred, self.midstance_knee, self.gait = self.expert_data(
      motion, cfg, env.cfg.seed
    )
    self.history = self.expert.new_zeros((env.num_envs, self.offset, FRAME_DIM))
    self.pair = self.expert.new_zeros((env.num_envs, 2 * FRAME_DIM))
    training = env.cfg.commands["motion"].tracking and self.history.is_cuda
    self.rollout_score = torch.compile(self.score, disable=not training)

  def expert_data(self, motion, cfg, seed):
    model = build_model(cfg)
    data = mujoco.MjData(model)
    xy = motion.root_pos_w
    frames = torch.arange(len(xy), device=xy.device)
    feet = motion.body_state(frames)[0][:, self.tracked_feet[::2]]
    pose = torch.cat((xy, motion.root_quat_w), -1)
    table = (
      motion_frame(
        pose,
        motion.joint_pos[:, self.joints],
        motion.joint_vel[:, self.joints],
        motion.root_lin_vel_w,
        motion.root_ang_vel_w,
        feet,
        pose[:, 2],
      )
      .cpu()
      .numpy()
    )
    poses = torch.cat((pose, motion.joint_pos), -1).cpu().numpy()
    recordings, standing, preferred = [], [], None
    geoms = [model.geom(name).id for name in ("foot_r", "foot_l")]
    mujoco.mj_resetDataKeyframe(model, data, model.key("feet_down").id)
    mujoco.mj_forward(model, data)
    self.standing_y = xy.new_tensor(data.geom_xpos[geoms, 1] - data.qpos[1])
    start = 0
    for name, end in zip(motion.motion_names, motion.motion_ends.tolist(), strict=True):
      clip = table[start:end]
      if self.terrain is not None and name == "B1_stand_to_walk":
        # Center the transfer and swing on the first knee leaving stance.
        flexion = -clip[:, KNEE_COLUMNS].min(axis=1)
        lift = np.flatnonzero(flexion > np.deg2rad(6))[0]
        self.swing = int(clip[lift, KNEE_COLUMNS].argmin())
        half = round(cfg.walk_transition_seconds / cfg.dt)
        first_step = clip[max(0, lift - half) : lift + half + 1]
        self.first_step = torch.as_tensor(first_step, device=xy.device, dtype=xy.dtype)
      speed = None
      if name in (
        "B3_walk",
        "B1_stand_to_walk",
        "B2_walk_to_stand",
        "B2_t2_walk_to_stand",
      ):
        supported, landings, air = [], [[], []], np.zeros(2)
        contacts = []
        leading_side = None
        landed = False
        for i, q in enumerate(poses[start:end]):
          _, distances = ground_height(model, data, q)
          contact = distances <= 0.002
          contacts.append(contact)
          if contact.all():
            supported.append(i)
          axis = data.xmat[model.body("pelvis").id].reshape(3, 3)[:2, 0]
          lead = (data.geom_xpos[geoms[0], :2] - data.geom_xpos[geoms[1], :2]) @ (
            axis / np.linalg.norm(axis)
          )
          # The retargeted mesh can lose and regain floor contact during one
          # stance. Only the first landing of the leading foot is a new step.
          side = 0 if lead > 0 else 1
          if side != leading_side:
            leading_side, landed = side, False
          if not landed and contact[side] and air[side] >= 0.04:
            landings[side].append(abs(lead))
            landed = True
          air = np.where(contact, 0.0, air + cfg.dt)
        if name == "B3_walk":
          if not all(landings):
            raise ValueError("B3_walk has no alternating landings")
          middle = np.asarray(contacts) & (
            abs(clip[:, FOOT_X_COLUMNS]) < MIDSTANCE_WIDTH
          )
          if not middle.any(axis=0).all():
            raise ValueError("B3_walk lacks midstance samples for both legs")
          knee = [
            np.median(clip[mask, column])
            for mask, column in zip(middle.T, KNEE_COLUMNS, strict=True)
          ]
          preferred = float(np.mean([np.median(x) for x in landings]))
          speed = float((xy[end - 1, :2] - xy[start, :2]).norm()) / (
            (end - start - 1) * cfg.dt
          )
          walk_features = gait_features(torch.from_numpy(clip)).numpy()
          walk_speed = speed
        else:
          best = clip[supported][
            np.linalg.norm(clip[supported, 17:35], axis=1).argmin()
          ].copy()
          best[17:35] = 0
          standing.append(best)
      recordings.append((clip, speed))
      start = end
    if preferred is None:
      raise ValueError("The command task requires B3_walk")
    standing = np.asarray(standing)
    gait = StraightGait(
      walk_features,
      gait_features(torch.from_numpy(standing.mean(0))),
      walk_speed,
      cfg.dt,
      xy.device,
    )
    expert = expert_windows(
      recordings,
      standing,
      cfg.walking_speed,
      self.offset,
      slice(17, 35),
      8192,
      np.random.default_rng(seed),
    )
    return (
      torch.as_tensor(expert, device=xy.device, dtype=torch.float32),
      preferred,
      xy.new_tensor(knee),
      gait,
    )

  def measure(self, env):
    data = env.sim.data
    force = data.sensordata[:, self.forces].reshape(-1, 2, 2, 3).sum(-2).norm(dim=-1)
    rnd = env.action_manager.get_term("tendons").randomization
    weight = ((self.mass * rnd.mass).sum(-1) + rnd.payload[:, 0]) * rnd.gravity[:, 0]
    return torch.cat(
      (
        data.actuator_force / self.limits,
        self.sole_contacts(),
        force / weight[:, None],
      ),
      -1,
    )

  def root_height(self, pose):
    height = pose[:, 2]
    if self.terrain is not None:
      height = height - self.terrain.height(pose[:, :2])
    return height

  def frame(self, pose, joints, velocities, linear, angular, feet):
    return motion_frame(
      pose, joints, velocities, linear, angular, feet, self.root_height(pose)
    )

  def ramp_stance_cost(self, world, foot_rotations, target, foot_x, load, regions):
    sole = world + (foot_rotations @ self.sole_from_geom[..., None]).squeeze(-1)
    ground, face = self.terrain.ramp_surface(sole[..., :2])
    same_ramp = (face[:, ::2] >= 0) & (face[:, ::2] == face[:, 1::2])
    rise = ground[:, 1::2] - ground[:, ::2]
    gap = (sole[..., 2] - ground - 0.01).clamp_min(0) / 0.01
    heel, forefoot, toe, inclined = regions.unbind(-1)
    uphill = rise > 0.002
    downhill = rise < -0.002
    # On descent, allow heel strike but bring the front of the foot down under load.
    heel_only = heel * (1 - forefoot) * (1 - toe)
    clearance = uphill * gap[:, ::2] + downhill * heel_only * gap[:, 1::2]
    midstance = same_ramp * midstance_weight(foot_x, load) * clearance
    # A toe can carry the whole load before the heel reaches the ramp.
    toe_only = toe * (1 - heel) * (1 - forefoot)
    toe_cost = uphill * inclined.detach() * toe_only * (1 + load)
    return (target > 0) * (midstance + toe_cost).sum(-1)

  def landing_cost(self, regions, phase, air, target):
    heel, forefoot, toe, slope = regions.unbind(-1)
    supported = torch.maximum(torch.maximum(heel, forefoot), toe)
    # Only a swing of at least 40 ms starts a new contact sequence.
    phase = torch.where(air >= 0.04, 0.0, phase)
    # On inclines, accept sole support without forcing a flat-ground roll.
    phase = torch.where((slope > 0) & ((heel + forefoot) > 0), 3.0, phase)
    early_forefoot = (phase == 0) * forefoot
    wrong_toe = (phase < 2) * toe
    # One control frame can establish only one new contact in the sequence.
    strike = (phase == 0) * heel * (1 - forefoot) * (1 - toe)
    roll = (phase == 1) * forefoot * (1 - toe)
    finish = (phase == 2) * toe
    phase = phase + strike + roll + finish
    # Score omitted regions once at lift-off; short breaks in contact do not count.
    lift = (supported == 0) & (air < 0.04) & (air + self.dt >= 0.04)
    walking = target[:, None] > 0
    cost = torch.maximum(early_forefoot, wrong_toe) + lift * (3 - phase)
    return (walking * cost).sum(-1), torch.where(walking, phase, 3.0)

  def sim_inputs(self, env, ids=slice(None)):
    d, origins = env.scene["robot"].data, env.scene.env_origins[ids]
    pose = torch.cat((d.root_link_pos_w[ids] - origins, d.root_link_quat_w[ids]), -1)
    linear, angular = d.root_link_vel_w[ids].split(3, dim=-1)
    feet = env.sim.data.xpos[ids][:, self.bodies[::2]] - origins[:, None]
    style = self.frame(
      pose,
      d.joint_pos[ids][:, self.joints],
      d.joint_vel[ids][:, self.joints],
      linear,
      angular,
      feet,
    )
    world = env.sim.data.geom_xpos[ids][:, self.geoms] - origins[:, None]
    return pose, linear, angular, world, style

  def standing_reward(self, pose, yaw, origin, world, linear, support):
    # Use horizontal distances so different ground heights do not skew symmetry.
    forward = torch.stack((yaw.cos(), yaw.sin()), -1)
    lateral = torch.stack((-yaw.sin(), yaw.cos()), -1)
    feet = world[:, ::2, :2] - pose[:, None, :2]
    stagger = ((feet[:, 0] - feet[:, 1]) * forward).sum(-1)
    offset = (feet * lateral[:, None]).sum(-1) - self.standing_y
    symmetry = (stagger.square() + offset.square().sum(-1)) / 0.03**2
    drift = (pose[:, :2] - origin).square().sum(-1) / 0.05**2
    speed = linear[:, :2].norm(dim=-1)
    return (
      support.amin(-1)
      - speed / self.cfg.reward.standing_velocity_tracking_sigma
      - symmetry / (1 + symmetry)
      - drift / (1 + drift)
    )

  def reset(self, env, ids):
    if ids is None:
      ids = slice(None)
    pose, _, _, world, frame = self.sim_inputs(env, ids)
    reward_state = env.command_manager.get_term("motion").reward_state
    reward_state[ids] = 0
    state = reward_state[:, : self.base_state_dim]
    state[ids, :12] = world.flatten(1)
    state[ids, 12:26] = env.action_manager.get_term("tendons").applied[ids]
    state[ids, -6:-4] = pose[:, :2]
    state[ids, -4:-2] = 100
    state[ids, -2:] = 3  # The reset stance is already grounded.
    self.history[ids] = frame[:, None]

  def score_start(
    self, state, speed, last_speed, course, pair, world, old_world, support, air
  ):
    ticks = state[:, 0]
    launch = (last_speed == 0) & (speed > 0) & (speed < self.cfg.walking_speed[0])
    active = launch | ((ticks > 0) & (speed >= last_speed))
    travel = state[:, 1:].reshape(-1, 2, 2)
    travel = travel + (world - old_world.reshape_as(world))[:, ::2, :2]
    swing, stance = self.swing, 1 - self.swing
    direction = torch.stack((course.cos(), course.sin()), -1)
    forward = (travel[:, swing] * direction).sum(-1)
    touchdown = (support[:, swing] > 0) & (air[:, swing] >= 0.04) & (ticks * self.dt >= 0.04)
    landed = touchdown & (forward >= first_step_distance(self.cfg))
    pending = torch.cat(((ticks + 1)[:, None], travel.flatten(1)), -1)
    continuing = active & ~landed & (ticks + 1 < launch_steps(self.cfg))
    next_state = torch.where(continuing[:, None], pending, 0.0)

    # Keep the same supporting foot from the command through first touchdown.
    drift = travel[:, stance] / START_FOOT_TOLERANCE_M
    support_cost = torch.sqrt(1 + drift.square().sum(-1)) - 1 + 2 * (1 - support[:, stance])
    past, frame = pair.chunk(2, -1)
    index = ticks.long() + 1
    last = len(self.first_step) - 1
    reference = self.first_step[index.clamp_max(last)]
    before = self.first_step[(index - self.offset).clamp(0, last)]
    # Match changes in pelvis velocity and swing-foot position over 100 ms.
    change = (frame - past) - (reference - before)
    surge = (change[:, 17:20] / 0.1).square().mean(-1)
    swing_change = change[:, -6:].reshape(-1, 2, 3)[:, swing]
    swing_error = (swing_change / 0.05).square().mean(-1)
    lateral = (frame[:, 18] - reference[:, 18]) / 0.10
    knees = (frame[:, KNEE_COLUMNS] - reference[:, KNEE_COLUMNS]) / np.deg2rad(10)
    feet = (frame[:, -6:] - reference[:, -6:]) / 0.05
    error = lateral.square() + knees.square().mean(-1) + feet.square().mean(-1)
    score = 2 - torch.sqrt(1 + error / 3 + surge + swing_error)
    return active, score, support_cost, next_state

  def score(
    self,
    pose,
    linear,
    angular,
    world,
    foot_rotations,
    measure,
    applied,
    previous,
    targets,
    stalled,
    pair,
    valid,
  ):
    target, course, turn = targets
    forces, regions, ratio = measure.split((14, 8, 2), -1)
    regions = regions.reshape(-1, 2, 4)  # heel, forefoot, toe, inclined support
    contact = torch.stack((regions[..., :2].amax(-1), regions[..., 2]), -1).flatten(1)
    base = previous[:, : self.base_state_dim]
    old_world, old_action, air, lead, speed_history, origin, age, phase = base.split(
      (12, 14, 2, 2, 2, 2, 2, 2), -1
    )
    upright = 1 - 2 * pose[:, 4:6].square().sum(-1)
    height = self.root_height(pose)
    fallen = (height < 0.45) | (height > 1.55) | (upright < 0.45)
    frame = pair[:, FRAME_DIM:]
    support = contact.reshape(-1, 2, 2).amax(-1)
    load = (ratio * support).detach().clamp(0, 1)
    stance_cost = transition_knee_cost(
      frame[:, KNEE_COLUMNS],
      frame[:, KNEE_RATE_COLUMNS],
      load,
      (target / self.cfg.walking_speed[0]).clamp(0, 1)[:, None],
      self.standing_knee,
      self.midstance_knee,
    )
    landing, phase = self.landing_cost(regions, phase, air, target)
    stance_cost = stance_cost + landing
    impact = torch.where(target > 0, ratio.square().sum(-1), 0.0)
    starting = first_step = None
    if self.terrain is not None:
      starting, first_step, support_cost, start_state = self.score_start(
        previous[:, self.base_state_dim :], target, speed_history[:, 0], course,
        pair, world, old_world, support, air,
      )
      rocking = angular[:, :2].square().sum(-1)
      stance_cost = stance_cost + starting * (support_cost + rocking)
      stance_cost = stance_cost + self.ramp_stance_cost(
        world, foot_rotations, target, frame[:, FOOT_X_COLUMNS], load, regions
      )
    yaw = heading(pose[:, 3:7])
    stride_scale = self.gait.stride_scale(target)
    val, state = task_reward(
      self.cfg.reward,
      torch,
      dt=self.dt,
      target=target,
      heading=course,
      yaw_rate=turn,
      max_turn_speed=self.cfg.max_turn_speed,
      walking_min=self.cfg.walking_speed[0],
      stance_cost=stance_cost,
      max_yaw_rate=self.cfg.yaw_rate,
      pelvis_yaw=yaw,
      upright=upright,
      velocity_xy=linear[:, :2],
      angular_z=angular[:, 2],
      world=world,
      contact=contact,
      applied=applied,
      effort=10000 * forces.square().mean(-1),
      impact=impact,
      starting=starting,
      first_step=first_step,
      stalled=stalled,
      fallen=fallen,
      valid=valid,
      preferred=self.preferred * stride_scale,
      cycle_similarity=self.gait.similarity(
        pair,
        target,
        self.offset * self.dt,
        support,
        self.midstance_knee,
        self.cfg.walking_speed[0],
        stride_scale,
      ),
      distal=self.distal,
      previous=(old_world.reshape(-1, 4, 3), old_action, air, lead, age, speed_history),
    )
    # The last moving frame fixes the origin for the entire stationary hold.
    origin = torch.where(target[:, None] > 0, pose[:, :2], origin)
    stand = self.standing_reward(pose, yaw, origin, world, linear, support)
    style = torch.where(target == 0, stand, self.prior(pair))
    task, style = reward_components(val, style, TASK_SCALE, STYLE_WEIGHT)
    world, action, air, lead, age, speed_history = state
    next_state = torch.cat(
      (world.flatten(1), action, air, lead, speed_history, origin, age, phase), -1
    )
    if self.terrain is not None:
      next_state = torch.cat((next_state, start_state), -1)
    return task, style, next_state

  def sim_score(self, env, motion):
    pose, linear, angular, world, frame = self.sim_inputs(env)
    self.pair = torch.cat((self.history[:, 0], frame), -1)
    self.history = torch.cat((self.history[:, 1:], frame[:, None]), 1)
    task, style, motion.reward_state = self.rollout_score(
      pose,
      linear,
      angular,
      world,
      env.sim.data.xmat[:, self.bodies].reshape(-1, 4, 3, 3),
      self.measure(env),
      env.action_manager.get_term("tendons").applied,
      motion.reward_state,
      motion.episode.reward_targets(motion.state),
      motion.episode.stalled(motion.state),
      self.pair,
      torch.isfinite(env.sim.data.qpos).all(-1)
      & torch.isfinite(env.sim.data.qvel).all(-1)
      & torch.isfinite(env.sim.data.ctrl).all(-1),
    )
    env.extras["raw_task_reward"] = task / ((1 - STYLE_WEIGHT) * TASK_SCALE)
    env.extras["policy_metrics"].update(
      amp_task_sum=task.sum(), amp_style_sum=style.sum(), amp_steps=env.num_envs
    )
    return task + style
