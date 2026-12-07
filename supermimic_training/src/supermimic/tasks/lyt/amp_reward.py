from itertools import pairwise

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_mul
from torch import nn

from .amp_equations import reward_components, style_reward, task_reward
from .amp_samples import expert_windows
from .episode import ground_height, yaw_rotation
from .gait_cycle import MIDSTANCE_WIDTH, StraightGait, gait_features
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
FOOT_X_COLUMNS = [FRAME_DIM - 6, FRAME_DIM - 3]


def motion_frame(pose, joints, velocities, linear, angular, foot_positions):
  quat = pose[:, 3:7]
  tilt = quat_mul(yaw_rotation(-heading(quat)), quat)
  tilt = torch.where(tilt[:, :1] < 0, -tilt, tilt)
  feet = quat_apply_inverse(
    quat[:, None].expand(-1, 2, -1), foot_positions - pose[:, None, :3]
  )
  planar_angular = torch.cat((angular[:, :2], torch.zeros_like(angular[:, 2:])), -1)
  return torch.cat(
    (
      pose[:, 2:3],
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

  state_dim = 12 + 14 + 6
  measurement_dim = 14 + 4 + 2

  def __init__(self, cfg, env, motion):
    self.cfg, self.dt = cfg, cfg.dt
    model, device = env.sim.mj_model, env.device
    foot_names = sum(FEET, ())
    self.joints = [motion.fk.joint_names.index(name) for name in JOINTS]
    self.tracked_feet = [TRACKED.index(name) for name in foot_names]
    self.bodies = [model.body(f"robot/{name}").id for name in foot_names]
    self.geoms = model.body_geomadr[self.bodies]
    self.offsets = torch.as_tensor(
      model.geom_pos[self.geoms], device=device, dtype=torch.float32
    )
    self.distal = [i for i in range(model.nu) if "ankle" in model.actuator(i).name]
    self.limits = torch.as_tensor(
      np.maximum(abs(model.actuator_forcerange).max(axis=1), 1),
      device=device,
      dtype=torch.float32,
    )
    self.mass = torch.as_tensor(
      model.body_mass.copy(), device=device, dtype=torch.float32
    )

    def addresses(kind):
      result = []
      for foot in foot_names:
        sensor = model.sensor(f"robot/walking_{kind}_{foot}")
        result.extend(range(int(sensor.adr[0]), int(sensor.adr[0] + sensor.dim[0])))
      return result

    self.contacts, self.forces = addresses("contact"), addresses("force")
    self.offset = max(1, round(0.1 / cfg.dt))
    self.prior = MotionPrior().to(device).requires_grad_(False)
    self.expert, self.preferred, self.midstance_knee, self.gait = self.expert_data(
      motion, cfg, env.cfg.seed
    )
    self.history = self.expert.new_zeros((env.num_envs, self.offset, FRAME_DIM))
    self.pair = self.expert.new_zeros((env.num_envs, 2 * FRAME_DIM))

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
      )
      .cpu()
      .numpy()
    )
    poses = torch.cat((pose, motion.joint_pos), -1).cpu().numpy()
    recordings, standing, preferred = [], [], None
    geoms = [model.geom(name).id for name in ("foot_r", "foot_l")]
    start = 0
    for name, end in zip(motion.motion_names, motion.motion_ends.tolist(), strict=True):
      clip = table[start:end]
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
          gait = StraightGait(
            gait_features(torch.from_numpy(clip)).numpy(), speed, cfg.dt, xy.device
          )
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
    expert = expert_windows(
      recordings,
      np.asarray(standing),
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

  def geom_contacts(self, env):
    values = env.sim.data.sensordata[:, self.contacts].reshape(env.num_envs, 4, -1, 2)
    return ((values[..., 0] > 0) & (values[..., 1] <= 0)).any(-1).float()

  def measure(self, env):
    data = env.sim.data
    force = data.sensordata[:, self.forces].reshape(-1, 2, 2, 3).sum(-2).norm(dim=-1)
    rnd = env.action_manager.get_term("tendons").randomization
    weight = ((self.mass * rnd.mass).sum(-1) + rnd.payload[:, 0]) * rnd.gravity[:, 0]
    return torch.cat(
      (
        data.actuator_force / self.limits,
        self.geom_contacts(env),
        force / weight[:, None],
      ),
      -1,
    )

  def sim_inputs(self, env):
    d, origins = env.scene["robot"].data, env.scene.env_origins
    pose = torch.cat((d.root_link_pos_w - origins, d.root_link_quat_w), -1)
    feet = env.sim.data.xpos[:, self.bodies[::2]] - origins[:, None]
    style = motion_frame(
      pose,
      d.joint_pos[:, self.joints],
      d.joint_vel[:, self.joints],
      d.root_link_lin_vel_w,
      d.root_link_ang_vel_w,
      feet,
    )
    world = env.sim.data.geom_xpos[:, self.geoms] - origins[:, None]
    return pose, d.root_link_lin_vel_w, d.root_link_ang_vel_w, world, style

  def reset(self, env, ids):
    if ids is None:
      ids = slice(None)
    _, _, _, world, frame = self.sim_inputs(env)
    state = env.command_manager.get_term("motion").reward_state
    state[ids] = 0
    state[ids, :12] = world[ids].flatten(1)
    state[ids, -2:] = 100
    self.history[ids] = frame[ids, None]

  def score(
    self,
    pose,
    linear,
    angular,
    world,
    measure,
    applied,
    previous,
    targets,
    stalled,
    pair,
    valid,
  ):
    target, course, turn = targets
    forces, contact, ratio = measure.split((14, 4, 2), -1)
    old_world, old_action, air, lead, age = previous.split((12, 14, 2, 2, 2), -1)
    upright = 1 - 2 * pose[:, 4:6].square().sum(-1)
    fallen = (pose[:, 2] < 0.45) | (pose[:, 2] > 1.55) | (upright < 0.45)
    val, state = task_reward(
      self.cfg.reward,
      torch,
      dt=self.dt,
      target=target,
      heading=course,
      yaw_rate=turn,
      max_turn_speed=self.cfg.max_turn_speed,
      max_yaw_rate=self.cfg.yaw_rate,
      pelvis_yaw=heading(pose[:, 3:7]),
      upright=upright,
      velocity_xy=linear[:, :2],
      angular_z=angular[:, 2],
      world=world,
      contact=contact,
      applied=applied,
      effort=10000 * forces.square().mean(-1),
      impact=(ratio - 1.5).clamp_min(0).square().sum(-1),
      stalled=stalled,
      fallen=fallen,
      valid=valid,
      preferred=torch.full_like(target, self.preferred),
      cycle_similarity=self.gait.similarity(
        pair,
        target,
        self.offset * self.dt,
        contact.reshape(-1, 2, 2).amax(-1),
        self.midstance_knee,
        self.cfg.walking_speed[0],
      ),
      distal=self.distal,
      previous=(old_world.reshape(-1, 4, 3), old_action, air, lead, age),
    )
    task, style = reward_components(val, self.prior(pair), TASK_SCALE, STYLE_WEIGHT)
    return task, style, torch.cat((state[0].flatten(1), *state[1:]), -1)

  def sim_score(self, env, motion):
    pose, linear, angular, world, frame = self.sim_inputs(env)
    self.pair = torch.cat((self.history[:, 0], frame), -1)
    self.history = torch.cat((self.history[:, 1:], frame[:, None]), 1)
    task, style, motion.reward_state = self.score(
      pose,
      linear,
      angular,
      world,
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
