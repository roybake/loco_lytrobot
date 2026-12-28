import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from copy import copy
from dataclasses import replace

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse
from torch import nn

from supermimic.tasks.lyt.amp_reward import JOINTS as GAIT_JOINTS
from supermimic.tasks.lyt.config import step_length
from supermimic.tasks.lyt.controls import VelocityPanel
from supermimic.tasks.lyt.environment import (
  configure_physics,
  unhealthy_state,
)
from supermimic.tasks.lyt.episode import (
  launch_steps,
  slew_speed,
  slew_velocity,
  standing_configuration,
)
from supermimic.tasks.lyt.flat_command import steer_velocity, wrap
from supermimic.tasks.lyt.gait_cycle import (
  MIDSTANCE_KNEE_TOL_DEG,
  MIDSTANCE_WIDTH,
  START_FOOT_TOLERANCE_M,
  complete_cycles,
  first_step_distance,
  forward_reach,
  transition_knee_cost,
)
from supermimic.tasks.lyt.policy import (
  FORMAT,
  flat_policy_command,
  heading,
  policy_command,
  uses_free_turn_speed,
  walking_command,
)
from supermimic.tasks.lyt.robot import (
  FEET,
  TendonSensors,
  robot_spec,
  sensor_addresses,
)


class SinglePolicy(nn.Module):
  def __init__(self, actor):
    super().__init__()
    self.actor = actor

  def forward(self, sensor_history, command):
    return self.actor.act(sensor_history, command)


class OnnxPolicy:
  def __init__(self, path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    self.session = ort.InferenceSession(
      str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    metadata = self.session.get_modelmeta().custom_metadata_map
    self.policy_format = metadata["format"]
    self.free_turn_speed = uses_free_turn_speed(self.policy_format)

  def __call__(self, sensor_history, command):
    command = policy_command(command, self.free_turn_speed)
    feeds = {
      "sensor_history": sensor_history.cpu().numpy(),
      "command": command.cpu().numpy(),
    }
    return torch.from_numpy(self.session.run(["action"], feeds)[0])


class KeyboardCommand:
  def __init__(self, cfg):
    self.cfg = cfg
    self.target = [0.0, 0.0, 0.0]
    self.pressed = set()
    self.speed = cfg.walking_speed[0]

  def key(self, key, pressed=True):
    previous = self.target.copy()
    if key in (265, 264, 263, 262):
      if pressed:
        if not self.pressed:
          self.speed = max(self.cfg.walking_speed[0], self.target[0])
        self.pressed.add(key)
      else:
        if key not in self.pressed:
          return
        self.pressed.discard(key)
      if not self.pressed:
        self.speed = self.cfg.walking_speed[0]
        self.target[:] = [0.0, 0.0, 0.0]
    elif pressed and key == 257:
      self.pressed.difference_update((263, 262))
      self.target[2] = 0.0
    elif pressed and key == 32:
      self.pressed.clear()
      self.speed = self.cfg.walking_speed[0]
      self.target[:] = [0.0, 0.0, 0.0]
    if self.target[0] == 0:
      self.target[2] = 0.0
    if self.target != previous:
      print(
        f"目标速度 {self.target[0]:.2f} m/s；转向 {self.target[2]:+.2f} rad/s",
        flush=True,
      )

  def set_target(self, axis, value):
    self.pressed.clear()
    bound = self.cfg.walking_speed[1] if axis == 0 else self.cfg.yaw_rate
    self.target[axis] = float(
      np.clip(round(value, 2), 0 if axis == 0 else -bound, bound)
    )
    if self.target[0] == 0:
      self.target[2] = 0.0
    self.speed = max(self.cfg.walking_speed[0], self.target[0])

  def update(self):
    if not self.pressed:
      return
    minimum, maximum = self.cfg.walking_speed
    direction = (265 in self.pressed) - (264 in self.pressed)
    self.speed = float(
      np.clip(
        self.speed + direction * self.cfg.acceleration * self.cfg.dt, minimum, maximum
      )
    )
    if direction < 0 and self.speed <= minimum:
      self.target[:] = [0.0, 0.0, 0.0]
    else:
      turning = (263 in self.pressed) - (262 in self.pressed)
      self.target[:] = [self.speed, 0.0, turning * self.cfg.yaw_rate]


def slew_command(current, target, age, cfg):
  velocity = slew_velocity(current, target, cfg)
  return torch.where((age * cfg.dt < cfg.stand_seconds)[:, None], 0.0, velocity)


def advance_history(history, frame, done):
  shifted = torch.cat((history[:, 1:], frame[:, None]), 1)
  return torch.where(done[:, None, None], frame[:, None], shifted)


def body_velocity(env):
  robot = env.scene["robot"].data
  return quat_apply_inverse(
    robot.root_link_quat_w, robot.root_link_lin_vel_w
  ), quat_apply_inverse(robot.root_link_quat_w, robot.root_link_ang_vel_w)


def evaluation_score(metrics):
  return (
    metrics["command_success"],
    metrics["worst_command_score"],
    metrics["mean_command_score"],
  )


def control_sequence(robot):
  targets = (
    ("Stand", 0.0, 0.0),
    ("Slow walk", robot.walking_speed[0], 0.0),
    ("Walk", sum(robot.walking_speed) / 2, 0.0),
    ("Speed up", robot.walking_speed[1], 0.0),
    ("Slow down", robot.walking_speed[0], 0.0),
    ("Turn left", robot.walking_speed[0], robot.yaw_rate),
    ("Turn right", robot.walking_speed[0], -robot.yaw_rate),
    ("Stop", 0.0, 0.0),
  )
  sequence, previous = [], (0.0, 0.0)
  for index, (label, speed, turn) in enumerate(targets):
    ramp = max(
      abs(speed - previous[0]) / robot.acceleration,
      abs(turn - previous[1]) / robot.yaw_acceleration,
    )
    seconds = robot.stand_seconds if index == 0 else ramp + 3.0
    sequence.append((label, max(1, round(seconds / robot.dt)), speed, turn))
    previous = speed, turn
  return sequence


class PlaybackRandomization:
  """One native MuJoCo world, sampled at full training intensity."""

  def __init__(self, model, data, cfg, seed):
    from .randomization import MODEL_FIELDS
    from .sheath import SheathFriction

    self.model, self.cfg = model, cfg
    self.baseline = {k: getattr(model, k).copy() for k in MODEL_FIELDS}
    self.ground = (model.geom_bodyid == 0) & (
      (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    )
    self.bodies = np.flatnonzero(model.body_mass > 0)
    self.episodes = np.random.SeedSequence(seed)
    self.noise = torch.Generator()
    self.sheath_mu = torch.zeros((1, model.nu))
    self.sheath = SheathFriction(model, data, self.sheath_mu, cfg.sheath_friction_limit_n)

  def integer(self, bounds):
    return int(self.rng.integers(*bounds, endpoint=True))

  def reset(self, data):
    import mujoco

    # A fall must not change the next trial's physics, pushes or sensor noise.
    self.rng = np.random.default_rng(self.episodes.spawn(1)[0])
    self.noise.manual_seed(int(self.rng.integers(2**63)))
    m, c, base = self.model, self.cfg, self.baseline
    uniform = self.rng.uniform
    mass = uniform(*c.mass_range, m.nbody)
    m.body_mass[:] = base["body_mass"] * mass
    m.body_mass[m.body("pelvis").id] += uniform(*c.payload_mass_range)
    m.body_inertia[:] = base["body_inertia"] * mass[:, None]
    m.dof_damping[:] = base["dof_damping"] * uniform(*c.damping_range, m.nv)
    strength = uniform(*c.strength_range, (m.nu, 1))
    for k in ("actuator_gainprm", "actuator_biasprm"):
      getattr(m, k)[:] = base[k] * strength
    m.geom_friction[:] = base["geom_friction"] * uniform(*c.friction_range)
    m.geom_friction[self.ground, 0] = uniform(*c.ground_friction_range)
    m.opt.gravity[2] = -uniform(*c.gravity_range)
    self.sheath_mu.numpy()[:] = uniform(*c.sheath_mu_range, m.nu)
    m.tendon_frictionloss[:] = c.sheath_friction_limit_n
    mujoco.mj_setConst(m, data)
    self.tendon_scale = torch.from_numpy(uniform(*c.tendon_length_scale_range, m.nu)).float()
    self.delay = self.integer(c.action_delay_ticks(m.opt.timestep))
    self.wait = self.integer(c.push_interval_range)
    self.remaining = 0

  def seed_controls(self, controls):
    self.history = np.tile(controls, (self.delay + 1, 1))
    self.index = 0

  def step(self, data, controls, substeps):
    data.xfrc_applied[:] = 0
    if not self.remaining:
      self.wait -= 1
      if self.wait == 0:
        self.body = self.rng.choice(self.bodies)
        direction = self.rng.normal(size=3)
        self.force = direction / np.linalg.norm(direction) * self.integer(self.cfg.push_force_range)
        self.remaining = self.integer(self.cfg.push_duration_range)
        self.wait = self.integer(self.cfg.push_interval_range)
    if self.remaining:
      data.xfrc_applied[self.body, :3] = self.force
      self.remaining -= 1
    for _ in range(substeps):
      self.history[self.index] = controls
      self.index = (self.index + 1) % len(self.history)
      data.ctrl[:] = self.history[self.index]
      self.sheath.native_dynamics(self.model, data, integrate=True)


class CommandSimulation:
  """MuJoCo robot initialized from its model and driven only by its sensors."""

  def __init__(self, robot, *, scene_name=None, domain_randomization=False, seed=None):
    import mujoco

    self.robot = robot
    self.model = robot_spec(robot.terrain, scene_name=scene_name, detailed=True).compile()
    self.standing = standing_configuration(self.model)
    self.terrain = None
    if not scene_name and robot.terrain is not None:
      from supermimic.tasks.lyt.terrain import TerrainGeometry

      self.terrain = TerrainGeometry(robot.terrain, "cpu", self.model)
    # Match training solver settings without constructing a motion command.
    self.substeps = configure_physics(robot, self.model)
    self.data = mujoco.MjData(self.model)
    self.root_id = self.model.body("pelvis").id
    self.foot_geoms = {
      self.model.geom(name).id: side
      for side, names in enumerate(FEET)
      for name in names
    }
    self.io = TendonSensors(self.model, robot)
    self.randomization = (
      PlaybackRandomization(self.model, self.data, robot.randomization, seed)
      if domain_randomization else None
    )

  def foot_contact(self):
    contact = np.zeros(2, bool)
    for c in self.data.contact:
      if c.dist < c.includemargin:
        a, b = c.geom
        if a in self.foot_geoms and self.model.geom_bodyid[b] == 0:
          contact[self.foot_geoms[a]] = True
        elif b in self.foot_geoms and self.model.geom_bodyid[a] == 0:
          contact[self.foot_geoms[b]] = True
    return contact

  def root_pose(self):
    return torch.from_numpy(
      np.concatenate((self.data.xpos[self.root_id], self.data.xquat[self.root_id]))
    ).float()[None]

  def forward(self):
    import mujoco

    if self.randomization is None:
      mujoco.mj_forward(self.model, self.data)
    else:
      self.randomization.sheath.native_dynamics(self.model, self.data, integrate=False)

  def observe(self, reset=False):
    measurement = self.io.measure(
      torch.from_numpy(self.data.sensordata).float()[None],
      torch.from_numpy(self.data.ten_length).float()[None],
    )
    self.frame = self.io.frame(
      measurement, self.applied, self.frame, torch.tensor([reset])
    )
    actor = self.frame
    if self.randomization is not None:
      noise = torch.empty_like(actor).uniform_(-1, 1, generator=self.randomization.noise)
      actor = actor + noise * self.robot.normalized_noise_std
    return {"actor": actor, "full_state": self.root_pose()}

  def reset(self, *, terrain_start=None):
    import mujoco

    if self.randomization is not None:
      self.randomization.reset(self.data)
    mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("feet_down").id)
    if self.terrain is not None:
      if terrain_start is None:
        xy = self.terrain.sample_start(1)
        self.route = self.terrain.centers[self.terrain.sample_route(1)[0]]
      else:
        xy, self.route = terrain_start
      self.data.qpos[:] = self.terrain.spawn_pose(
        torch.from_numpy(self.standing).float(), xy, self.route[:1]
      )[0].numpy()
    self.applied = self.io.rest_length[None]
    self.forward()
    if self.randomization is not None:
      self.randomization.seed_controls(self.data.ctrl)
    self.frame = torch.zeros(1, self.io.frame_dim)
    return self.observe(reset=True)

  def step(self, action):
    import mujoco

    rnd = self.randomization
    if rnd is None:
      self.applied = self.io.applied(action, self.applied)
      self.data.ctrl[:] = self.io.lengths(self.applied)[0].numpy()
      mujoco.mj_step(self.model, self.data, nstep=self.substeps)
    else:
      noise = torch.empty_like(action).normal_(generator=rnd.noise)
      noisy = action.clamp(-1, 1) + noise * rnd.cfg.action_noise_std
      self.applied = self.io.applied(noisy, self.applied, rnd.tendon_scale)
      rnd.step(self.data, self.io.lengths(self.applied)[0].numpy(), self.substeps)
    self.forward()
    pose = self.root_pose()
    if self.terrain is not None:
      pose[:, 2] -= self.terrain.height(pose[:, :2])
    done = unhealthy_state(
      pose,
      torch.from_numpy(self.data.qpos)[None],
      torch.from_numpy(self.data.qvel)[None],
    )
    if self.terrain is not None:
      done |= self.terrain.outside(pose[:, :2])
    return self.observe(), done


class DriveCommand:
  def __init__(self, speed, robot=None):
    self.robot = robot
    self.walk_speed = speed
    self.reset()

  def reset(self):
    self.speed = 0.0
    self.request = None
    self.target_heading = 0.0
    self.turning = False

  def update(self, moving, angle, quat):
    yaw = heading(quat)
    request = angle if moving else None
    if request != self.request:
      self.target_heading = float(yaw.item()) + np.deg2rad(angle)
      self.turning = moving and angle != 0
    self.request = request
    error = self.target_heading - yaw
    if self.turning and abs(torch.atan2(error.sin(), error.cos()).item()) <= np.deg2rad(
      3
    ):
      self.turning = False
    command = walking_command(
      yaw.new_full(yaw.shape, self.walk_speed if moving else 0.0),
      torch.full_like(yaw, self.turning, dtype=torch.bool),
      self.target_heading,
      yaw,
    )
    if self.robot is not None:
      speed = slew_speed(yaw.new_full(yaw.shape, self.speed), command[:, 0], self.robot)
      self.speed = speed.item()
      return flat_policy_command(speed, command[:, 0], error)
    return command


@torch.inference_mode()
def terrain_trial(sim, policy, speed, render=None, *, terrain_start=None):
  robot, terrain = sim.robot, sim.terrain
  obs = sim.reset(terrain_start=terrain_start)
  history = obs["actor"][:, None].repeat(1, robot.history, 1)
  target_speed = torch.tensor([speed], dtype=torch.float32)
  course = heading(obs["full_state"][:, 3:7])
  ramped_speed = turn = torch.zeros_like(course)
  wait = round(robot.stand_seconds / robot.dt)
  reached = 0
  for step in range(robot.max_episode_steps):
    pose = obs["full_state"]
    target = sim.route[reached]
    bearing = terrain.bearing(pose[:, :2], target)
    requested = target_speed if step >= wait else torch.zeros_like(target_speed)
    course = wrap(course + turn * robot.dt)
    ramped_speed, _, turn = steer_velocity(
      ramped_speed, turn, course, requested, bearing, robot
    ).unbind(-1)
    command = flat_policy_command(
      ramped_speed, requested, bearing - heading(pose[:, 3:7])
    )
    obs, done = sim.step(policy(history, command))
    if render is not None:
      render(step)
    if done.item():
      break
    if terrain.reached(obs["full_state"][:, :2], target).item():
      reached += 1
      if reached == terrain.goal_count:
        break
    history = advance_history(history, obs["actor"], done)
  return dict(
    target_mps=float(speed),
    seconds=(step + 1) * robot.dt,
    survived=not done.item(),
    goals_reached=reached,
    completed=reached == terrain.goal_count,
  )


@torch.inference_mode()
def evaluate_commands(robot, policy, policy_format=FORMAT, *, domain_randomization=False):
  """Fixed deployment trials: start from rest, never load a reference motion."""
  sim = CommandSimulation(robot, domain_randomization=domain_randomization)
  low, high = robot.walking_speed
  mid = (low + high) / 2
  if sim.terrain is not None:
    metrics = {}
    for name, speed in (("slow", low), ("medium", mid), ("fast", high)):
      result = terrain_trial(sim, policy, speed)
      metrics.update({f"{name}/{key}": value for key, value in result.items()})
    return metrics
  trials = [
    ("stand", 0.0, 0.0, 0),
    ("slow", low, 0.0, 0),
    ("medium", mid, 0.0, 0),
    ("fast", high, 0.0, 0),
    ("start_after_wait", mid, robot.stand_seconds, 0),
    ("left45", mid, robot.stand_seconds, 45),
    ("right90", mid, robot.stand_seconds, -90),
  ]
  metrics, scores, successes = {}, [], []
  for name, speed, wait, turn in trials:
    obs = sim.reset()
    start = sim.data.qpos[:2].copy()
    base_heading = heading(obs["full_state"][:, 3:7]).item()
    history = obs["actor"][:, None].repeat(1, robot.history, 1)
    drive = DriveCommand(speed, robot if policy_format == FORMAT else None)
    displacement = idle_drift = 0.0
    walking_steps = 0
    did_turn = False
    for tick in range(robot.episode_steps):
      t = tick * robot.dt
      moving = speed > 0 and t >= wait
      angle = turn if turn and t >= wait + 3.0 else 0
      if angle and not did_turn:
        turn_target = heading(obs["full_state"][:, 3:7]).item() + np.deg2rad(angle)
        did_turn = True
      command = drive.update(moving, angle, obs["full_state"][:, 3:7])
      before = sim.data.qpos[:2].copy()
      obs, done = sim.step(policy(history, command))
      if not moving:
        idle_drift = max(idle_drift, float(np.linalg.norm(sim.data.qpos[:2] - start)))
      elif not drive.turning and (drive.robot is None or drive.speed >= speed - 1e-6):
        h = drive.target_heading
        displacement += float(
          (sim.data.qpos[:2] - before) @ np.array([np.cos(h), np.sin(h)])
        )
        walking_steps += 1
      if done.item():
        break
      history = advance_history(history, obs["actor"], done)
    seconds = (tick + 1) * robot.dt
    survived = not done.item()
    metrics[f"{name}/seconds"] = seconds
    quality = max(0.0, 1 - idle_drift / 0.25)
    success = survived and idle_drift <= 0.15
    if speed:
      mean_speed = displacement / (max(1, walking_steps) * robot.dt)
      error = abs(mean_speed - speed)
      metrics[f"{name}/forward_mps"] = mean_speed
      quality *= max(0.0, 1 - error / speed)
      success = success and error <= MAX_SPEED_ERROR
    if turn:
      yaw = heading(obs["full_state"][:, 3:7]).item()
      delta = (turn_target if did_turn else base_heading + np.deg2rad(turn)) - yaw
      error_deg = abs(np.rad2deg(np.arctan2(np.sin(delta), np.cos(delta))))
      metrics[f"{name}/yaw_error_deg"] = float(error_deg)
      quality *= max(0.0, 1 - error_deg / abs(turn)) if did_turn else 0.0
      success = success and did_turn and error_deg <= MAX_HEADING_ERROR_DEG
    metrics[f"{name}/success"] = float(success)
    scores.append(quality * (tick + 1) / robot.episode_steps)
    successes.append(success)
  metrics.update(
    command_success=float(np.mean(successes)),
    worst_command_score=min(scores),
    mean_command_score=float(np.mean(scores)),
  )
  return metrics


GAIT_WINDOW_SECONDS = 5.0
MIN_LEAD_GAIN = 0.05
GAIT_MAX_SHORT_FRACTION = 0.5
MAX_SPEED_ERROR = 0.10
MAX_STOP_DRIFT_M = 0.10
MAX_STAND_RMS_MPS = 0.15
MAX_HEADING_ERROR_DEG = 10.0
MAX_TRANSITION_FLIGHT_SECONDS = 0.04
MAX_START_SPEED_CHANGE_MPS = 0.25  # Forward speed change over 100 ms.


def _gait_trial(
  sim,
  policy,
  speed,
  angle,
  steps,
  bodies,
  preferred=None,
  policy_format=FORMAT,
  knee_target=None,
  gait=None,
):
  robot, data = sim.robot, sim.data
  obs = sim.reset()
  history = obs["actor"][:, None].repeat(1, robot.history, 1)
  drive = DriveCommand(speed, robot if policy_format == FORMAT else None)
  previous = sim.foot_contact()
  grounded = previous.copy()  # The first contact from the spawn pose is not a step.
  last = [None, None]
  spans, leads = [], []
  # Full B3 strides and cruise speed are only expected after acceleration.
  ramp_ticks = (
    int(np.ceil(speed / (robot.acceleration * robot.dt))) if drive.robot else 0
  )
  cruise_ticks = max(1, steps - ramp_ticks)
  windows = max(1, round(cruise_ticks * robot.dt / GAIT_WINDOW_SECONDS))
  landings = np.zeros(windows, dtype=int)
  short = np.zeros_like(landings)
  if gait is not None:
    stride_scale = gait.stride_scale(speed)
    if preferred is not None:
      preferred *= stride_scale
  required = robot.reward.min_landing_fraction * (
    step_length(speed) if preferred is None else preferred
  )
  air = np.zeros(2)
  by_side = [[], []]
  geoms = [sim.model.geom(foot).id for foot, _ in FEET]
  cycle_frames = []
  if gait is not None and angle == 0:
    joint_ids = [sim.model.joint(name).id for name in GAIT_JOINTS]
    q = sim.model.jnt_qposadr[joint_ids]
    v = sim.model.jnt_dofadr[joint_ids]
  stance_knees = [[], []]
  if knee_target is not None:
    knees = [
      int(sim.model.joint(f"knee_angle_{side}").qposadr[0]) for side in ("r", "l")
    ]
  distance = 0.0
  speed_ticks = 0
  turn_tick = min(round(3 / robot.dt), steps // 2)
  for tick in range(steps):
    quat = obs["full_state"][:, 3:7]
    command = drive.update(True, angle if tick >= turn_tick else 0, quat)
    # Project along the body while turning and along the requested course otherwise.
    yaw = heading(quat).item() if drive.turning else drive.target_heading
    direction = np.array([np.cos(yaw), np.sin(yaw)])
    before = data.qpos[:2].copy()
    obs, done = sim.step(policy(history, command))
    cruising = tick >= ramp_ticks
    if cruising and not drive.turning:
      distance += (data.qpos[:2] - before) @ direction
      speed_ticks += 1
    if done.item():
      break
    history = advance_history(history, obs["actor"], done)
    contact = sim.foot_contact()
    touchdown = (
      contact & ~previous & grounded if preferred is None else contact & (air >= 0.04)
    )
    if gait is not None:
      touchdown &= air <= (tick - ramp_ticks) * robot.dt
    air = np.where(contact, 0.0, air + robot.dt)
    grounded |= contact
    previous = contact
    if not cruising:
      continue
    if knee_target is not None and angle == 0:
      forward = data.xmat[sim.root_id].reshape(3, 3)[:, 0]
      foot_x = (data.xpos[list(bodies)] - data.xpos[sim.root_id]) @ forward
      for side in np.flatnonzero(contact & (np.abs(foot_x) < MIDSTANCE_WIDTH)):
        stance_knees[side].append(data.qpos[knees[side]])
    if gait is not None and angle == 0:
      feet = (data.xpos[list(bodies)] - data.xpos[sim.root_id]) @ data.xmat[
        sim.root_id
      ].reshape(3, 3)
      cycle_frames.append(np.concatenate((data.qpos[q], data.qvel[v], feet.ravel())))
    window = (tick - ramp_ticks) * windows // cruise_ticks
    points = (
      data.xpos[list(bodies), :2] if preferred is None else data.geom_xpos[geoms, :2]
    )
    for foot in np.flatnonzero(touchdown):
      position = points[foot].copy()
      lead = (position - points[1 - foot]) @ direction
      if not drive.turning:
        by_side[foot].append(lead)
      leads.append(lead)
      landings[window] += 1
      short[window] += lead < required
      if last[foot] is not None:
        spans.append((position - last[foot]) @ direction)
      last[foot] = position

  waveform = {}
  if knee_target is not None and angle == 0:
    errors = []
    for side, angles, target_knee in zip(
      ("right", "left"), stance_knees, knee_target, strict=True
    ):
      if angles:
        waveform[f"{side}_midstance_knee_deg"] = -float(np.rad2deg(np.median(angles)))
        errors.append(
          float(np.rad2deg(np.abs(np.asarray(angles) - target_knee).mean()))
        )
      else:
        errors.append(180.0)
    waveform["midstance_knee_error_deg"] = max(errors)
  if gait is not None and angle == 0:
    cycles, lengths = complete_cycles(np.asarray(cycle_frames).reshape(-1, 30))
    waveform["complete_cycles"] = len(cycles)
    if len(cycles):
      standing = gait.standing.cpu().numpy()
      template = standing + stride_scale * (gait.template - standing)
      delta = cycles - template
      waveform["cycle_joint_rmse_deg"] = float(
        np.rad2deg(np.sqrt(np.mean(delta[:, :, :12] ** 2)))
      )
      waveform["cycle_foot_rmse_m"] = float(np.sqrt(np.mean(delta[:, :, 24:] ** 2)))
      # Compare each leg with the same leg in B3. A mesh touching the floor
      # twice in one stance is not a second stride, and a turn is not B3.
      reach = forward_reach(cycles)
      expected = forward_reach(template)
      waveform["right_reach_m"], waveform["left_reach_m"] = map(
        float, reach.mean(axis=0)
      )
      error = reach - expected
      waveform["reach_error_m"] = float(np.abs(error).mean(axis=0).max())
      waveform["reach_asymmetry_error_m"] = float(
        abs(error[:, 0].mean() - error[:, 1].mean())
      )
      waveform["short_cycle_fraction"] = float(
        (reach < robot.reward.min_landing_fraction * expected).mean(axis=0).max()
      )
      expected_seconds = gait.seconds * gait.speed * stride_scale / speed
      waveform["cycle_period_relative_error"] = float(
        np.abs(lengths * robot.dt / expected_seconds - 1).mean()
      )
  elapsed = (tick + 1) * robot.dt
  # No footsteps in a commanded walking window is itself a failure.
  observed = max(0, tick - ramp_ticks) * windows // cruise_ticks + 1
  fractions = np.divide(
    short[:observed],
    landings[:observed],
    out=np.ones(observed),
    where=landings[:observed] > 0,
  )
  starts = (
    ramp_ticks + (np.arange(observed) * cruise_ticks + windows - 1) // windows
  ) * robot.dt
  worst = int(fractions.argmax())
  yaw_error = drive.target_heading - heading(obs["full_state"][:, 3:7]).item()
  return {
    **waveform,
    "seconds": elapsed,
    "survived": float(not done.item()),
    "forward_mps": distance / (max(speed_ticks, 1) * robot.dt),
    "heading_error_deg": abs(
      np.rad2deg(np.arctan2(np.sin(yaw_error), np.cos(yaw_error)))
    ),
    "turn_completed": float(not angle or (tick >= turn_tick and not drive.turning)),
    **(
      {
        "step_error_m": max(
          float(np.abs(np.asarray(side) - preferred).mean()) if side else preferred
          for side in by_side
        ),
        "asymmetry_m": abs(float(np.mean(by_side[0]) - np.mean(by_side[1])))
        if all(by_side)
        else preferred,
      }
      if preferred is not None
      else {}
    ),
    "stride_m": float(np.mean(spans)) if spans else 0.0,
    "lead_m": float(np.mean(leads)) if leads else 0.0,
    "steps_per_s": len(leads) / (max(1, tick + 1 - ramp_ticks) * robot.dt),
    "max_short_fraction": float(fractions[worst]),
    "worst_window_start_s": float(starts[worst]),
    **{
      f"short_fraction_from_{t:g}s": float(f)
      for t, f in zip(starts, fractions, strict=True)
    },
  }


def _transition_trial(sim, policy, speed, midstance_knee, wait_seconds):
  robot = sim.robot
  drive = DriveCommand(speed, robot)
  terrain_start = None
  if sim.terrain is not None:
    # Cross the same central platform for every candidate, starting at the toe of its slope.
    terrain = sim.terrain
    i = (terrain.centers - terrain.origin[:2]).norm(dim=-1).argmin()
    target = terrain.centers[i][None]
    xy = target.clone()
    xy[:, 0] -= terrain.bottoms[i, 0]
    terrain_start = xy, target
  obs = sim.reset(terrain_start=terrain_start)
  history = obs["actor"][:, None].repeat(1, robot.history, 1)
  stop_wait = round(robot.command_hold_seconds[0] / robot.dt)
  wait = round(wait_seconds / robot.dt)
  delta = robot.acceleration * robot.dt
  brake = int(np.ceil(speed / delta))
  ramp = brake
  start_until = 0
  restart_steps = 0
  if sim.terrain is not None:
    ramp = launch_steps(robot) + int(np.ceil((speed - robot.walking_speed[0]) / delta))
    restart_steps = ramp
    foot_ids = [sim.model.geom(names[0]).id for names in FEET]
    min_travel = first_step_distance(robot)
    speed_window = max(1, round(0.1 / robot.dt))
    peak_speed_change = 0.0
    first_steps = 0
    successful_starts = 0
    peak_tilt = 0.0
  hold = round(2 / robot.dt)
  stop = wait + ramp + hold
  restart = stop + brake + stop_wait
  stand_origin = sim.data.qpos[:2].copy()
  stop_origin = None
  stand_drift = stop_drift = 0.0
  stand_speeds = []
  stop_speeds = []
  air = np.zeros(2)
  flight = max_flight = settled_steps = 0
  start_error = brake_error = 0.0
  knees = [sim.model.joint(f"knee_angle_{side}") for side in ("r", "l")]
  q = [j.qposadr.item() for j in knees]
  v = [j.dofadr.item() for j in knees]
  force_ids = [
    i
    for foot in sum(FEET, ())
    for i in sensor_addresses(sim.model, f"walking_force_{foot}")
  ]
  weight = sim.model.body_mass.sum() * np.linalg.norm(sim.model.opt.gravity)
  peak_knee_cost = 0.0
  for tick in range(restart + restart_steps):
    moving = wait <= tick < stop or tick >= restart
    command = drive.update(moving, 0, obs["full_state"][:, 3:7])
    if tick in (wait, restart):
      direction = np.array([np.cos(drive.target_heading), np.sin(drive.target_heading)])
      if sim.terrain is not None:
        start_until = tick + launch_steps(robot)
        start_xy = sim.data.qpos[:2].copy()
        start_feet = sim.data.geom_xpos[foot_ids, :2].copy()
        planted = sim.foot_contact()
        forward_speeds = [sim.data.qvel[:2] @ direction]
        air.fill(0)
        first_step_ok = None
    if tick in (wait, stop, restart):
      expected = sim.data.qpos[:2].copy()
      flight = 0
    if stop <= tick < restart and drive.speed == 0 and stop_origin is None:
      stop_origin = sim.data.qpos[:2].copy()
    obs, done = sim.step(policy(history, command))
    if tick < wait:
      stand_drift = max(stand_drift, np.linalg.norm(sim.data.qpos[:2] - stand_origin))
      stand_speeds.append(np.linalg.norm(sim.data.qvel[:2]))
    if stop_origin is not None and tick < restart:
      stop_drift = max(stop_drift, np.linalg.norm(sim.data.qpos[:2] - stop_origin))
      stop_speeds.append(np.linalg.norm(sim.data.qvel[:2]))
    feet = sim.foot_contact()
    fraction = min(drive.speed / robot.walking_speed[0], 1.0)
    if fraction < 1:
      force = sim.data.sensordata[force_ids].reshape(2, 2, 3).sum(axis=1)
      load = feet * np.linalg.norm(force, axis=-1) / weight
      knee_cost = transition_knee_cost(
        sim.data.qpos[q],
        sim.data.qvel[v],
        load,
        fraction,
        sim.standing[q],
        midstance_knee,
      )
      peak_knee_cost = max(peak_knee_cost, float(knee_cost))
    if stop + brake <= tick < restart:
      settled_steps += np.count_nonzero(feet & (air >= 0.04))
    if moving and tick < start_until:
      upright = sim.data.xmat[sim.root_id, 8]
      peak_tilt = max(peak_tilt, np.arccos(np.clip(upright, -1, 1)))
      speed_now = sim.data.qvel[:2] @ direction
      prior = forward_speeds[max(0, len(forward_speeds) - speed_window)]
      peak_speed_change = max(peak_speed_change, abs(speed_now - prior))
      forward_speeds.append(speed_now)
      if first_step_ok is None:
        travel = sim.data.geom_xpos[foot_ids, :2] - start_feet
        planted &= feet & (np.linalg.norm(travel, axis=1) <= START_FOOT_TOLERANCE_M)
        landed = feet & (air >= 0.04)
        if landed.any():
          valid = landed & planted[::-1] & (travel @ direction >= min_travel)
          first_step_ok = bool(valid.any()) and not done.item()
          first_steps += int(first_step_ok)
      if tick + 1 == start_until:
        # Match the training progress criterion over the half-cosine ramp.
        distance = (sim.data.qpos[:2] - start_xy) @ direction
        minimum = min(robot.min_forward_progress_speed, robot.walking_speed[0] / 4)
        progressed = distance >= minimum * launch_steps(robot) * robot.dt
        successful_starts += int(bool(first_step_ok) and progressed and not done.item())
    air = np.where(feet, 0, air + robot.dt)
    if wait <= tick < wait + ramp or tick >= stop:
      expected += drive.speed * robot.dt * direction
      error = np.linalg.norm(sim.data.qpos[:2] - expected)
      if moving:
        start_error = max(start_error, error)
      else:
        brake_error = max(brake_error, error)
      flight = 0 if feet.any() else flight + 1
      max_flight = max(max_flight, flight)
    if done.item():
      break
    history = advance_history(history, obs["actor"], done)
  metrics = {
    "gait/brake_survived": float(not done.item()),
    "gait/stand_drift_m": float(stand_drift),
    "gait/stop_drift_m": float(stop_drift),
    "gait/stand_rms_mps": max(
      float(np.sqrt(np.mean(np.square(samples)))) if samples else 0.0
      for samples in (stand_speeds, stop_speeds)
    ),
    "gait/settled_steps": int(settled_steps),
    "gait/start_path_error_m": float(start_error),
    "gait/brake_path_error_m": float(brake_error),
    "gait/transition_flight_s": max_flight * robot.dt,
    "gait/peak_transition_knee_cost": peak_knee_cost,
  }
  if sim.terrain is not None:
    survived_ticks = tick + int(not done.item())
    metrics["gait/stands_completed"] = int(survived_ticks >= wait)
    metrics["gait/first_steps"] = first_steps
    metrics["gait/transition_seconds"] = survived_ticks * robot.dt
    metrics["gait/missed_starts"] = 2 - successful_starts
    metrics["gait/peak_start_tilt_deg"] = float(np.rad2deg(peak_tilt))
    metrics["gait/start_speed_change_mps"] = float(peak_speed_change)
  return metrics


def _transition_metrics(sim, policy, speeds, knee_target):
  # All speeds have the same initial ramp. Vary the standing hold across trials.
  hold = sim.robot.command_hold_seconds[0]
  first = sim.robot.stand_seconds if sim.terrain is not None else hold
  waits = np.linspace(first, max(first, hold), len(speeds))
  trials = [
    _transition_trial(sim, policy, speed, np.asarray(knee_target), wait)
    for speed, wait in zip(speeds, waits, strict=True)
  ]
  aggregate = {
    "gait/brake_survived": min,
    "gait/stands_completed": sum,
    "gait/first_steps": sum,
    "gait/transition_seconds": sum,
    "gait/missed_starts": sum,
  }
  return {
    key: aggregate.get(key, max)(trial[key] for trial in trials) for key in trials[0]
  }


@torch.inference_mode()
def gait_metrics(
  robot,
  policy,
  speeds=None,
  seconds=None,
  preferred=None,
  policy_format=FORMAT,
  knee_target=None,
  gait=None,
  randomization_seed=None,
):
  """Compare cruise strides with flat B3; assess start/stop on the training terrain."""
  randomized = randomization_seed is not None
  sim = CommandSimulation(
    replace(robot, terrain=None) if robot.terrain else robot,
    domain_randomization=randomized,
    seed=randomization_seed,
  )
  if speeds is None:
    speeds = np.linspace(*robot.walking_speed, 3)
  speeds = sorted(set(map(float, speeds)))
  low, high = robot.turn_angle_range
  angles = (0, high / 2, high, low / 2, low)
  steps = (
    robot.episode_steps
    if seconds is None
    else min(robot.episode_steps, max(1, round(seconds / robot.dt)))
  )
  model = sim.model
  bodies = (model.body("foot_r").id, model.body("foot_l").id)

  metrics, trials, straight_leads, speed_errors = {}, [], [], []
  for speed in speeds:
    for angle in angles:
      trial = _gait_trial(
        sim,
        policy,
        speed,
        angle,
        steps,
        bodies,
        preferred,
        policy_format,
        knee_target,
        gait,
      )
      course = f"{speed:g}mps_{angle:+g}deg"
      metrics.update({f"gait/{course}/{k}": v for k, v in trial.items()})
      trials.append(trial)
      speed_errors.append(abs(trial["forward_mps"] - speed))
      if angle == 0:
        straight_leads.append(trial["lead_m"])
  metrics.update(
    {
      "gait/min_stride_m": min(t["stride_m"] for t in trials),
      "gait/max_short_fraction": max(t["max_short_fraction"] for t in trials),
      "gait/max_steps_per_s": max(t["steps_per_s"] for t in trials),
      "gait/survived": min(t["survived"] for t in trials),
      "gait/mean_trial_seconds": sum(t["seconds"] for t in trials) / len(trials),
      "gait/max_speed_error": max(speed_errors),
      "gait/max_heading_error_deg": max(t["heading_error_deg"] for t in trials),
      "gait/turn_completed": min(t["turn_completed"] for t in trials),
    }
  )
  if preferred is not None:
    metrics["gait/max_step_error_m"] = max(t["step_error_m"] for t in trials)
    metrics["gait/max_asymmetry_m"] = max(t["asymmetry_m"] for t in trials)
  if gait is not None:
    straight = [t for t in trials if "complete_cycles" in t]
    metrics["gait/min_complete_cycles"] = min(t["complete_cycles"] for t in straight)
    if metrics["gait/min_complete_cycles"] > 0:
      for key in (
        "cycle_joint_rmse_deg",
        "cycle_foot_rmse_m",
        "cycle_period_relative_error",
        "reach_error_m",
        "reach_asymmetry_error_m",
        "short_cycle_fraction",
      ):
        metrics[f"gait/max_{key}"] = max(t[key] for t in straight)
  if knee_target is not None:
    metrics["gait/max_midstance_knee_error_deg"] = max(
      t["midstance_knee_error_deg"] for t in trials if "midstance_knee_error_deg" in t
    )
    transition_sim = sim
    if robot.terrain:
      transition_sim = CommandSimulation(
        robot, domain_randomization=randomized,
        seed=randomization_seed + 1 if randomized else None,
      )
    mid_speed = sum(robot.walking_speed) / 2
    metrics.update(
      _transition_metrics(
        transition_sim, policy, speeds if randomized else [mid_speed], knee_target
      )
    )
    terrain = transition_sim.terrain
    if terrain is not None:
      if randomized:
        nominal = _transition_metrics(CommandSimulation(robot), policy, speeds, knee_target)
        for key in (
          "stands_completed", "first_steps", "transition_seconds",
          "missed_starts", "start_path_error_m", "start_speed_change_mps",
        ):
          metrics[f"gait/nominal_{key}"] = nominal[f"gait/{key}"]
      # Compare candidates on the same continuous route, giving credit for each waypoint.
      route = terrain_trial(
        transition_sim,
        policy,
        mid_speed,
        terrain_start=(terrain.origin[None, :2], terrain.centers),
      )
      metrics["gait/route_fraction"] = route["goals_reached"] / terrain.goal_count
      metrics["gait/route_survived"] = float(route["survived"])
  if len(straight_leads) > 1:
    metrics["gait/lead_gain"] = straight_leads[-1] - straight_leads[0]
  return metrics


def smooth_start(metrics, prefix=""):
  return (
    metrics[f"gait/{prefix}missed_starts"] == 0
    and metrics[f"gait/{prefix}start_speed_change_mps"] <= MAX_START_SPEED_CHANGE_MPS
  )


def gait_ok(metrics):
  if not metrics:
    return False
  if "gait/min_complete_cycles" in metrics:
    if not metrics["gait/min_complete_cycles"]:
      return False
    stride_ok = (
      metrics["gait/max_reach_error_m"] <= 0.10
      and metrics["gait/max_midstance_knee_error_deg"] <= MIDSTANCE_KNEE_TOL_DEG
      and metrics["gait/max_reach_asymmetry_error_m"] <= 0.10
      and metrics["gait/max_short_cycle_fraction"] <= GAIT_MAX_SHORT_FRACTION
    )
  else:
    stride_ok = metrics["gait/max_short_fraction"] <= GAIT_MAX_SHORT_FRACTION and (
      metrics.get("gait/lead_gain", MIN_LEAD_GAIN) >= MIN_LEAD_GAIN
    )
  return stride_ok and (
    metrics["gait/survived"] == 1.0
    and metrics.get("gait/brake_survived", 1.0) == 1.0
    and metrics.get("gait/stand_drift_m", 0.0) <= MAX_STOP_DRIFT_M
    and metrics.get("gait/stop_drift_m", 0.0) <= MAX_STOP_DRIFT_M
    and metrics.get("gait/stand_rms_mps", 0.0) <= MAX_STAND_RMS_MPS
    and metrics.get("gait/route_survived", 1.0) == 1.0
    and metrics.get("gait/route_fraction", 1.0) > 0
    and metrics.get("gait/settled_steps", 0) <= 1
    and ("gait/missed_starts" not in metrics or smooth_start(metrics))
    and ("gait/nominal_missed_starts" not in metrics or smooth_start(metrics, "nominal_"))
    and metrics.get("gait/transition_flight_s", 0) <= MAX_TRANSITION_FLIGHT_SECONDS
    and metrics["gait/turn_completed"] == 1.0
    and metrics["gait/max_heading_error_deg"] <= MAX_HEADING_ERROR_DEG
    and metrics["gait/max_speed_error"] <= MAX_SPEED_ERROR
  )


def _sync_viewer(viewer, data, draw_forces):
  import mujoco

  if draw_forces:
    with viewer.lock():
      scene = viewer.user_scn
      scene.ngeom = 0
      for body in np.flatnonzero(data.xfrc_applied[:, :3].any(axis=1)):
        force = data.xfrc_applied[body, :3]
        origin = data.xipos[body]  # Applied force acts at the body's center of mass.
        arrow = scene.geoms[scene.ngeom]
        kind = mujoco.mjtGeom.mjGEOM_ARROW
        mujoco.mjv_initGeom(
          arrow, kind, np.zeros(3), origin, np.eye(3).ravel(),
          np.array([1.0, 0.3, 0.05, 1.0], dtype=np.float32),
        )
        # One centimeter of arrow length per newton, in world coordinates.
        mujoco.mjv_connector(arrow, kind, 0.012, origin, origin + 0.01 * force)
        scene.ngeom += 1
  qpos = data.qpos.copy()
  viewer.sync()
  return data.qpos != qpos


@contextmanager
def playback_viewer(sim, key_callback, *, show_ui=False):
  import mujoco.viewer

  from .randomization import MODEL_FIELDS

  # The passive viewer can edit both model and data during sync.
  model = copy(sim.model)
  data = mujoco.MjData(model)
  mujoco.mj_copyData(data, model, sim.data)
  randomized = sim.randomization is not None
  with mujoco.viewer.launch_passive(
    model, data, key_callback=key_callback, show_left_ui=show_ui, show_right_ui=show_ui
  ) as viewer, ThreadPoolExecutor(max_workers=1) as worker:
    with viewer.lock():
      viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
      viewer.cam.trackbodyid = sim.root_id
      viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 2.5, -15, 135
      viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    viewer.sync()
    pending = None
    new_episode = False

    def finish_step(done):
      nonlocal pending, new_episode
      if done.item() or sim.data.time == 0:
        new_episode = True
        return True

      # Only the worker owns the display buffers while a sync is in flight.
      # Drop intermediate frames instead of queuing them behind a slow viewer.
      if pending is not None:
        if not pending.done():
          return False
        changed = pending.result()
        pending = None
        # A late UI edit must not overwrite the next episode's state.
        if not new_episode:
          if data.time == 0:  # Native viewer Reset
            new_episode = True
            return True
          sim.data.qpos[changed] = data.qpos[changed]
          sim.model.opt = model.opt
          if not randomized:
            sim.data.xfrc_applied[:] = data.xfrc_applied

      if new_episode and randomized:
        for name in (*MODEL_FIELDS, "tendon_frictionloss"):
          getattr(model, name)[:] = getattr(sim.model, name)
        model.opt.gravity[:] = sim.model.opt.gravity
        mujoco.mj_setConst(model, data)
      new_episode = False
      mujoco.mj_copyData(data, model, sim.data)
      pending = worker.submit(_sync_viewer, viewer, data, randomized)
      return False

    yield viewer, finish_step
    if pending is not None:
      pending.result()


@torch.no_grad()
def keyboard(robot, policy, max_steps=None, walk_speed=None, policy_format=FORMAT, *, scene_name=None, domain_randomization=False):
  simulation = CommandSimulation(robot, scene_name=scene_name, domain_randomization=domain_randomization)
  obs = simulation.reset()
  history = obs["actor"][:, None].repeat(1, robot.history, 1)
  drive = DriveCommand(
    robot.walking_speed[0] if walk_speed is None else walk_speed,
    robot if policy_format == FORMAT else None,
  )
  panel = VelocityPanel(drive, robot.walking_speed, robot.turn_angle_range)
  data = simulation.data
  status_stride = max(1, round(0.1 / robot.dt))
  tick = 0
  trace = []
  straight_sum = straight_steps = 0
  with closing(panel), playback_viewer(simulation, panel.viewer_key) as (viewer, finish_step):
    playback_start = time.monotonic()
    while max_steps is None or tick < max_steps:
      panel.root.update()
      if panel.closed or not viewer.is_running():
        break
      speed, angle = panel.update(robot.acceleration, robot.dt)
      settling = robot.terrain is not None and data.time < robot.stand_seconds
      moving = speed > 0 and not settling
      command = drive.update(moving, angle, obs["full_state"][:, 3:7])
      turning = bool(command[0, 1])
      if moving and not turning:
        straight_sum += float(
          data.qvel[:2]
          @ np.array([np.cos(drive.target_heading), np.sin(drive.target_heading)])
        )
        straight_steps += 1
      else:
        straight_sum = straight_steps = 0
      if tick % status_stride == 0:
        ground_speed = np.linalg.norm(data.qvel[:2])
        mean = f"   Mean forward {straight_sum / straight_steps:.2f} m/s" if straight_steps else ""
        if settling:
          mode = "Settling"
        elif not moving:
          mode = "Stop"
        elif turning:
          mode = "Turn"
        elif robot.terrain is not None and command[0, 0] < robot.walking_speed[0]:
          mode = "Starting"
        else:
          mode = "Walk"
        panel.status.configure(text=(
          f"{mode}   Target {command[0, 0].item():.2f}   Ground {ground_speed:.2f} m/s{mean}\n"
          f"Yaw error {np.rad2deg(command[0, 2].item()):+.1f} deg   "
          "↑ Walk   ← / → Turn   Shift 90°   +/- Speed   Space Stop   Esc Close"
        ))
      action = policy(history, command)
      obs, done = simulation.step(action)
      if finish_step(done):
        obs = simulation.reset()
        drive.reset()
        straight_sum = straight_steps = 0
        done.fill_(True)
      history = advance_history(history, obs["actor"], done)
      if max_steps is not None:
        trace.append(command[0].clone())
      tick += 1
      next_step = playback_start + tick * robot.dt
      remaining = next_step - time.monotonic()
      if remaining > 0:
        time.sleep(remaining)
  return torch.stack(trace).cpu().tolist() if trace else []
