import time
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
  slew_speed,
  slew_velocity,
  standing_configuration,
)
from supermimic.tasks.lyt.flat_command import steer_velocity, wrap
from supermimic.tasks.lyt.gait_cycle import (
  MIDSTANCE_KNEE_TOL_DEG,
  MIDSTANCE_WIDTH,
  complete_cycles,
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
  build_model,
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

  def __init__(self, model, data, cfg):
    from .randomization import MODEL_FIELDS
    from .sheath import SheathFriction

    self.model, self.cfg = model, cfg
    self.baseline = {k: getattr(model, k).copy() for k in MODEL_FIELDS}
    self.ground = (model.geom_bodyid == 0) & (
      (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    )
    self.bodies = np.flatnonzero(model.body_mass > 0)
    self.rng = np.random.default_rng()
    self.sheath_mu = torch.zeros((1, model.nu))
    self.sheath = SheathFriction(model, data, self.sheath_mu, cfg.sheath_friction_limit_n)

  def integer(self, bounds):
    return int(self.rng.integers(*bounds, endpoint=True))

  def reset(self, data):
    import mujoco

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
    self.delay = round(self.integer(c.action_delay_ms_range) / (1000 * m.opt.timestep))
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
  """Nominal MuJoCo robot, initialized from its model and driven only by its sensors."""

  def __init__(self, robot, *, scene_name=None, domain_randomization=False):
    import mujoco

    self.robot = robot
    nominal = build_model(robot)
    self.standing = standing_configuration(nominal)
    self.model, self.terrain = nominal, None
    if scene_name:
      self.model = robot_spec(scene_name=scene_name).compile()
    elif robot.terrain is not None:
      from supermimic.tasks.lyt.terrain import TerrainGeometry

      self.model = robot_spec(robot.terrain).compile()
      self.terrain = TerrainGeometry(robot.terrain, "cpu")
    # Match training solver settings without constructing a motion command.
    self.substeps = configure_physics(robot, self.model)
    self.data = mujoco.MjData(self.model)
    self.root_id = self.model.body("pelvis").id
    self.foot_geoms = {
      self.model.geom(name).id: side
      for side, names in enumerate(FEET)
      for name in names
    }
    self.io = TendonSensors(nominal, robot)
    self.randomization = (
      PlaybackRandomization(self.model, self.data, robot.randomization)
      if domain_randomization else None
    )

  def foot_contact(self):
    contact = np.zeros(2, bool)
    for c in self.data.contact:
      if c.dist <= 0:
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
      actor = actor + (2 * torch.rand_like(actor) - 1) * self.robot.normalized_noise_std
    return {"actor": actor, "full_state": self.root_pose()}

  def reset(self, *, terrain_start=None):
    import mujoco

    if self.randomization is not None:
      self.randomization.reset(self.data)
    mujoco.mj_resetData(self.model, self.data)
    self.data.qpos[:] = self.standing
    if self.terrain is not None:
      if terrain_start is None:
        xy = self.terrain.sample_start(1)
        self.route = self.terrain.centers[self.terrain.sample_route(1)[0]]
      else:
        xy, self.route = terrain_start
      self.data.qpos[:] = self.terrain.spawn_pose(
        torch.from_numpy(self.standing).float(), xy, self.route[:1]
      )[0].numpy()
    mujoco.mj_forward(self.model, self.data)
    lengths = torch.from_numpy(self.data.ten_length).float()[None, self.io.tendons]
    self.applied = self.io.normalize_lengths(lengths).clamp(-1, 1)
    self.data.ctrl[:] = self.io.lengths(self.applied)[0].numpy()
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
      noisy = action.clamp(-1, 1) + torch.randn_like(action) * rnd.cfg.action_noise_std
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
    goals_reached=reached,
    completed=reached == terrain.goal_count,
  )


@torch.inference_mode()
def evaluate_commands(robot, policy, policy_format=FORMAT):
  """Fixed deployment trials: start from rest, never load a reference motion."""
  sim = CommandSimulation(robot)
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
MAX_HEADING_ERROR_DEG = 10.0
MAX_TRANSITION_FLIGHT_SECONDS = 0.04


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
  required = robot.reward.min_landing_fraction * (
    step_length(speed) if preferred is None else preferred
  )
  air = np.zeros(2)
  by_side = [[], []]
  geoms = sim.model.body_geomadr[list(bodies)]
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
      delta = cycles - gait.template
      waveform["cycle_joint_rmse_deg"] = float(
        np.rad2deg(np.sqrt(np.mean(delta[:, :, :12] ** 2)))
      )
      waveform["cycle_foot_rmse_m"] = float(np.sqrt(np.mean(delta[:, :, 24:] ** 2)))
      # Compare each leg with the same leg in B3. A mesh touching the floor
      # twice in one stance is not a second stride, and a turn is not B3.
      reach = forward_reach(cycles)
      expected = forward_reach(gait.template)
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
      expected_seconds = gait.seconds * gait.speed / speed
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


def _transition_trial(sim, policy, speed, midstance_knee):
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
  wait = round(robot.command_hold_seconds[0] / robot.dt)
  ramp = int(np.ceil(speed / (robot.acceleration * robot.dt)))
  hold = round(2 / robot.dt)
  stop = wait + ramp + hold
  restart = stop + ramp + wait
  stand_origin = sim.data.qpos[:2].copy()
  stop_origin = None
  stand_drift = stop_drift = 0.0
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
  for tick in range(restart + (ramp if sim.terrain is not None else 0)):
    moving = wait <= tick < stop or tick >= restart
    command = drive.update(moving, 0, obs["full_state"][:, 3:7])
    if tick in (wait, restart):
      direction = np.array([np.cos(drive.target_heading), np.sin(drive.target_heading)])
    if tick in (wait, stop, restart):
      expected = sim.data.qpos[:2].copy()
      flight = 0
    if stop <= tick < restart and drive.speed == 0 and stop_origin is None:
      stop_origin = sim.data.qpos[:2].copy()
    obs, done = sim.step(policy(history, command))
    if tick < wait:
      stand_drift = max(stand_drift, np.linalg.norm(sim.data.qpos[:2] - stand_origin))
    if stop_origin is not None and tick < restart:
      stop_drift = max(stop_drift, np.linalg.norm(sim.data.qpos[:2] - stop_origin))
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
    if stop + ramp <= tick < restart:
      settled_steps += np.count_nonzero(feet & (air >= 0.04))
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
  return {
    "gait/brake_survived": float(not done.item()),
    "gait/stand_drift_m": float(stand_drift),
    "gait/stop_drift_m": float(stop_drift),
    "gait/settled_steps": int(settled_steps),
    "gait/start_path_error_m": float(start_error),
    "gait/brake_path_error_m": float(brake_error),
    "gait/transition_flight_s": max_flight * robot.dt,
    "gait/peak_transition_knee_cost": peak_knee_cost,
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
):
  """Compare cruise strides with flat B3; assess start/stop on the training terrain."""
  sim = CommandSimulation(replace(robot, terrain=None) if robot.terrain else robot)
  if speeds is None:
    speeds = np.linspace(*robot.walking_speed, 3)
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
  for speed in sorted(set(map(float, speeds))):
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
    transition_sim = CommandSimulation(robot) if robot.terrain else sim
    mid_speed = sum(robot.walking_speed) / 2
    metrics.update(
      _transition_trial(transition_sim, policy, mid_speed, np.asarray(knee_target))
    )
    terrain = transition_sim.terrain
    if terrain is not None:
      # Compare candidates on the same continuous route, giving credit for each waypoint.
      route = terrain_trial(
        transition_sim,
        policy,
        mid_speed,
        terrain_start=(terrain.origin[None, :2], terrain.centers),
      )
      metrics["gait/route_fraction"] = route["goals_reached"] / terrain.goal_count
  if len(straight_leads) > 1:
    metrics["gait/lead_gain"] = straight_leads[-1] - straight_leads[0]
  return metrics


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
    and metrics.get("gait/settled_steps", 0) <= 1
    and metrics.get("gait/transition_flight_s", 0) <= MAX_TRANSITION_FLIGHT_SECONDS
    and metrics["gait/turn_completed"] == 1.0
    and metrics["gait/max_heading_error_deg"] <= MAX_HEADING_ERROR_DEG
    and metrics["gait/max_speed_error"] <= MAX_SPEED_ERROR
  )


@torch.no_grad()
def keyboard(robot, policy, max_steps=None, walk_speed=None, policy_format=FORMAT, *, scene_name=None, domain_randomization=False):
  import glfw
  import mujoco

  simulation = CommandSimulation(robot, scene_name=scene_name, domain_randomization=domain_randomization)
  obs = simulation.reset()
  history = obs["actor"][:, None].repeat(1, robot.history, 1)
  drive = DriveCommand(
    robot.walking_speed[0] if walk_speed is None else walk_speed,
    robot if policy_format == FORMAT else None,
  )
  panel = VelocityPanel(drive, robot.walking_speed, robot.turn_angle_range)
  model, data = simulation.model, simulation.data
  camera_root = simulation.root_id
  tick = 0
  trace = []
  if not glfw.init():
    raise RuntimeError("Could not initialize the keyboard viewer")
  screen_x, screen_y, screen_width, screen_height = glfw.get_monitor_workarea(
    glfw.get_primary_monitor()
  )
  width, height = min(1280, screen_width - 80), min(800, screen_height - 80)
  window = glfw.create_window(width, height, "LYT SuperMimic", None, None)
  if window is None:
    glfw.terminate()
    raise RuntimeError("Could not create the keyboard viewer window")
  glfw.make_context_current(window)
  glfw.set_window_size_limits(window, 960, 540, glfw.DONT_CARE, glfw.DONT_CARE)
  glfw.set_window_pos(
    window,
    screen_x + (screen_width - width) // 2,
    screen_y + (screen_height - height) // 2,
  )
  glfw.swap_interval(0)
  context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
  scene, options, camera = (
    mujoco.MjvScene(model, maxgeom=10000),
    mujoco.MjvOption(),
    mujoco.MjvCamera(),
  )
  camera.distance, camera.elevation, camera.azimuth = 2.5, -15, 135
  camera_offset = np.zeros(3)
  cursor = glfw.get_cursor_pos(window)
  straight_sum = straight_steps = 0

  def on_mouse(window, button, action, modifiers):
    if button == glfw.MOUSE_BUTTON_LEFT:
      panel.resize(*glfw.get_window_size(window))
      panel.mouse_button(*glfw.get_cursor_pos(window), action == glfw.PRESS)

  def on_cursor(window, x, y):
    nonlocal cursor
    dx, dy = x - cursor[0], y - cursor[1]
    cursor = x, y
    if panel.move(x, y):
      return
    shift = any(
      glfw.get_key(window, key) == glfw.PRESS
      for key in (glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT)
    )
    if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
      action = (
        mujoco.mjtMouse.mjMOUSE_ROTATE_H if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V
      )
    elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
      action = (
        mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
      )
    elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS:
      action = mujoco.mjtMouse.mjMOUSE_ZOOM
    else:
      return
    height = max(1, glfw.get_window_size(window)[1])
    lookat = camera.lookat.copy()
    mujoco.mjv_moveCamera(model, action, dx / height, dy / height, camera)
    camera_offset[:] += camera.lookat - lookat

  def on_scroll(window, xoffset, yoffset):
    if panel.contains(*glfw.get_cursor_pos(window)):
      return
    mujoco.mjv_moveCamera(
      model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, 0.05 * yoffset, camera
    )

  def on_key(window, key, scancode, action, modifiers):
    if action != glfw.PRESS:
      return
    if key == glfw.KEY_ESCAPE:
      glfw.set_window_should_close(window, True)
    elif key in (
      glfw.KEY_UP,
      glfw.KEY_DOWN,
      glfw.KEY_LEFT,
      glfw.KEY_RIGHT,
      glfw.KEY_SPACE,
    ):
      panel.running = False
      panel.angle = 0
      panel.cancel()

  glfw.set_key_callback(window, on_key)
  glfw.set_cursor_pos_callback(window, on_cursor)
  glfw.set_scroll_callback(window, on_scroll)
  panel.resize(*glfw.get_window_size(window))
  glfw.set_window_size_callback(window, lambda _, w, h: panel.resize(w, h))
  glfw.set_mouse_button_callback(window, on_mouse)

  def on_focus(window, focused):
    if not focused:
      panel.cancel()

  glfw.set_window_focus_callback(window, on_focus)

  def held(key):
    return glfw.get_key(window, key) == glfw.PRESS

  next_render = 0.0
  playback_start = time.monotonic()
  try:
    while not glfw.window_should_close(window) and (
      max_steps is None or tick < max_steps
    ):
      started = time.monotonic()
      glfw.poll_events()
      root = obs["full_state"]
      if not panel.running:
        turn = held(glfw.KEY_LEFT) - held(glfw.KEY_RIGHT)
        large_turn = held(glfw.KEY_LEFT_SHIFT) or held(glfw.KEY_RIGHT_SHIFT)
        panel.angle = float(
          np.clip(turn * (90 if large_turn else 45), *robot.turn_angle_range)
        )
      moving = (panel.running or held(glfw.KEY_UP) or bool(panel.angle)) and not (
        held(glfw.KEY_DOWN) or held(glfw.KEY_SPACE)
      )
      speed_change = held(glfw.KEY_EQUAL) - held(glfw.KEY_MINUS)
      drive.walk_speed = float(
        np.clip(
          drive.walk_speed + speed_change * robot.acceleration * robot.dt,
          *robot.walking_speed,
        )
      )
      command = drive.update(moving, panel.angle, root[:, 3:7])
      if moving and not drive.turning:
        straight_sum += float(
          data.qvel[:2]
          @ np.array([np.cos(drive.target_heading), np.sin(drive.target_heading)])
        )
        straight_steps += 1
      else:
        straight_sum = straight_steps = 0
      if started >= next_render:
        camera.lookat[:] = data.xpos[camera_root] + camera_offset
        viewport = mujoco.MjrRect(0, 0, *glfw.get_framebuffer_size(window))
        mujoco.mjv_updateScene(
          model, data, options, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene
        )
        if domain_randomization:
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
        ground_speed = np.linalg.norm(data.qvel[:2])
        selected_speed = command[0, 0].item()
        panel_height = round(244 * viewport.height / max(1, panel.height))
        scene_view = mujoco.MjrRect(
          0, panel_height, viewport.width, max(1, viewport.height - panel_height)
        )
        mujoco.mjr_rectangle(
          mujoco.MjrRect(0, 0, viewport.width, panel_height), 0.025, 0.035, 0.055, 1
        )
        panel.draw(viewport, context, selected_speed, ground_speed)
        mujoco.mjr_render(scene_view, scene, context)
        mean = (
          f"Mean forward: {straight_sum / straight_steps:.2f} m/s"
          if straight_steps
          else ""
        )
        mode = "Turn (free speed)" if drive.turning else "Walk" if moving else "Stop"
        mujoco.mjr_overlay(
          mujoco.mjtFont.mjFONT_NORMAL,
          mujoco.mjtGridPos.mjGRID_TOPLEFT,
          scene_view,
          f"{mode}   Ground speed: {ground_speed:.2f} m/s\n{mean}\n"
          f"Yaw error: {np.rad2deg(command[0, 2].item()):+.1f} deg",
          "Up: walk | - / +: walk speed | Left / Right: turn\nShift: 90 degrees | Space: stop | Esc: close",
          context,
        )
        glfw.swap_buffers(window)
        next_render = started + 1 / 60
      obs, done = simulation.step(policy(history, command))
      if bool(done[0]):
        straight_sum = straight_steps = 0
        drive.reset()
        obs = simulation.reset()
      history = advance_history(history, obs["actor"], done)
      if max_steps is not None:
        trace.append(command[0].clone())
      tick += 1
      next_step = playback_start + tick * robot.dt
      remaining = next_step - time.monotonic()
      if remaining > 0:
        time.sleep(remaining)
  finally:
    context.free()
    glfw.destroy_window(window)
    glfw.terminate()
  return torch.stack(trace).cpu().tolist() if trace else []
