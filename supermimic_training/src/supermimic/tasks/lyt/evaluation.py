import time

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse
from torch import nn

from supermimic.tasks.lyt.config import step_length
from supermimic.tasks.lyt.controls import VelocityPanel
from supermimic.tasks.lyt.environment import (
  configure_physics,
  unhealthy_state,
)
from supermimic.tasks.lyt.episode import slew_velocity, standing_configuration
from supermimic.tasks.lyt.policy import FORMAT, heading, walking_command
from supermimic.tasks.lyt.robot import TendonSensors, build_model, robot_spec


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
    if metadata.get("format") != FORMAT:
      raise ValueError(
        "This ONNX is not a command-only policy. Train a new policy without --resume."
      )

  def __call__(self, sensor_history, command):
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


class CommandSimulation:
  """Nominal MuJoCo robot, initialized from its model and driven only by its sensors."""

  def __init__(self, robot):
    import mujoco

    self.robot = robot
    nominal = build_model(robot)
    self.standing = standing_configuration(nominal)
    self.model, self.terrain = nominal, None
    if robot.terrain is not None:
      from supermimic.tasks.lyt.terrain import TerrainGeometry

      self.model = robot_spec(robot.terrain).compile()
      self.terrain = TerrainGeometry(robot.terrain, "cpu")
    # Match training solver settings without constructing a motion command.
    self.substeps = configure_physics(robot, self.model)
    self.data = mujoco.MjData(self.model)
    self.root_id = self.model.body("pelvis").id
    self.io = TendonSensors(nominal, robot)

  def root_pose(self):
    return torch.from_numpy(
      np.concatenate((self.data.xpos[self.root_id], self.data.xquat[self.root_id]))
    ).float()[None]

  def observe(self, reset=False):
    measurement = self.io.measure(
      torch.from_numpy(self.data.sensordata).float()[None],
      torch.from_numpy(self.data.ten_length).float()[None],
    )
    self.frame = self.io.frame(
      measurement, self.applied, self.frame, torch.tensor([reset])
    )
    return {"actor": self.frame, "full_state": self.root_pose()}

  def reset(self):
    import mujoco

    mujoco.mj_resetData(self.model, self.data)
    self.data.qpos[:] = self.standing
    if self.terrain is not None:
      xy = self.terrain.sample_start(1)
      self.route = self.terrain.centers[self.terrain.sample_route(1)[0]]
      self.data.qpos[:] = self.terrain.spawn_pose(
        torch.from_numpy(self.standing).float(), xy, self.route[:1]
      )[0].numpy()
    mujoco.mj_forward(self.model, self.data)
    lengths = torch.from_numpy(self.data.ten_length).float()[None, self.io.tendons]
    self.applied = self.io.normalize_lengths(lengths).clamp(-1, 1)
    self.data.ctrl[:] = self.io.lengths(self.applied)[0].numpy()
    mujoco.mj_forward(self.model, self.data)
    self.frame = torch.zeros(1, self.io.frame_dim)
    return self.observe(reset=True)

  def step(self, action):
    import mujoco

    self.applied = self.io.applied(action, self.applied)
    self.data.ctrl[:] = self.io.lengths(self.applied)[0].numpy()
    mujoco.mj_step(self.model, self.data, nstep=self.substeps)
    mujoco.mj_forward(self.model, self.data)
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
  def __init__(self, speed):
    self.walk_speed = speed
    self.reset()

  def reset(self):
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
    return walking_command(
      yaw.new_full(yaw.shape, self.walk_speed if moving else 0.0),
      torch.full_like(yaw, self.turning, dtype=torch.bool),
      self.target_heading,
      yaw,
    )


@torch.inference_mode()
def terrain_trial(sim, policy, speed, render=None):
  robot, terrain = sim.robot, sim.terrain
  obs = sim.reset()
  history = obs["actor"][:, None].repeat(1, robot.history, 1)
  target_speed = torch.tensor([speed], dtype=torch.float32)
  reached = 0
  for step in range(robot.max_episode_steps):
    pose = obs["full_state"]
    yaw = heading(pose[:, 3:7])
    moving = torch.tensor([step * robot.dt >= robot.stand_seconds])
    target = sim.route[reached]
    bearing, requested, turning, _ = terrain.navigation(
      pose[:, :2], yaw, target, target_speed, moving
    )
    command = walking_command(requested, turning, bearing, yaw)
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
def evaluate_commands(robot, policy):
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
    drive = DriveCommand(speed)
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
      elif not drive.turning:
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
      success = success and error <= 0.10
    if turn:
      yaw = heading(obs["full_state"][:, 3:7]).item()
      delta = (turn_target if did_turn else base_heading + np.deg2rad(turn)) - yaw
      error_deg = abs(np.rad2deg(np.arctan2(np.sin(delta), np.cos(delta))))
      metrics[f"{name}/yaw_error_deg"] = float(error_deg)
      quality *= max(0.0, 1 - error_deg / abs(turn)) if did_turn else 0.0
      success = success and did_turn and error_deg <= 10
    metrics[f"{name}/success"] = float(success)
    scores.append(quality * (tick + 1) / robot.episode_steps)
    successes.append(success)
  metrics.update(
    command_success=float(np.mean(successes)),
    worst_command_score=min(scores),
    mean_command_score=float(np.mean(scores)),
  )
  return metrics


GAIT_SPEEDS = (0.6, 1.0, 1.4)
GAIT_SECONDS = 14.0
GAIT_SKIP_SECONDS = 4.0
MIN_LANDING_FRACTION = 0.7  # of step_length(speed)
MIN_LEAD_GAIN = 0.05  # landing lead must grow from the slowest to the fastest speed
GAIT_MAX_SHORT_FRACTION = 0.5


@torch.inference_mode()
def gait_metrics(robot, policy, speeds=GAIT_SPEEDS, seconds=GAIT_SECONDS):
  """Step length and cadence of a straight walk from rest, measured at touchdown.

  Returns an empty dict on terrain, where a flat straight walk is not defined."""
  sim = CommandSimulation(robot)
  if sim.terrain is not None:
    return {}
  model, data = sim.model, sim.data
  geom_foot = {
    model.geom(name).id: index
    for index, names in enumerate((("foot_r", "toe_r"), ("foot_l", "toe_l")))
    for name in names
  }
  bodies = (model.body("foot_r").id, model.body("foot_l").id)
  strides, shorts, cadences, survived, lead_means = [], [], [], [], []
  for speed in speeds:
    obs = sim.reset()
    history = obs["actor"][:, None].repeat(1, robot.history, 1)
    drive = DriveCommand(float(speed))
    previous = np.zeros(2, bool)
    last, leads, spans = [None, None], [], []
    steps = min(robot.episode_steps, round(seconds / robot.dt))
    fell = False
    step = 0
    for step in range(1, steps + 1):
      command = drive.update(True, 0, obs["full_state"][:, 3:7])
      obs, finished = sim.step(policy(history, command))
      if finished.item():
        fell = True
        break
      history = advance_history(history, obs["actor"], finished)
      contact = np.zeros(2, bool)
      for k in range(data.ncon):
        c = data.contact[k]
        if c.dist > 0:
          continue
        for geom, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
          if geom in geom_foot and model.geom_bodyid[other] == 0:
            contact[geom_foot[geom]] = True
      angle = drive.target_heading
      direction = np.array([np.cos(angle), np.sin(angle)])
      for foot in range(2):
        if contact[foot] and not previous[foot]:
          position = data.xpos[bodies[foot]][:2].copy()
          if step * robot.dt >= GAIT_SKIP_SECONDS:
            lead = (position - data.xpos[bodies[1 - foot]][:2]) @ direction
            leads.append(float(lead))
            if last[foot] is not None:
              spans.append(float((position - last[foot]) @ direction))
          last[foot] = position
      previous = contact
    measured = max(step * robot.dt - GAIT_SKIP_SECONDS, 1e-6)
    strides.append(float(np.mean(spans)) if spans else 0.0)
    required = MIN_LANDING_FRACTION * step_length(float(speed))
    shorts.append(float(np.mean(np.asarray(leads) < required)) if leads else 1.0)
    lead_means.append(float(np.mean(leads)) if leads else 0.0)
    cadences.append(len(leads) / measured)
    survived.append(float(not fell))
  return {
    "gait/min_stride_m": min(strides),
    "gait/max_short_fraction": max(shorts),
    "gait/max_steps_per_s": max(cadences),
    "gait/survived": min(survived),
    "gait/lead_gain": lead_means[-1] - lead_means[0],
  }


def gait_ok(metrics):
  """Terrain runs have no flat gait measure and are judged by their route score."""
  return not metrics or (
    metrics["gait/survived"] == 1.0
    and metrics["gait/max_short_fraction"] <= GAIT_MAX_SHORT_FRACTION
    and metrics.get("gait/lead_gain", MIN_LEAD_GAIN) >= MIN_LEAD_GAIN
  )


@torch.no_grad()
def keyboard(robot, policy, max_steps=None, walk_speed=None):
  import glfw
  import mujoco

  simulation = CommandSimulation(robot)
  obs = simulation.reset()
  history = obs["actor"][:, None].repeat(1, robot.history, 1)
  drive = DriveCommand(robot.walking_speed[0] if walk_speed is None else walk_speed)
  panel = VelocityPanel(drive, robot.walking_speed)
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
        panel.angle = turn * (90 if large_turn else 45)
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
