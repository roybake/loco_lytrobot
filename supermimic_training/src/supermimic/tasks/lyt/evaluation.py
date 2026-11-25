import time
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from supermimic.tasks.lyt.controls import VelocityPanel
from supermimic.tasks.lyt.environment import LytEnv, environment_config
from supermimic.tasks.lyt.episode import limit_velocity, slew_velocity


class SinglePolicy(nn.Module):
  def __init__(self, actor):
    super().__init__()
    self.actor = actor

  def forward(self, sensor_history, motion_goal, velocity_goal):
    return self.actor.act(sensor_history, motion_goal, velocity_goal)


class OnnxPolicy:
  def __init__(self, path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    self.session = ort.InferenceSession(
      str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    metadata = self.session.get_modelmeta().custom_metadata_map
    if metadata.get("format") != "supermimic_lyt_v13":
      raise ValueError("Preview requires a newly trained v13 residual tendon policy")

  def __call__(self, sensor_history, motion_goal, velocity_goal):
    history_width = sensor_history.shape[1] * sensor_history.shape[2]
    inputs = (
      torch.cat((sensor_history.flatten(1), motion_goal, velocity_goal), -1)
      .cpu()
      .numpy()
    )
    history, motion, velocity = np.split(
      inputs, (history_width, history_width + motion_goal.shape[1]), axis=-1
    )
    action = self.session.run(
      ["action"],
      {
        "sensor_history": history.reshape(sensor_history.shape),
        "motion_goal": motion,
        "velocity_goal": velocity,
      },
    )[0]
    return torch.from_numpy(action).to(sensor_history.device)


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
  from mjlab.utils.lab_api.math import quat_apply_inverse

  return quat_apply_inverse(
    robot.root_link_quat_w, robot.root_link_lin_vel_w
  ), quat_apply_inverse(robot.root_link_quat_w, robot.root_link_ang_vel_w)


def control_sequence(robot):
  targets = (
    ("Stand", 0.0, 0.0),
    ("Slow walk", min(0.2, robot.walking_speed[1]), 0.0),
    ("Walk", robot.walking_speed[0], 0.0),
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


class Evaluation:
  def __init__(self, robot, actor, motions, device, episodes=5, clip=None):
    self.robot, self.actor = robot, actor
    self.episodes, self.device, self.clip = episodes, device, clip
    self.control_env = None
    low, high = robot.walking_speed
    turn = robot.yaw_rate
    self.goals = torch.tensor(
      [
        [0.0, 0, 0],
        [min(0.2, high), 0, 0],
        [low, 0, 0],
        [high, 0, 0],
        [low, 0, turn],
        [low, 0, -turn],
        [high, 0, turn],
        [high, 0, -turn],
      ],
      device=device,
    )
    self.goals = limit_velocity(self.goals, robot)
    self.envs = []
    for tracking, batch in ((True, episodes), (False, len(self.goals) * episodes)):
      cfg = environment_config(robot, motions, play=True, tracking=tracking)
      cfg.scene.num_envs = batch
      if tracking:
        cfg.commands["motion"].sampling_mode = "start"
      self.envs.append(LytEnv(cfg, device))
    self.policy = torch.compile(SinglePolicy(actor), dynamic=False)

  def run(self, record_video=False):
    motion = self.envs[0].command_manager.get_term("motion").motion
    clips = range(len(motion.motion_names)) if self.clip is None else (self.clip,)
    results = [self._rollout(clip=clip)[0] for clip in clips]
    metrics = {
      name: sum(result[name] for result in results) / len(results)
      for name in results[0]
    }
    velocity_metrics, video = self.record() if record_video else self._rollout()
    return {**metrics, **velocity_metrics}, video

  def record(self):
    metrics, video = self._rollout(record_video=True)
    video["motions"] = []
    motion = self.envs[0].command_manager.get_term("motion").motion
    for clip, name in enumerate(motion.motion_names):
      _, frames = self._rollout(clip=clip, record_video=True)
      video["motions"].append({"name": name, **frames})
    video["fps"] = 1 / self.robot.dt
    return metrics, video

  @torch.no_grad()
  def _rollout(self, clip=None, record_video=False):
    metrics, video = {}, {}
    tracking = clip is not None
    index = 0 if tracking else 1
    env = self.envs[index]
    motion = env.command_manager.get_term("motion")
    limit = self.robot.episode_steps
    if tracking:
      motion.cfg.motion_clip = clip
      length = int((motion.episode.ends - motion.episode.starts)[clip])
      limit = min(limit, length - 1)
    obs, _ = env.reset()
    frame = obs["actor"]
    history = frame[:, None].repeat(1, self.robot.history, 1)
    active = torch.ones(env.num_envs, dtype=torch.bool, device=self.device)
    returns, steps, complete, failed, speed_error, yaw_error = (
      torch.zeros(env.num_envs, device=self.device) for _ in range(6)
    )
    command = torch.zeros(env.num_envs, 3, device=self.device)
    steady_steps = torch.zeros(env.num_envs, device=self.device)
    steady_totals = torch.zeros(env.num_envs, 4, device=self.device)
    target = (
      self.goals.repeat_interleave(self.episodes, dim=0) if not tracking else command
    )
    drive_until = self.robot.episode_steps - round(
      (self.robot.walking_speed[1] / self.robot.acceleration + self.robot.stand_seconds)
      / self.robot.dt
    )
    poses, references = [], []
    for tick in range(limit):
      reached_end = motion.episode.clip_finished(motion.state) if tracking else None
      if record_video:
        poses.append(env.sim.data.qpos.clone())
      if record_video and tracking:
        position, rotation, joints, *_ = motion.episode.reference(
          motion.state, torch.zeros(1, device=self.device)
        )
        references.append(
          torch.cat(
            (
              position[:, 0] + env.scene.env_origins,
              rotation[:, 0],
              joints[:, 0],
            ),
            -1,
          )
        )
      if not tracking:
        desired = target if tick < drive_until else torch.zeros_like(target)
        command = slew_command(
          command,
          desired,
          env.episode_length_buf,
          self.robot,
        )
        motion.set_velocity(command, desired)
        linear, angular = body_velocity(env)
        speed_difference = (linear[:, :2] - command[:, :2]).norm(dim=-1)
        yaw_difference = (angular[:, 2] - command[:, 2]).abs()
        speed_error += speed_difference * active
        yaw_error += yaw_difference * active
        steady = (
          active & ((command - target).abs().amax(-1) < 1e-5) & (tick < drive_until)
        )
        steady_steps += steady
        steady_totals += (
          torch.stack(
            (linear[:, 0], angular[:, 2], speed_difference, yaw_difference), -1
          )
          * steady[:, None]
        )
      _, motion_goal = motion.episode.goal(motion.state, obs["full_state"][:, :7])
      velocity_goal = motion.episode.command(motion.state)
      action = self.policy(history, motion_goal, velocity_goal)
      obs, reward, terminated, truncated, _ = env.step(action)
      done = terminated | truncated
      returns += reward * active
      steps += active
      failed += terminated * active
      if tracking:
        complete += truncated * active * ~terminated * reached_end
      active &= ~done
      history = advance_history(history, obs["actor"], done)
      command = torch.where(done[:, None], 0.0, command)
      if tick % 100 == 99 and not bool(active.any()):
        break
    if tracking:
      metrics.update(
        motion_completion=float(complete.mean()),
        motion_return=float(returns.mean()),
        motion_seconds=float(steps.mean() * self.robot.dt),
      )
    else:
      count = steps.sum().clamp_min(1)
      metrics.update(
        velocity_return=float(returns.mean()),
        velocity_survival=float((failed == 0).float().mean()),
        velocity_error_mps=float(speed_error.sum() / count),
        yaw_error_rad_s=float(yaw_error.sum() / count),
      )
      case_steps = steady_steps.reshape(len(self.goals), self.episodes).sum(-1)
      case_means = steady_totals.reshape(len(self.goals), self.episodes, 4).sum(
        1
      ) / case_steps[:, None].clamp_min(1)
      case_data = (
        torch.cat(
          (
            self.goals[:, [0, 2]],
            case_means,
            (case_steps * self.robot.dt / self.episodes)[:, None],
            (failed == 0)
            .float()
            .reshape(len(self.goals), self.episodes)
            .mean(-1, keepdim=True),
          ),
          -1,
        )
        .cpu()
        .tolist()
      )
      names = (
        "target_vx_mps",
        "target_yaw_rad_s",
        "steady_vx_mps",
        "steady_yaw_rad_s",
        "steady_velocity_error_mps",
        "steady_yaw_error_rad_s",
        "steady_seconds",
        "survival",
      )
      for case, values in enumerate(case_data):
        for index, (name, value) in enumerate(zip(names, values, strict=True)):
          metrics[f"velocity_case_{case}/{name}"] = (
            None if 2 <= index <= 5 and values[6] == 0 else value
          )
    if record_video:
      if tracking:
        selected = int(steps.argmax())
      else:
        turning = (target[:, 0] > 0) & (target[:, 2] != 0)
        selected = int(steps.masked_fill(~turning, -1).argmax())
      count = int(steps[selected])
      video["motion" if tracking else "velocity"] = (
        torch.stack(poses)[:count, selected].cpu().numpy()
      )
      if tracking:
        video["reference"] = torch.stack(references)[:count, selected].cpu().numpy()
        video["motion_result"] = (
          "Failed"
          if failed[selected]
          else "Complete"
          if complete[selected]
          else "Time limit"
        )
    return metrics, video if record_video else None

  @torch.no_grad()
  def record_commands(self):
    sequence = control_sequence(self.robot)
    total_steps = sum(stage[1] for stage in sequence)
    if self.control_env is None:
      robot = replace(self.robot, episode_steps=total_steps + 1)
      cfg = environment_config(
        robot,
        self.envs[1].command_manager.get_term("motion").cfg.motion_file,
        play=True,
      )
      cfg.scene.num_envs = 1
      self.control_env = LytEnv(cfg, self.device)
    env = self.control_env
    obs, _ = env.reset()
    history = obs["actor"][:, None].repeat(1, self.robot.history, 1)
    command = torch.zeros(1, 3, device=self.device)
    poses, readings, stages = [], [], []
    for label, count, speed, turn in sequence:
      target = command.new_tensor([[speed, 0.0, turn]])
      for _ in range(count):
        command = slew_command(command, target, env.episode_length_buf, self.robot)
        motion = env.command_manager.get_term("motion")
        motion.set_velocity(command, target)
        linear, angular = body_velocity(env)
        poses.append(env.sim.data.qpos[0].clone())
        readings.append(
          torch.cat(
            (target[0, [0, 2]], command[0, [0, 2]], linear[0, :2], angular[0, 2:3])
          )
        )
        stages.append(label)
        _, motion_goal = motion.episode.goal(motion.state, obs["full_state"][:, :7])
        action = self.policy(history, motion_goal, command)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated | truncated
        if bool(done[0]):
          return {
            "velocity": torch.stack(poses).cpu().numpy(),
            "readings": torch.stack(readings).cpu().numpy(),
            "stages": np.asarray(stages),
            "velocity_result": "Failed" if terminated[0] else "Time limit",
          }
        history = advance_history(history, obs["actor"], done)
    return {
      "velocity": torch.stack(poses).cpu().numpy(),
      "readings": torch.stack(readings).cpu().numpy(),
      "stages": np.asarray(stages),
      "velocity_result": "Complete",
    }

  def close(self):
    for env in self.envs:
      env.close()
    if self.control_env is not None:
      self.control_env.close()


@torch.no_grad()
def keyboard(robot, policy, motions, device, speed=0.0, turn=0.0, max_steps=None):
  import glfw
  import mujoco

  cfg = environment_config(robot, motions, play=True, external_control=True)
  cfg.scene.num_envs = 1
  env = LytEnv(cfg, device)
  command = KeyboardCommand(robot)
  command.target = [speed, 0.0, turn]
  obs, _ = env.reset()
  history = obs["actor"][:, None].repeat(1, robot.history, 1)
  velocity = torch.zeros(1, 3, device=device)
  goal = torch.zeros_like(velocity)
  target_host = torch.zeros((1, 3), pin_memory=True)
  target_array = target_host.numpy()
  motion = env.command_manager.get_term("motion")
  episode = motion.episode

  def prepare_goal(velocity, target, state, root_pose, age):
    velocity = episode.command(state)
    state = episode.set_velocity(state, velocity, target)
    _, motion_goal = episode.goal(state, root_pose)
    return velocity, state, motion_goal

  if isinstance(policy, OnnxPolicy):
    prepare_goal = torch.cuda.make_graphed_callables(
      prepare_goal,
      (velocity, goal, motion.state, obs["full_state"], env.episode_length_buf),
    )

  def infer_action(history, velocity, target, state, root_pose, age):
    velocity, state, motion_goal = prepare_goal(velocity, target, state, root_pose, age)
    return velocity, state, policy(history, motion_goal, velocity)

  if isinstance(policy, SinglePolicy):
    infer_action = torch.cuda.make_graphed_callables(
      infer_action,
      (
        history,
        velocity,
        goal,
        motion.state,
        obs["full_state"],
        env.episode_length_buf,
      ),
    )
  episode.advance = torch.cuda.make_graphed_callables(episode.advance, (motion.state,))
  episode.progress = torch.cuda.make_graphed_callables(
    episode.progress, (motion.state, obs["full_state"][:, :2])
  )
  infer_action(
    history, velocity, goal, motion.state, obs["full_state"], env.episode_length_buf
  )
  torch.cuda.current_stream().synchronize()
  model = env.sim.mj_model
  data = mujoco.MjData(model)
  camera_root = model.body("robot/pelvis").id
  print(
    "拖动底部滑杆设定速度和转向，松手保持；↑/↓ 速度，←/→ 转向；Enter 直行；空格停车",
    flush=True,
  )
  tick = 0
  trace = []
  if not glfw.init():
    env.close()
    raise RuntimeError("Could not initialize the keyboard viewer")
  screen_x, screen_y, screen_width, screen_height = glfw.get_monitor_workarea(
    glfw.get_primary_monitor()
  )
  width, height = min(1280, screen_width - 80), min(800, screen_height - 80)
  window = glfw.create_window(width, height, "LYT SuperMimic", None, None)
  if window is None:
    glfw.terminate()
    env.close()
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
  panel = VelocityPanel(command)

  def update_panel_layout():
    panel.resize(*glfw.get_window_size(window))

  update_panel_layout()

  def on_mouse_button(window, button, action, modifiers):
    if button == glfw.MOUSE_BUTTON_LEFT:
      update_panel_layout()
      x, y = glfw.get_cursor_pos(window)
      panel.mouse_button(x, y, action == glfw.PRESS)

  def on_cursor(window, x, y):
    nonlocal cursor
    dx, dy = x - cursor[0], y - cursor[1]
    cursor = x, y
    update_panel_layout()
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
    update_panel_layout()
    if panel.captured or panel.contains(*glfw.get_cursor_pos(window)):
      return
    mujoco.mjv_moveCamera(
      model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, 0.05 * yoffset, camera
    )

  def on_key(window, key, scancode, action, modifiers):
    if action == glfw.REPEAT:
      return
    if key == glfw.KEY_ESCAPE:
      if action == glfw.PRESS:
        glfw.set_window_should_close(window, True)
    else:
      if action == glfw.PRESS and key in (
        glfw.KEY_UP,
        glfw.KEY_DOWN,
        glfw.KEY_LEFT,
        glfw.KEY_RIGHT,
        glfw.KEY_ENTER,
        glfw.KEY_SPACE,
      ):
        panel.active = None
      command.key(key, pressed=action != glfw.RELEASE)

  def on_focus(window, focused):
    if not focused:
      panel.cancel()
      command.key(glfw.KEY_SPACE)

  glfw.set_key_callback(window, on_key)
  glfw.set_window_focus_callback(window, on_focus)
  glfw.set_cursor_pos_callback(window, on_cursor)
  glfw.set_mouse_button_callback(window, on_mouse_button)
  glfw.set_scroll_callback(window, on_scroll)
  next_render = 0.0
  playback_start = next_step = time.monotonic()
  try:
    while not glfw.window_should_close(window) and (
      max_steps is None or tick < max_steps
    ):
      started = time.monotonic()
      glfw.poll_events()
      command.update()
      if started >= next_render:
        linear, angular = body_velocity(env)
        render_state = (
          torch.cat(
            (
              env.sim.data.qpos[0],
              env.sim.data.qvel[0],
              env.sim.data.ctrl[0],
              velocity[0, [0, 2]],
              linear[0, :1],
              angular[0, 2:3],
            )
          )
          .cpu()
          .numpy()
        )
        qpos, qvel, ctrl, readings = np.split(
          render_state, (model.nq, model.nq + model.nv, model.nq + model.nv + model.nu)
        )
        data.qpos[:], data.qvel[:], data.ctrl[:] = qpos, qvel, ctrl
        speed, turn, actual_speed, actual_turn = readings
        mujoco.mj_forward(model, data)
        camera.lookat[:] = data.xpos[camera_root] + camera_offset
        viewport = mujoco.MjrRect(0, 0, *glfw.get_framebuffer_size(window))
        mujoco.mjv_updateScene(
          model, data, options, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene
        )
        panel_height = round(244 * viewport.height / glfw.get_window_size(window)[1])
        scene_viewport = mujoco.MjrRect(
          0, panel_height, viewport.width, max(1, viewport.height - panel_height)
        )
        mujoco.mjr_render(scene_viewport, scene, context)
        mujoco.mjr_rectangle(
          mujoco.MjrRect(0, 0, viewport.width, panel_height), 0.025, 0.035, 0.055, 1
        )
        update_panel_layout()
        panel.draw(viewport, context, (speed, turn), (actual_speed, actual_turn))
        mujoco.mjr_overlay(
          mujoco.mjtFont.mjFONT_NORMAL,
          mujoco.mjtGridPos.mjGRID_TOPLEFT,
          viewport,
          "LYT / SUPER MIMIC\n"
          f"Playback  {tick * robot.dt / max(started - playback_start, robot.dt):.2f}x",
          "Arrows: hold to drive / release to stop\nMouse: rotate / pan / zoom",
          context,
        )
        glfw.swap_buffers(window)
        next_render = started + 1 / 60
      target_array[0] = command.target
      goal.copy_(target_host, non_blocking=True)
      velocity, motion.state, action = infer_action(
        history, velocity, goal, motion.state, obs["full_state"], env.episode_length_buf
      )
      obs, _, terminated, truncated, _ = env.step(action)
      done = terminated | truncated
      history = advance_history(history, obs["actor"], done)
      if max_steps is not None:
        trace.append(velocity[0].clone())
      velocity = torch.where(done[:, None], 0.0, velocity)
      next_step += robot.dt
      time.sleep(max(0, next_step - time.monotonic()))
      tick += 1
  finally:
    context.free()
    glfw.destroy_window(window)
    glfw.terminate()
    env.close()
  return torch.stack(trace).cpu().tolist() if trace else []
