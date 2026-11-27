import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from mjlab.tasks.tracking.mdp.commands import MotionLoader
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import quat_apply_inverse
from torch import nn

from supermimic.tasks.lyt.bwalk_drive import BwalkDrive
from supermimic.tasks.lyt.environment import (
  LytEnv,
  environment_config,
  unhealthy_state,
)
from supermimic.tasks.lyt.episode import limit_velocity, slew_velocity
from supermimic.tasks.lyt.motion_episode import MotionEpisode
from supermimic.tasks.lyt.robot import TRACKED, TendonSensors, build_model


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
    if metadata.get("format") != "supermimic_lyt_v16_bwalk_tracking":
      raise ValueError("Preview requires a Bwalk tracking policy")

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
  return quat_apply_inverse(
    robot.root_link_quat_w, robot.root_link_lin_vel_w
  ), quat_apply_inverse(robot.root_link_quat_w, robot.root_link_ang_vel_w)


def evaluation_score(metrics, robot):
  cost = (
    metrics["motion_foot_slip_mps"] / robot.reward.stance_foot_vel_sigma
    + metrics["motion_joint_acceleration_rad_s2"]
    / robot.reward.joint_acceleration_scale
    + metrics["motion_foot_lateral_error_m"] / robot.reward.foot_lateral_tracking_sigma
    + metrics["motion_foot_heading_error_rad"]
    / robot.reward.foot_heading_tracking_sigma
  )
  clip_completion = min(
    value
    for name, value in metrics.items()
    if name.startswith("motion_clip_") and name.endswith("_completion")
  )
  return clip_completion, metrics["motion_return"] - cost, metrics["motion_seconds"]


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
    self.motions = motions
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
    self.envs = [None, None]
    self.policy = actor if isinstance(actor, OnnxPolicy) else SinglePolicy(actor)

  def _environment(self, tracking):
    index = 0 if tracking else 1
    if self.envs[index] is None:
      cfg = environment_config(self.robot, self.motions, play=True, tracking=tracking)
      cfg.scene.num_envs = (
        self.episodes if tracking else len(self.goals) * self.episodes
      )
      if tracking:
        cfg.commands["motion"].sampling_mode = "start"
      self.envs[index] = LytEnv(cfg, self.device)
    return self.envs[index]

  def run(self, record_video=False):
    motion = self._environment(True).command_manager.get_term("motion").motion
    clips = range(len(motion.motion_names)) if self.clip is None else (self.clip,)
    rollouts = [self._rollout(clip=clip, record_video=record_video) for clip in clips]
    results = [result for result, _ in rollouts]
    metrics = {
      name: sum(result[name] for result in results) / len(results)
      for name in results[0]
    }
    for clip, result in zip(clips, results, strict=True):
      metrics[f"motion_clip_{clip}_completion"] = result["motion_completion"]
      metrics[f"motion_clip_{clip}_joint_rmse_rad"] = result["motion_joint_rmse_rad"]
    video = None
    if record_video:
      video = {
        "motions": [
          {"name": motion.motion_names[clip], **frames}
          for clip, (_, frames) in zip(clips, rollouts, strict=True)
        ],
        "fps": 1 / self.robot.dt,
      }
    return metrics, video

  def record(self):
    metrics, video = self._rollout(record_video=True)
    video["motions"] = []
    motion = self._environment(True).command_manager.get_term("motion").motion
    for clip, name in enumerate(motion.motion_names):
      _, frames = self._rollout(clip=clip, record_video=True)
      video["motions"].append({"name": name, **frames})
    video["fps"] = 1 / self.robot.dt
    return metrics, video

  @torch.no_grad()
  def _rollout(self, clip=None, record_video=False):
    metrics, video = {}, {}
    tracking = clip is not None
    env = self._environment(tracking)
    motion = env.command_manager.get_term("motion")
    limit = self.robot.episode_steps
    if tracking:
      motion.cfg.motion_clip = clip
      length = int((motion.episode.ends - motion.episode.starts)[clip])
      limit = min(limit, length - 1)
    env.sim.reset()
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
    quality_totals = torch.zeros(env.num_envs, 4, device=self.device)
    quality_steps = torch.zeros(env.num_envs, device=self.device)
    joint_squared_error = torch.zeros_like(steps)
    target = (
      self.goals.repeat_interleave(self.episodes, dim=0) if not tracking else command
    )
    drive_until = max(
      self.robot.episode_steps // 2,
      self.robot.episode_steps
      - round(
        (
          self.robot.walking_speed[1] / self.robot.acceleration
          + self.robot.stand_seconds
        )
        / self.robot.dt
      ),
    )
    poses, references = [], []
    for tick in range(limit):
      reached_end = motion.episode.clip_finished(motion.state) if tracking else None
      if tracking:
        frames = motion.episode.frames(motion.state)
        error = env.scene["robot"].data.joint_pos - motion.motion.joint_pos[frames]
        joint_squared_error += (
          error[:, motion.reward.joint_indices].square().mean(-1) * active
        )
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
      quality_active = active if tracking else active & (command[:, 0] > 0)
      quality_totals += motion.quality * quality_active[:, None]
      quality_steps += quality_active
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
        motion_joint_rmse_rad=float((joint_squared_error.sum() / steps.sum()).sqrt()),
      )
    else:
      count = steps.sum().clamp_min(1)
      metrics.update(
        velocity_return=float(returns.mean()),
        velocity_survival=float((failed == 0).float().mean()),
        velocity_seconds=float(steps.mean() * self.robot.dt),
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
    prefix = "motion" if tracking else "velocity"
    means = quality_totals.sum(0) / quality_steps.sum().clamp_min(1)
    for name, value in zip(
      (
        "foot_slip_mps",
        "joint_acceleration_rad_s2",
        "foot_lateral_error_m",
        "foot_heading_error_rad",
      ),
      means.cpu().tolist(),
      strict=True,
    ):
      metrics[f"{prefix}_{name}"] = value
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
        self.motions,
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
      if env is not None:
        env.close()
    if self.control_env is not None:
      self.control_env.close()


class KeyboardSimulation:
  def __init__(self, robot, motions, clip, tracking):
    import mujoco

    self.robot, self.clip, self.tracking = robot, clip, tracking
    cfg = environment_config(
      robot, motions, play=True, tracking=True, external_control=True
    )
    self.model = build_model(robot)
    cfg.sim.mujoco.apply(self.model)
    self.substeps = cfg.decimation
    self.data = mujoco.MjData(self.model)
    self.root_id = self.model.body("pelvis").id
    self.joint_qadr = self.model.jnt_qposadr[1:]
    self.joint_vadr = self.model.jnt_dofadr[1:]
    self.joint_limits = np.where(
      self.model.jnt_limited[1:, None],
      self.model.jnt_range[1:],
      [-np.inf, np.inf],
    )
    fk = ForwardKinematics(
      self.model,
      torch.arange(1, self.model.nbody),
      torch.as_tensor(self.joint_qadr),
      torch.tensor([self.model.body(name).id - 1 for name in TRACKED]),
    )
    self.motion = MotionLoader(motions, fk)
    self.episode = MotionEpisode(robot, self.motion)
    self.io = TendonSensors(self.model, robot)

  @property
  def joint_pos(self):
    return torch.from_numpy(self.data.qpos[self.joint_qadr]).float()[None]

  @property
  def joint_vel(self):
    return torch.from_numpy(self.data.qvel[self.joint_vadr]).float()[None]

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

  def reset(self, clip=None):
    import mujoco

    if clip is not None:
      self.clip = clip
    self.state = self.episode.sample(1, clip=self.clip, random_start=False)
    position, rotation, joints, linear, angular, velocities = self.episode.reference(
      self.state, torch.zeros(1)
    )
    mujoco.mj_resetData(self.model, self.data)
    self.data.qpos[:7] = torch.cat((position, rotation), -1)[0, 0].numpy()
    self.data.qpos[self.joint_qadr] = np.clip(
      joints[0, 0].numpy(), *self.joint_limits.T
    )
    self.data.qvel[:3] = linear[0, 0].numpy()
    self.data.qvel[3:6] = quat_apply_inverse(rotation, angular)[0, 0].numpy()
    self.data.qvel[self.joint_vadr] = velocities[0, 0].numpy()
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
    self.state = self.episode.progress(self.state, pose[:, :2])
    done = (
      unhealthy_state(
        pose,
        torch.from_numpy(self.data.qpos)[None],
        torch.from_numpy(self.data.qvel)[None],
      )
      | self.episode.stalled(self.state).bool()
    )
    done |= self.episode.age(self.state) + 1 >= self.robot.episode_steps
    if self.tracking:
      done |= self.episode.clip_finished(self.state)
    if bool(done[0]):
      return self.reset(), done
    self.state = self.episode.advance(self.state)
    return self.observe(), done


@torch.no_grad()
def keyboard(robot, policy, motions, clip=None, max_steps=None):
  import glfw
  import mujoco

  driving = clip is None
  if driving:
    clip = [Path(path).stem for path in motions].index(BwalkDrive.start)
  simulation = KeyboardSimulation(robot, motions, clip, tracking=not driving)
  obs = simulation.reset()
  history = obs["actor"][:, None].repeat(1, robot.history, 1)
  motion, episode = simulation.motion, simulation.episode
  drive = BwalkDrive(simulation) if driving else None
  if drive is not None:
    progress = episode.progress

    def drive_progress(state, xy):
      return progress(state, drive.local_xy(xy))

    episode.progress = drive_progress
  model, data = simulation.model, simulation.data
  camera_root = simulation.root_id
  print(f"播放 Bwalk 动作 {clip}: {motion.motion_names[clip]}", flush=True)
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

  def on_cursor(window, x, y):
    nonlocal cursor
    dx, dy = x - cursor[0], y - cursor[1]
    cursor = x, y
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
    mujoco.mjv_moveCamera(
      model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, 0.05 * yoffset, camera
    )

  def on_key(window, key, scancode, action, modifiers):
    nonlocal clip, obs, history
    if action != glfw.PRESS:
      return
    if key == glfw.KEY_ESCAPE:
      glfw.set_window_should_close(window, True)
    elif not driving and key in (glfw.KEY_LEFT, glfw.KEY_RIGHT, glfw.KEY_UP):
      delta = (key == glfw.KEY_RIGHT) - (key == glfw.KEY_LEFT)
      clip = (clip + delta) % len(motions)
      obs = simulation.reset(clip)
      history = obs["actor"][:, None].repeat(1, robot.history, 1)

  glfw.set_key_callback(window, on_key)
  glfw.set_cursor_pos_callback(window, on_cursor)
  glfw.set_scroll_callback(window, on_scroll)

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
      if drive is not None:
        turn = held(glfw.KEY_LEFT) - held(glfw.KEY_RIGHT)
        desired = drive.walk if held(glfw.KEY_UP) else None
        if turn:
          angle = 90 if held(glfw.KEY_LEFT_SHIFT) or held(glfw.KEY_RIGHT_SHIFT) else 45
          desired = drive.turns[turn, angle]
        if held(glfw.KEY_DOWN) or held(glfw.KEY_SPACE):
          desired = None
        drive.update(desired, root, simulation)
        clip = drive.clips[drive.name][0]
        root = drive.local_root(root)
      velocity = episode.command(simulation.state)
      if started >= next_render:
        camera.lookat[:] = data.xpos[camera_root] + camera_offset
        viewport = mujoco.MjrRect(0, 0, *glfw.get_framebuffer_size(window))
        mujoco.mjv_updateScene(
          model, data, options, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene
        )
        mujoco.mjr_render(viewport, scene, context)
        mujoco.mjr_overlay(
          mujoco.mjtFont.mjFONT_NORMAL,
          mujoco.mjtGridPos.mjGRID_TOPLEFT,
          viewport,
          f"Bwalk {clip + 1}/{len(motion.motion_names)}: "
          f"{motion.motion_names[clip]}\n"
          f"Ground speed: {np.linalg.norm(data.qvel[:2]):.2f} m/s  |  "
          f"Reference: {velocity[0, :2].norm().item():.2f} m/s\n"
          f"Playback  {tick * robot.dt / max(started - playback_start, robot.dt):.2f}x",
          "Up: walk | Left / Right: turn | Shift: 90 degrees\nRelease: stop | Esc: close"
          if driving
          else "Left / Right: select clip | Up: restart\nEsc: close",
          context,
        )
        glfw.swap_buffers(window)
        next_render = started + 1 / 60
      _, motion_goal = episode.goal(simulation.state, root)
      action = policy(history, motion_goal, velocity)
      obs, done = simulation.step(action)
      if drive is not None and bool(done[0]):
        drive.reset()
      history = advance_history(history, obs["actor"], done)
      if max_steps is not None:
        trace.append(velocity[0].clone())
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
