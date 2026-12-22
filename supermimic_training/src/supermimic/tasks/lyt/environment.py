from dataclasses import dataclass, field, replace
from functools import partial
from math import gcd

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp
from mjlab.actuator import XmlActuatorCfg
from mjlab.actuator.actuator import TransmissionType
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import TendonLengthAction, TendonLengthActionCfg
from mjlab.managers import (
  EventTermCfg,
  ObservationGroupCfg,
  ObservationTermCfg,
  RewardTermCfg,
  TerminationTermCfg,
)
from mjlab.managers.termination_manager import TerminationManager
from mjlab.sim.sim import _suspend_gc
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg

from supermimic.tasks.env_cfgs import gencoord_env_cfg
from supermimic.tasks.lyt.amp_reward import CommandReward
from supermimic.tasks.lyt.config import CommandRewardConfig, RewardConfig, RobotConfig
from supermimic.tasks.lyt.episode import (
  HEADING,
  SPEED,
  STAND,
  TURN,
  WalkingEpisode,
  standing_configuration,
)
from supermimic.tasks.lyt.flat_command import FlatCommandEpisode
from supermimic.tasks.lyt.motion_episode import MotionEpisode
from supermimic.tasks.lyt.policy import heading as pelvis_heading
from supermimic.tasks.lyt.randomization import LytRandomization, reset_randomization
from supermimic.tasks.lyt.rewards import WalkingReward, walking_reward
from supermimic.tasks.lyt.robot import TRACKED, TendonSensors, build_model, robot_spec
from supermimic.tasks.lyt.terrain_episode import TerrainEpisode


def standing_pose(cfg):
  model = build_model(cfg)
  return model, standing_configuration(model)


@dataclass(kw_only=True)
class TendonActionCfg(TendonLengthActionCfg):
  standing_ctrl: tuple[float, ...]
  robot: RobotConfig = field(default_factory=RobotConfig)
  randomization_enabled: bool = True
  external_control: bool = False

  def build(self, env):
    return TendonAction(self, env)


class TendonAction(TendonLengthAction):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.io = TendonSensors(
      env.sim.mj_model, cfg.robot, prefix="robot/", standing_ctrl=cfg.standing_ctrl
    ).to(env.device)
    self._scale = torch.ones_like(self.io.half_range)
    self._offset = torch.zeros_like(self.io.mid)
    self.applied = torch.zeros_like(self._raw_actions)
    self.frame = torch.zeros((env.num_envs, self.io.frame_dim), device=env.device)
    self.sensor_reset = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    self.sensor_tick = -1
    self.sensor_reset_pending = True
    self.substep_targets = None
    self.randomization = LytRandomization(
      env, cfg.robot.randomization, cfg.randomization_enabled
    )

  def process_actions(self, actions):
    self._raw_actions.copy_(actions.clamp(-1, 1))
    randomization = self.randomization
    noisy = self._raw_actions
    if not self.cfg.external_control:
      noisy = noisy + torch.randn_like(actions) * (
        randomization.cfg.action_noise_std * randomization.episode_intensity
      )
    self.applied = self.io.applied(noisy, self.applied, randomization.tendon_scale)
    self._processed_actions = self.io.lengths(self.applied)
    if not self.cfg.external_control:
      self.substep_targets = randomization.substep_controls(self._processed_actions)
      self.substep = 0
    randomization.push()

  def apply_actions(self):
    controls = self._processed_actions
    if self.substep_targets is not None:
      controls = self.substep_targets[self.substep]
      self.substep += 1
    self._entity.set_tendon_len_target(controls, tendon_ids=self.target_ids)

  def seed(self, env_ids, motion):
    lengths = self._env.sim.data.ten_length[env_ids][:, self.io.tendons]
    initial = self.io.normalize_lengths(lengths).clamp(-1, 1)
    if motion.command_amp:
      # Moving reference frames have no XML control keyframe.
      initial = torch.where(motion.standing_start(env_ids), self.io.rest_length, initial)
    controls = self.io.lengths(initial)
    self.applied[env_ids] = initial
    self._processed_actions[env_ids] = controls
    self.randomization.seed(env_ids, controls)
    self._entity.set_tendon_len_target(
      controls, tendon_ids=self.target_ids, env_ids=env_ids
    )
    self.sensor_reset[env_ids] = True
    self.sensor_reset_pending = True


def sensor_frame(env):
  action = env.action_manager.get_term("tendons")
  same_tick = action.sensor_tick == env.common_step_counter
  if same_tick and not action.sensor_reset_pending:
    return action.frame
  io = action.io
  measurement = io.measure(env.sim.data.sensordata, env.sim.data.ten_length)
  frame = io.frame(measurement, action.applied, action.frame, action.sensor_reset)
  if same_tick:
    # A partial reset must not advance the other robots' velocity filters.
    frame = torch.where(action.sensor_reset[:, None], frame, action.frame)
  action.frame = frame
  action.sensor_tick = env.common_step_counter
  if action.sensor_reset_pending:
    action.sensor_reset.zero_()
    action.sensor_reset_pending = False
  return action.frame


def full_state(env):
  robot = env.scene["robot"]
  data = robot.data
  if env.command_manager.get_term("motion").cfg.external_control:
    return torch.cat(
      (data.root_link_pos_w - env.scene.env_origins, data.root_link_quat_w), -1
    )
  action = env.action_manager.get_term("tendons")
  controls = action.randomization.previous_controls().reshape(
    env.num_envs, -1, action.io.actuators
  )
  history = action.io.normalize_lengths(controls).flatten(1)
  return torch.cat(
    (
      data.root_link_pos_w - env.scene.env_origins,
      data.root_link_quat_w,
      data.joint_pos,
      data.root_link_lin_vel_w,
      data.root_link_ang_vel_w,
      data.joint_vel,
      history,
      env.command_manager.get_term("motion").reward.measure(env),
      sensor_frame(env),
    ),
    -1,
  )


def unhealthy_state(pose, qpos, qvel):
  upright = 1 - 2 * pose[:, 4:6].square().sum(-1)
  height = pose[:, 2]
  return (
    (height < 0.45)
    | (height > 1.55)
    | (upright < 0.45)
    | ~torch.isfinite(qpos).all(-1)
    | ~torch.isfinite(qvel).all(-1)
  )


def unhealthy(env):
  pose = env.scene["robot"].data.root_link_pose_w.clone()
  pose[:, :3] -= env.scene.env_origins
  command = env.command_manager.get_term("motion")
  if command.cfg.robot.terrain is not None:
    pose[:, 2] -= command.episode.terrain.height(pose[:, :2])
  return unhealthy_state(pose, env.sim.data.qpos, env.sim.data.qvel)


def terrain_outside(env):
  command = env.command_manager.get_term("motion")
  position = (
    env.scene["robot"].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
  )
  return command.episode.terrain.outside(position)


def terrain_route_complete(env):
  command = env.command_manager.get_term("motion")
  xy = env.scene["robot"].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
  return command.episode.route_complete(command.state, xy)


def forward_progress_failed(env):
  command = env.command_manager.get_term("motion")
  position = (
    env.scene["robot"].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
  )
  command.state = command.episode.progress(command.state, position)
  return command.episode.stalled(command.state).bool()


def motion_finished(env):
  command = env.command_manager.get_term("motion")
  return command.episode.clip_finished(command.state)


def command_reward(env):
  motion = env.command_manager.get_term("motion")
  return motion.reward.sim_score(env, motion)


def episode_goal(env):
  command = env.command_manager.get_term("motion")
  robot = env.scene["robot"].data
  aux = torch.cat(
    (robot.root_link_pos_w - env.scene.env_origins, robot.root_link_quat_w), -1
  )
  return command.episode.goal(command.state, aux)[0]


@dataclass(kw_only=True)
class LytMotionCommandCfg(MotionCommandCfg):
  robot: RobotConfig = field(default_factory=RobotConfig)
  external_control: bool = False
  tracking: bool = False
  motion_clip: int | None = None
  command_amp: bool = False

  def build(self, env):
    return LytMotionCommand(self, env)


class LytMotionCommand(MotionCommand):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.command_amp = cfg.command_amp
    if cfg.robot.terrain is not None:
      episode = TerrainEpisode
    elif self.command_amp:
      episode = FlatCommandEpisode
    else:
      episode = MotionEpisode if cfg.tracking else WalkingEpisode
    self.episode = episode(cfg.robot, self.motion)
    terrain = self.episode.terrain if cfg.robot.terrain is not None else None
    self.reward = (
      CommandReward(cfg.robot, env, self.motion, terrain)
      if self.command_amp
      else WalkingReward(
        cfg.robot,
        env,
        self.motion.fk.joint_names,
        tracking=cfg.tracking,
      )
    )
    self.reward_state = torch.zeros(
      (env.num_envs, self.reward.state_dim), device=self.device
    )
    self.quality = torch.zeros((env.num_envs, 4), device=self.device)
    self.previous_contact = None
    self.walk_speeds = None
    self.state = self.episode.sample(env.num_envs)
    self._refresh_reference()
    if self.command_amp:
      self.metrics.clear()  # No tracking error against a clocked reference.

  def reset(self, env_ids):
    extras = {}
    for name, values in self.metrics.items():
      extras[name] = values[env_ids].mean()
      values[env_ids] = 0.0
    self.command_counter[env_ids] = 0
    self._resample(env_ids)
    self._pending_forward = False
    return extras

  @property
  def joint_pos(self):
    return self.episode.reference(self.state, torch.zeros(1, device=self.device))[2][
      :, 0
    ]

  @property
  def joint_vel(self):
    return self.episode.reference(self.state, torch.zeros(1, device=self.device))[5][
      :, 0
    ]

  def standing_start(self, env_ids):
    start = self.episode.starts[self.episode.start_clip]
    return (self.time_steps[env_ids] == start)[:, None]

  def _resample_command(self, env_ids):
    if self.cfg.tracking:
      state = self.episode.sample(
        len(env_ids),
        clip=self.cfg.motion_clip,
        walk_speed=None if self.walk_speeds is None else self.walk_speeds[env_ids],
        random_start=self.cfg.sampling_mode == "uniform",
      )
    else:
      state = self.episode.sample(len(env_ids))
    self.state[env_ids] = state
    if self.command_amp and self.cfg.tracking and not self.cfg.debug_vis:
      # AMP only needs the floating base and joints at the sampled frame.
      self.time_steps[env_ids] = self.episode.frames(state)
      pos, quat, joints, lin, ang, velocities = (
        value[:, 0] for value in self.episode.reference(state, state.new_zeros(1))
      )
      quat = torch.nn.functional.normalize(quat, dim=-1)
    else:
      self._refresh_reference()
      pos = self._body_pos_w[env_ids, 0]
      quat = self.body_quat_w[env_ids, 0]
      lin = self.body_lin_vel_w[env_ids, 0]
      ang = self.body_ang_vel_w[env_ids, 0]
      joints, velocities = self.joint_pos[env_ids], self.joint_vel[env_ids]
    if self.command_amp:
      # Exactly the model standing pose and zero velocity used by CommandSimulation.
      launch = self.standing_start(env_ids)
      default = self.robot.data.default_root_state[env_ids]
      if self.cfg.robot.terrain is not None:
        target, _ = self.episode.route(state)
        default = self.episode.terrain.spawn_pose(default[:, :7], pos[:, :2], target)
      pos = torch.where(launch, default[:, :3], pos)
      quat = torch.where(launch, default[:, 3:7], quat)
      lin, ang = torch.where(launch, 0.0, lin), torch.where(launch, 0.0, ang)
      joints = torch.where(launch, self.robot.data.default_joint_pos[env_ids], joints)
      velocities = torch.where(launch, 0.0, velocities)
    pos = pos + self._env.scene.env_origins[env_ids]
    self._write_reference_state_to_sim(env_ids, pos, quat, lin, ang, joints, velocities)

  def _update_command(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    state = self.state[ids]
    advance = self.episode.age(state) < self._env.episode_length_buf[ids]
    self.state[ids] = torch.where(advance[:, None], self.episode.advance(state), state)
    if not self.cfg.external_control and not self.command_amp:
      self._refresh_reference()
      self.update_relative_body_poses()

  def compute(self, dt, env_ids=None):
    if self.cfg.external_control or self.command_amp:
      self._update_command(env_ids)
    else:
      super().compute(dt, env_ids)

  def _refresh_reference(self):
    self.time_steps.copy_(self.episode.frames(self.state))
    self._body_pos_w, self._body_quat_w, self._body_lin_vel_w, self._body_ang_vel_w = (
      self.episode.body_state(self.state)
    )

  def set_velocity(self, velocity, target):
    self.state = self.episode.set_velocity(self.state, velocity, target)
    if not self.cfg.external_control and not self.command_amp:
      self._refresh_reference()
      self.update_relative_body_poses()


class LytTerminationManager(TerminationManager):
  def compute(self):
    # Contacts, spatial velocities and joint state must describe the same
    # post-integration instant used by the imagined reward.
    self._env.sim.forward()
    dones = super().compute()
    env = self._env
    motion = env.command_manager.get_term("motion")
    if motion.command_amp:
      speed, heading, _ = motion.episode.reward_targets(motion.state)
      active = speed > 0
    elif motion.cfg.tracking:
      speed, turning, heading = motion.episode.command_target(motion.state)
      heading = torch.where(
        turning, pelvis_heading(env.scene["robot"].data.root_link_quat_w), heading
      )
      active = speed > 0
    else:
      state = motion.state
      heading = state[:, HEADING] + state[:, TURN] * env.step_dt
      speed, active = state[:, SPEED], state[:, STAND] <= 1
    direction = torch.stack((heading.cos(), heading.sin()), -1)
    forward = (env.sim.data.qvel[:, :2] * direction).sum(-1)
    finished = self._term_dones["time_out"]
    failed = self._term_dones["health"] | self._term_dones["forward_progress"]
    metrics = {
      "completed": dones.sum(),
      "speed_error": torch.where(active, (forward - speed).abs(), 0.0).sum(),
      "speed_samples": active.sum(),
    }
    if motion.cfg.robot.terrain is not None:
      failed = failed | self._term_dones["terrain_boundary"]
      finished = finished | self._term_dones["route_complete"]
      xy = env.scene["robot"].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
      goals = motion.episode.goals_reached(motion.state, xy)
      # Only valid arrivals on the terminal step count toward route success.
      goals = torch.where(failed, motion.state[:, motion.episode.target_index], goals)
      metrics.update(
        routes=dones.sum(),
        all_goals=(dones & (goals == motion.episode.terrain.goal_count)).sum(),
        goals_reached=torch.where(dones, goals, 0).sum(),
      )
    metrics["survived"] = (finished & ~failed).sum()
    env.extras["policy_metrics"] = metrics
    return dones

  def reset(self, env_ids=None):
    if env_ids is None:
      env_ids = slice(None)
    extras = {
      f"Episode_Termination/{name}": values[env_ids].count_nonzero()
      for name, values in self._term_dones.items()
    }
    for cfg in self._class_term_cfgs:
      cfg.func.reset(env_ids=env_ids)
    return extras


class LytEnv(ManagerBasedRlEnv):
  def load_managers(self):
    super().load_managers()
    self.termination_manager = LytTerminationManager(self.cfg.terminations, self)

  def __init__(self, cfg, device):
    super().__init__(cfg, device)
    if not cfg.actions["tendons"].randomization_enabled:
      self.sim.wp_model.opt.deterministic = True
    # The per-world gravity array is allocated while the action term is built.
    self.sim.model.clear_cache()
    self.sim.create_graph()
    self.reset_kinematics = None
    motion = cfg.commands["motion"]
    if self.sim.use_cuda_graph and motion.tracking and motion.command_amp:
      self._capture_training_graphs()

  def _capture_training_graphs(self):
    sim = self.sim
    model, data = sim.wp_model, sim.wp_data
    # Only the post-integration forward graph supplies IMU and contact readings.
    flags = model.opt.disableflags | int(mjwarp.DisableBit.SENSOR)
    options = replace(model.opt, disableflags=flags)
    with _suspend_gc(), wp.ScopedDevice(sim.wp_device):
      with wp.ScopedCapture() as step:
        mjwarp.step(replace(model, opt=options), data)
      sim.step_graph = step.graph
      # Seed tendon targets and reward history before solving with the new controls.
      with wp.ScopedCapture() as reset:
        mjwarp.fwd_kinematics(model, data)
        mjwarp.com_vel(model, data)
      self.reset_kinematics = reset.graph

  def step(self, action):
    motion = self.command_manager.get_term("motion")
    if motion.cfg.tracking and not motion.command_amp:
      motion.previous_contact = (
        motion.reward.geom_contacts(self).reshape(-1, 2, 2).amax(-1)
      )
    if not self.cfg.auto_reset or not (motion.command_amp or motion.cfg.external_control):
      return super().step(action)

    self.extras["log"] = {}
    self.action_manager.process_action(action.to(self.device))
    targets = self.action_manager.get_term("tendons").substep_targets
    for substep in range(self.cfg.decimation):
      if substep == 0 or targets is not None:
        self.action_manager.apply_action()
        self.scene.write_data_to_sim()
      self.sim.step()
      self.scene.update(dt=self.physics_dt)
    self._sim_step_counter += self.cfg.decimation
    self.episode_length_buf += 1
    self.common_step_counter += 1

    self.reset_buf = self.termination_manager.compute()
    self.reset_terminated = self.termination_manager.terminated
    self.reset_time_outs = self.termination_manager.time_outs
    self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
    reset_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
    # Termination already ran forward() at the post-integration state.
    if len(reset_ids) > 0:
      self._reset_idx(reset_ids)
      self.scene.write_data_to_sim(env_ids=reset_ids)
      self.sim.forward()
    motion.compute(dt=self.step_dt)
    self.sim.sense()
    self.obs_buf = self.observation_manager.compute(update_history=True)
    return (
      self.obs_buf,
      self.reward_buf,
      self.reset_terminated,
      self.reset_time_outs,
      self.extras,
    )

  def _reset_idx(self, env_ids=None):
    super()._reset_idx(env_ids)
    if self.reset_kinematics is None:
      self.sim.forward()
    else:
      with wp.ScopedDevice(self.sim.wp_device):
        wp.capture_launch(self.reset_kinematics)
    motion = self.command_manager.get_term("motion")
    self.action_manager.get_term("tendons").seed(env_ids, motion)
    motion.reward.reset(self, env_ids)


def configure_physics(robot_cfg, model):
  # Resolve integer-millisecond control delays without rounding to control steps.
  physics_dt = gcd(round(robot_cfg.timestep * 1_000_000), 1000) / 1_000_000
  model.opt.timestep = physics_dt
  return round(robot_cfg.dt / physics_dt)


def environment_config(
  robot_cfg, motions, play=False, tracking=False, external_control=False
):
  command_amp = (tracking and not play) or robot_cfg.terrain is not None
  if not command_amp and isinstance(robot_cfg.reward, CommandRewardConfig):
    robot_cfg = replace(robot_cfg, reward=RewardConfig())
  model, pose = standing_pose(robot_cfg)
  tendon_names = [model.tendon(int(t)).name for t in model.actuator_trnid[:, 0]]
  cfg = gencoord_env_cfg(play=play)
  cfg.scene.terrain = None
  cfg.scene.sensors = ()
  cfg.scene.entities = {
    "robot": EntityCfg(
      spec_fn=partial(robot_spec, terrain=robot_cfg.terrain, detailed=play),
      articulation=EntityArticulationInfoCfg(
        actuators=(
          XmlActuatorCfg(
            target_names_expr=tuple(tendon_names),
            transmission_type=TransmissionType.TENDON,
          ),
        ),
        soft_joint_pos_limit_factor=1.0,
      ),
      init_state=EntityCfg.InitialStateCfg(
        pos=tuple(pose[:3]),
        rot=tuple(pose[3:7]),
        joint_pos=None,
      ),
    )
  }
  cfg.actions = {
    "tendons": TendonActionCfg(
      entity_name="robot",
      actuator_names=tendon_names,
      preserve_order=True,
      # Read the robot key before scene assembly, which can zero init_state.ctrl.
      standing_ctrl=tuple(model.key("feet_down").ctrl),
      robot=robot_cfg,
      randomization_enabled=not play,
      external_control=external_control,
    )
  }
  cfg.observations = {
    "actor": ObservationGroupCfg(
      terms={"sensors": ObservationTermCfg(func=sensor_frame)},
      concatenate_terms=True,
      enable_corruption=False,
    ),
    "full_state": ObservationGroupCfg(
      terms={"state": ObservationTermCfg(func=full_state)},
      concatenate_terms=True,
      enable_corruption=False,
    ),
    "goal": ObservationGroupCfg(
      terms={"command": ObservationTermCfg(func=episode_goal)},
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }
  cfg.commands = {
    "motion": LytMotionCommandCfg(
      entity_name="robot",
      motion_file=motions,
      anchor_body_name="pelvis",
      body_names=TRACKED,
      pose_range={},
      velocity_range={},
      joint_position_range=(0.0, 0.0),
      resampling_time_range=(1e9, 1e9),
      debug_vis=False,
      sampling_mode="uniform" if tracking else "start",
      robot=robot_cfg,
      external_control=external_control,
      tracking=tracking,
      command_amp=command_amp,
    )
  }
  cfg.events = {
    "domain_randomization": EventTermCfg(func=reset_randomization, mode="reset")
  }
  if command_amp:
    cfg.scale_rewards_by_dt = False
    cfg.rewards = {"walking": RewardTermCfg(func=command_reward, weight=1.0)}
  else:
    cfg.rewards = (
      {
        "walking": RewardTermCfg(
          func=walking_reward, weight=robot_cfg.reward.max_reward
        )
      }
      if not external_control
      else {}
    )
  if external_control:
    cfg.observations.pop("goal")
    cfg.rewards = {}
  cfg.terminations = {
    "time_out": cfg.terminations["time_out"],
    "health": TerminationTermCfg(func=unhealthy),
    "forward_progress": TerminationTermCfg(func=forward_progress_failed),
  }
  if tracking and play and robot_cfg.terrain is None:
    cfg.terminations["motion_end"] = TerminationTermCfg(
      func=motion_finished, time_out=True
    )
  # mjlab attaches the robot to a parent scene with its own solver defaults.
  cfg.decimation = configure_physics(robot_cfg, model)
  options = cfg.sim.mujoco
  options.timestep = model.opt.timestep
  integrator = mujoco.mjtIntegrator(model.opt.integrator).name
  options.integrator = integrator.removeprefix("mjINT_").lower()
  options.iterations = model.opt.iterations
  options.ls_iterations = model.opt.ls_iterations
  options.ccd_iterations = model.opt.ccd_iterations
  options.gravity = tuple(model.opt.gravity)
  cfg.sim.nconmax, cfg.sim.njmax = 32, 128
  if robot_cfg.terrain is not None:
    cfg.terminations["route_complete"] = TerminationTermCfg(func=terrain_route_complete)
    cfg.terminations["terrain_boundary"] = TerminationTermCfg(func=terrain_outside)
    cfg.sim.nconmax, cfg.sim.njmax = 128, 512
  if not play and robot_cfg.randomization.enabled:
    cfg.sim.njmax += model.ntendon
  cfg.episode_length_s = robot_cfg.dt * robot_cfg.max_episode_steps
  cfg.viewer.entity_name, cfg.viewer.body_name = "robot", "pelvis"
  return cfg
