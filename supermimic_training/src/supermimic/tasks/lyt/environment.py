from dataclasses import dataclass, field, replace
from functools import partial
from math import gcd

import torch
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
from supermimic.tasks.lyt.motion_sequence import MotionSequence
from supermimic.tasks.lyt.policy import heading as pelvis_heading
from supermimic.tasks.lyt.randomization import LytRandomization, reset_randomization
from supermimic.tasks.lyt.rewards import WalkingReward, walking_reward
from supermimic.tasks.lyt.robot import TRACKED, TendonSensors, build_model, robot_spec


def standing_pose(cfg):
  model = build_model(cfg)
  return model, standing_configuration(model)


@dataclass(kw_only=True)
class TendonActionCfg(TendonLengthActionCfg):
  robot: RobotConfig = field(default_factory=RobotConfig)
  randomization_enabled: bool = True
  external_control: bool = False

  def build(self, env):
    return TendonAction(self, env)


class TendonAction(TendonLengthAction):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    model = build_model(cfg.robot)
    self.io = TendonSensors(model, cfg.robot).to(env.device)
    # Scene sensor addresses include the entity prefix; actuator/tendon order
    # stays in the XML's 14-channel order.
    addresses = []
    for body in (
      "root",
      "femur_r",
      "tibia_r",
      "foot_r",
      "femur_l",
      "tibia_l",
      "foot_l",
    ):
      for kind in ("acc", "gyro"):
        sensor = env.sim.mj_model.sensor(f"robot/{body}{kind}")
        addresses.extend(range(int(sensor.adr[0]), int(sensor.adr[0] + sensor.dim[0])))
    self.io.imu.copy_(torch.tensor(addresses, device=env.device))
    self.global_tendons = self._entity.indexing.tendon_ids[self.target_ids]
    self._scale = torch.ones_like(self.io.half_range)
    self._offset = torch.zeros_like(self.io.mid)
    self.applied = torch.zeros_like(self._raw_actions)
    self.frame = torch.zeros((env.num_envs, self.io.frame_dim), device=env.device)
    self.sensor_reset = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    self.sensor_tick = torch.full(
      (env.num_envs,), -1, device=env.device, dtype=torch.long
    )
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
    randomization.push()

  def apply_actions(self):
    controls = self._processed_actions
    if not self.cfg.external_control:
      controls = self.randomization.delayed(controls)
    self._entity.set_tendon_len_target(controls, tendon_ids=self.target_ids)

  def seed(self, env_ids):
    lengths = self._env.sim.data.ten_length[:, self.global_tendons]
    initial = self.io.normalize_lengths(lengths).clamp(-1, 1)
    self.applied[env_ids] = initial[env_ids]
    self._processed_actions[env_ids] = self.io.lengths(initial[env_ids])
    self.randomization.seed(env_ids, self._processed_actions)
    self._entity.set_tendon_len_target(
      self._processed_actions, tendon_ids=self.target_ids
    )
    self.sensor_reset[env_ids] = True
    self.sensor_tick[env_ids] = -1


def sensor_frame(env):
  action = env.action_manager.get_term("tendons")
  io = action.io
  imu = env.sim.data.sensordata[:, io.imu] / io.imu_scale
  lengths = io.normalize_lengths(env.sim.data.ten_length[:, action.global_tendons])
  measurement = torch.cat((imu, lengths), -1)
  frame = io.frame(measurement, action.applied, action.frame, action.sensor_reset)
  changed = action.sensor_tick != env.common_step_counter
  action.frame = torch.where(changed[:, None], frame, action.frame)
  action.sensor_tick.fill_(env.common_step_counter)
  action.sensor_reset.zero_()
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
  sequence: bool = False

  def build(self, env):
    return LytMotionCommand(self, env)


class LytMotionCommand(MotionCommand):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    episode = MotionEpisode if cfg.tracking else WalkingEpisode
    if cfg.sequence:
      episode = MotionSequence
    if cfg.robot.terrain is not None:
      from supermimic.tasks.lyt.terrain_episode import TerrainEpisode

      episode = TerrainEpisode
    self.flat_commands = cfg.sequence and cfg.robot.terrain is None
    if self.flat_commands:
      episode = FlatCommandEpisode
    self.episode = episode(cfg.robot, self.motion)
    self.reward = (
      CommandReward(cfg.robot, env, self.motion)
      if self.flat_commands
      else WalkingReward(
        cfg.robot,
        env,
        self.motion.fk.joint_names,
        tracking=cfg.tracking,
        terrain=self.episode.terrain if cfg.robot.terrain is not None else None,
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
    if self.flat_commands:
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

  def _resample_command(self, env_ids):
    if self.cfg.tracking:
      self.state[env_ids] = self.episode.sample(
        len(env_ids),
        clip=self.cfg.motion_clip,
        walk_speed=None if self.walk_speeds is None else self.walk_speeds[env_ids],
        random_start=self.cfg.sampling_mode == "uniform",
      )
    else:
      self.state[env_ids] = self.episode.sample(len(env_ids))
    self._refresh_reference()
    pos = self.body_pos_w[env_ids, 0]
    quat = self.body_quat_w[env_ids, 0]
    lin = self.body_lin_vel_w[env_ids, 0]
    ang = self.body_ang_vel_w[env_ids, 0]
    joints, velocities = self.joint_pos[env_ids], self.joint_vel[env_ids]
    if self.cfg.sequence:
      # Exactly the model standing pose and zero velocity used by CommandSimulation.
      launch = (
        self.episode.frames(self.state[env_ids])
        == self.episode.starts[self.episode.start_clip]
      )[:, None]
      default = self.robot.data.default_root_state[env_ids]
      if self.cfg.robot.terrain is not None:
        xy = pos[:, :2] - self._env.scene.env_origins[env_ids, :2]
        target, _ = self.episode.route(self.state[env_ids])
        default = self.episode.terrain.spawn_pose(default[:, :7], xy, target)
      pos = torch.where(
        launch, default[:, :3] + self._env.scene.env_origins[env_ids], pos
      )
      quat = torch.where(launch, default[:, 3:7], quat)
      lin, ang = torch.where(launch, 0.0, lin), torch.where(launch, 0.0, ang)
      joints = torch.where(launch, self.robot.data.default_joint_pos[env_ids], joints)
      velocities = torch.where(launch, 0.0, velocities)
    self._write_reference_state_to_sim(env_ids, pos, quat, lin, ang, joints, velocities)

  def _update_command(self, env_ids=None):
    ids = (
      torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
    )
    advance = self.episode.age(self.state[ids]) < self._env.episode_length_buf[ids]
    self.state[ids] = torch.where(
      advance[:, None], self.episode.advance(self.state[ids]), self.state[ids]
    )
    if self.cfg.robot.terrain is not None:
      data = self.robot.data
      aux = torch.cat(
        (data.root_link_pos_w - self._env.scene.env_origins, data.root_link_quat_w), -1
      )
      self.state[ids] = torch.where(
        advance[:, None],
        self.episode.synchronize(self.state[ids], aux[ids]),
        self.state[ids],
      )
    if not self.cfg.external_control and not self.flat_commands:
      self._refresh_reference()
      self.update_relative_body_poses()

  def compute(self, dt, env_ids=None):
    if self.cfg.external_control or self.flat_commands:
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
    if not self.cfg.external_control and not self.flat_commands:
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
    if motion.cfg.robot.terrain is not None:
      xy = env.scene["robot"].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
      goals = motion.episode.goals_reached(motion.state, xy)
      valid = ~(
        self._term_dones["health"]
        | self._term_dones["terrain_boundary"]
        | self._term_dones["forward_progress"]
      )
      # Only valid arrivals on the terminal step count toward route success.
      goals = torch.where(valid, goals, motion.state[:, motion.episode.target_index])
      env.extras["policy_metrics"] = {
        "routes": dones.sum(),
        "all_goals": (dones & (goals == motion.episode.terrain.goal_count)).sum(),
        "goals_reached": torch.where(dones, goals, 0).sum(),
      }
    else:
      # Collect terminal-state statistics before automatic episode resets.
      if motion.flat_commands:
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
      velocity = env.sim.data.qvel[:, :2]
      forward = (velocity * direction).sum(-1)
      env.extras["policy_metrics"] = {
        "completed": dones.sum(),
        "survived": (
          self._term_dones["time_out"]
          & ~self._term_dones["health"]
          & ~self._term_dones["forward_progress"]
        ).sum(),
        "speed_error": torch.where(active, (forward - speed).abs(), 0.0).sum(),
        "speed_samples": active.sum(),
      }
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

  def step(self, action):
    motion = self.command_manager.get_term("motion")
    if motion.cfg.tracking and not motion.flat_commands:
      motion.previous_contact = (
        motion.reward.geom_contacts(self).reshape(-1, 2, 2).amax(-1)
      )
    if not motion.cfg.external_control:
      return super().step(action)

    self.extras["log"] = {}
    self.action_manager.process_action(action)
    # Playback has no actuator delay: the tendon targets stay fixed throughout
    # the control interval, so write them once before the physics substeps.
    self.action_manager.apply_action()
    self.scene.write_data_to_sim()
    for _ in range(self.cfg.decimation):
      self.sim.step()
    self.scene.update(dt=self.step_dt)
    self._sim_step_counter += self.cfg.decimation
    self.episode_length_buf += 1
    self.common_step_counter += 1

    self.reset_buf = self.termination_manager.compute()
    self.reset_terminated = self.termination_manager.terminated
    self.reset_time_outs = self.termination_manager.time_outs
    self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
    reset_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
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
    self.sim.forward()
    motion = self.command_manager.get_term("motion")
    motion.reward.reset(self, env_ids)
    self.action_manager.get_term("tendons").seed(env_ids)
    self.scene.write_data_to_sim(env_ids=env_ids)
    self.sim.forward()


def solver_options(robot_cfg, options):
  # Resolve integer-millisecond control delays without rounding to control steps.
  physics_dt = gcd(round(robot_cfg.timestep * 1_000_000), 1000) / 1_000_000
  options.timestep = physics_dt
  options.integrator = "implicitfast"
  options.iterations = 100
  options.ls_iterations = 50
  return round(robot_cfg.dt / physics_dt)


def configure_physics(robot_cfg, model):
  options = gencoord_env_cfg(play=True).sim.mujoco
  substeps = solver_options(robot_cfg, options)
  options.apply(model)
  return substeps


def environment_config(
  robot_cfg, motions, play=False, tracking=False, external_control=False
):
  if not (tracking and not play and robot_cfg.terrain is None) and isinstance(
    robot_cfg.reward, CommandRewardConfig
  ):
    robot_cfg = replace(robot_cfg, reward=RewardConfig())
  model, pose = standing_pose(robot_cfg)
  tendon_names = [model.tendon(int(t)).name for t in model.actuator_trnid[:, 0]]
  cfg = gencoord_env_cfg(play=play)
  cfg.scene.terrain = None
  cfg.scene.sensors = ()
  cfg.scene.entities = {
    "robot": EntityCfg(
      spec_fn=(
        robot_spec
        if robot_cfg.terrain is None
        else partial(robot_spec, terrain=robot_cfg.terrain)
      ),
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
        joint_pos={
          model.joint(i).name: float(pose[model.jnt_qposadr[i]])
          for i in range(1, model.njnt)
        },
      ),
    )
  }
  cfg.actions = {
    "tendons": TendonActionCfg(
      entity_name="robot",
      actuator_names=tendon_names,
      preserve_order=True,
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
      sequence=tracking and not play,
    )
  }
  cfg.events = {
    "domain_randomization": EventTermCfg(func=reset_randomization, mode="reset")
  }
  if tracking and not play and robot_cfg.terrain is None:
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
  cfg.decimation = solver_options(robot_cfg, cfg.sim.mujoco)
  cfg.sim.nconmax, cfg.sim.njmax = 32, 128
  if robot_cfg.terrain is not None:
    cfg.terminations["route_complete"] = TerminationTermCfg(func=terrain_route_complete)
    cfg.terminations["terrain_boundary"] = TerminationTermCfg(func=terrain_outside)
    cfg.sim.nconmax, cfg.sim.njmax = 128, 512
  cfg.episode_length_s = robot_cfg.dt * robot_cfg.max_episode_steps
  cfg.viewer.entity_name, cfg.viewer.body_name = "robot", "pelvis"
  return cfg
