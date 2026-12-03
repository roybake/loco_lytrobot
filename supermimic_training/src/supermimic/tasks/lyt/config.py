import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
REFERENCE_DATA = ROOT / "robot/reference_data"
WALKING_CYCLE = REFERENCE_DATA / "prepared/walking_cycle.npz"
FAST_WALK_REFERENCE = REFERENCE_DATA / "prepared/walk_1p0_straight.npz"
STRIDE_SPEEDS = tuple(round(0.6 + 0.1 * i, 1) for i in range(9))
STRIDE_DIRECTORY = REFERENCE_DATA / "stride_scaled"


def stride_reference(speed):
  tenths = round(speed * 10)
  return STRIDE_DIRECTORY / f"walk_stride_{tenths // 10}p{tenths % 10}.npz"


def step_length(speed):
  """Preferred distance between successive footfalls at a walking speed (float or tensor).

  Capped at 0.67 m: longer steps need the pelvis lowered far enough that the stance
  knee stays visibly bent."""
  low, high = STRIDE_SPEEDS[0], STRIDE_SPEEDS[-1]
  speed = (
    speed.clamp(low, high) if hasattr(speed, "clamp") else min(max(speed, low), high)
  )
  return (
    (0.45 + 0.29 * (speed - low)).clip(max=0.67)
    if hasattr(speed, "clip")
    else min(0.45 + 0.29 * (speed - low), 0.67)
  )


UPSTREAM_COMMIT = "5fb92297ab4fe3d86629d9f0c635334791bb0d5f"
TASK_ID = "SuperMimic-LYT"


@dataclass(frozen=True)
class RandomizationConfig:
  enabled: bool = True
  start_steps: int = 100_000_000
  ramp_steps: int = 120_000_000
  mass_range: tuple = (0.85, 1.15)
  friction_range: tuple = (1.0, 1.0)
  damping_range: tuple = (0.9, 1.1)
  strength_range: tuple = (1.0, 1.0)
  payload_mass_range: tuple = (0.0, 3.0)
  ground_friction_range: tuple = (0.55, 1.40)
  gravity_range: tuple = (9.75, 9.85)
  tendon_length_scale_range: tuple = (0.95, 1.05)
  action_noise_std: float = 0.01
  action_delay_ms_range: tuple = (20, 150)
  push_force_range: tuple = (0, 30)
  push_interval_range: tuple = (25, 100)
  push_duration_range: tuple = (2, 8)

  def __post_init__(self):
    if self.start_steps < 0 or self.ramp_steps <= 0:
      raise ValueError("Randomization requires start_steps >= 0 and ramp_steps > 0")
    if not math.isfinite(self.action_noise_std) or self.action_noise_std < 0:
      raise ValueError("action_noise_std must be finite and nonnegative")
    for name, bounds in vars(self).items():
      if not name.endswith("_range"):
        continue
      if (
        len(bounds) != 2
        or not all(math.isfinite(x) for x in bounds)
        or not 0 <= bounds[0] <= bounds[1]
      ):
        raise ValueError(f"Invalid randomization range: {name}")
      if (
        name not in ("payload_mass_range", "action_delay_ms_range", "push_force_range")
        and bounds[0] <= 0
      ):
        raise ValueError(f"{name} must be positive")
      if name.startswith("push_") or name == "action_delay_ms_range":
        if any(int(x) != x for x in bounds):
          raise ValueError(f"{name} requires integer bounds")

  def intensity(self, steps):
    return (
      min(1.0, max(0.0, (steps - self.start_steps) / self.ramp_steps))
      if self.enabled
      else 0.0
    )


@dataclass(frozen=True)
class RewardConfig:
  reference_joint_position_reward_coef: float = 1.4
  reference_joint_velocity_reward_coef: float = 0.45
  reference_root_velocity_reward_coef: float = 0.9
  reference_foot_position_reward_coef: float = 1.25
  foot_vel_reward_coef: float = 0.35
  contact_reward_coef: float = 0.7
  missed_contact_penalty_coef: float = 0.8
  forward_velocity_reward_coef: float = 2.0
  forward_velocity_tracking_sigma: float = 0.25
  standing_velocity_tracking_sigma: float = 0.15
  forward_progress_reward_coef: float = 1.0
  forward_velocity_deficit_penalty_coef: float = 1.0
  forward_velocity_excess_penalty_coef: float = 1.0
  forward_progress_termination_penalty: float = 2.0
  stance_foot_reward_coef: float = 1.0
  stance_foot_vel_sigma: float = 0.15
  short_step_penalty_coef: float = 1.0
  min_landing_fraction: float = 0.7  # of step_length(commanded speed)
  # Legacy and unused; keeps older checkpoints loadable.
  min_landing_separation: float = 0.40
  gait_alignment_penalty_coef: float = 0.4
  foot_lateral_tracking_sigma: float = 0.04
  foot_heading_tracking_sigma: float = 0.15
  joint_acceleration_penalty_coef: float = 0.15
  joint_acceleration_scale: float = 100.0
  foot_impact_penalty_coef: float = 0.5
  torque_penalty_coef: float = 0.0004
  action_rate_penalty_coef: float = 2.0
  leg_action_rate_penalty_coef: float = 2.4
  fall_penalty: float = 10.0

  @property
  def max_reward(self):
    return (
      0.05
      + 0.75
      + 0.9
      + 0.45
      + 1.5
      + self.reference_joint_position_reward_coef
      + self.reference_joint_velocity_reward_coef
      + self.reference_root_velocity_reward_coef
      + self.reference_foot_position_reward_coef
      + self.foot_vel_reward_coef
      + self.contact_reward_coef
      + self.forward_velocity_reward_coef
      + self.forward_progress_reward_coef
      + self.stance_foot_reward_coef
    )


@dataclass(frozen=True)
class TerrainConfig:
  scene_path: str = "robot/terrains/scene_terrain.xml"
  spawn_inset: float = 0.6
  goal_radius: float = 0.5
  route_seconds: float = 240.0

  def __post_init__(self):
    if not all(
      math.isfinite(x) and x > 0
      for x in (self.spawn_inset, self.goal_radius, self.route_seconds)
    ):
      raise ValueError(
        "Terrain spawn inset, goal radius and route duration must be positive"
      )


@dataclass(frozen=True)
class RobotConfig:
  reference_path: str = "robot/reference_data/Bwalk"
  timestep: float = 0.002
  substeps: int = 5
  episode_steps: int = 3000
  stand_seconds: float = 1.0
  walking_speed: tuple = (0.6, 1.4)
  yaw_rate: float = 0.6
  acceleration: float = 0.2
  yaw_acceleration: float = 1.2
  command_hold_seconds: tuple = (4.0, 8.0)
  walk_transition_seconds: float = 0.5
  max_turn_speed: float = 0.8
  min_forward_progress_speed: float = 0.15
  forward_progress_window_steps: int = 200
  history: int = 19
  normalized_noise_std: float = 0.02
  tendon_estimation_mae: float = 0.001
  control_smoothing: float = 0.5
  velocity_filter: float = 0.25
  length_rate: float = 1.0
  randomization: RandomizationConfig = field(default_factory=RandomizationConfig)
  reward: RewardConfig = field(default_factory=RewardConfig)
  terrain: TerrainConfig | None = None

  def __post_init__(self):
    if isinstance(self.terrain, dict):
      object.__setattr__(self, "terrain", TerrainConfig(**self.terrain))
    if isinstance(self.randomization, dict):
      object.__setattr__(
        self, "randomization", RandomizationConfig(**self.randomization)
      )
    if isinstance(self.reward, dict):
      object.__setattr__(self, "reward", RewardConfig(**self.reward))
    if (
      min(
        self.timestep, self.substeps, self.episode_steps, self.history, self.length_rate
      )
      <= 0
    ):
      raise ValueError("Simulation, history and controller sizes must be positive")
    if not 0 < self.control_smoothing <= 1 or not 0 < self.velocity_filter <= 1:
      raise ValueError("Filter coefficients must be in (0, 1]")
    if not math.isfinite(self.tendon_estimation_mae) or self.tendon_estimation_mae < 0:
      raise ValueError("Tendon estimation MAE must be finite and nonnegative")
    if tuple(self.walking_speed) != type(self).walking_speed:
      raise ValueError("Walking speeds must span [0.6, 1.4] m/s")
    if self.yaw_rate <= 0:
      raise ValueError("Yaw rate must be positive")
    if (
      not 0 < self.command_hold_seconds[0] <= self.command_hold_seconds[1]
      or min(
        self.acceleration,
        self.yaw_acceleration,
        self.walk_transition_seconds,
        self.max_turn_speed,
        self.min_forward_progress_speed,
        self.forward_progress_window_steps,
      )
      <= 0
    ):
      raise ValueError(
        "Command timing, acceleration and progress limits must be positive"
      )

  @property
  def max_episode_steps(self):
    return (
      math.ceil(self.terrain.route_seconds / self.dt)
      if self.terrain
      else self.episode_steps
    )

  @classmethod
  def from_saved(cls, settings):
    return cls(**(settings | {"walking_speed": cls.walking_speed}))

  @property
  def dt(self):
    return self.timestep * self.substeps


@dataclass(frozen=True)
class TrainingConfig:
  seed: int = 1
  num_envs: int = 2048
  total_steps: int = 1_000_000_000
  model_layers: tuple = (2048, 2048, 2048)
  actor_layers: tuple = (2048, 1024, 512, 256)
  critic_layers: tuple = (256, 128)
  model_batch_size: int = 2048
  model_batches: int = 10
  wm_horizon_seconds: float = 0.14
  policy_horizon_seconds: float = 0.64
  policy_batch_size: int = 1024
  replay_steps: int = 1000
  replay_ratio: float = 16.0
  lr: float = 2e-4
  log_interval: int = 100
  checkpoint_interval: int = 4000
  wandb_project: str = "lytrobot"


def load_config(path):
  with Path(path).open("rb") as stream:
    data = tomllib.load(stream)
  robot = RobotConfig(
    **data.get("robot", {}),
    randomization=RandomizationConfig(**data.get("randomization", {})),
    reward=RewardConfig(**data.get("reward", {})),
    terrain=TerrainConfig(**data["terrain"]) if "terrain" in data else None,
  )
  training = TrainingConfig(**data.get("training", {}))
  if training.num_envs < 1:
    raise ValueError("Environment count must be positive")
  return robot, training


def runner_config(robot, training):
  from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
  from supermimic.learners.wm_learner import WorldModelLearnerCfg
  from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg

  return SuperMimicRunnerCfg(
    representation="lyt",
    actor_obs="proprio",
    history_length=robot.history,
    dynamics_hidden_dims=tuple(training.model_layers),
    actor_hidden_dims=tuple(training.actor_layers),
    critic_hidden_dims=tuple(training.critic_layers),
    max_iterations=math.ceil(training.total_steps / training.num_envs),
    buffer_size=training.replay_steps,
    replay_ratio=training.replay_ratio,
    latent_bc_weight=0.0,
    sampling_mode="uniform",
    slot_mix={},
    log_interval=training.log_interval,
    save_interval=training.checkpoint_interval,
    wandb_project=training.wandb_project,
    wm=WorldModelLearnerCfg(
      lr=training.lr,
      batch_size=training.model_batch_size,
      num_batches=training.model_batches,
      horizon=round(training.wm_horizon_seconds / robot.dt) + 1,
    ),
    policy=ActorCriticPolicyLearnerCfg(
      lr=training.lr,
      batch_size=training.policy_batch_size,
      horizon=round(training.policy_horizon_seconds / robot.dt),
      gamma=0.99 ** (robot.dt / 0.02),
      lam=0.95 ** (robot.dt / 0.02),
    ),
  )
