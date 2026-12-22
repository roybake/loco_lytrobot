import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
REFERENCE_DATA = ROOT / "robot/reference_data"
WALKING_CYCLE = REFERENCE_DATA / "prepared/walking_cycle.npz"
FAST_WALK_REFERENCE = REFERENCE_DATA / "prepared/walk_1p0_straight.npz"
STRAIGHT_WALK = "B3_walk"
STRAIGHT_WALKS = (STRAIGHT_WALK, FAST_WALK_REFERENCE.stem)
STRIDE_SPEEDS = tuple(round(0.6 + 0.1 * i, 1) for i in range(9))
STRIDE_DIRECTORY = REFERENCE_DATA / "stride_scaled"


def training_motion_paths(reference_path):
  path = ROOT / reference_path
  if not path.is_dir():
    return [path]
  paths = sorted(path.glob("*.npz"))
  if not paths:
    raise ValueError(f"No reference motions found in {path}")
  return paths


def recorded_walking_speed_range(reference_path):
  speeds = []
  for path in training_motion_paths(reference_path):
    if path.stem in STRAIGHT_WALKS:
      with np.load(path) as clip:
        xy = clip["qpos"][:, :2].astype(np.float64)
        duration = (len(xy) - 1) / float(clip["frequency"])
        speeds.append(float(np.linalg.norm(xy[-1] - xy[0])) / duration)
  if not speeds:
    raise ValueError(f"No straight walking clips in {reference_path}")
  return (0.6, max(speeds))


def stride_reference(speed):
  tenths = round(speed * 10)
  return STRIDE_DIRECTORY / f"walk_stride_{tenths // 10}p{tenths % 10}.npz"


def step_length(speed):
  """Preferred distance between successive footfalls (float or tensor)."""
  low, high = STRIDE_SPEEDS[0], STRIDE_SPEEDS[-1]
  speed = (
    speed.clamp(low, high) if hasattr(speed, "clamp") else min(max(speed, low), high)
  )
  return (
    (0.36 + 0.20 * (speed - low)).clip(max=0.52)
    if hasattr(speed, "clip")
    else min(0.36 + 0.20 * (speed - low), 0.52)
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
  sheath_mu_range: tuple = (0.05, 0.10)
  sheath_friction_limit_n: float = 10.0
  action_noise_std: float = 0.01
  action_delay_ms_range: tuple = (20, 150)
  push_force_range: tuple = (0, 30)
  push_interval_range: tuple = (25, 100)
  push_duration_range: tuple = (2, 8)

  def __post_init__(self):
    if self.start_steps < 0 or self.ramp_steps <= 0:
      raise ValueError("Randomization requires start_steps >= 0 and ramp_steps > 0")
    if not (0 <= self.sheath_friction_limit_n < math.inf):
      raise ValueError("sheath_friction_limit_n must be finite and nonnegative")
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
        name not in (
          "payload_mass_range", "action_delay_ms_range", "push_force_range", "sheath_mu_range"
        )
        and bounds[0] <= 0
      ):
        raise ValueError(f"{name} must be positive")
      if name.startswith("push_") or name == "action_delay_ms_range":
        if any(int(x) != x for x in bounds):
          raise ValueError(f"{name} requires integer bounds")

  def action_delay_ticks(self, timestep):
    return tuple(round(ms / (1000 * timestep)) for ms in self.action_delay_ms_range)

  def intensity(self, steps):
    return (
      min(1.0, max(0.0, (steps - self.start_steps) / self.ramp_steps))
      if self.enabled
      else 0.0
    )


@dataclass(frozen=True)
class RewardConfig:
  reference_joint_position_reward_coef: float = 3.0
  reference_joint_velocity_reward_coef: float = 1.0
  reference_distal_velocity_reward_coef: float = 0.45
  reference_root_velocity_reward_coef: float = 0.9
  reference_foot_position_reward_coef: float = 2.0
  foot_vel_reward_coef: float = 0.7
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
  swing_height_reward_coef: float = 1.0
  swing_height_sigma_m: float = 0.025
  step_length_reward_coef: float = 2.0
  step_length_sigma_m: float = 0.10
  min_landing_fraction: float = 0.7  # of step_length(commanded speed)
  # Legacy and unused; keeps older checkpoints loadable.
  min_landing_separation: float = 0.40
  gait_alignment_penalty_coef: float = 0.1
  foot_lateral_tracking_sigma: float = 0.04
  foot_heading_tracking_sigma: float = 0.15
  joint_acceleration_penalty_coef: float = 0.0
  joint_acceleration_scale: float = 100.0
  foot_impact_penalty_coef: float = 0.2
  torque_penalty_coef: float = 0.0004
  action_rate_penalty_coef: float = 0.02
  leg_action_rate_penalty_coef: float = 0.0
  fall_penalty: float = 10.0

  def __post_init__(self):
    if not all(
      math.isfinite(s) and s > 0
      for s in (self.swing_height_sigma_m, self.step_length_sigma_m)
    ):
      raise ValueError("Gait tracking scales must be finite and positive")
    if not all(
      math.isfinite(w) and w >= 0
      for w in (self.swing_height_reward_coef, self.step_length_reward_coef)
    ):
      raise ValueError("Gait tracking weights must be finite and nonnegative")

  @property
  def max_reward(self):
    return (
      0.05
      + 0.75
      + 0.9
      + 1.5
      + self.reference_joint_position_reward_coef
      + self.reference_joint_velocity_reward_coef
      + self.reference_distal_velocity_reward_coef
      + self.reference_root_velocity_reward_coef
      + self.swing_height_reward_coef
      + self.step_length_reward_coef
      + self.reference_foot_position_reward_coef
      + self.foot_vel_reward_coef
      + self.contact_reward_coef
      + self.forward_velocity_reward_coef
      + self.forward_progress_reward_coef
      + self.stance_foot_reward_coef
    )


@dataclass(frozen=True)
class CommandRewardConfig:
  forward_velocity_reward_coef: float = 2.0
  forward_velocity_tracking_sigma: float = 0.25
  standing_velocity_tracking_sigma: float = 0.15
  forward_progress_reward_coef: float = 1.0
  forward_velocity_deficit_penalty_coef: float = 1.0
  forward_velocity_excess_penalty_coef: float = 1.0
  forward_progress_termination_penalty: float = 2.0
  stance_foot_reward_coef: float = 1.0
  stance_foot_vel_sigma: float = 0.15
  step_length_reward_coef: float = 2.0
  step_length_sigma_m: float = 0.10
  torque_penalty_coef: float = 0.0004
  action_rate_penalty_coef: float = 0.02
  distal_action_rate_penalty_coef: float = 0.0
  foot_impact_penalty_coef: float = 0.005
  fall_penalty: float = 10.0
  min_landing_fraction: float = 0.7


@dataclass(frozen=True)
class TerrainConfig:
  scene_path: str = "robot/terrains/scene_terrain.xml"
  spawn_inset: float = 0.6
  goal_radius: float = 0.5
  route_seconds: float = 30.0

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
  walking_speed: tuple[float, float] | None = None
  yaw_rate: float = 0.6
  turn_angle_range: tuple = (-90.0, 90.0)
  acceleration: float = 0.2
  yaw_acceleration: float = 1.2
  command_hold_seconds: tuple = (4.0, 8.0)
  walk_transition_seconds: float = 0.5
  max_turn_speed: float | None = None
  min_forward_progress_speed: float = 0.15
  forward_progress_window_steps: int = 200
  history: int = 19
  normalized_noise_std: float = 0.02
  tendon_estimation_mae: float = 0.001
  control_smoothing: float = 0.5
  velocity_filter: float = 0.25
  length_rate: float = 1.0
  randomization: RandomizationConfig = field(default_factory=RandomizationConfig)
  reward: CommandRewardConfig | RewardConfig | None = None
  terrain: TerrainConfig | None = None

  def __post_init__(self):
    if isinstance(self.terrain, dict):
      object.__setattr__(self, "terrain", TerrainConfig(**self.terrain))
    if isinstance(self.randomization, dict):
      object.__setattr__(
        self, "randomization", RandomizationConfig(**self.randomization)
      )
    if self.reward is None or isinstance(self.reward, dict):
      object.__setattr__(self, "reward", CommandRewardConfig(**(self.reward or {})))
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
    speeds = self.walking_speed
    if speeds is None:
      speeds = recorded_walking_speed_range(self.reference_path)
    low, high = speeds
    if not 0 < low <= high or not math.isfinite(high):
      raise ValueError(f"Invalid walking speed range: {speeds}")
    object.__setattr__(self, "walking_speed", (low, high))
    if self.max_turn_speed is None:
      object.__setattr__(self, "max_turn_speed", high)
    if self.yaw_rate <= 0:
      raise ValueError("Yaw rate must be positive")
    if not -90 <= self.turn_angle_range[0] < 0 < self.turn_angle_range[1] <= 90:
      raise ValueError("Turn angle bounds must straddle zero within [-90, 90] degrees")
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
    if self.terrain is not None:
      return math.ceil(self.terrain.route_seconds / self.dt)
    return self.episode_steps

  @classmethod
  def from_saved(cls, settings):
    reward = settings["reward"] | {
      "foot_impact_penalty_coef": CommandRewardConfig.foot_impact_penalty_coef
    }
    return cls(**(settings | {"reward": reward}))

  @classmethod
  def for_evaluation(cls, settings):
    # Inference uses no training reward; the gait audit only needs its short-step threshold.
    fraction = settings.get("reward", {}).get(
      "min_landing_fraction", RewardConfig.min_landing_fraction
    )
    return cls(**(settings | {"reward": RewardConfig(min_landing_fraction=fraction)}))

  @property
  def dt(self):
    return self.timestep * self.substeps


@dataclass(frozen=True)
class TrainingConfig:
  seed: int = 1
  num_envs: int = 2048
  total_steps: int = 3_000_000_000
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


def load_config(path, *, terrain=False):
  with Path(path).open("rb") as stream:
    data = tomllib.load(stream)
  robot = RobotConfig(
    **data.get("robot", {}),
    randomization=RandomizationConfig(**data.get("randomization", {})),
    reward=data.get("reward", {}),
    terrain=TerrainConfig(**data.get("terrain", {}))
    if terrain or "terrain" in data
    else None,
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
