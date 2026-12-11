"""Speed and heading commands shared by AMP training and keyboard control."""
import jax
import mujoco
import numpy as np
from flax import struct

from loco_mujoco.core.observations import ObservationType
from loco_mujoco.core.reward import Reward
from .amp_equations import task_reward
from .components import LYTSensorHistory, LYTTerminal, SensorState, random_uniform, reference_at_phase
from .contacts import contact_geometry, foot_force_ratio, foot_impact_penalty, reference_ground_distances
from .motion import couple_reference_joints


SPEED_RANGE = (0.0, 1.4)
STANDING_TRANSITION_SPEED = 0.6


def walking_weight(speed, transition_speed, backend=np):
    return backend.clip(speed/transition_speed, 0.0, 1.0)


def walking_turn_rate(speed, turn, max_turn_speed, max_yaw_rate, backend=np):
    """Reduce the turn limit with speed and stop rotation at rest."""
    limit = max_yaw_rate*backend.clip(speed/max_turn_speed, 0.0, 1.0)
    return backend.clip(turn, -limit, limit)


def walking_gait_speed(speed, yaw_rate, turn_radius, backend=np):
    """Leg motion follows translation and the tangential speed of a turn."""
    return backend.sqrt(speed**2+(yaw_rate*turn_radius)**2)


def walking_phase_rate(speed, reference_speed, transition_speed, backend=np):
    # Below the transition speed, shorten strides at a fixed cadence. Scaling
    # both stride amplitude and cadence would undershoot the commanded speed.
    return backend.where(speed > 0, backend.clip(speed, transition_speed, None)/reference_speed, 0.0)


def walking_progress_active(speed, goal_speed, stand_remaining):
    """Measure progress while a walking command is active."""
    return ((stand_remaining <= 0) & (goal_speed > 0) & (speed > 0)
            & ((speed >= goal_speed) | (speed >= STANDING_TRANSITION_SPEED)))


def walking_reference_command(table, speed, phase, transition_speed, backend=np, blend=1.0):
    """Sample a reference derived from the same pose at every speed and phase.

    ``blend`` is the independent standing-to-gait transition used at startup.
    It is separate from the command speed so the command can jump to the
    minimum walking speed while the reference still eases out of standing.
    """
    table = backend.asarray(table)
    position = walking_weight(speed, transition_speed, backend)*blend*(table.shape[0]-1)
    lower = backend.astype(backend.floor(position), int)
    upper = backend.clip(lower+1, None, table.shape[0]-1)
    weight = position-lower
    return ((1-weight)*reference_at_phase(backend.take(table, lower, axis=0), phase, backend)
            +weight*reference_at_phase(backend.take(table, upper, axis=0), phase, backend))


def walking_reference_pose(qpos, standing, speed, transition_speed, backend=np, blend=1.0):
    """Reduce stride amplitude continuously to the model's double-support pose."""
    weight = walking_weight(speed, transition_speed, backend)*blend
    standing = backend.asarray(standing)
    orientation = rotate_quaternion(standing[3:7], yaw(qpos[3:7], backend), backend)
    orientation = backend.where(backend.dot(orientation, qpos[3:7]) < 0, -orientation, orientation)
    orientation = weight*qpos[3:7]+(1-weight)*orientation
    orientation /= backend.linalg.norm(orientation)
    return backend.concatenate((qpos[:2], weight*qpos[2:3]+(1-weight)*standing[2:3], orientation,
                                weight*qpos[7:]+(1-weight)*standing[7:]))


def walking_reference_height(env, speed, phase, backend=np, blend=1.0):
    height, velocity = walking_reference_command(
        env.walking_reference_heights, speed, phase, STANDING_TRANSITION_SPEED, backend, blend=blend)
    return height, velocity*walking_phase_rate(
        speed, env.reference_speed, STANDING_TRANSITION_SPEED, backend)*blend


def sample_walking_speed(carry, backend, speed_range):
    """Uniform walking speeds on an inclusive grid, with both bounds eligible."""
    key, subkey = jax.random.split(carry.key)
    # Equal-probability fractions include 0 and 1 without overweighting either.
    fraction = backend.asarray(jax.random.randint(subkey, (), 0, (1 << 24)+1), dtype=np.float32) / (1 << 24)
    low, high = speed_range
    speed = backend.clip(low+(high-low)*fraction, low, high)
    return speed, carry.replace(key=key)


def sample_walking_command_speed(env, carry, backend, standing_probability=0.2):
    speed, carry = sample_walking_speed(carry, backend, env.walking_commands["walking_speed_range"])
    choice, carry = random_uniform(carry, (), 0, 1, backend)
    if "turn_angle_range" in env.walking_commands:
        return backend.where(choice < standing_probability, 0.0, speed), carry
    minimum, maximum = env.walking_commands["walking_speed_range"]
    moving_choice = (choice-standing_probability)/(1-standing_probability)
    return backend.where(choice < standing_probability, 0.0,
                         backend.where(moving_choice < 0.125, minimum,
                                       backend.where(moving_choice < 0.25, maximum, speed))), carry


def sample_walking_turn(env, speed, carry, backend):
    maximum = env.walking_commands["max_yaw_rate"]
    turn, carry = random_uniform(carry, (), -maximum, maximum, backend)
    choice, carry = random_uniform(carry, (), 0, 1, backend)
    turn = backend.where(choice < 0.4, 0.0,
                         backend.where(choice < 0.5, -maximum, backend.where(choice < 0.6, maximum, turn)))
    turn = walking_turn_rate(speed, turn, env.walking_commands["max_turn_speed"], maximum, backend)
    return turn, carry


def yaw(quaternion, backend):
    w, x, y, z = quaternion
    return backend.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def wrap_angle(angle, backend):
    return backend.arctan2(backend.sin(angle), backend.cos(angle))


def walking_command_velocity(speed, heading, backend):
    return speed*backend.stack((backend.cos(heading), backend.sin(heading)))


def walking_policy_command(speed, yaw_rate, heading_error, backend=np):
    """Only measured heading and onboard commands enter the actor."""
    return backend.stack((speed/3, yaw_rate, backend.sin(heading_error), backend.cos(heading_error)))


def rotate_quaternion(quaternion, angle, backend):
    w, x, y, z = quaternion
    c, s = backend.cos(angle/2), backend.sin(angle/2)
    return backend.stack((c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w))


def slew_walking_command(speed, turn, goal_speed, goal_turn, max_turn_speed, max_yaw_rate,
                         speed_delta, turn_delta, backend=np, start_speed=0.0):
    goal_speed = backend.where(goal_turn != 0, backend.clip(goal_speed, 0.0, max_turn_speed), goal_speed)
    speed_target = backend.where(turn != 0, backend.clip(goal_speed, 0.0, max_turn_speed), goal_speed)
    next_speed = speed+backend.clip(speed_target-speed, -speed_delta, speed_delta)
    # Start walking at the lower bound immediately. Ramping through zero to
    # the lower bound would delay the first step and is not the keyboard
    # contract (release still decelerates through this range).
    if start_speed > 0:
        starting_walk = (speed < start_speed) & (goal_speed > 0)
        start_cap = backend.where(goal_speed < start_speed, goal_speed, start_speed)
        next_speed = backend.where(starting_walk, start_cap, next_speed)
    # Finish slowing down before turning; finish turning before accelerating.
    turn_target = backend.where(next_speed <= max_turn_speed, goal_turn, 0.0)
    next_turn = turn+backend.clip(turn_target-turn, -turn_delta, turn_delta)
    next_turn = walking_turn_rate(next_speed, next_turn, max_turn_speed, max_yaw_rate, backend)
    return next_speed, next_turn, goal_speed


def step_walking_targets(speed, turn, goal_speed, goal_turn, remaining, stand_remaining,
                         sampled_speed, sampled_turn, duration, settings, dt, backend):
    starting = stand_remaining > 1
    due = (remaining <= 0) & ~starting
    goal_speed = backend.where(due, sampled_speed, goal_speed)
    goal_turn = backend.where(due, sampled_turn, goal_turn)
    speed_delta, turn_delta = settings["acceleration"]*dt, settings["yaw_acceleration"]*dt
    next_speed, next_turn, goal_speed = slew_walking_command(
        speed, turn, goal_speed, goal_turn, settings["max_turn_speed"], settings["max_yaw_rate"],
        speed_delta, turn_delta, backend, start_speed=settings["walking_speed_range"][0])
    next_speed = backend.where(starting, 0.0, next_speed)
    next_turn = backend.where(starting, 0.0, next_turn)
    reached = (next_speed == goal_speed) & (next_turn == goal_turn)
    remaining = backend.where(due, duration, remaining)-backend.where(reached & ~starting, dt, 0.0)
    return next_speed, next_turn, goal_speed, goal_turn, remaining


@struct.dataclass
class WalkingSensorState(SensorState):
    phase: object
    heading: object
    yaw_rate: object
    goal_speed: object
    goal_yaw_rate: object
    goal_heading: object
    remaining: object
    reward_speed: object
    reward_heading: object
    reward_yaw_rate: object
    progress_position: object
    progress_distance: object
    progress_command_distance: object
    progress_steps: object
    progress_speed: object
    stalled: object
    standing_position: object
    stand_remaining: object  # Control ticks, avoiding floating-point countdown drift.
    walk_blend: object  # Standing-to-gait transition, independent of command speed.
    reward_walk_blend: object
    route: object = None


class LYTWalkingSensors(LYTSensorHistory):
    def _init_from_mj(self, env, model, data, current_obs_size):
        super()._init_from_mj(env, model, data, current_obs_size)
        self.command_dim = 6+model.nu if env.reference_control else 4
        self.frame_dim += self.command_dim-3
        self.dim = self.history_steps*self.frame_dim
        self.obs_ind = np.arange(current_obs_size, current_obs_size+self.dim)
        self.min, self.max = [-20.0]*self.dim, [20.0]*self.dim

    def init_state(self, env, key, model, data, backend):
        base = super().init_state(env, key, model, data, backend)
        zero = backend.asarray(0.0)
        heading = yaw(data.qpos[3:7], backend)
        return WalkingSensorState(
            **vars(base), phase=zero, heading=heading, yaw_rate=zero,
            goal_speed=base.target_speed, goal_yaw_rate=zero, goal_heading=heading, remaining=zero,
            reward_speed=base.target_speed, reward_heading=heading, reward_yaw_rate=zero,
            progress_position=backend.array(data.qpos[:2]), progress_distance=zero,
            progress_command_distance=zero, progress_steps=backend.asarray(0, dtype=int),
            progress_speed=zero, stalled=backend.asarray(False),
            standing_position=backend.array(data.qpos[:2]), stand_remaining=backend.asarray(0, dtype=int),
            walk_blend=zero, reward_walk_blend=zero)

    def reset_state(self, env, model, data, carry, backend):
        previous = carry.observation_states.sensors
        data, carry = super().reset_state(env, model, data, carry, backend)
        state = carry.observation_states.sensors
        stand_steps = int(np.ceil(env.walking_commands["initial_stand_time"]/env.dt))
        moving_start = env.reference_config.get("recorded_commands", False) & (previous.target_speed > 0)
        if previous.route is not None:
            wait = backend.where(moving_start, 0, stand_steps)
            route = previous.route
            route = route.replace(stop_at=backend.where(route.stop_at >= 0, route.stop_at + wait*env.dt, -1))
            goal, speed = route.target(data.qpos[:2], backend)
            state = state.replace(route=route, goal_heading=goal, goal_speed=speed,
                                  target_speed=previous.target_speed, reward_speed=previous.target_speed,
                                  stand_remaining=wait)
            return data, carry.replace(observation_states=carry.observation_states.replace(sensors=state))
        speed = backend.asarray(0.0) if stand_steps else previous.target_speed
        goal_speed = speed
        phase = backend.asarray(carry.traj_state.subtraj_step_no, dtype=float)
        walk_blend = backend.asarray(1.0)
        if stand_steps:
            goal_speed, carry = sample_walking_command_speed(env, carry, backend)
            if env.fixed_start:
                goal_speed = backend.asarray(env.target_speed)
            speed = backend.where(moving_start, previous.target_speed, speed)
            goal_speed = backend.where(moving_start, previous.target_speed, goal_speed)
            if getattr(env, "walk_transition_enabled", False):
                phase = backend.asarray(getattr(env, "walking_start_phase", 0), dtype=float)
                walk_blend = backend.asarray(0.0)
            elif not env.reference_config.get("recorded_commands", False):
                phase = backend.asarray(0.0)
        elif getattr(env, "walk_transition_enabled", False):
            walk_blend = backend.asarray(1.0)
        turn, carry = sample_walking_turn(env, goal_speed, carry, backend)
        goal_speed = backend.where(turn != 0, backend.minimum(goal_speed, env.walking_commands["max_turn_speed"]), goal_speed)
        duration, carry = random_uniform(carry, (), *env.walking_commands["resample_time"], backend)
        state = state.replace(phase=phase, target_speed=speed, goal_speed=goal_speed, reward_speed=speed,
                              goal_yaw_rate=turn, remaining=duration,
                              stand_remaining=backend.where(moving_start, 0, stand_steps),
                              walk_blend=walk_blend, reward_walk_blend=walk_blend)
        if "turn_angle_range" in env.walking_commands:
            angle, carry = random_uniform(carry, (), *env.walking_commands["turn_angle_range"], backend)
            angle = backend.where(moving_start | (goal_speed == 0), 0.0, angle)
            goal = wrap_angle(state.heading+angle*np.pi/180, backend)
            state = state.replace(goal_heading=goal, goal_yaw_rate=backend.asarray(0.0))
        return data, carry.replace(observation_states=carry.observation_states.replace(sensors=state))

    def command(self, env, data, carry, backend):
        state = carry.observation_states.sensors
        target = state.goal_heading if "turn_angle_range" in env.walking_commands else state.heading
        error = wrap_angle(target-yaw(data.qpos[3:7], backend), backend)
        return walking_policy_command(state.target_speed, state.yaw_rate, error, backend)


def advance_commands(env, data, carry, backend):
    """Advance after physics; retain the command that produced this transition."""
    state = carry.observation_states.sensors
    settings = env.walking_commands
    heading = wrap_angle(state.heading+state.yaw_rate*env.dt, backend)
    updated = state.replace(heading=heading, reward_speed=state.target_speed,
                            reward_heading=heading, reward_yaw_rate=state.yaw_rate,
                            reward_walk_blend=state.walk_blend,
                            stand_remaining=backend.maximum(state.stand_remaining-1, 0))
    # Accumulate displacement along the commanded route, including turns.
    # Sensor reset runs after the initial pose is installed, so the first
    # displacement starts at the actual episode spawn position.
    direction = state.heading+0.5*state.yaw_rate*env.dt
    direction = backend.stack((backend.cos(direction), backend.sin(direction)))
    active = walking_progress_active(state.target_speed, state.goal_speed, state.stand_remaining)
    if env.reference_control:
        active &= state.walk_blend >= 1.0
    distance = backend.where(active,
                             state.progress_distance+backend.dot(data.qpos[:2]-state.progress_position, direction), 0.0)
    commanded_distance = backend.where(active,
                                       state.progress_command_distance+state.target_speed*env.dt, 0.0)
    steps = backend.where(active, state.progress_steps+1, 0)
    terminal = env._terminal_state_handler
    complete = steps >= terminal.forward_progress_window_steps
    elapsed = backend.maximum(steps, 1)*env.dt
    window_speed = distance/elapsed
    minimum_speed = backend.minimum(terminal.min_forward_progress_speed, 0.5*commanded_distance/elapsed)
    updated = updated.replace(
        progress_position=backend.array(data.qpos[:2]),
        progress_distance=backend.where(complete, 0.0, distance),
        progress_command_distance=backend.where(complete, 0.0, commanded_distance),
        progress_steps=backend.where(complete, 0, steps),
        progress_speed=backend.where(active, backend.where(complete, window_speed, state.progress_speed), 0.0),
        stalled=state.stalled | (complete & (window_speed < minimum_speed)),
        standing_position=backend.where(state.target_speed > 0, data.qpos[:2], state.standing_position))
    if "turn_angle_range" in settings:
        goal_speed, goal_heading, remaining = state.goal_speed, state.goal_heading, state.remaining
        if state.route is not None and not env.manual_commands:
            route = state.route.advance(data.qpos[:2], env.course.radius, backend)
            goal_heading, goal_speed = route.target(data.qpos[:2], backend)
            # Allow enough time to brake from maximum speed and hold at zero.
            stop_duration = settings["walking_speed_range"][1] / settings["acceleration"] + settings["resample_time"][0]
            since_stop = data.time - route.stop_at
            stopping = (route.stop_at >= 0) & (since_stop >= 0) & (since_stop < stop_duration)
            goal_speed = backend.where(stopping, 0.0, goal_speed)
            updated = updated.replace(route=route)
        elif not env.manual_commands:
            speed, carry = sample_walking_command_speed(env, carry, backend)
            angle, carry = random_uniform(carry, (), *settings["turn_angle_range"], backend)
            duration, carry = random_uniform(carry, (), *settings["resample_time"], backend)
            due = (remaining <= 0) & (updated.stand_remaining <= 0)
            goal_speed = backend.where(due, speed, goal_speed)
            sampled_heading = backend.where(speed > 0, heading+angle*np.pi/180, heading)
            goal_heading = backend.where(due, wrap_angle(sampled_heading, backend), goal_heading)
            remaining = backend.where(due, duration, remaining)
        desired = backend.clip(2*wrap_angle(goal_heading-heading, backend),
                               -settings["max_yaw_rate"], settings["max_yaw_rate"])
        desired = backend.where(goal_speed > 0, desired, 0.0)
        speed, turn, goal_speed = slew_walking_command(
            state.target_speed, state.yaw_rate, goal_speed, desired,
            settings["max_turn_speed"], settings["max_yaw_rate"],
            settings["acceleration"]*env.dt, settings["yaw_acceleration"]*env.dt,
            backend, start_speed=settings["walking_speed_range"][0])
        waiting = updated.stand_remaining > 0
        reached = (backend.abs(speed-goal_speed) < 1e-5) & (
            (goal_speed <= 0) | (backend.abs(wrap_angle(goal_heading-heading, backend)) < np.deg2rad(3)))
        if state.route is None:
            remaining = remaining-backend.where(reached & ~waiting, env.dt, 0.0)
        updated = updated.replace(target_speed=backend.where(waiting, 0.0, speed),
                                  yaw_rate=backend.where(waiting, 0.0, turn),
                                  goal_speed=goal_speed, goal_heading=goal_heading,
                                  goal_yaw_rate=desired, remaining=remaining)
    elif not env.manual_commands:
        speed, carry = sample_walking_command_speed(env, carry, backend, standing_probability=0.0)
        speed = backend.where(state.goal_speed > 0, 0.0, speed)
        turn, carry = sample_walking_turn(env, speed, carry, backend)
        duration, carry = random_uniform(carry, (), *settings["resample_time"], backend)
        next_speed, next_turn, goal_speed, goal_turn, remaining = step_walking_targets(
            state.target_speed, state.yaw_rate, state.goal_speed, state.goal_yaw_rate,
            state.remaining, state.stand_remaining, speed, turn, duration, settings, env.dt, backend)
        updated = updated.replace(goal_speed=goal_speed, goal_yaw_rate=goal_turn,
                                  remaining=remaining, target_speed=next_speed, yaw_rate=next_turn)
    if env.reference_control:
        from .reference_walking import advance_reference_walking_phase
        updated = advance_reference_walking_phase(env, state, updated, backend)
        carry = carry.replace(traj_state=carry.traj_state.replace(subtraj_step_no=updated.phase.astype(int)))
    return carry.replace(observation_states=carry.observation_states.replace(sensors=updated))


@struct.dataclass
class WalkingRewardState:
    foot_world: object
    previous_action: object
    air_time: object
    landing_lead: object
    landing_age: object


def initialize_walking_experts(env):
    """Prepare standing and speed transforms for AMP samples and episode resets."""
    env.standing_qpos = env.model.qpos0.copy().astype(np.float32)
    couple_reference_joints(env.model, env.standing_qpos)
    data = mujoco.MjData(env.model)
    data.qpos[:] = env.standing_qpos
    mujoco.mj_forward(env.model, data)
    pelvis = env.model.body("pelvis").id
    bodies = [env.model.body(f"{part}_{side}").id for side in ("r", "l") for part in ("foot", "toe")]
    feet = (data.geom_xpos[env.model.body_geomadr[bodies]]-data.xpos[pelvis]) @ data.xmat[pelvis].reshape((3, 3))
    env.turn_radius = float(np.max(np.linalg.norm(feet[:, :2], axis=1)))
    env.reference_audit["clips"][0]["standing_qpos"] = env.standing_qpos.tolist()
    if env.reference_config.get("recorded_commands", False):
        from .command_reference import prepare_command_reference
        env.standing_qpos[2] -= reference_ground_distances(env, data).min()
        env.reference_audit["clips"][0]["standing_qpos"] = env.standing_qpos.tolist()
        prepare_command_reference(env)
        return
    env.walking_reference_heights = walking_reference_height_table(env, np.asarray(env.th.traj.data.qpos))


def walking_reference_height_table(env, poses):
    data = mujoco.MjData(env.model)
    heights = []
    blend_steps = int(np.ceil(STANDING_TRANSITION_SPEED/0.01))
    for speed in np.linspace(0.0, STANDING_TRANSITION_SPEED, blend_steps+1):
        speed_heights = []
        for pose in poses:
            data.qpos[:] = walking_reference_pose(pose, env.standing_qpos, speed, STANDING_TRANSITION_SPEED)
            mujoco.mj_kinematics(env.model, data)
            speed_heights.append(data.qpos[2]-reference_ground_distances(env, data).min())
        heights.append(speed_heights)
    heights = np.asarray(heights, dtype=np.float32)
    velocity = (np.roll(heights, -1, axis=1)-np.roll(heights, 1, axis=1))/(2*env.dt)
    return np.stack((heights, velocity), axis=-1)


class LYTWalkingReward(Reward):
    def __init__(self, env, forward_velocity_reward_coef=2.0, forward_velocity_tracking_sigma=0.25,
                 standing_velocity_tracking_sigma=0.15, forward_progress_reward_coef=1.0,
                 forward_velocity_deficit_penalty_coef=1.0, forward_velocity_excess_penalty_coef=1.0,
                 forward_progress_termination_penalty=2.0, stance_foot_reward_coef=1.0,
                 stance_foot_vel_sigma=0.15, foot_impact_penalty_coef=0.5, torque_penalty_coef=0.0004,
                 action_rate_penalty_coef=0.1, distal_action_rate_penalty_coef=0.12, fall_penalty=10.0,
                 step_length_reward_coef=0.0, step_length_sigma_m=0.10):
        super().__init__(env)
        if (not np.isfinite([standing_velocity_tracking_sigma, forward_velocity_tracking_sigma]).all()
                or not 0 < standing_velocity_tracking_sigma <= forward_velocity_tracking_sigma):
            raise ValueError("Require 0 < standing_velocity_tracking_sigma <= forward_velocity_tracking_sigma")
        if not np.isfinite(stance_foot_vel_sigma) or stance_foot_vel_sigma <= 0:
            raise ValueError("stance_foot_vel_sigma must be finite and positive")
        for name, value in (("foot_impact_penalty_coef", foot_impact_penalty_coef),
                            ("forward_progress_termination_penalty", forward_progress_termination_penalty),
                            ("step_length_reward_coef", step_length_reward_coef)):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not np.isfinite(step_length_sigma_m) or step_length_sigma_m <= 0:
            raise ValueError("step_length_sigma_m must be finite and positive")
        self.forward_velocity_reward_coef = forward_velocity_reward_coef
        self.forward_velocity_tracking_sigma = forward_velocity_tracking_sigma
        self.standing_velocity_tracking_sigma = standing_velocity_tracking_sigma
        self.forward_progress_reward_coef = forward_progress_reward_coef
        self.forward_velocity_deficit_penalty_coef = forward_velocity_deficit_penalty_coef
        self.forward_velocity_excess_penalty_coef = forward_velocity_excess_penalty_coef
        self.forward_progress_termination_penalty = forward_progress_termination_penalty
        self.stance_foot_reward_coef, self.stance_foot_vel_sigma = stance_foot_reward_coef, stance_foot_vel_sigma
        self.foot_impact_penalty_coef, self.torque_penalty_coef = foot_impact_penalty_coef, torque_penalty_coef
        self.action_rate_penalty_coef = action_rate_penalty_coef
        self.distal_action_rate_penalty_coef = distal_action_rate_penalty_coef
        self.fall_penalty = fall_penalty
        self.step_length_reward_coef = step_length_reward_coef
        self.step_length_sigma_m = step_length_sigma_m
        self.pelvis_id = env.model.body("pelvis").id
        self.foot_body_ids = np.asarray([env.model.body(f"{part}_{side}").id
                                         for side in ("r", "l") for part in ("foot", "toe")])
        self.foot_geom_ids = env.model.body_geomadr[self.foot_body_ids].copy()
        if env.terrain_types == ["complex"]:
            # Select the lowest sole vertex in each foot/toe body's axes;
            # keep its geom-local coordinates for the live world transform.
            sole_points = []
            for geom in self.foot_geom_ids:
                mesh = env.model.geom_dataid[geom]
                start, count = env.model.mesh_vertadr[mesh], env.model.mesh_vertnum[mesh]
                vertices = env.model.mesh_vert[start:start+count]
                rotation = np.empty(9)
                mujoco.mju_quat2Mat(rotation, env.model.geom_quat[geom])
                sole_points.append(vertices[np.argmin(vertices @ rotation.reshape(3, 3)[2])])
            self.sole_points = np.asarray(sole_points)
        self.distal_actions = np.asarray([i for i in range(env.model.nu) if "ankle" in env.model.actuator(i).name])
        # Sum the magnitudes before opposing actuator torques can cancel.
        self.force_limits = np.maximum(np.abs(env.model.actuator_forcerange).max(axis=1), 1.0)

    def init_state(self, env, key, model, data, backend):
        return WalkingRewardState(backend.array(data.geom_xpos[self.foot_geom_ids]),
                                  backend.zeros(model.nu), backend.zeros(2),
                                  backend.zeros(2), backend.full(2, 100.0))

    def reset(self, env, model, data, carry, backend):
        return data, carry.replace(reward_state=self.init_state(env, carry.key, model, data, backend))

    def uphill_heel_cost(self, course, data, speed, contact, force_ratio, backend):
        rotations = data.geom_xmat[self.foot_geom_ids].reshape(-1, 3, 3)
        sole = data.geom_xpos[self.foot_geom_ids] + (rotations @ self.sole_points[..., None])[..., 0]
        height, face = course.surface(sole[:, :2], backend)
        # Per foot: rear sole and toe must lie on the same exposed uphill face.
        uphill = (face[::2] >= 0) & (face[::2] == face[1::2]) & (height[1::2] - height[::2] > 0.002)
        heel_gap = backend.maximum((sole[::2, 2] - height[::2] - 0.01) / 0.01, 0.0)
        foot_offset = data.xpos[self.foot_body_ids[::2]] - data.xpos[self.pelvis_id]
        foot_x = foot_offset @ data.xmat[self.pelvis_id].reshape(3, 3)[:, 0]
        load = backend.clip(force_ratio * backend.maximum(contact[::2], contact[1::2]), 0, 1)
        midstance = backend.maximum(1 - (foot_x / 0.05)**2, 0.0)
        return backend.sum(backend.where((speed > 0) & uphill, load * midstance * heel_gap, 0.0))

    def __call__(self, state, action, next_state, absorbing, info, env, model, data, carry, backend):
        command = carry.observation_states.sensors
        previous = carry.reward_state
        rotation = data.xmat[self.pelvis_id].reshape((3, 3))
        world = data.geom_xpos[self.foot_geom_ids]
        pairs, distances, _ = contact_geometry(env, data, backend)
        bodies = backend.asarray(model.geom_bodyid)[backend.maximum(pairs, 0)]
        feet = backend.any(bodies[:, :, None] == backend.asarray(self.foot_body_ids), axis=1)
        terrain = backend.any(pairs[:, :, None] == backend.asarray(env.ground_geom_ids), axis=(1, 2))
        active = terrain & backend.all(pairs >= 0, axis=1) & (distances <= 0)
        contact = backend.any(feet & active[:, None], axis=0).astype(float)
        preferred = (backend.interp(command.reward_speed, backend.asarray(env.step_target_speeds),
                                    backend.asarray(env.step_target_lengths))
                     if self.step_length_reward_coef > 0 else None)
        clipped_action = (carry.control_func_state.applied
                          if env.reference_config.get("recorded_commands", False)
                          else backend.clip(action, -1, 1))
        effort = backend.mean(data.qfrc_actuator[6:]**2)
        if env.reference_config.get("recorded_commands", False):
            # Express tendon force as a normalized effort in the existing torque scale.
            effort = 10000*backend.mean((data.actuator_force/backend.asarray(self.force_limits))**2)
        valid = (backend.all(backend.isfinite(data.qpos)) & backend.all(backend.isfinite(data.qvel))
                 & backend.all(backend.isfinite(data.ctrl)))
        force_ratio = foot_force_ratio(env, data, carry, backend)
        heel_cost = (self.uphill_heel_cost(env.course, data, command.reward_speed, contact, force_ratio, backend)
                     if env.course is not None else 0.0)
        reward, state = task_reward(
            self, backend, dt=env.dt, target=command.reward_speed, heading=command.reward_heading,
            yaw_rate=command.reward_yaw_rate, max_turn_speed=env.walking_commands["max_turn_speed"],
            max_yaw_rate=env.walking_commands["max_yaw_rate"], pelvis_yaw=yaw(data.qpos[3:7], backend),
            upright=rotation[2, 2], velocity_xy=data.qvel[:2], angular_z=(rotation @ data.qvel[3:6])[2],
            world=world, contact=contact, applied=clipped_action, effort=effort,
            impact=foot_impact_penalty(force_ratio, backend), uphill_heel_cost=heel_cost,
            stalled=command.stalled, fallen=env._terminal_state_handler.health_failed(env, data, backend, carry),
            valid=valid, preferred=preferred, distal=self.distal_actions,
            previous=(previous.foot_world, previous.previous_action, previous.air_time,
                      previous.landing_lead, previous.landing_age))
        return reward, carry.replace(reward_state=WalkingRewardState(*state))


class LYTWalkingTerminal(LYTTerminal):
    def __init__(self, env, min_forward_progress_speed=0.15, forward_progress_window_steps=50, **kwargs):
        super().__init__(env, **kwargs)
        if not np.isfinite(min_forward_progress_speed) or min_forward_progress_speed <= 0:
            raise ValueError("min_forward_progress_speed must be finite and positive")
        if (not isinstance(forward_progress_window_steps, (int, np.integer))
                or forward_progress_window_steps < 1):
            raise ValueError("forward_progress_window_steps must be a positive integer")
        self.min_forward_progress_speed = min_forward_progress_speed
        self.forward_progress_window_steps = forward_progress_window_steps

    def check(self, env, data, carry, backend):
        state = carry.observation_states.sensors
        done = super().check(env, data, carry, backend) | state.stalled
        if env.course is not None:
            done |= env.course.outside(data.qpos[:2], backend) | state.route.complete
        return done


LYTWalkingSensors.register()
ObservationType.register(LYTWalkingSensors)
LYTWalkingReward.register()
LYTWalkingTerminal.register()
