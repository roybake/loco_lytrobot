"""Speed and heading commands shared by AMP training and keyboard control."""
import jax
import mujoco
import numpy as np
from flax import struct

from loco_mujoco.core.observations import ObservationType
from loco_mujoco.core.reward import Reward
from .amp_equations import task_reward
from .components import LYTSensorHistory, LYTTerminal, SensorState, random_uniform, reference_at_phase
from .contacts import (FOOT_GEOM_NAMES, contact_geometry, foot_force_ratio, foot_impact_penalty, normalized_ground_forces,
                       reference_ground_distances, sole_regions)
from .footsteps import mesh_vertices
from .gait_cycle import first_landing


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
        slow = backend.where(choice < standing_probability + 0.2, env.walking_commands["walking_speed_range"][0], speed)
        return backend.where(choice < standing_probability, 0.0, slow), carry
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


def heading_turn_rate(goal_speed, goal_heading, heading, maximum, backend=np):
    error = wrap_angle(goal_heading-heading, backend)
    return backend.where(goal_speed > 0, backend.clip(2*error, -maximum, maximum), 0.0)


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
                         speed_delta, turn_delta, backend=np, start_speed=0.0, launch_steps=None):
    goal_speed = backend.where(goal_turn != 0, backend.clip(goal_speed, 0.0, max_turn_speed), goal_speed)
    speed_target = backend.where(turn != 0, backend.clip(goal_speed, 0.0, max_turn_speed), goal_speed)
    error = speed_target-speed
    next_speed = backend.where(backend.abs(error) <= speed_delta, speed_target,
                               speed+backend.clip(error, -speed_delta, speed_delta))
    if launch_steps is not None:
        goal_turn = walking_turn_rate(goal_speed, goal_turn, max_turn_speed, max_yaw_rate, backend)
        if launch_steps:
            phase = backend.arccos(1-2*backend.clip(speed/start_speed, 0, 1))/np.pi
            launch = 0.5*start_speed*(1-backend.cos(np.pi*backend.minimum(1, phase+1/launch_steps)))
            next_speed = backend.where((speed < start_speed) & (speed_target > speed),
                                       backend.minimum(launch, speed_target), next_speed)
    elif start_speed > 0:
        next_speed = backend.where((speed < start_speed) & (goal_speed > 0),
                                   backend.minimum(goal_speed, start_speed), next_speed)
    # Finish slowing down before turning; finish turning before accelerating.
    turn_target = backend.where(next_speed <= max_turn_speed, goal_turn, 0.0)
    next_turn = backend.where(backend.abs(turn_target-turn) <= turn_delta, turn_target,
                              turn+backend.clip(turn_target-turn, -turn_delta, turn_delta))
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
        stand_steps = round(env.walking_commands["initial_stand_time"]/env.dt)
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
        turn = backend.asarray(0.0)
        if "turn_angle_range" not in env.walking_commands:
            turn, carry = sample_walking_turn(env, goal_speed, carry, backend)
            goal_speed = backend.where(turn != 0, backend.minimum(goal_speed, env.walking_commands["max_turn_speed"]), goal_speed)
        duration, carry = random_uniform(carry, (), *env.walking_commands["resample_time"], backend)
        state = state.replace(phase=phase, target_speed=speed, goal_speed=goal_speed, reward_speed=speed,
                              goal_yaw_rate=turn, remaining=duration,
                              stand_remaining=backend.where(moving_start, 0, stand_steps),
                              walk_blend=walk_blend, reward_walk_blend=walk_blend)
        if "turn_angle_range" in env.walking_commands:
            angle, carry = random_uniform(carry, (), *env.walking_commands["turn_angle_range"], backend)
            angle = backend.where(moving_start | (goal_speed <= env.walking_commands["walking_speed_range"][0]), 0.0, angle)
            goal = wrap_angle(state.heading+angle*np.pi/180, backend)
            state = state.replace(goal_heading=goal)
        return data, carry.replace(observation_states=carry.observation_states.replace(sensors=state))

    def command(self, env, data, carry, backend):
        state = carry.observation_states.sensors
        target = state.goal_heading if "turn_angle_range" in env.walking_commands else state.heading
        if env.launch_steps:
            target = backend.where(state.stand_remaining > 0, state.heading, target)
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
    if env.reference_config.get("recorded_commands", False):
        active = (state.stand_remaining <= 0) & (state.goal_speed > 0) & (state.target_speed > 0)
        if env.course is None:
            active &= state.target_speed >= settings["walking_speed_range"][0]
    if env.reference_control:
        active &= state.walk_blend >= 1.0
    distance = backend.where(active,
                             state.progress_distance+backend.dot(data.qpos[:2]-state.progress_position, direction), 0.0)
    commanded_distance = backend.where(active,
                                       state.progress_command_distance+state.target_speed*env.dt, 0.0)
    steps = backend.where(active, state.progress_steps+1, 0)
    terminal = env._terminal_state_handler
    complete = steps >= terminal.forward_progress_window_steps
    if env.course is not None:
        complete &= (state.target_speed >= settings["walking_speed_range"][0]) | (steps >= env.launch_steps)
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
        follow_route = state.route is not None and not env.manual_commands
        if follow_route:
            moving = ((state.target_speed > 0) & ~updated.stalled
                      & ~terminal.health_failed(env, data, backend, carry)
                      & ~env.course.outside(data.qpos[:2], backend))
            route = state.route.advance(state.progress_position, data.qpos[:2], moving, env.course.radius, backend)
            goal_heading, goal_speed = route.target(data.qpos[:2], backend)
            stopping = (route.stop_at >= 0) & (backend.rint(data.time/env.dt) >= backend.rint(route.stop_at/env.dt))
            goal_heading = backend.where(stopping | route.complete, heading, goal_heading)
            goal_speed = backend.where(stopping, 0.0, goal_speed)
        elif not env.manual_commands:
            speed, carry = sample_walking_command_speed(env, carry, backend)
            angle, carry = random_uniform(carry, (), *settings["turn_angle_range"], backend)
            duration, carry = random_uniform(carry, (), *settings["resample_time"], backend)
            due = (remaining <= 0) & (updated.stand_remaining <= 0)
            goal_speed = backend.where(due, speed, goal_speed)
            sampled_heading = backend.where(speed > settings["walking_speed_range"][0], heading+angle*np.pi/180, heading)
            goal_heading = backend.where(due, wrap_angle(sampled_heading, backend), goal_heading)
            remaining = backend.where(due, duration, remaining)
        desired = heading_turn_rate(goal_speed, goal_heading, heading, settings["max_yaw_rate"], backend)
        speed, turn, goal_speed = slew_walking_command(
            state.target_speed, state.yaw_rate, goal_speed, desired,
            settings["max_turn_speed"], settings["max_yaw_rate"],
            settings["acceleration"]*env.dt, settings["yaw_acceleration"]*env.dt,
            backend, start_speed=settings["walking_speed_range"][0], launch_steps=env.launch_steps)
        if follow_route:
            # Start the hold when the speed command reaches zero, regardless of entry speed.
            stopped = stopping & (speed == 0)
            hold = round(settings["resample_time"][0] / env.dt)
            updated = updated.replace(
                route=route.replace(stop_at=backend.where(stopped, -1.0, route.stop_at)),
                stand_remaining=backend.where(stopped, hold, updated.stand_remaining))
        waiting = updated.stand_remaining > 0
        if state.route is None:
            reached = (backend.abs(speed-goal_speed) < 1e-5) & (
                (goal_speed <= 0) | (backend.abs(wrap_angle(goal_heading-heading, backend)) < np.deg2rad(3)))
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
    value: object
    launch_ticks: object
    launch_travel: object
    planted: object
    start_attempts: object
    first_steps: object


def initialize_walking_experts(env):
    """Prepare standing and speed transforms for AMP samples and episode resets."""
    data = mujoco.MjData(env.model)
    mujoco.mj_resetDataKeyframe(env.model, data, env.model.key("feet_down").id)
    env.standing_qpos = data.qpos.astype(np.float32)
    mujoco.mj_forward(env.model, data)
    pelvis = env.model.body("pelvis").id
    geoms = [env.model.geom(name).id for name in FOOT_GEOM_NAMES]
    feet = (data.geom_xpos[geoms]-data.xpos[pelvis]) @ data.xmat[pelvis].reshape((3, 3))
    env.standing_knee = env.standing_qpos[env.tracking_qpos_indices[3::6]]
    env.turn_radius = float(np.max(np.linalg.norm(feet[:, :2], axis=1)))
    env.reference_audit["clips"][0]["standing_qpos"] = env.standing_qpos.tolist()
    if env.reference_config.get("recorded_commands", False):
        from .command_reference import prepare_command_reference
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
                 step_length_reward_coef=0.0, step_length_sigma_m=0.10, goal_arrival_reward_coef=0.0):
        super().__init__(env)
        if (not np.isfinite([standing_velocity_tracking_sigma, forward_velocity_tracking_sigma]).all()
                or not 0 < standing_velocity_tracking_sigma <= forward_velocity_tracking_sigma):
            raise ValueError("Require 0 < standing_velocity_tracking_sigma <= forward_velocity_tracking_sigma")
        if not np.isfinite(stance_foot_vel_sigma) or stance_foot_vel_sigma <= 0:
            raise ValueError("stance_foot_vel_sigma must be finite and positive")
        for name, value in (("foot_impact_penalty_coef", foot_impact_penalty_coef),
                            ("goal_arrival_reward_coef", goal_arrival_reward_coef),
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
        self.goal_arrival_reward_coef = goal_arrival_reward_coef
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
        self.foot_geom_ids = np.array([env.model.geom(name).id for name in FOOT_GEOM_NAMES])
        if env.reference_config.get("recorded_commands", False):
            # The standing foot and toe frames are tilted relative to the ground.
            standing = mujoco.MjData(env.model)
            standing.qpos[:] = env.model.key("feet_down").qpos
            mujoco.mj_fwdPosition(env.model, standing)
            sole_points = []
            for geom in self.foot_geom_ids:
                vertices = mesh_vertices(env.model, geom)
                up = standing.geom_xmat[geom].reshape(3, 3)[2]
                sole_points.append(vertices[np.argmin(vertices @ up)])
            self.sole_points = np.asarray(sole_points)
        self.distal_actions = np.asarray([i for i in range(env.model.nu) if "ankle" in env.model.actuator(i).name])
        # Sum the magnitudes before opposing actuator torques can cancel.
        self.force_limits = np.maximum(np.abs(env.model.actuator_forcerange).max(axis=1), 1.0)

    def init_state(self, env, key, model, data, backend):
        zero = backend.asarray(0, dtype=int)
        return WalkingRewardState(backend.array(data.geom_xpos[self.foot_geom_ids]),
                                  backend.zeros(model.nu), backend.zeros(2),
                                  backend.zeros(2), backend.full(2, 100.0), backend.asarray(0.0),
                                  zero, backend.zeros((2, 2)), backend.ones(2, dtype=bool), zero, zero)

    def reset(self, env, model, data, carry, backend):
        return data, carry.replace(reward_state=self.init_state(env, carry.key, model, data, backend))

    def sole_positions(self, data):
        rotations = data.geom_xmat[self.foot_geom_ids].reshape(-1, 3, 3)
        return data.geom_xpos[self.foot_geom_ids] + (rotations @ self.sole_points[..., None])[..., 0]

    def uphill_heel_cost(self, env, data, speed, contact, force_ratio, backend):
        sole = self.sole_positions(data)
        height, face = env.course.surface(sole[:, :2], backend)
        # Per foot: rear sole and toe must lie on the same exposed uphill face.
        uphill = (face[::2] >= 0) & (face[::2] == face[1::2]) & (height[1::2] - height[::2] > 0.002)
        heel_gap = backend.maximum((sole[::2, 2] - height[::2] - 0.01) / 0.01, 0.0)
        foot_offset = data.xpos[env.foot_body_ids] - data.xpos[self.pelvis_id]
        foot_x = foot_offset @ data.xmat[self.pelvis_id].reshape(3, 3)[:, 0]
        load = backend.clip(force_ratio * backend.maximum(contact[::2], contact[1::2]), 0, 1)
        midstance = backend.maximum(1 - (foot_x / 0.05)**2, 0.0)
        return backend.sum(backend.where((speed > 0) & uphill, load * midstance * heel_gap, 0.0))

    def __call__(self, state, action, next_state, absorbing, info, env, model, data, carry, backend):
        if not env.reference_config.get("recorded_commands", False):
            carry = self.advance(env, data, carry, backend, action)
        return carry.reward_state.value, carry

    def _gait_reward(self, env, data, carry, world, contact, stride, failed, backend):
        command = carry.observation_states.sensors
        previous = carry.reward_state
        speed = command.reward_speed
        minimum = env.walking_commands["walking_speed_range"][0]
        # Integrate foot motion only while accelerating from rest, including a restart.
        launching = (speed > 0) & (speed < minimum) & (command.target_speed > speed)
        ticks = backend.where(launching, previous.launch_ticks + 1, 0)
        travel = backend.where(launching, previous.launch_travel + (world - previous.foot_world)[::2, :2], 0.0)
        feet = backend.maximum(contact[::2], contact[1::2]) > 0
        direction = walking_command_velocity(1.0, command.reward_heading, backend)
        air = backend.minimum(previous.air_time, backend.maximum(ticks - 1, 0) * env.dt)
        planted, landed = first_landing(previous.planted, feet, air, travel, direction, minimum, backend)
        landed &= ~failed
        state = previous.replace(launch_ticks=ticks, launch_travel=travel,
                                 planted=backend.where(launching, planted, feet),
                                 start_attempts=previous.start_attempts + (ticks == 1),
                                 first_steps=previous.first_steps + landed)

        history = carry.observation_states.amp_features.history
        load = backend.abs(normalized_ground_forces(env, data, carry, backend)[:, 2])
        support = feet * backend.clip(load, 0, 1)
        # A missed contact invalidates the first-step metric, not the remaining demonstration.
        starting = launching & (ticks < len(env.gait.start))
        first, lateral = env.gait.start_score(ticks, history[-1], travel, direction, support, backend)
        cycle = env.gait.cycle_score(history, speed, minimum, stride, env.dt, backend)
        score = backend.where(starting, first, cycle)
        return state, starting, landed, backend.where(starting, lateral, 0.0), score

    def advance(self, env, data, carry, backend, action=None):
        command = carry.observation_states.sensors
        previous = carry.reward_state
        speed, heading = command.reward_speed, command.reward_heading
        rotation = data.xmat[self.pelvis_id].reshape(3, 3)
        angular = rotation @ data.qvel[3:6]
        world = data.geom_xpos[self.foot_geom_ids]
        ratio = foot_force_ratio(env, data, carry, backend)
        valid = (backend.all(backend.isfinite(data.qpos)) & backend.all(backend.isfinite(data.qvel))
                 & backend.all(backend.isfinite(data.ctrl)))
        fallen = env._terminal_state_handler.health_failed(env, data, backend, carry)
        preferred = motion_score = None
        starting, landed, lateral, drift = False, False, 0.0, 0.0
        minimum = STANDING_TRANSITION_SPEED
        if env.reference_config.get("recorded_commands", False):
            minimum = env.walking_commands["walking_speed_range"][0]
            stride = env.gait.stride_scale(speed, backend)
            preferred = env.gait.preferred * stride
            regions = sole_regions(env, data, backend)
            contact = backend.stack((backend.maximum(regions[0], regions[1]), regions[2]), axis=-1).ravel()
            applied = carry.control_func_state.applied
            effort = 10000*backend.mean((data.actuator_force/backend.asarray(self.force_limits))**2)
            failed = fallen | command.stalled | ~valid
            if env.course is not None:
                failed |= env.course.outside(data.qpos[:2], backend)
            previous, starting, landed, lateral, motion_score = self._gait_reward(
                env, data, carry, world, contact, stride, failed, backend)
            drift = backend.linalg.norm(data.qpos[:2] - command.standing_position)
        else:
            pairs, distance, _ = contact_geometry(env, data, backend)
            touching = backend.any(pairs[:, :, None] == backend.asarray(self.foot_geom_ids), axis=1)
            contact = backend.any(touching & (distance <= 0)[:, None], axis=0).astype(float)
            applied = backend.clip(action, -1, 1)
            effort = backend.mean(data.qfrc_actuator[6:]**2)
        heel_cost = (self.uphill_heel_cost(env, data, speed, contact, ratio, backend)
                     if env.course is not None else 0.0)
        reward, state = task_reward(
            self, backend, dt=env.dt, target=speed, heading=heading,
            yaw_rate=command.reward_yaw_rate, max_turn_speed=env.walking_commands["max_turn_speed"],
            max_yaw_rate=env.walking_commands["max_yaw_rate"], pelvis_yaw=yaw(data.qpos[3:7], backend),
            upright=rotation[2, 2], velocity_xy=data.qvel[:2], angular_z=angular[2],
            world=world, contact=contact, applied=applied, effort=effort,
            walking_min=minimum, launching=previous.launch_ticks > 0, starting=starting, first_landing=landed,
            route=None if env.manual_commands else command.route,
            lateral=lateral, motion_score=motion_score, drift=drift,
            impact=foot_impact_penalty(ratio, backend), uphill_heel_cost=heel_cost,
            stalled=command.stalled, fallen=fallen,
            valid=valid, preferred=preferred, distal=self.distal_actions,
            previous=(previous.foot_world, previous.previous_action, previous.air_time,
                      previous.landing_lead, previous.landing_age))
        world, applied, air, lead, age = state
        return carry.replace(reward_state=previous.replace(
            foot_world=world, previous_action=applied, air_time=air, landing_lead=lead, landing_age=age,
            value=reward))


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
            done |= env.course.outside(data.qpos[:2], backend)
        return done


LYTWalkingSensors.register()
ObservationType.register(LYTWalkingSensors)
LYTWalkingReward.register()
LYTWalkingTerminal.register()
