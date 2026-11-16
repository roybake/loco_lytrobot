"""Speed and heading commands shared by AMP training and keyboard control."""
import jax
import mujoco
import numpy as np
from flax import struct

from loco_mujoco.core.observations import ObservationType
from .components import LYTSensorHistory, LYTTerminal, SensorState, random_uniform, reference_at_phase
from .contacts import reference_ground_distances
from .motion import couple_reference_joints
from .reference_reward import LYTReferenceReward, ReferenceRewardState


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
    return backend.where(speed > 0, backend.maximum(speed, transition_speed)/reference_speed, 0.0)


def walking_phase_step(speed, turn, goal_speed, phase, blend, reference_speed, turn_radius,
                       acceleration, dt, stop_phases, frames, backend=np):
    """Finish a deceleration at the center of a double-support interval."""
    gait_speed = walking_gait_speed(speed, turn, turn_radius, backend)
    rate = walking_phase_rate(gait_speed, reference_speed, STANDING_TRANSITION_SPEED, backend)*blend
    delta = acceleration*dt
    ticks = backend.ceil(speed/delta)
    fast_ticks = backend.ceil(backend.maximum(speed-STANDING_TRANSITION_SPEED, 0.0)/delta)
    distance = (fast_ticks*speed-delta*fast_ticks*(fast_ticks-1)/2
                +(ticks-fast_ticks)*STANDING_TRANSITION_SPEED)/reference_speed*blend
    projected = phase+distance
    errors = (backend.asarray(stop_phases)-projected+frames/2) % frames-frames/2
    correction = errors[backend.argmin(backend.abs(errors))]
    stopping_rate = rate*backend.maximum(1+correction/backend.maximum(distance, 1e-6), 0.0)
    stopping = (goal_speed <= 0) & (speed > 0) & (speed <= STANDING_TRANSITION_SPEED)
    return backend.where(stopping, stopping_rate, rate)


def walking_progress_active(speed, goal_speed, stand_remaining, walk_blend):
    """Start a fresh progress window once the standing-to-walking blend is complete."""
    return ((stand_remaining <= 0) & (walk_blend >= 1.0) & (goal_speed > 0) & (speed > 0)
            & ((speed >= goal_speed) | (speed >= STANDING_TRANSITION_SPEED)))


def walking_reference_command(table, speed, phase, transition_speed, backend=np, blend=1.0):
    """Sample a reference derived from the same pose at every speed and phase.

    ``blend`` is the independent standing-to-gait transition used at startup.
    It is separate from the command speed so the command can jump to the
    minimum walking speed while the reference still eases out of standing.
    """
    table = backend.asarray(table)
    position = walking_weight(speed, transition_speed, backend)*blend*(table.shape[0]-1)
    lower = backend.floor(position).astype(int)
    upper = backend.minimum(lower+1, table.shape[0]-1)
    weight = position-lower
    return ((1-weight)*reference_at_phase(table[lower], phase, backend)
            +weight*reference_at_phase(table[upper], phase, backend))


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


def walking_policy_command(speed, yaw_rate, heading_error, phase, phase_step, table,
                           transition_speed, turn_radius, low, high, backend=np, blend=1.0):
    """Only measured heading and onboard commands enter the actor."""
    angle = 2*backend.pi*phase/table.shape[1]
    gait_speed = walking_gait_speed(speed, yaw_rate, turn_radius, backend)
    next_phase = phase+phase_step
    next_reference = walking_reference_command(table, gait_speed, next_phase,
                                               transition_speed, backend, blend=blend)
    normalized = (next_reference-(high+low)/2)/((high-low)/2)
    command = backend.stack((speed/3, yaw_rate, backend.sin(heading_error), backend.cos(heading_error),
                             backend.sin(angle), backend.cos(angle)))
    return backend.concatenate((command, normalized))


def rotate_quaternion(quaternion, angle, backend):
    w, x, y, z = quaternion
    c, s = backend.cos(angle/2), backend.sin(angle/2)
    return backend.stack((c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w))


def walking_expert_state(env, poses, phase, speed, turn, acceleration, blend, tick):
    """Differentiate the same pose path for steady, starting and braking experts."""
    def sample(offset):
        seconds = offset*env.dt
        current_speed = np.clip(speed+acceleration*seconds, 0.0,
                                env.walking_commands["walking_speed_range"][1])
        current_turn = walking_turn_rate(current_speed, turn, env.walking_commands["max_turn_speed"],
                                         env.walking_commands["max_yaw_rate"])
        gait = walking_gait_speed(current_speed, current_turn, env.turn_radius)
        base_gait = walking_gait_speed(speed, turn, env.turn_radius)
        current_blend = (np.clip(blend+seconds/env.walking_commands["walk_transition_time"], 0.0, 1.0)
                         if blend < 1.0 else 1.0)
        rate = (walking_phase_rate(base_gait, env.reference_speed, STANDING_TRANSITION_SPEED)
                +walking_phase_rate(gait, env.reference_speed, STANDING_TRANSITION_SPEED))/2
        current_phase = phase+offset*rate*(blend+current_blend)/2
        pose = walking_reference_pose(reference_at_phase(poses, current_phase), env.standing_qpos,
                                      gait, STANDING_TRANSITION_SPEED, blend=current_blend)
        height, _ = walking_reference_height(env, gait, current_phase, blend=current_blend)
        pose[2] = height
        return pose, current_speed*current_blend

    position, target = sample(tick)
    previous, _ = sample(tick-0.5)
    following, _ = sample(tick+0.5)
    velocity = np.empty(env.model.nv)
    mujoco.mj_differentiatePos(env.model, velocity, env.dt, previous, following)
    velocity[:2] = walking_command_velocity(target, yaw(position[3:7], np), np)
    return position, velocity


def slew_walking_command(speed, turn, goal_speed, goal_turn, max_turn_speed, max_yaw_rate,
                         speed_delta, turn_delta, backend=np, start_speed=0.0):
    goal_speed = backend.where(goal_turn != 0, backend.clip(goal_speed, 0.0, max_turn_speed), goal_speed)
    speed_target = backend.where(turn != 0, backend.clip(goal_speed, 0.0, max_turn_speed), goal_speed)
    next_speed = speed+backend.clip(speed_target-speed, -speed_delta, speed_delta)
    # Start walking at the lower bound immediately. Ramping through zero to
    # the lower bound would delay the first step and is not the keyboard
    # contract (release still decelerates through this range).
    starting_walk = (speed < start_speed) & (goal_speed > 0) & (start_speed > 0)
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
    start_speed = settings.get("walking_speed_range", (0.0,))[0]
    next_speed, next_turn, goal_speed = slew_walking_command(
        speed, turn, goal_speed, goal_turn, settings["max_turn_speed"], settings["max_yaw_rate"],
        speed_delta, turn_delta, backend, start_speed=start_speed)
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


class LYTWalkingSensors(LYTSensorHistory):
    def _init_from_mj(self, env, model, data, current_obs_size):
        super()._init_from_mj(env, model, data, current_obs_size)
        self.command_dim = 6+model.nu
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
            goal_speed=base.target_speed, goal_yaw_rate=zero, remaining=zero,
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
        speed = backend.asarray(0.0) if stand_steps else previous.target_speed
        goal_speed = speed
        phase = backend.asarray(carry.traj_state.subtraj_step_no, dtype=float)
        walk_blend = backend.asarray(1.0)
        if stand_steps:
            goal_speed, carry = sample_walking_command_speed(env, carry, backend)
            if env.fixed_start:
                goal_speed = backend.asarray(env.target_speed)
            if getattr(env, "walk_transition_enabled", False):
                phase = backend.asarray(getattr(env, "walking_start_phase", 0), dtype=float)
                walk_blend = backend.asarray(0.0)
            else:
                phase = backend.asarray(0.0)
        elif getattr(env, "walk_transition_enabled", False):
            walk_blend = backend.asarray(1.0)
        turn, carry = sample_walking_turn(env, goal_speed, carry, backend)
        goal_speed = backend.where(turn != 0, backend.minimum(goal_speed, env.walking_commands["max_turn_speed"]), goal_speed)
        duration, carry = random_uniform(carry, (), *env.walking_commands["resample_time"], backend)
        state = state.replace(phase=phase, target_speed=speed, goal_speed=goal_speed, reward_speed=speed,
                              goal_yaw_rate=turn, remaining=duration,
                              stand_remaining=backend.asarray(stand_steps, dtype=int),
                              walk_blend=walk_blend, reward_walk_blend=walk_blend)
        return data, carry.replace(observation_states=carry.observation_states.replace(sensors=state))

    def command(self, env, data, carry, backend):
        state = carry.observation_states.sensors
        error = wrap_angle(state.heading-yaw(data.qpos[3:7], backend), backend)
        step = walking_phase_step(
            state.target_speed, state.yaw_rate, state.goal_speed, state.phase, state.walk_blend,
            env.reference_speed, env.turn_radius, env.walking_commands["acceleration"], env.dt,
            env.walking_stop_phases, env.th.len_trajectory(0), backend)
        return walking_policy_command(state.target_speed, state.yaw_rate, error, state.phase,
                                      step, env.walking_reference_commands,
                                      STANDING_TRANSITION_SPEED,
                                      env.turn_radius,
                                      backend.asarray(self.low), backend.asarray(self.high), backend,
                                      blend=state.walk_blend)


def advance_commands(env, data, carry, backend):
    """Advance after physics; retain the command that produced this transition."""
    state = carry.observation_states.sensors
    settings = env.walking_commands
    heading = wrap_angle(state.heading+state.yaw_rate*env.dt, backend)
    step = walking_phase_step(
        state.target_speed, state.yaw_rate, state.goal_speed, state.phase, state.walk_blend,
        env.reference_speed, env.turn_radius, settings["acceleration"], env.dt,
        env.walking_stop_phases, env.th.len_trajectory(0), backend)
    phase = (state.phase+step) % env.th.len_trajectory(0)
    updated = state.replace(phase=phase, heading=heading, reward_speed=state.target_speed,
                            reward_heading=heading, reward_yaw_rate=state.yaw_rate,
                            reward_walk_blend=state.walk_blend,
                            stand_remaining=backend.maximum(state.stand_remaining-1, 0))
    # Accumulate displacement along the commanded route, including turns.
    # Sensor reset runs after the reference pose is installed, so the first
    # displacement starts at the actual episode spawn position.
    direction = state.heading+0.5*state.yaw_rate*env.dt
    direction = backend.stack((backend.cos(direction), backend.sin(direction)))
    active = walking_progress_active(state.target_speed, state.goal_speed,
                                     state.stand_remaining, state.walk_blend)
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
    next_speed, next_turn = state.target_speed, state.yaw_rate
    if not env.manual_commands:
        speed, carry = sample_walking_command_speed(env, carry, backend, standing_probability=0.0)
        # Each moving hold is followed by a complete braking and standing hold.
        speed = backend.where(state.goal_speed > 0, 0.0, speed)
        turn, carry = sample_walking_turn(env, speed, carry, backend)
        duration, carry = random_uniform(carry, (), *settings["resample_time"], backend)
        next_speed, next_turn, goal_speed, goal_turn, remaining = step_walking_targets(
            state.target_speed, state.yaw_rate, state.goal_speed, state.goal_yaw_rate,
            state.remaining, state.stand_remaining, speed, turn, duration, settings, env.dt, backend)
        updated = updated.replace(
            goal_speed=goal_speed, goal_yaw_rate=goal_turn,
            remaining=remaining,
            target_speed=next_speed, yaw_rate=next_turn)
    # Start a new gait only after the robot has been released from standing.
    # The reference eases from the standing pose over walk_transition_time;
    # the command speed itself may already be at its minimum walking value.
    if getattr(env, "walk_transition_enabled", False):
        transition_time = float(settings.get("walk_transition_time", 0.5))
        blend_delta = env.dt/transition_time
        blend_target = backend.where(state.target_speed > 0, 1.0, 0.0)
        walk_blend = backend.clip(
            state.walk_blend+backend.clip(blend_target-state.walk_blend, -blend_delta, blend_delta), 0.0, 1.0)
        starting_walk = (state.walk_blend <= 0) & (next_speed > 0)
        phase = backend.where(
            starting_walk, backend.asarray(getattr(env, "walking_start_phase", 0), dtype=float), phase)
    else:
        walk_blend = state.walk_blend
    updated = updated.replace(phase=phase, walk_blend=walk_blend)
    index = phase.astype(int)
    return carry.replace(observation_states=carry.observation_states.replace(sensors=updated),
                         traj_state=carry.traj_state.replace(subtraj_step_no=index))


@struct.dataclass
class WalkingRewardState(ReferenceRewardState):
    reference_qpos: object
    reference_feet: object


class LYTWalkingReward(LYTReferenceReward):
    def __init__(self, env, forward_progress_termination_penalty=2.0,
                 knee_cocontraction_penalty_coef=0.0, standing_velocity_tracking_sigma=0.15, **kwargs):
        super().__init__(env, **kwargs)
        if (not np.isfinite(standing_velocity_tracking_sigma)
                or not 0 < standing_velocity_tracking_sigma <= self.forward_velocity_tracking_sigma):
            raise ValueError("standing_velocity_tracking_sigma must be positive and no greater than "
                             "forward_velocity_tracking_sigma")
        self.standing_velocity_tracking_sigma = float(standing_velocity_tracking_sigma)
        if not np.isfinite(forward_progress_termination_penalty) or forward_progress_termination_penalty < 0:
            raise ValueError("forward_progress_termination_penalty must be finite and nonnegative")
        if not np.isfinite(knee_cocontraction_penalty_coef) or knee_cocontraction_penalty_coef < 0:
            raise ValueError("knee_cocontraction_penalty_coef must be finite and nonnegative")
        self.forward_progress_termination_penalty = forward_progress_termination_penalty
        self.knee_cocontraction_penalty_coef = knee_cocontraction_penalty_coef
        self.knee_actuator_ids = np.asarray([
            [env.model.actuator(f"knee_{side}{direction}").id for direction in ("b", "f")]
            for side in ("r", "l")])
        self.knee_force_limits = -env.model.actuator_forcerange[self.knee_actuator_ids, 0].copy()
        self.knee_gain = env.model.actuator_gainprm[self.knee_actuator_ids, 0].copy()
        self.knee_bias = env.model.actuator_biasprm[self.knee_actuator_ids, :3].copy()
        self.knee_control_high = env.model.actuator_ctrlrange[self.knee_actuator_ids, 1].copy()

    def init_state(self, env, key, model, data, backend):
        state = super().init_state(env, key, model, data, backend)
        feet, _ = self.foot_positions(data)
        return WalkingRewardState(**vars(state), reference_qpos=backend.array(data.qpos), reference_feet=feet)

    def initialize_reference(self, env):
        super().initialize_reference(env)
        poses = np.asarray(env.th.traj.data.qpos)
        contacts = np.asarray(env.reference_contacts)
        both = contacts.all(axis=1)
        starts = np.flatnonzero(both & ~np.roll(both, 1))
        if not len(starts):
            raise ValueError("Walking reference requires alternating single and double support")
        centers = []
        for start in starts:
            length = 1
            while both[(start+length) % len(both)]:
                length += 1
            centers.append((start+(length-1)/2) % len(both))
        env.walking_stop_phases = np.asarray(centers, dtype=np.float32)
        start_phase = int(round(centers[0]))
        # Start the gait at double support rather than a single-support stride.
        # The straight-leg model qpos0 remains the standing pose because an
        # averaged gait frame is toe-down and is not a stable flat-foot stance.
        data = mujoco.MjData(env.model)
        env.standing_qpos = env.model.qpos0.copy().astype(np.float32)
        couple_reference_joints(env.model, env.standing_qpos)
        env.walk_transition_enabled = env._reward_function.get_name() == "LYTWalkingReward"
        data.qpos[:] = env.standing_qpos
        mujoco.mj_forward(env.model, data)
        env.walking_start_phase = start_phase
        self.standing_feet, _ = self.foot_positions(data)
        env.turn_radius = float(np.max(np.linalg.norm(self.standing_feet[:, :2], axis=1)))
        env.standing_tendon_commands = np.clip(
            data.actuator_length, *env.model.actuator_ctrlrange.T).astype(np.float32)
        env.reference_audit["clips"][0]["walking_start_phase"] = start_phase
        env.reference_audit["clips"][0]["standing_qpos"] = env.standing_qpos.tolist()
        # One pose source for tendon lengths, foot positions and support labels.
        blend_steps = int(np.ceil(STANDING_TRANSITION_SPEED/0.01))
        commands, feet, contacts, heights = [], [], [], []
        for speed in np.linspace(0.0, STANDING_TRANSITION_SPEED, blend_steps+1):
            speed_commands, speed_feet, speed_contacts, speed_heights = [], [], [], []
            for pose in poses:
                data.qpos[:] = walking_reference_pose(pose, env.standing_qpos, speed, STANDING_TRANSITION_SPEED)
                mujoco.mj_kinematics(env.model, data)
                mujoco.mj_comPos(env.model, data)
                mujoco.mj_tendon(env.model, data)
                mujoco.mj_transmission(env.model, data)
                local, _ = self.foot_positions(data)
                speed_feet.append(local.copy())
                speed_commands.append(np.clip(data.actuator_length, *env.model.actuator_ctrlrange.T))
                distances = reference_ground_distances(env, data)
                clearance = distances.min()
                speed_heights.append(data.qpos[2]-clearance)
                speed_contacts.append(distances-clearance <= 0.002)
            commands.append(speed_commands)
            feet.append(speed_feet)
            contacts.append(speed_contacts)
            heights.append(speed_heights)
        env.walking_reference_commands = np.asarray(commands, dtype=np.float32)
        self.walking_reference_feet = np.asarray(feet, dtype=np.float32)
        self.walking_reference_contacts = np.asarray(contacts, dtype=np.float32)
        heights = np.asarray(heights, dtype=np.float32)
        vertical_velocity = (np.roll(heights, -1, axis=1)-np.roll(heights, 1, axis=1))/(2*env.dt)
        env.walking_reference_heights = np.stack((heights, vertical_velocity), axis=-1)

    def reference_targets(self, env, carry, backend):
        ref = env.th.get_current_traj_data(carry, backend)
        command = carry.observation_states.sensors
        blend = command.reward_walk_blend
        gait_speed = walking_gait_speed(command.reward_speed, command.reward_yaw_rate, env.turn_radius, backend)
        pose = walking_reference_pose(reference_at_phase(env.th.traj.data.qpos, command.phase, backend),
                                      env.standing_qpos, gait_speed, STANDING_TRANSITION_SPEED, backend,
                                      blend=blend)
        height, _ = walking_reference_height(
            env, gait_speed, command.phase, backend, blend=blend)
        pose = backend.concatenate((pose[:2], height[None], pose[3:]))
        previous = carry.reward_state
        joint_velocity = (pose[7:]-previous.reference_qpos[7:])/env.dt
        vertical_velocity = (height-previous.reference_qpos[2])/env.dt
        heading = yaw(pose[3:7], backend)
        horizontal_velocity = walking_command_velocity(command.reward_speed*blend, heading, backend)
        ref = ref.replace(
            qpos=pose,
            qvel=backend.concatenate((horizontal_velocity, vertical_velocity[None],
                                     backend.zeros(3), joint_velocity)))
        feet, contacts = (walking_reference_command(
            table, gait_speed, command.phase, STANDING_TRANSITION_SPEED, backend, blend=blend) for table in (
                self.walking_reference_feet, self.walking_reference_contacts))
        foot_velocity = (feet-previous.reference_feet)/env.dt
        return ref, feet, foot_velocity, contacts

    def desired_yaw_rate(self, env, data, carry, backend):
        state = carry.observation_states.sensors
        error = wrap_angle(state.reward_heading-yaw(data.qpos[3:7], backend), backend)
        maximum = env.walking_commands["max_yaw_rate"]
        return walking_turn_rate(state.reward_speed, state.reward_yaw_rate+2*error,
                                 env.walking_commands["max_turn_speed"], maximum, backend)

    def reference_velocity(self, carry, ref, backend):
        heading = carry.observation_states.sensors.reward_heading-yaw(ref.qpos[3:7], backend)
        c, s = backend.cos(heading), backend.sin(heading)
        vx, vy = ref.qvel[:2]
        return backend.stack((c*vx-s*vy, s*vx+c*vy))

    def movement_targets(self, env, data, carry, ref, backend):
        command = carry.observation_states.sensors
        direction = backend.stack((backend.cos(command.reward_heading), backend.sin(command.reward_heading)))
        moving = command.reward_speed > 0
        forward = backend.where(moving, backend.dot(data.qvel[:2], direction), 0.0)
        target = backend.dot(self.reference_velocity(carry, ref, backend), direction)
        speed_scale = backend.maximum(command.reward_speed, self.standing_velocity_tracking_sigma)
        progress = backend.clip(backend.minimum(forward, command.reward_speed)/speed_scale, -1, 1)
        progress = backend.where(moving, progress, 0.0)
        weight = walking_weight(command.reward_speed, STANDING_TRANSITION_SPEED, backend)
        speed_sigma = (self.standing_velocity_tracking_sigma
                       +weight*(self.forward_velocity_tracking_sigma-self.standing_velocity_tracking_sigma))
        return forward, target, speed_scale, progress, speed_sigma

    def tracking_targets(self, env, data, carry, ref, backend):
        state = carry.observation_states.sensors
        reference = rotate_quaternion(ref.qpos[3:7], state.reward_heading-yaw(ref.qpos[3:7], backend), backend)
        dot = backend.abs(backend.dot(data.qpos[3:7], reference))
        dot /= backend.linalg.norm(data.qpos[3:7])*backend.linalg.norm(reference)
        angle = 2*backend.arccos(backend.clip(dot, 0, 1))
        horizontal_error = data.qvel[:2]-self.reference_velocity(carry, ref, backend)
        linear_error = backend.concatenate((horizontal_error, data.qvel[2:3]-ref.qvel[2:3]))
        rotation = data.xmat[self.pelvis_id].reshape((3, 3))
        angular_error = rotation @ data.qvel[3:6]-backend.stack((
            backend.asarray(0.0), backend.asarray(0.0), self.desired_yaw_rate(env, data, carry, backend)))
        return angle, linear_error, angular_error, backend.sum(horizontal_error**2), 1.0

    def __call__(self, state, action, next_state, absorbing, info, env, model, data, carry, backend):
        reward, carry = super().__call__(state, action, next_state, absorbing, info,
                                         env, model, data, carry, backend)
        rotation = data.xmat[self.pelvis_id].reshape((3, 3))
        actual_yaw_rate = (rotation @ data.qvel[3:6])[2]
        error = actual_yaw_rate-self.desired_yaw_rate(env, data, carry, backend)
        turn = backend.exp(-error**2/0.35**2)
        ref, feet, _, _ = self.reference_targets(env, carry, backend)
        angle, _, _, _, _ = self.tracking_targets(env, data, carry, ref, backend)
        orientation = backend.exp(-angle**2/0.35**2)
        height = backend.exp(-(data.qpos[2]-ref.qpos[2])**2/0.09**2)
        reward += 1.5*turn*backend.sqrt(orientation*height)
        # Penalize only avoidable opposing tension. At deep knee flexion the
        # extensor can remain taut even at maximum travel; charging that force
        # would reward avoiding the demonstrated flexion itself.
        tension = backend.maximum(-data.actuator_force[self.knee_actuator_ids], 0.0)
        ids = self.knee_actuator_ids
        # MJX rewards receive the nominal model; CPU uses a mutated model.
        # Reconstruct the episode's gains from the same randomization state.
        strength = carry.domain_randomizer_state.strength[ids]
        bias = backend.asarray(self.knee_bias)*strength[..., None]
        release_force = (backend.asarray(self.knee_gain)*strength*backend.asarray(self.knee_control_high)
                         +bias[..., 0]+bias[..., 1]*data.actuator_length[ids]
                         +bias[..., 2]*data.actuator_velocity[ids])
        release_force = backend.clip(release_force, -backend.asarray(self.knee_force_limits), 0.0)
        avoidable = backend.maximum(tension-backend.maximum(-release_force, 0.0), 0.0)
        activation = avoidable/backend.asarray(self.knee_force_limits)
        cocontraction = backend.minimum(activation[:, 0], activation[:, 1])
        reward -= self.knee_cocontraction_penalty_coef*backend.mean(cocontraction**2)
        reward -= self.forward_progress_termination_penalty*carry.observation_states.sensors.stalled
        valid = (backend.all(backend.isfinite(data.qpos)) & backend.all(backend.isfinite(data.qvel))
                 & backend.all(backend.isfinite(data.ctrl)) & backend.isfinite(reward))
        reward = backend.where(valid, reward, -self.fall_penalty)
        return reward, carry.replace(reward_state=carry.reward_state.replace(
            reference_qpos=ref.qpos, reference_feet=feet))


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
        return super().check(env, data, carry, backend) | carry.observation_states.sensors.stalled


LYTWalkingSensors.register()
ObservationType.register(LYTWalkingSensors)
LYTWalkingReward.register()
LYTWalkingTerminal.register()
