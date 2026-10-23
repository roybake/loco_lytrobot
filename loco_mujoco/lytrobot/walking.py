"""Speed and heading commands shared by AMP training and keyboard control."""
import numpy as np
from flax import struct

from loco_mujoco.core.observations import ObservationType
from .components import LYTSensorHistory, LYTTerminal, SensorState, random_uniform, reference_at_phase
from .reference_reward import LYTReferenceReward


SPEED_RANGE = (0.6, 1.28)


def yaw(quaternion, backend):
    w, x, y, z = quaternion
    return backend.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def wrap_angle(angle, backend):
    return backend.arctan2(backend.sin(angle), backend.cos(angle))


def walking_policy_command(speed, yaw_rate, heading_error, phase, reference_speed, table, low, high, backend=np):
    """Only measured heading and onboard commands enter the actor."""
    angle = 2*backend.pi*phase/len(table)
    next_reference = reference_at_phase(table, phase+speed/reference_speed, backend)
    normalized = (next_reference-(high+low)/2)/((high-low)/2)
    command = backend.stack((speed/3, yaw_rate, backend.sin(heading_error), backend.cos(heading_error),
                             backend.sin(angle), backend.cos(angle)))
    return backend.concatenate((command, normalized))


def rotate_quaternion(quaternion, angle, backend):
    w, x, y, z = quaternion
    c, s = backend.cos(angle/2), backend.sin(angle/2)
    return backend.stack((c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w))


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
    progress_steps: object
    progress_speed: object
    stalled: object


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
        return WalkingSensorState(base.history, base.pipeline, base.bias, base.delay,
                                  base.target_speed, base.initialized, base.previous_lengths, base.tendon_velocity,
                                  zero, heading, zero, base.target_speed, zero, zero, base.target_speed, heading, zero,
                                  backend.array(data.qpos[:2]), zero, backend.asarray(0, dtype=int),
                                  zero, backend.asarray(False))

    def reset_state(self, env, model, data, carry, backend):
        speed = carry.observation_states.sensors.target_speed
        data, carry = super().reset_state(env, model, data, carry, backend)
        state = carry.observation_states.sensors
        phase = backend.asarray(carry.traj_state.subtraj_step_no, dtype=float)
        state = state.replace(phase=phase, target_speed=speed, goal_speed=speed, reward_speed=speed)
        return data, carry.replace(observation_states=carry.observation_states.replace(sensors=state))

    def command(self, env, data, carry, backend):
        state = carry.observation_states.sensors
        error = wrap_angle(state.heading-yaw(data.qpos[3:7], backend), backend)
        return walking_policy_command(state.target_speed, state.yaw_rate, error, state.phase,
                                      env.reference_speed, env.reference_tendon_commands,
                                      backend.asarray(self.low), backend.asarray(self.high), backend)


def advance_commands(env, data, carry, backend):
    """Advance after physics; retain the command that produced this transition."""
    state = carry.observation_states.sensors
    settings = env.walking_commands
    heading = wrap_angle(state.heading+state.yaw_rate*env.dt, backend)
    phase = (state.phase+state.target_speed/env.reference_speed) % env.th.len_trajectory(0)
    updated = state.replace(phase=phase, heading=heading, reward_speed=state.target_speed,
                            reward_heading=heading, reward_yaw_rate=state.yaw_rate)
    # Accumulate displacement along the commanded route, including turns.
    # Sensor reset runs after the reference pose is installed, so the first
    # displacement starts at the actual episode spawn position.
    direction = state.heading+0.5*state.yaw_rate*env.dt
    direction = backend.stack((backend.cos(direction), backend.sin(direction)))
    distance = state.progress_distance+backend.dot(data.qpos[:2]-state.progress_position, direction)
    steps = state.progress_steps+1
    terminal = env._terminal_state_handler
    complete = steps >= terminal.forward_progress_window_steps
    window_speed = distance/(steps*env.dt)
    updated = updated.replace(
        progress_position=backend.array(data.qpos[:2]),
        progress_distance=backend.where(complete, 0.0, distance),
        progress_steps=backend.where(complete, 0, steps),
        progress_speed=backend.where(complete, window_speed, state.progress_speed),
        stalled=state.stalled | (complete & (window_speed < terminal.min_forward_progress_speed)))
    if not env.manual_commands:
        # A mixture explicitly includes both closed-interval endpoints.
        speed, carry = random_uniform(carry, (), *SPEED_RANGE, backend)
        choice, carry = random_uniform(carry, (), 0, 1, backend)
        speed = backend.where(choice < 0.1, SPEED_RANGE[0],
                              backend.where(choice > 0.9, SPEED_RANGE[1], speed))
        turn, carry = random_uniform(carry, (), -settings["max_yaw_rate"], settings["max_yaw_rate"], backend)
        straight, carry = random_uniform(carry, (), 0, 1, backend)
        turn = backend.where(straight < 0.4, 0.0, turn)
        duration, carry = random_uniform(carry, (), *settings["resample_time"], backend)
        due = state.remaining <= 0
        goal_speed = backend.where(due, speed, state.goal_speed)
        goal_turn = backend.where(due, turn, state.goal_yaw_rate)
        speed_delta = settings["acceleration"]*env.dt
        turn_delta = settings["yaw_acceleration"]*env.dt
        updated = updated.replace(
            goal_speed=goal_speed, goal_yaw_rate=goal_turn,
            remaining=backend.where(due, duration, state.remaining)-env.dt,
            target_speed=backend.clip(state.target_speed+backend.clip(
                goal_speed-state.target_speed, -speed_delta, speed_delta), *SPEED_RANGE),
            yaw_rate=state.yaw_rate+backend.clip(goal_turn-state.yaw_rate, -turn_delta, turn_delta))
    index = phase.astype(int)
    return carry.replace(observation_states=carry.observation_states.replace(sensors=updated),
                         traj_state=carry.traj_state.replace(subtraj_step_no=index))


class LYTWalkingReward(LYTReferenceReward):
    def __init__(self, env, forward_progress_termination_penalty=2.0,
                 knee_cocontraction_penalty_coef=1.0, **kwargs):
        super().__init__(env, **kwargs)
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

    def desired_yaw_rate(self, env, data, carry, backend):
        state = carry.observation_states.sensors
        error = wrap_angle(state.reward_heading-yaw(data.qpos[3:7], backend), backend)
        maximum = env.walking_commands["max_yaw_rate"]
        return backend.clip(state.reward_yaw_rate+2*error, -maximum, maximum)

    def reference_velocity(self, env, carry, ref, backend):
        state = carry.observation_states.sensors
        angle = state.reward_heading-yaw(ref.qpos[3:7], backend)
        c, s = backend.cos(angle), backend.sin(angle)
        vx, vy = ref.qvel[:2]
        return backend.stack((c*vx-s*vy, s*vx+c*vy))*(state.reward_speed/env.reference_speed)

    def progress_velocities(self, env, data, carry, ref, backend):
        command = carry.observation_states.sensors
        direction = backend.stack((backend.cos(command.reward_heading), backend.sin(command.reward_heading)))
        forward = backend.dot(data.qvel[:2], direction)
        target = backend.dot(self.reference_velocity(env, carry, ref, backend), direction)
        return forward, target, command.reward_speed

    def tracking_targets(self, env, data, carry, ref, backend):
        state = carry.observation_states.sensors
        rate = state.reward_speed/env.reference_speed
        reference = rotate_quaternion(ref.qpos[3:7], state.reward_heading-yaw(ref.qpos[3:7], backend), backend)
        dot = backend.abs(backend.dot(data.qpos[3:7], reference))
        dot /= backend.linalg.norm(data.qpos[3:7])*backend.linalg.norm(reference)
        angle = 2*backend.arccos(backend.clip(dot, 0, 1))
        horizontal_error = data.qvel[:2]-self.reference_velocity(env, carry, ref, backend)
        linear_error = backend.concatenate((horizontal_error, (data.qvel[2:3]-ref.qvel[2:3]*rate)))
        rotation = data.xmat[self.pelvis_id].reshape((3, 3))
        angular_error = rotation @ data.qvel[3:6]-backend.stack((
            backend.asarray(0.0), backend.asarray(0.0), self.desired_yaw_rate(env, data, carry, backend)))
        return angle, linear_error, angular_error, backend.sum(horizontal_error**2), rate

    def __call__(self, state, action, next_state, absorbing, info, env, model, data, carry, backend):
        reward, carry = super().__call__(state, action, next_state, absorbing, info,
                                         env, model, data, carry, backend)
        rotation = data.xmat[self.pelvis_id].reshape((3, 3))
        actual_yaw_rate = (rotation @ data.qvel[3:6])[2]
        error = actual_yaw_rate-self.desired_yaw_rate(env, data, carry, backend)
        turn = backend.exp(-error**2/0.35**2)
        ref = env.th.get_current_traj_data(carry, backend)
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
        return reward, carry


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
