"""Reference-conditioned AMP walking with residual tendon control."""
import mujoco
import numpy as np
from flax import struct

from loco_mujoco.core.observations import ObservationType
from .components import reference_at_phase
from .contacts import reference_ground_distances
from .motion import couple_reference_joints
from .reference_reward import LYTReferenceReward, ReferenceRewardState
from .walking import (LYTWalkingSensors, STANDING_TRANSITION_SPEED, walking_gait_speed,
                      walking_phase_rate, walking_reference_command, walking_reference_pose,
                      walking_reference_height, walking_weight, walking_turn_rate,
                      walking_command_velocity, rotate_quaternion, wrap_angle, yaw)


def walking_phase_step(speed, turn, goal_speed, phase, blend, reference_speed, turn_radius,
                       acceleration, dt, stop_phases, frames, backend=np):
    """Finish a deceleration at the center of a double-support interval."""
    gait_speed = walking_gait_speed(speed, turn, turn_radius, backend)
    rate = walking_phase_rate(gait_speed, reference_speed, STANDING_TRANSITION_SPEED, backend)*blend
    delta = acceleration*dt
    ticks = backend.ceil(speed/delta)
    fast_ticks = backend.ceil(backend.clip(speed-STANDING_TRANSITION_SPEED, 0.0, None)/delta)
    distance = (fast_ticks*speed-delta*fast_ticks*(fast_ticks-1)/2
                +(ticks-fast_ticks)*STANDING_TRANSITION_SPEED)/reference_speed*blend
    projected = phase+distance
    errors = (backend.asarray(stop_phases)-projected+frames/2) % frames-frames/2
    correction = backend.take(errors, backend.argmin(backend.abs(errors)), axis=0)
    stopping_rate = rate*backend.clip(1+correction/backend.clip(distance, 1e-6, None), 0.0, None)
    stopping = (goal_speed <= 0) & (speed > 0) & (speed <= STANDING_TRANSITION_SPEED)
    return backend.where(stopping, stopping_rate, rate)


def reference_walking_policy_command(speed, yaw_rate, heading_error, phase, phase_step, table,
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


class LYTReferenceWalkingSensors(LYTWalkingSensors):
    def command(self, env, data, carry, backend):
        state = carry.observation_states.sensors
        error = wrap_angle(state.heading-yaw(data.qpos[3:7], backend), backend)
        step = walking_phase_step(
            state.target_speed, state.yaw_rate, state.goal_speed, state.phase, state.walk_blend,
            env.reference_speed, env.turn_radius, env.walking_commands["acceleration"], env.dt,
            env.walking_stop_phases, env.th.len_trajectory(0), backend)
        return reference_walking_policy_command(state.target_speed, state.yaw_rate, error, state.phase,
                                               step, env.walking_reference_commands, STANDING_TRANSITION_SPEED,
                                               env.turn_radius, backend.asarray(self.low),
                                               backend.asarray(self.high), backend, blend=state.walk_blend)


def advance_reference_walking_phase(env, state, updated, backend):
    phase = (state.phase+walking_phase_step(
        state.target_speed, state.yaw_rate, state.goal_speed, state.phase, state.walk_blend,
        env.reference_speed, env.turn_radius, env.walking_commands["acceleration"], env.dt,
        env.walking_stop_phases, env.th.len_trajectory(0), backend)) % env.th.len_trajectory(0)
    walk_blend = state.walk_blend
    if env.walk_transition_enabled:
        delta = env.dt/env.walking_commands["walk_transition_time"]
        target = backend.where(state.target_speed > 0, 1.0, 0.0)
        walk_blend = backend.clip(
            state.walk_blend+backend.clip(target-state.walk_blend, -delta, delta), 0.0, 1.0)
        starting_walk = (state.walk_blend <= 0) & (updated.target_speed > 0)
        phase = backend.where(starting_walk, backend.asarray(env.walking_start_phase, dtype=float), phase)
    return updated.replace(phase=phase, walk_blend=walk_blend)


@struct.dataclass
class ReferenceWalkingRewardState(ReferenceRewardState):
    reference_qpos: object
    reference_feet: object


class LYTReferenceWalkingReward(LYTReferenceReward):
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
        return ReferenceWalkingRewardState(**vars(state), reference_qpos=backend.array(data.qpos), reference_feet=feet)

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
        env.walk_transition_enabled = bool(env.reference_walking_contract.get("walk_transition_enabled", True))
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
        return forward, target, progress, speed_sigma

    def velocity_penalties(self, env, carry, forward, target, sigma, backend):
        if env.reference_walking_contract.get("velocity_error_penalty") == "forward_error_over_tracking_sigma_uncapped":
            return super().velocity_penalties(env, carry, forward, target, sigma, backend)
        scale = backend.maximum(carry.observation_states.sensors.reward_speed,
                                self.standing_velocity_tracking_sigma)
        return (backend.clip((target-forward)/scale, 0, 2),
                backend.clip((forward-target)/scale, 0, 2))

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


LYTReferenceWalkingSensors.register()
ObservationType.register(LYTReferenceWalkingSensors)
LYTReferenceWalkingReward.register()

