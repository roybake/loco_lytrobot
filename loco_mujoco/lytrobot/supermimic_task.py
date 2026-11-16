"""Commanded motion tracking shared by simulation and differentiable rollouts."""
from types import SimpleNamespace

import mujoco
import numpy as np

from loco_mujoco.core.initial_state_handler import InitialStateHandler
from .contacts import foot_force_ratio, foot_impact_penalty
from .components import random_uniform
from .motion import load_clip
from .reference_reward import LYTReferenceReward
from .walking import (LYTWalkingReward, LYTWalkingTerminal, LYTWalkingSensors,
                      STANDING_TRANSITION_SPEED, sample_walking_command_speed, sample_walking_turn,
                      step_walking_targets)


def normalize(value, xp):
    return value/xp.sqrt((value*value).sum(-1)[..., None]+1e-12)


def quaternion_matrix(q, xp):
    q = normalize(q, xp)
    w, x, y, z = (q[..., i] for i in range(4))
    return xp.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                     2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), -1).reshape(q.shape[:-1]+(3, 3))


def rotate_heading(q, angle, xp):
    w, x, y, z = (q[..., i] for i in range(4))
    c, s = xp.cos(angle/2), xp.sin(angle/2)
    return xp.stack((c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w), -1)


def quaternion_yaw(q, xp):
    w, x, y, z = (q[..., i] for i in range(4))
    return xp.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def cross(a, b, xp):
    return xp.stack((a[..., 1]*b[..., 2]-a[..., 2]*b[..., 1],
                     a[..., 2]*b[..., 0]-a[..., 0]*b[..., 2],
                     a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]), -1)


def command_state(sensor, xp, *, reward=False):
    speed = sensor.reward_speed if reward else sensor.target_speed
    heading = sensor.reward_heading if reward else sensor.heading
    turn = sensor.reward_yaw_rate if reward else sensor.yaw_rate
    return xp.concatenate((xp.stack((sensor.phase, heading, speed, turn, sensor.goal_speed,
        sensor.goal_yaw_rate, sensor.remaining, sensor.stand_remaining.astype(float)), -1),
        sensor.standing_position,
        xp.asarray(sensor.reward_walk_blend if reward else sensor.walk_blend)[..., None]), -1)


def speed_reference(table, speeds, speed, phase, xp=np):
    """Interpolate actual clips at a common phase, including the standing endpoint."""
    speed = xp.clip(speed, speeds[0], speeds[-1])
    upper = xp.clip(xp.searchsorted(speeds, speed, side="right"), 1, len(speeds)-1)
    lower = upper-1
    weight = ((speed-speeds[lower])/(speeds[upper]-speeds[lower]))[..., None]
    phase = phase % table.shape[1]
    first = xp.floor(phase)
    first = first.long() if xp.__name__ == "torch" else first.astype(int)
    second = (first+1) % table.shape[1]
    fraction = (phase-first)[..., None]
    a = table[lower, first]+fraction*(table[lower, second]-table[lower, first])
    b = table[upper, first]+fraction*(table[upper, second]-table[upper, first])
    return a+weight*(b-a)


def supermimic_gait_speed(speed, turn, turn_radius, xp=np):
    vector = xp.stack((speed, turn*turn_radius), -1)
    return (xp.linalg.vector_norm(vector, dim=-1) if xp.__name__ == "torch"
            else xp.linalg.norm(vector, axis=-1))


def supermimic_phase_rate(speed, turn, reference_speed, turn_radius, xp=np):
    gait_speed = supermimic_gait_speed(speed, turn, turn_radius, xp)
    return xp.where(gait_speed > 0, xp.clip(gait_speed, STANDING_TRANSITION_SPEED, None)/reference_speed, 0.0)


def supermimic_walk_blend(blend, speed, dt, transition_time, xp=np):
    # Deceleration already reduces the gait to standing through the speed
    # reference. Clear the startup blend at rest so the next start also eases in.
    return xp.where(speed > 0, xp.clip(blend+dt/transition_time, 0.0, 1.0), 0.0)


def supermimic_policy_command(speed, turn, heading_error, phase, blend, reference_speed,
                              turn_radius, table, speeds, low, high, xp=np):
    blend = xp.asarray(blend)
    angle = 2*xp.pi*phase/table.shape[1]
    next_phase = phase+supermimic_phase_rate(speed, turn, reference_speed, turn_radius, xp)*blend
    gait_speed = supermimic_gait_speed(speed, turn, turn_radius, xp)
    reference = speed_reference(table, speeds, gait_speed, next_phase, xp)
    reference = table[0, 0]+blend[..., None]*(reference-table[0, 0])
    normalized = (reference-(high+low)/2)/((high-low)/2)
    command = xp.stack((speed/3, turn, xp.sin(heading_error), xp.cos(heading_error),
                        xp.sin(angle), xp.cos(angle)), -1)
    return xp.concatenate((command, normalized), -1)


class LYTSuperMimicSensors(LYTWalkingSensors):
    def command(self, env, data, carry, backend):
        state = carry.observation_states.sensors
        error = state.heading-quaternion_yaw(data.qpos[3:7], backend)
        return supermimic_policy_command(state.target_speed, state.yaw_rate, error, state.phase,
            state.walk_blend, env.reference_speed, env.turn_radius,
            backend.asarray(env.walking_reference_commands), backend.asarray(env.reference_speeds),
            backend.asarray(self.low), backend.asarray(self.high), backend)


def advance_supermimic_commands(env, data, carry, backend):
    state = carry.observation_states.sensors
    phase = (state.phase+supermimic_phase_rate(state.target_speed, state.yaw_rate,
        env.reference_speed, env.turn_radius, backend)*state.walk_blend) % env.th.len_trajectory(0)
    heading = state.heading+state.yaw_rate*env.dt
    heading = backend.arctan2(backend.sin(heading), backend.cos(heading))
    updated = state.replace(phase=phase, heading=heading, reward_speed=state.target_speed,
        reward_heading=heading, reward_yaw_rate=state.yaw_rate, reward_walk_blend=state.walk_blend,
        standing_position=backend.where(state.target_speed > 0, data.qpos[:2], state.standing_position),
        stand_remaining=backend.maximum(state.stand_remaining-1, 0))
    if not env.manual_commands:
        speed, carry = sample_walking_command_speed(env, carry, backend)
        turn, carry = sample_walking_turn(env, speed, carry, backend)
        duration, carry = random_uniform(carry, (), *env.walking_commands["resample_time"], backend)
        speed, turn, goal, goal_turn, remaining = step_walking_targets(
            state.target_speed, state.yaw_rate, state.goal_speed, state.goal_yaw_rate,
            state.remaining, state.stand_remaining, speed, turn, duration, env.walking_commands, env.dt, backend)
        updated = updated.replace(target_speed=speed, yaw_rate=turn, goal_speed=goal,
                                  goal_yaw_rate=goal_turn, remaining=remaining)
    blend = supermimic_walk_blend(state.walk_blend, updated.target_speed, env.dt,
                                 env.walking_commands["walk_transition_time"], backend)
    phase = backend.where((state.walk_blend <= 0) & (updated.target_speed > 0),
                          backend.asarray(env.walking_start_phase, dtype=float), phase)
    updated = updated.replace(walk_blend=blend, phase=phase)
    return carry.replace(observation_states=carry.observation_states.replace(sensors=updated),
                         traj_state=carry.traj_state.replace(subtraj_step_no=phase.astype(int)))


def motion_reference(table, speeds, standing, command, position, turn_radius, nq, xp):
    phase, heading, speed, turn = (command[..., i] for i in range(4))
    gait_speed = supermimic_gait_speed(speed, turn, turn_radius, xp)
    ref = speed_reference(table, speeds, gait_speed, phase, xp)
    weight = command[..., 10:11]
    q = normalize(ref[..., 3:7], xp)
    neutral = rotate_heading(standing[3:7], -quaternion_yaw(standing[3:7], xp), xp)+q*0
    neutral = xp.where((neutral*q).sum(-1)[..., None] < 0, -neutral, neutral)
    q = normalize(weight*q+(1-weight)*neutral, xp)
    q = rotate_heading(q, heading, xp)
    height = weight*ref[..., 2:3]+(1-weight)*standing[2:3]
    joints = weight*ref[..., 7:nq]+(1-weight)*standing[7:]
    origin = xp.where((speed > 0)[..., None], position[..., :2], command[..., 8:10])
    c, s = xp.cos(heading), xp.sin(heading)
    velocity = ref[..., nq:nq+3]*weight
    translation_scale = speed/xp.clip(gait_speed, 1e-8, None)
    vx, vy = velocity[..., 0]*translation_scale, velocity[..., 1]*translation_scale
    velocity = xp.stack((c*vx-s*vy, s*vx+c*vy, velocity[..., 2]), -1)
    ref_rotation = quaternion_matrix(rotate_heading(normalize(ref[..., 3:7], xp), heading, xp), xp)
    angular = (ref_rotation @ (ref[..., nq+3:nq+6]*weight)[..., None])[..., 0]
    angular = angular+xp.stack((turn*0, turn*0, turn), -1)
    angular = (xp.swapaxes(quaternion_matrix(q, xp), -1, -2) @ angular[..., None])[..., 0]
    return xp.concatenate((origin, height, q, joints, velocity, angular, ref[..., nq+6:]*weight), -1)


def kinematic_spec(model, body_ids):
    return SimpleNamespace(
        parent=model.body_parentid.tolist(),
        joints=[list(range(model.body_jntadr[i], model.body_jntadr[i]+model.body_jntnum[i]))
                for i in range(model.nbody)],
        joint_types=model.jnt_type.tolist(), qpos_indices=model.jnt_qposadr.tolist(),
        qvel_indices=model.jnt_dofadr.tolist(), body_ids=body_ids.tolist(), nq=model.nq,
        offsets=model.body_pos.copy(), body_quats=model.body_quat.copy(),
        anchors=model.jnt_pos.copy(), axes=model.jnt_axis.copy(), reference=model.qpos0.copy())


def body_kinematics(state, spec, xp):
    zero = state[..., :3]*0
    one = zero[..., 0]+1
    identity = xp.stack((one, one*0, one*0, one*0, one, one*0, one*0, one*0, one), -1)
    identity = identity.reshape(state.shape[:-1]+(3, 3))
    positions, rotations, velocities, angular = [zero], [identity], [zero], [zero]
    arrays = {name: xp.asarray(getattr(spec, name)) for name in
              ("offsets", "body_quats", "anchors", "axes", "reference")}
    for body in range(1, len(spec.parent)):
        parent = spec.parent[body]
        rotation = rotations[parent] @ quaternion_matrix(arrays["body_quats"][body], xp)
        offset = (rotations[parent] @ arrays["offsets"][body, :, None])[..., 0]
        position, omega = positions[parent]+offset, angular[parent]
        velocity = velocities[parent]+cross(omega, offset, xp)
        for joint in spec.joints[body]:
            qi, vi, kind = spec.qpos_indices[joint], spec.qvel_indices[joint], spec.joint_types[joint]
            if kind == mujoco.mjtJoint.mjJNT_FREE:
                position, rotation = state[..., qi:qi+3], quaternion_matrix(state[..., qi+3:qi+7], xp)
                velocity = state[..., spec.nq+vi:spec.nq+vi+3]
                omega = (rotation @ state[..., spec.nq+vi+3:spec.nq+vi+6, None])[..., 0]
                continue
            axis = (rotation @ arrays["axes"][joint, :, None])[..., 0]
            displacement, speed = state[..., qi]-arrays["reference"][qi], state[..., spec.nq+vi, None]
            if kind == mujoco.mjtJoint.mjJNT_SLIDE:
                shift = axis*displacement[..., None]
                position = position+shift
                velocity = velocity+cross(omega, shift, xp)+axis*speed
            else:
                anchor = (rotation @ arrays["anchors"][joint, :, None])[..., 0]
                pivot, pivot_velocity = position+anchor, velocity+cross(omega, anchor, xp)
                half = displacement[..., None]/2
                q = xp.concatenate((xp.cos(half), arrays["axes"][joint]*xp.sin(half)), -1)
                rotation = rotation @ quaternion_matrix(q, xp)
                omega = omega+axis*speed
                anchor = (rotation @ arrays["anchors"][joint, :, None])[..., 0]
                position, velocity = pivot-anchor, pivot_velocity-cross(omega, anchor, xp)
        positions.append(position)
        rotations.append(rotation)
        velocities.append(velocity)
        angular.append(omega)
    return tuple(xp.stack([values[i] for i in spec.body_ids], dim) for values, dim in (
        (positions, -2), (rotations, -3), (velocities, -2), (angular, -2)))


def rotation_error(a, b, xp):
    cosine = ((a*b).sum((-1, -2))-1)/2
    return xp.acos(xp.clip(cosine, -1+1e-6, 1-1e-6))**2


def tracking_reward(motion, reference, joints, action, previous_action, soft_low, soft_high, dt, xp):
    positions, rotations, velocities, angular = motion
    ref_position, ref_rotation, ref_velocity, ref_angular = reference
    errors = (
        ((positions[..., 0, :]-ref_position[..., 0, :])**2).sum(-1),
        rotation_error(rotations[..., 0, :, :], ref_rotation[..., 0, :, :], xp),
        ((positions-ref_position)**2).sum(-1).mean(-1),
        rotation_error(rotations, ref_rotation, xp).mean(-1),
        ((velocities-ref_velocity)**2).sum(-1).mean(-1),
        ((angular-ref_angular)**2).sum(-1).mean(-1),
        ((velocities[..., 0, :]-ref_velocity[..., 0, :])**2).sum(-1),
        ((angular[..., 0, :]-ref_angular[..., 0, :])**2).sum(-1),
    )
    reward = sum(weight*xp.exp(-error/(scale*scale)) for error, weight, scale in zip(
        errors, (0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0), (0.3, 0.4, 0.3, 0.4, 1.0, 3.14, 0.25, 0.35)))
    limits = xp.clip(joints-soft_high, 0.0, None)+xp.clip(soft_low-joints, 0.0, None)
    return dt*(reward-0.1*((action-previous_action)**2).sum(-1)-2.0*limits.sum(-1))


def tracking_termination_errors(positions, rotations, reference_positions, reference_rotations, feet, xp):
    distance = xp.sqrt(((positions[..., 0, :]-reference_positions[..., 0, :])**2).sum(-1)+1e-12)
    tilt = xp.abs(rotations[..., 0, 2, 2]-reference_rotations[..., 0, 2, 2])
    foot_error = xp.sqrt(((positions[..., feet, :]-reference_positions[..., feet, :])**2).sum(-1)+1e-12)
    return xp.stack((distance, tilt, xp.amax(foot_error, -1)), -1)


class LYTSuperMimicInitialState(InitialStateHandler):
    def reset(self, env, model, data, carry, backend):
        qpos = backend.asarray(env.standing_qpos)
        qvel = backend.zeros(model.nv)
        zero = backend.asarray(0, dtype=int)
        carry = carry.replace(traj_state=carry.traj_state.replace(subtraj_step_no=zero, subtraj_step_no_init=zero))
        if backend is np:
            data.qpos[:], data.qvel[:] = qpos, qvel
            mujoco.mj_forward(model, data)
        else:
            from mujoco import mjx
            data = mjx.forward(model, data.replace(qpos=qpos, qvel=qvel))
        return data, carry


class LYTSuperMimicReward(LYTWalkingReward):
    def init_state(self, env, key, model, data, backend):
        return LYTReferenceReward.init_state(self, env, key, model, data, backend)

    def initialize_reference(self, env):
        self.body_ids = np.asarray([env.model.body(name).id for name in (
            "pelvis", "femur_r", "tibia_r", "foot_r", "toe_r",
            "femur_l", "tibia_l", "foot_l", "toe_l")])
        self.foot_indices = np.asarray([3, 4, 7, 8])
        self.kinematics = kinematic_spec(env.model, self.body_ids)
        env.standing_qpos = env.model.qpos0.copy().astype(np.float32)
        env.walk_transition_enabled = True
        both = np.flatnonzero(env.reference_contacts.all(axis=1))
        env.walking_start_phase = int(both[0]) if len(both) else 0
        data = mujoco.MjData(env.model)
        data.qpos[:] = env.standing_qpos
        mujoco.mj_forward(env.model, data)
        self.standing_feet, _ = self.foot_positions(data)
        env.turn_radius = float(np.max(np.linalg.norm(self.standing_feet[:, :2], axis=1)))
        low, high = env.model.actuator_ctrlrange.T
        env.standing_tendon_commands = np.clip(data.actuator_length, low, high).astype(np.float32)
        frames = int(env.th.len_trajectory(0))
        standing = np.concatenate((env.standing_qpos, np.zeros(env.model.nv))).astype(np.float32)
        states = [np.tile(standing, (frames, 1))]
        commands = [np.tile(env.standing_tendon_commands, (frames, 1))]
        speeds, reports = [0.0], []
        clips = []
        for path in env.reference_expert_paths:
            with np.load(path, allow_pickle=True) as source:
                speed = float(source["speed_m_s"])
                duration = (len(source["qpos"])-1)/float(source["frequency"])
            if not np.isfinite(speed) or speed <= 0:
                raise ValueError(f"{path}: SuperMimic reference speed must be finite and positive")
            clips.append((speed, path, duration))
        if not clips:
            raise ValueError("SuperMimic requires reference.expert_paths for its speed-conditioned motions")
        with np.load(env.reference_audit["clips"][0]["source"], allow_pickle=True) as primary:
            env.reference_speed = float(primary["speed_m_s"])
        for speed, path, duration in sorted(clips):
            if speed <= speeds[-1]:
                raise ValueError("SuperMimic reference speeds must be unique")
            if not np.isclose(duration*speed, frames*env.dt*env.reference_speed):
                raise ValueError(f"{path}: motion duration and speed disagree with the common reference phase")
            # Align each complete clip to the same phase grid, retaining its
            # own physical velocities. Runtime cadence supplies its timing.
            qpos, qvel, report = load_clip(path, env.model, duration/frames,
                preserve_root_xy_velocity=True, loop=True)
            if len(qpos) != frames:
                raise ValueError(f"{path}: motion does not align with the common reference phase")
            state = self.canonical_reference(qpos, qvel)
            states.append(state)
            tendon = []
            for pose in state[:, :env.model.nq]:
                data.qpos[:] = pose
                mujoco.mj_kinematics(env.model, data)
                mujoco.mj_comPos(env.model, data)
                mujoco.mj_tendon(env.model, data)
                mujoco.mj_transmission(env.model, data)
                tendon.append(np.clip(data.actuator_length, low, high))
            commands.append(np.asarray(tendon, dtype=np.float32))
            speeds.append(speed)
            reports.append({**report, "speed_m_s": speed, "phase_frames": frames})
        minimum, maximum = env.walking_commands["walking_speed_range"]
        if speeds[1] > minimum or speeds[-1] < maximum:
            raise ValueError("SuperMimic motion speeds must cover the complete walking speed range")
        env.reference_speeds = np.asarray(speeds, dtype=np.float32)
        self.reference_states = np.asarray(states, dtype=np.float32)
        env.walking_reference_commands = np.asarray(commands, dtype=np.float32)
        primary = speeds.index(env.reference_speed)
        self.reference_tendon_commands = ((env.walking_reference_commands[primary]-(low+high)/2)
                                           /((high-low)/2)).astype(np.float32)
        env.reference_audit["speed_references"] = reports
        env.reference_audit["clips"][0].update(walking_start_phase=env.walking_start_phase,
                                              standing_qpos=env.standing_qpos.tolist())
        self.body_root_ids = env.model.body_rootid[self.body_ids].copy()
        joint_ids = np.flatnonzero(env.model.jnt_limited & (env.model.jnt_type != mujoco.mjtJoint.mjJNT_FREE))
        self.limit_qpos_indices = env.model.jnt_qposadr[joint_ids].copy()
        low, high = env.model.jnt_range[joint_ids].T
        mid, half = (low+high)/2, (high-low)/2
        self.soft_low, self.soft_high = mid-0.9*half, mid+0.9*half

    @staticmethod
    def canonical_reference(qpos, qvel):
        qpos, qvel = qpos.copy(), qvel.copy()
        heading = quaternion_yaw(qpos[:, 3:7], np)
        rotation = quaternion_matrix(qpos[:, 3:7], np)
        angular = (rotation @ qvel[:, 3:6, None])[..., 0]
        forward = rotation[:, :, 0]
        heading_rate = angular[:, 2]-forward[:, 2]*(forward[:, 0]*angular[:, 0]
            +forward[:, 1]*angular[:, 1])/np.maximum((forward[:, :2]**2).sum(-1), 1e-9)
        # Removing the clip's heading from poses also removes its yaw velocity.
        qvel[:, 3:6] -= rotation[:, 2, :]*heading_rate[:, None]
        qpos[:, :2] = 0
        qpos[:, 3:7] = rotate_heading(qpos[:, 3:7], -heading, np)
        for i in range(1, len(qpos)):
            if np.dot(qpos[i-1, 3:7], qpos[i, 3:7]) < 0:
                qpos[i, 3:7] *= -1
        vx, vy = qvel[:, 0].copy(), qvel[:, 1].copy()
        c, s = np.cos(heading), np.sin(heading)
        qvel[:, 0], qvel[:, 1] = c*vx+s*vy, -s*vx+c*vy
        return np.concatenate((qpos, qvel), -1).astype(np.float32)

    def reference_state(self, env, data, carry, backend):
        command = command_state(carry.observation_states.sensors, backend, reward=True)
        return motion_reference(backend.asarray(self.reference_states), backend.asarray(env.reference_speeds),
            backend.asarray(env.standing_qpos), command, data.qpos[:3], env.turn_radius, env.model.nq, backend)

    def body_motion(self, data, backend):
        positions = data.xpos[self.body_ids]
        rotations = data.xmat[self.body_ids].reshape((-1, 3, 3))
        spatial = data.cvel[self.body_ids]
        angular = spatial[:, :3]
        velocities = spatial[:, 3:]+backend.cross(angular, positions-data.subtree_com[self.body_root_ids])
        return positions, rotations, velocities, angular

    def termination_errors(self, env, data, carry, backend):
        positions, rotations, _, _ = self.body_motion(data, backend)
        reference = body_kinematics(self.reference_state(env, data, carry, backend), self.kinematics, backend)
        return tracking_termination_errors(positions, rotations, *reference[:2], self.foot_indices, backend)

    def __call__(self, state, action, next_state, absorbing, info, env, model, data, carry, backend):
        reference = body_kinematics(self.reference_state(env, data, carry, backend), self.kinematics, backend)
        reward = tracking_reward(self.body_motion(data, backend), reference, data.qpos[self.limit_qpos_indices],
            action, carry.reward_state.previous_action, backend.asarray(self.soft_low),
            backend.asarray(self.soft_high), env.dt, backend)
        force_ratio = foot_force_ratio(env, data, carry, backend)
        reward -= env.dt*self.foot_impact_penalty_coef*foot_impact_penalty(force_ratio, backend)
        carry = carry.replace(reward_state=carry.reward_state.replace(previous_action=action))
        return reward, carry


class LYTSuperMimicTerminal(LYTWalkingTerminal):
    def __init__(self, env, max_root_error=0.5, max_foot_error=0.5, max_tilt_error=0.8):
        super().__init__(env, max_root_error=max_root_error, max_foot_error=max_foot_error)
        self.thresholds = np.asarray((max_root_error, max_tilt_error, max_foot_error), dtype=np.float32)
        if not np.isfinite(self.thresholds).all() or np.any(self.thresholds <= 0):
            raise ValueError("SuperMimic termination thresholds must be finite and positive")

    def check(self, env, data, carry, backend):
        error = env._reward_function.termination_errors(env, data, carry, backend)
        finite = backend.all(backend.isfinite(data.qpos)) & backend.all(backend.isfinite(data.qvel))
        finite &= backend.all(backend.isfinite(data.ctrl))
        return backend.any(error > backend.asarray(self.thresholds)) | ~finite


LYTSuperMimicSensors.register()
LYTSuperMimicReward.register()
LYTSuperMimicTerminal.register()
LYTSuperMimicInitialState.register()
