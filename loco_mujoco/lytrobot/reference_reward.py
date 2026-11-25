"""Stage1 reference reward used by the local lytrobot-amp Teacher/Student."""
import mujoco
import numpy as np
from flax import struct

from loco_mujoco.core.reward import Reward
from .contacts import contact_geometry, foot_force_ratio, foot_impact_penalty


@struct.dataclass
class ReferenceRewardState:
    foot_local: object
    foot_world: object
    previous_action: object
    foot_x_min: object
    foot_x_max: object
    stride_ema: object
    contact_ema: object
    action_ema: object


class LYTReferenceReward(Reward):
    # requires_trajectory remains False: AMP reference phases loop indefinitely.
    def __init__(self, env, velocity_range=(0.6, 1.28), reference_joint_position_reward_coef=1.4,
                 reference_joint_velocity_reward_coef=0.45,
                 reference_root_velocity_reward_coef=0.9,
                 reference_foot_position_reward_coef=1.25,
                 forward_velocity_reward_coef=2.0, forward_velocity_tracking_sigma=0.25,
                 forward_progress_reward_coef=0.0, forward_velocity_deficit_penalty_coef=0.0,
                 forward_velocity_excess_penalty_coef=0.0,
                 foot_vel_reward_coef=0.35, foot_vel_tracking_sigma=1.0,
                 stance_foot_reward_coef=1.0, stance_foot_vel_sigma=0.15,
                 contact_reward_coef=0.7, missed_contact_penalty_coef=0.8,
                 distal_joint_vel_sigma=2.0, symmetry_reward_coef=1.2,
                 symmetry_foot_pos_sigma=0.08, symmetry_balance_sigma=0.25,
                 symmetry_ema_decay=0.99, symmetry_foot_weight=0.6,
                 symmetry_contact_weight=0.25, symmetry_action_weight=0.15,
                 torque_penalty_coef=0.0004, action_rate_penalty_coef=0.1,
                 distal_action_rate_penalty_coef=0.12, fall_penalty=2.0,
                 foot_impact_penalty_coef=0.5):
        super().__init__(env)
        if env.task != "amp":
            raise ValueError("LYTReferenceReward requires the AMP walking task")
        if (len(velocity_range) != 2 or not np.isfinite(velocity_range).all()
                or not 0 < velocity_range[0] <= velocity_range[1]):
            raise ValueError("velocity_range must contain finite, positive, ordered bounds")
        self.velocity_range = tuple(velocity_range)
        if not np.isfinite(foot_impact_penalty_coef) or foot_impact_penalty_coef < 0:
            raise ValueError("foot_impact_penalty_coef must be finite and nonnegative")
        self.foot_impact_penalty_coef = foot_impact_penalty_coef
        self.reference_joint_position_reward_coef = reference_joint_position_reward_coef
        self.reference_joint_velocity_reward_coef = reference_joint_velocity_reward_coef
        self.reference_root_velocity_reward_coef = reference_root_velocity_reward_coef
        self.reference_foot_position_reward_coef = reference_foot_position_reward_coef
        self.forward_velocity_reward_coef = forward_velocity_reward_coef
        self.forward_velocity_tracking_sigma = forward_velocity_tracking_sigma
        self.forward_progress_reward_coef = forward_progress_reward_coef
        self.forward_velocity_deficit_penalty_coef = forward_velocity_deficit_penalty_coef
        self.forward_velocity_excess_penalty_coef = forward_velocity_excess_penalty_coef
        self.foot_vel_reward_coef, self.foot_vel_tracking_sigma = foot_vel_reward_coef, foot_vel_tracking_sigma
        self.stance_foot_reward_coef, self.stance_foot_vel_sigma = stance_foot_reward_coef, stance_foot_vel_sigma
        self.contact_reward_coef, self.missed_contact_penalty_coef = contact_reward_coef, missed_contact_penalty_coef
        self.distal_joint_vel_sigma, self.symmetry_reward_coef = distal_joint_vel_sigma, symmetry_reward_coef
        self.symmetry_foot_pos_sigma, self.symmetry_balance_sigma = symmetry_foot_pos_sigma, symmetry_balance_sigma
        self.symmetry_ema_decay, self.symmetry_foot_weight = symmetry_ema_decay, symmetry_foot_weight
        self.symmetry_contact_weight, self.symmetry_action_weight = symmetry_contact_weight, symmetry_action_weight
        self.torque_penalty_coef, self.action_rate_penalty_coef = torque_penalty_coef, action_rate_penalty_coef
        self.distal_action_rate_penalty_coef, self.fall_penalty = distal_action_rate_penalty_coef, fall_penalty
        names = [f"{joint}_{side}" for side in ("r", "l")
                 for joint in ("hip_flexion", "hip_adduction", "hip_rotation",
                               "knee_angle", "ankle_angle", "subtalar_angle", "mtp_angle")]
        joint_ids = [env.model.joint(name).id for name in names]
        self.qpos_indices = env.model.jnt_qposadr[joint_ids].copy()
        self.qvel_indices = env.model.jnt_dofadr[joint_ids].copy()
        self.joint_weights = np.asarray([
            1.35 if "knee" in name else 1.6 if "ankle" in name else
            0.8 if "subtalar" in name else 0.6 if "mtp" in name else 1.0
            for name in names])
        self.distal_indices = np.asarray([i for i, name in enumerate(names)
                                         if any(part in name for part in ("ankle", "subtalar", "mtp"))])
        self.pelvis_id = env.model.body("pelvis").id
        self.foot_body_ids = np.asarray([env.model.body(name).id
                                        for name in ("foot_r", "toe_r", "foot_l", "toe_l")])
        # Original mesh centers define the same four tracking points as Teacher.
        # Ground contacts use the actual colliders of those bodies, including boxes.
        self.point_geom_ids = env.model.body_geomadr[self.foot_body_ids].copy()
        actuator_names = [env.model.actuator(i).name for i in range(env.model.nu)]
        self.side_actions = [np.asarray([i for i, name in enumerate(actuator_names) if f"_{side}" in name])
                             for side in ("r", "l")]
        self.distal_actions = np.asarray([i for i, name in enumerate(actuator_names) if "ankle" in name])

    def foot_positions(self, data):
        world = data.geom_xpos[self.point_geom_ids]
        rotation = data.xmat[self.pelvis_id].reshape((3, 3))
        return (world-data.xpos[self.pelvis_id]) @ rotation, world

    def initialize_reference(self, env):
        qpos, qvel = np.asarray(env.th.traj.data.qpos), np.asarray(env.th.traj.data.qvel)
        data = mujoco.MjData(env.model)
        feet, tendon_commands = [], []
        for q, v in zip(qpos, qvel):
            data.qpos[:], data.qvel[:] = q, v
            mujoco.mj_forward(env.model, data)
            local, _ = self.foot_positions(data)
            feet.append(local.copy())
            tendon_commands.append(np.clip(data.actuator_length, *env.model.actuator_ctrlrange.T))
        low, high = env.model.actuator_ctrlrange.T
        self.reference_tendon_commands = ((np.asarray(tendon_commands)-(high+low)/2)/((high-low)/2)).astype(np.float32)
        self.reference_feet = np.asarray(feet, dtype=np.float32)
        if env.reference_audit["clips"][0]["loop"]:
            self.reference_foot_velocity = ((np.roll(self.reference_feet, -1, axis=0)
                                             -np.roll(self.reference_feet, 1, axis=0))/(2*env.dt)).astype(np.float32)
        else:
            self.reference_foot_velocity = np.gradient(self.reference_feet, env.dt, axis=0).astype(np.float32)
        if env.reference_contacts is None:
            raise ValueError("LYTReferenceReward requires foot_contact labels in the reference archive")
        self.reference_contacts = env.reference_contacts.astype(np.float32)

    def init_state(self, env, key, model, data, backend):
        local, world = self.foot_positions(data)
        side_x = backend.mean(local.reshape((2, 2, 3))[:, :, 0], axis=1)
        return ReferenceRewardState(local, world, backend.zeros(model.nu), side_x, side_x,
                                    backend.zeros(2), backend.zeros(2), backend.zeros(2))

    def reset(self, env, model, data, carry, backend):
        return data, carry.replace(reward_state=self.init_state(env, carry.key, model, data, backend))

    def contacts(self, env, model, data, backend):
        pairs, distances, _ = contact_geometry(env, data, backend)
        bodies = backend.asarray(model.geom_bodyid)[backend.maximum(pairs, 0)]
        feet = backend.any(bodies[:, :, None] == backend.asarray(self.foot_body_ids), axis=1)
        terrain = backend.any(pairs[:, :, None] == backend.asarray(env.ground_geom_ids), axis=(1, 2))
        active = terrain & backend.all(pairs >= 0, axis=1) & (distances <= 0)
        return backend.any(feet & active[:, None], axis=0).astype(float)

    def symmetry(self, local, contact, action, state, backend):
        side_centers = backend.mean(local.reshape((2, 2, 3)), axis=1)
        minimum = backend.minimum(state.foot_x_min, side_centers[:, 0])
        maximum = backend.maximum(state.foot_x_max, side_centers[:, 0])
        decay = self.symmetry_ema_decay
        stride = decay*state.stride_ema+(1-decay)*(maximum-minimum)
        stride_score = backend.exp(-(stride[0]-stride[1])**2/self.symmetry_foot_pos_sigma**2)
        phase_score = backend.exp(-backend.sum(side_centers[:, 0])**2/self.symmetry_foot_pos_sigma**2)
        lateral = backend.exp(-backend.sum(side_centers[:, 1])**2/self.symmetry_balance_sigma**2)
        foot_score = 0.85*backend.minimum(stride_score, phase_score)+0.15*lateral
        contact_ema = decay*state.contact_ema+(1-decay)*contact
        contact_score = backend.exp(-(contact_ema[0]-contact_ema[1])**2/self.symmetry_balance_sigma**2)
        activity = backend.stack([backend.mean(action[indices]**2) for indices in self.side_actions])
        action_ema = decay*state.action_ema+(1-decay)*activity
        action_score = backend.exp(-(action_ema[0]-action_ema[1])**2/self.symmetry_balance_sigma**2)
        score = (self.symmetry_foot_weight*foot_score+self.symmetry_contact_weight*contact_score
                 +self.symmetry_action_weight*action_score)/(self.symmetry_foot_weight
                 +self.symmetry_contact_weight+self.symmetry_action_weight)
        return score, state.replace(foot_x_min=minimum, foot_x_max=maximum, stride_ema=stride,
                                     contact_ema=contact_ema, action_ema=action_ema)

    def tracking_targets(self, env, data, carry, ref, backend):
        forward_velocity = data.qvel[0]
        tracked_velocity = backend.clip(forward_velocity, *self.velocity_range)
        quat = data.qpos[3:7]/backend.linalg.norm(data.qpos[3:7])
        ref_quat = ref.qpos[3:7]/backend.linalg.norm(ref.qpos[3:7])
        angle = 2*backend.arccos(backend.clip(backend.abs(backend.sum(quat*ref_quat)), 0, 1))
        linear_error = data.qvel[:3]-backend.stack((tracked_velocity, ref.qvel[1], ref.qvel[2]))
        return angle, linear_error, data.qvel[3:6]-ref.qvel[3:6], (forward_velocity-tracked_velocity)**2, 1.0

    def reference_targets(self, env, carry, backend):
        ref = env.th.get_current_traj_data(carry, backend)
        index = carry.traj_state.subtraj_step_no
        return (ref, backend.asarray(self.reference_feet)[index],
                backend.asarray(self.reference_foot_velocity)[index],
                backend.asarray(self.reference_contacts)[index])

    def movement_targets(self, env, data, carry, ref, backend):
        forward = data.qvel[0]
        target = backend.clip(forward, *self.velocity_range)
        progress = backend.clip(forward/self.velocity_range[0], -1, 1)
        return forward, target, progress, self.forward_velocity_tracking_sigma

    def velocity_penalties(self, env, carry, forward, target, sigma, backend):
        return (backend.maximum((target-forward)/sigma, 0),
                backend.maximum((forward-target)/sigma, 0))

    def __call__(self, state, action, next_state, absorbing, info, env, model, data, carry, backend):
        previous = carry.reward_state
        ref, reference_feet, reference_foot_velocity, expected = self.reference_targets(env, carry, backend)
        local, world = self.foot_positions(data)
        velocity = (local-previous.foot_local)/env.dt
        world_velocity = (world-previous.foot_world)/env.dt
        geom_contact = self.contacts(env, model, data, backend).reshape((2, 2))
        contact = backend.max(geom_contact, axis=1)
        contact_match = backend.clip(1-backend.mean(backend.abs(contact-expected)), 0, 1)
        missed_contact = backend.mean(expected*(1-contact))
        angle, linear_error, angular_error, speed_error, reference_rate = self.tracking_targets(
            env, data, carry, ref, backend)
        orientation = backend.exp(-angle**2/0.35**2)
        height = backend.exp(-(data.qpos[2]-ref.qpos[2])**2/0.09**2)
        root_velocity = (0.65*backend.exp(-backend.mean(linear_error**2)/0.75**2)
                         +0.35*backend.exp(-backend.mean(angular_error**2)/1.5**2))
        forward, target, progress, speed_sigma = self.movement_targets(env, data, carry, ref, backend)
        speed = backend.exp(-speed_error/speed_sigma**2)
        stability = backend.sqrt(orientation*height)
        stable_progress = backend.minimum(progress, 0)+backend.maximum(progress, 0)*stability
        # Keep a speed-error signal outside the narrow exponential reward peak.
        deficit, excess = self.velocity_penalties(env, carry, forward, target, speed_sigma, backend)
        weights = backend.asarray(self.joint_weights)
        pose_error = backend.sum((data.qpos[self.qpos_indices]-ref.qpos[self.qpos_indices])**2*weights)/backend.sum(weights)
        joint_velocity_error = data.qvel[self.qvel_indices]-ref.qvel[self.qvel_indices]*reference_rate
        velocity_error = backend.sum(joint_velocity_error**2*weights)/backend.sum(weights)
        pose = 0.7*backend.exp(-pose_error/0.28**2)+0.3*backend.exp(-pose_error/0.1**2)
        foot = backend.exp(-backend.mean((local-reference_feet)**2)/0.075**2)
        swing_weights = backend.repeat(1-expected, 2)
        swing_scores = backend.exp(-backend.mean((velocity-reference_foot_velocity)**2,
                                                axis=1)/self.foot_vel_tracking_sigma**2)
        swing_count = backend.sum(swing_weights)
        swing = backend.where(swing_count > 1e-6, backend.sum(swing_scores*swing_weights)
                              /backend.maximum(swing_count, 1e-6), 0.0)
        stance_scores = backend.exp(-backend.sum(world_velocity[:, :2]**2, axis=1)
                                    /self.stance_foot_vel_sigma**2).reshape((2, 2))
        side_scores = backend.sum(stance_scores*geom_contact, axis=1)/backend.maximum(backend.sum(geom_contact, axis=1), 1e-6)
        stance_weights = backend.maximum(contact, expected)
        stance_count = backend.sum(stance_weights)
        stance = backend.where(stance_count > 1e-6, backend.sum(side_scores*stance_weights)
                               /backend.maximum(stance_count, 1e-6), 1.0)
        clipped_action = backend.clip(action, -1, 1)
        symmetry, updated = self.symmetry(local, contact, clipped_action, previous, backend)
        action_delta = clipped_action-previous.previous_action
        reward = (0.05+self.reference_joint_position_reward_coef*pose
                  +self.reference_joint_velocity_reward_coef*backend.exp(-velocity_error/4.0**2)
                  +0.75*height+0.9*orientation+self.reference_root_velocity_reward_coef*root_velocity
                  +self.forward_velocity_reward_coef*speed*stability
                  +self.forward_progress_reward_coef*stable_progress
                  -self.forward_velocity_deficit_penalty_coef*deficit
                  -self.forward_velocity_excess_penalty_coef*excess
                  +self.reference_foot_position_reward_coef*foot+self.foot_vel_reward_coef*swing
                  +self.stance_foot_reward_coef*stance
                  +self.contact_reward_coef*contact_match
                  +0.45*backend.exp(-backend.mean(joint_velocity_error[self.distal_indices]**2)/self.distal_joint_vel_sigma**2)
                  +self.symmetry_reward_coef*symmetry
                  -self.torque_penalty_coef*backend.mean(data.qfrc_actuator[self.qvel_indices]**2)
                  -self.action_rate_penalty_coef*backend.mean(action_delta**2)
                  -self.distal_action_rate_penalty_coef*backend.mean(action_delta[self.distal_actions]**2)
                  -self.missed_contact_penalty_coef*missed_contact
                  -self.foot_impact_penalty_coef*foot_impact_penalty(
                      foot_force_ratio(env, data, carry, backend), backend))
        # Match the Teacher: retain dense pose/limb feedback and deduct the
        # fall cost. Contact mismatch does not switch off locomotion rewards.
        fallen = env._terminal_state_handler.health_failed(env, data, backend, carry)
        invalid = (~backend.all(backend.isfinite(data.qpos)) | ~backend.all(backend.isfinite(data.qvel))
                   | ~backend.all(backend.isfinite(data.ctrl)) | ~backend.isfinite(reward))
        reward = backend.where(invalid, -self.fall_penalty, reward-self.fall_penalty*fallen)
        updated = updated.replace(foot_local=local, foot_world=world, previous_action=clipped_action)
        return reward, carry.replace(reward_state=updated)


LYTReferenceReward.register()
