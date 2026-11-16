"""Physical dynamics, sensor reconstruction and reference-conditioned policies."""
import mujoco
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .contacts import foot_impact_penalty
from .supermimic_task import (tracking_reward, tracking_termination_errors, body_kinematics,
                              motion_reference, quaternion_yaw, supermimic_policy_command,
                              supermimic_phase_rate, supermimic_walk_blend)
from .walking import step_walking_targets, walking_turn_rate


def quat_mul(a, b):
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    return torch.cat((aw*bw-(av*bv).sum(-1, keepdim=True),
                      aw*bv+bw*av+torch.cross(av, bv, dim=-1)), -1)


def quat_inverse(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def quat_exp(vector):
    squared = vector.square().sum(-1, keepdim=True)
    angle = squared.clamp_min(1e-30).sqrt()
    factor = torch.where(squared < 1e-8, 0.5-squared/48, (angle/2).sin()/angle)
    real = torch.where(squared < 1e-8, 1-squared/8, (angle/2).cos())
    return torch.cat((real, factor*vector), -1)


def quat_log(q):
    q = torch.where(q[..., :1] < 0, -q, q)
    squared = q[..., 1:].square().sum(-1, keepdim=True)
    length = squared.clamp_min(1e-30).sqrt()
    angle = 2*torch.atan2(length, q[..., :1])
    factor = torch.where(squared < 1e-12, 2+angle.square()/12, angle/length)
    return q[..., 1:]*factor


def quat_matrix(q):
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), -1).reshape((*q.shape[:-1], 3, 3))


def heading_quat(q):
    w, x, y, z = q.unbind(-1)
    half = 0.5*torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    return torch.stack((half.cos(), half*0, half*0, half.sin()), -1)


def mlp(input_dim, hidden_dims, output_dim, *, zero_last=False, last_gain=None):
    layers = []
    previous = input_dim
    for width in hidden_dims:
        layers.extend((nn.Linear(previous, width), nn.SiLU()))
        previous = width
    last = nn.Linear(previous, output_dim)
    if zero_last:
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    elif last_gain is not None:
        nn.init.orthogonal_(last.weight, gain=last_gain)
        nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


class ReferenceSensorActor(nn.Module):
    def __init__(self, observation_dim, action_dim, hidden_layers, goal_dim,
                 latent_dim=32, **unused):
        super().__init__()
        self.encoder = mlp(goal_dim, hidden_layers, latent_dim)
        self.decoder = mlp(observation_dim+latent_dim, hidden_layers, action_dim, last_gain=0.01)
        self.goal_dim = goal_dim

    def forward(self, observations):
        latent = torch.tanh(self.encoder(observations[..., -self.goal_dim:]))
        return torch.tanh(self.decoder(torch.cat((latent, observations), -1)))


class PhysicalState(nn.Module):
    def __init__(self, model, dt):
        super().__init__()
        scalar = np.isin(model.jnt_type[1:], (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE))
        if model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE or not scalar.all():
            raise ValueError("SuperMimic expects one root free joint and scalar leg joints")
        self.nq, self.nv, self.nj, self.dt = model.nq, model.nv, model.nv-6, dt
        self.state_dim, self.delta_dim = model.nq+model.nv, 2*model.nv
        sliding = model.jnt_type[1:] == mujoco.mjtJoint.mjJNT_SLIDE
        arrays = {
            "joint_input_scale": np.where(sliding, 0.01, 1.0),
            "joint_velocity_scale": np.where(sliding, 0.05, 5.0),
            "joint_delta_velocity_scale": np.where(sliding, 0.02, 2.0),
            "joint_delta_position_scale": np.where(sliding, 0.001, 0.02),
            "joint_error_scale": np.where(sliding, 0.005, 0.1),
            "joint_velocity_error_scale": np.where(sliding, 0.05, 2.0),
        }
        for name, value in arrays.items():
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32))

    def split(self, state):
        return (state[..., :3], state[..., 3:7], state[..., 7:self.nq],
                state[..., self.nq:self.nq+3], state[..., self.nq+3:self.nq+6], state[..., self.nq+6:])

    def canonical(self, state):
        position, quat, joints, velocity, angular, joint_velocity = self.split(state)
        quat = F.normalize(quat, dim=-1)
        inverse_heading = quat_inverse(heading_quat(quat))
        rotation = quat_matrix(quat_mul(inverse_heading, quat))
        local_velocity = (quat_matrix(inverse_heading) @ velocity[..., None])[..., 0]
        return torch.cat((position[..., 2:3], rotation[..., :, :2].flatten(-2), local_velocity,
                          angular/2, joints/self.joint_input_scale, joint_velocity/self.joint_velocity_scale), -1)

    def integrate(self, state, delta):
        n = self.nj
        position, quat, joints, velocity, angular, joint_velocity = self.split(state)
        heading = quat_matrix(heading_quat(quat))
        dv, dw, dqd, dp, dr, dq = delta.split((3, 3, n, 3, 3, n), -1)
        velocity = velocity+(heading @ (0.3*dv)[..., None])[..., 0]
        angular = angular+0.5*dw
        joint_velocity = joint_velocity+self.joint_delta_velocity_scale*dqd
        position = position+self.dt*velocity+(heading @ (0.01*dp)[..., None])[..., 0]
        quat = F.normalize(quat_mul(quat, quat_exp(self.dt*angular+0.02*dr)), dim=-1)
        joints = joints+self.dt*joint_velocity+self.joint_delta_position_scale*dq
        return torch.cat((position, quat, joints, velocity, angular, joint_velocity), -1)

    def error(self, predicted, target):
        p, q, j, v, w, jd = self.split(predicted)
        rp, rq, rj, rv, rw, rjd = self.split(target)
        return torch.cat(((p-rp)/0.05, quat_log(quat_mul(quat_inverse(rq), q))/0.1,
            (v-rv)/0.5, w-rw, (j-rj)/self.joint_error_scale,
            (jd-rjd)/self.joint_velocity_error_scale), -1)


class Kinematics(nn.Module):
    def __init__(self, model, body_ids):
        super().__init__()
        self.parent = model.body_parentid.tolist()
        self.joints = [list(range(model.body_jntadr[i], model.body_jntadr[i]+model.body_jntnum[i]))
                       for i in range(model.nbody)]
        self.joint_types = model.jnt_type.tolist()
        self.qpos_indices, self.qvel_indices = model.jnt_qposadr.tolist(), model.jnt_dofadr.tolist()
        self.body_ids = body_ids.tolist()
        self.nq = model.nq
        for name, value in (("offsets", model.body_pos), ("body_quats", model.body_quat),
                            ("anchors", model.jnt_pos), ("axes", model.jnt_axis), ("reference", model.qpos0)):
            self.register_buffer(name, torch.tensor(value.copy(), dtype=torch.float32))

    def forward(self, state):
        return body_kinematics(state, self, torch)


class WalkingObjective(nn.Module):
    def __init__(self, env):
        super().__init__()
        reward = env._reward_function
        self.kinematics = Kinematics(env.model, reward.body_ids)
        self.dt, self.nq = env.dt, env.model.nq
        self.foot_impact_penalty_coef = reward.foot_impact_penalty_coef
        self.reference_speed, self.settings = env.reference_speed, env.walking_commands
        self.turn_radius = env.turn_radius
        self.start_phase = env.walking_start_phase
        self.feet = reward.foot_indices.tolist()
        self.joint_indices = reward.limit_qpos_indices.tolist()
        self.goal_dim = 6+env.model.nu
        low, high = env.model.actuator_ctrlrange.T
        for name, value in (("reference_states", reward.reference_states),
                            ("reference_speeds", env.reference_speeds),
                            ("standing_qpos", env.standing_qpos),
                            ("reference_commands", env.walking_reference_commands),
                            ("control_low", low), ("control_high", high),
                            ("soft_low", reward.soft_low), ("soft_high", reward.soft_high),
                            ("thresholds", env._terminal_state_handler.thresholds)):
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32))

    def reference(self, state, command):
        return motion_reference(self.reference_states, self.reference_speeds, self.standing_qpos,
                                command, state[..., :3], self.turn_radius, self.nq, torch)

    def reward(self, state, action, previous_action, command, force_ratio):
        reference = self.kinematics(self.reference(state, command))
        reward = tracking_reward(self.kinematics(state), reference, state[..., self.joint_indices],
            action, previous_action, self.soft_low, self.soft_high, self.dt, torch)
        return reward-self.dt*self.foot_impact_penalty_coef*foot_impact_penalty(force_ratio, torch)

    def termination_errors(self, state, command):
        position, rotation, _, _ = self.kinematics(state)
        reference = self.kinematics(self.reference(state, command))
        return tracking_termination_errors(position, rotation, *reference[:2], self.feet, torch)

    def policy_command(self, state, command):
        phase, heading, speed, turn = command[..., :4].unbind(-1)
        error = heading-quaternion_yaw(state[..., 3:7], torch)
        return supermimic_policy_command(speed, turn, error, phase, command[..., 10], self.reference_speed,
            self.turn_radius, self.reference_commands, self.reference_speeds,
            self.control_low, self.control_high, torch)

    def transition_command(self, state, command):
        phase, heading, speed, turn = command[..., :4].unbind(-1)
        phase = (phase+supermimic_phase_rate(speed, turn, self.reference_speed, self.turn_radius, torch)
                 *command[..., 10]) % self.reference_states.shape[1]
        heading = heading+turn*self.dt
        heading = torch.atan2(heading.sin(), heading.cos())
        origin = torch.where((speed > 0)[..., None], state[..., :2], command[..., 8:10])
        return torch.cat((torch.stack((phase, heading, speed, turn), -1), command[..., 4:8], origin,
                          command[..., 10:11]), -1)

    def advance_command(self, transition):
        phase, heading, speed, turn, goal, goal_turn, remaining, stand = transition[..., :8].unbind(-1)
        blend = transition[..., 10]
        low, high = self.settings["walking_speed_range"]
        sample = torch.randint(0, (1 << 24)+1, speed.shape, device=speed.device).float()/(1 << 24)
        sampled_speed = (low+(high-low)*sample).clamp(low, high)
        choice = torch.rand_like(speed)
        sampled_speed = torch.where(choice < 0.2, 0.0,
            torch.where(choice < 0.3, low, torch.where(choice < 0.4, high, sampled_speed)))
        maximum = self.settings["max_yaw_rate"]
        choice = torch.rand_like(speed)
        sampled_turn = (2*torch.rand_like(speed)-1)*maximum
        sampled_turn = torch.where(choice < 0.4, 0.0,
            torch.where(choice < 0.5, -maximum, torch.where(choice < 0.6, maximum, sampled_turn)))
        sampled_turn = walking_turn_rate(sampled_speed, sampled_turn,
                                         self.settings["max_turn_speed"], maximum, torch)
        low, high = self.settings["resample_time"]
        duration = low+(high-low)*torch.rand_like(speed)
        speed, turn, goal, goal_turn, remaining = step_walking_targets(
            speed, turn, goal, goal_turn, remaining, stand, sampled_speed, sampled_turn,
            duration, self.settings, self.dt, torch)
        phase = torch.where((blend <= 0) & (speed > 0), self.start_phase, phase)
        blend = supermimic_walk_blend(blend, speed, self.dt, self.settings["walk_transition_time"], torch)
        return torch.cat((torch.stack((phase, heading, speed, turn, goal, goal_turn, remaining,
                                      (stand-1).clamp_min(0)), -1), transition[..., 8:10], blend[..., None]), -1)


class WorldModel(nn.Module):
    def __init__(self, spec, action_dim, context_dim, measurement_dim, hidden_dims, thresholds):
        super().__init__()
        self.spec = spec
        self.dynamics = mlp(spec.state_dim+2*action_dim+context_dim, hidden_dims, spec.delta_dim, zero_last=True)
        self.measurements = mlp(spec.state_dim+2*action_dim+context_dim, (256, 128), measurement_dim+2)
        self.termination = mlp(6, (64, 64), 1)
        self.register_buffer("thresholds", thresholds.clone())

    def step(self, state, action, applied, context):
        inputs = torch.cat((self.spec.canonical(state), action, applied, context), -1)
        with torch.autocast(state.device.type, dtype=torch.bfloat16, enabled=state.is_cuda):
            delta = self.dynamics(inputs).float()
            measurement = self.measurements(inputs).float()
        force_ratio = F.softplus(measurement[..., -2:])
        return self.spec.integrate(state, delta), measurement[..., :-2], force_ratio

    def termination_logits(self, errors):
        scaled = errors/self.thresholds
        return self.termination(torch.cat((scaled, scaled.abs()), -1)).squeeze(-1)
