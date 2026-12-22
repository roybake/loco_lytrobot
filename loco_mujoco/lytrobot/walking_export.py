"""Export one tick of reference walking with all recurrent state on the interface."""
import hashlib
import json

import numpy as np
import torch
from torch import nn

from .components import filter_tendon_action, sensor_frame, tendon_velocity_from_lengths
from .reference_walking import reference_walking_policy_command, walking_phase_step
from .walking import STANDING_TRANSITION_SPEED, slew_walking_command


class _TorchOps:
    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def asarray(value):
        return value if isinstance(value, torch.Tensor) else torch.as_tensor(value, dtype=torch.float32)

    @staticmethod
    def astype(value, dtype):
        return value.long()

    @staticmethod
    def take(table, index, axis):
        return table.index_select(axis, index.reshape(1)).squeeze(axis)


_ops = _TorchOps()


class ReferenceWalkingController(nn.Module):
    def __init__(self, actor, contract, reference):
        super().__init__()
        self.actor = actor
        self.walking = contract["walking_commands"]
        self.dt = contract["dt"]
        self.smoothing = contract["control_smoothing"]
        self.use_tendon_velocity = contract["include_tendon_velocity"]
        self.velocity_scale = contract["tendon_velocity_scale"]
        self.velocity_alpha = contract["tendon_velocity_filter_alpha"]
        self.imu_count = len(contract["imu_names"])
        self.history_steps, self.frame_dim = contract["history_steps"], contract["frame_dim"]
        low, high = np.asarray(contract["control_ranges"], dtype=np.float32).T
        self.nu = len(low)
        self.state_dim = 6+3*self.nu+self.history_steps*self.frame_dim
        for name, value in (
                ("low", low), ("high", high), ("reference", reference),
                ("length_rates", contract["max_length_rate_m_s"]),
                ("residual_scale", contract["residual_scale_m"]), ("stop_phases", self.walking["stop_phases"])):
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32))

    def forward(self, imu, lengths, root_heading, target_speed, target_turn, reset, state_in):
        walking, dt = self.walking, self.dt
        phase, blend, speed, turn, heading, stand = state_in[:6].unbind()
        previous, velocity, applied = state_in[6:6+3*self.nu].reshape(3, self.nu).unbind()
        history = state_in[6+3*self.nu:].reshape(self.history_steps, self.frame_dim)
        zero = torch.zeros_like(speed)
        mid, half = (self.high+self.low)/2, (self.high-self.low)/2

        phase = torch.where(reset, walking["walking_start_phase"], phase)
        blend = torch.where(reset, 0.0 if walking["initial_stand_steps"] else 1.0, blend)
        heading = torch.where(reset, root_heading, heading)
        stand = torch.where(reset, walking["initial_stand_steps"], stand)
        applied = torch.where(reset, torch.clamp((lengths-mid)/half, -1, 1), applied)
        standing = stand > 0
        speed = torch.where(reset | standing, zero, speed)
        turn = torch.where(reset | standing, zero, turn)
        maximum = walking["max_yaw_rate_rad_s"]
        minimum_speed, maximum_speed = walking["walking_speed_range_m_s"]
        goal_turn = torch.clamp(target_turn, -maximum, maximum)
        goal_speed = torch.where((target_speed > 0) | (goal_turn != 0),
                                 torch.clamp(target_speed, minimum_speed, maximum_speed), zero)
        goal_speed = torch.where(standing, zero, goal_speed)
        goal_turn = torch.where(standing, zero, goal_turn)
        acceleration = walking["acceleration_m_s2"]
        speed, turn, goal_speed = slew_walking_command(
            speed, turn, goal_speed, goal_turn, walking["max_turn_speed_m_s"], maximum,
            acceleration*dt, walking["yaw_acceleration_rad_s2"]*dt, _ops, start_speed=minimum_speed)

        if walking["walk_transition_enabled"]:
            phase = torch.where((blend <= 0) & (speed > 0), walking["walking_start_phase"], phase)
        else:
            blend = torch.ones_like(blend)
        frames = walking["gait_frames"]
        step = walking_phase_step(speed, turn, goal_speed, phase, blend, walking["reference_speed_m_s"],
                                  walking["turn_radius_m"], acceleration, dt, self.stop_phases, frames, _ops)
        command = reference_walking_policy_command(
            speed, turn, heading-root_heading, phase, step, self.reference,
            STANDING_TRANSITION_SPEED, walking["turn_radius_m"], self.low, self.high, _ops, blend=blend)
        velocity = tendon_velocity_from_lengths(lengths, previous, velocity, ~reset, dt,
                                                self.velocity_scale, self.velocity_alpha, _ops)
        frame = sensor_frame(imu, lengths, applied, command, self.low, self.high, _ops,
                             tendon_velocity=velocity/self.velocity_scale if self.use_tendon_velocity else None)
        history = torch.where(reset, frame.expand_as(history), torch.cat((history[1:], frame[None]), dim=0))
        residue = self.actor(history.flatten())
        baseline = command[-self.nu:]*half+mid
        request = torch.clamp((baseline+residue*self.residual_scale-mid)/half, -1, 1)
        applied = filter_tendon_action(request, applied, self.smoothing, self.length_rates, dt, half, _ops)

        phase = (phase+step) % frames
        if walking["walk_transition_enabled"]:
            delta = dt/walking["walk_transition_time_s"]
            blend = torch.clamp(blend+torch.clamp((speed > 0).to(blend.dtype)-blend, -delta, delta), 0, 1)
        heading = (heading+turn*dt+np.pi) % (2*np.pi)-np.pi
        scalars = torch.stack((phase, blend, speed, turn, heading, torch.clamp(stand-1, min=0)))
        state_out = torch.cat((scalars, lengths, velocity, applied, history.flatten()))
        return torch.clamp(mid+half*applied, self.low, self.high), state_out


def write_controller_onnx(path, actor, contract, reference):
    import onnx

    if contract["control_mode"] != "reference_length_residual" or "walking_commands" not in contract:
        raise ValueError("Controller ONNX requires a reference walking actor")
    reference = np.asarray(reference, dtype="<f4")
    if hashlib.sha256(reference.tobytes()).hexdigest() != contract["reference_commands_sha256"]:
        raise ValueError("Reference tendon table differs from the actor's trained table")
    controller = ReferenceWalkingController(actor, contract, reference).eval()
    zero = torch.zeros(())
    inputs = (torch.zeros(controller.imu_count, 6), (controller.low+controller.high)/2,
              zero, zero, zero, torch.tensor(True), torch.zeros(controller.state_dim))
    with torch.no_grad():
        torch.onnx.export(controller, inputs, str(path), opset_version=17, dynamo=False,
                          input_names=["imu", "tendon_lengths_m", "root_heading_rad", "target_speed_m_s",
                                       "target_yaw_rate_rad_s", "reset", "state_in"],
                          output_names=["target_lengths_m", "state_out"])
    model = onnx.load(path)
    onnx.helper.set_model_props(model, {
        "format": "lytrobot_reference_walking_controller_v1",
        "observation_contract": json.dumps(contract),
        "state_dim": str(controller.state_dim),
    })
    onnx.checker.check_model(model)
    onnx.save_model(model, path, save_as_external_data=False)
