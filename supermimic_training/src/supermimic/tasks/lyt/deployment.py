import copy
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import ROOT
from .episode import (
  AGE,
  HEADING,
  PHASE,
  SCHEDULE,
  STAND,
  ReferenceEpisode,
  WalkingEpisode,
)
from .robot import IMUS, TendonSensors, build_model


class WalkingReference(nn.Module):
  """The same reference calculations as training, with exportable CPU buffers."""

  tensor_names = (
    "cycle_joints",
    "cycle_quat",
    "root_offsets",
    "standing",
    "heights",
    "stop_phases",
    "tendon_lengths",
    "tendon_mid",
    "tendon_half",
    "velocity_offset",
    "state_scale",
  )
  scalar_names = (
    "period",
    "start_phase",
    "turn_radius",
    "reference_speed",
    "state_dim",
  )

  def __init__(self, cfg, data):
    super().__init__()
    self.cfg = cfg
    self.schedule_length = (int(data["state_dim"]) - SCHEDULE) // 3
    for name in self.scalar_names:
      value = data[name]
      setattr(self, name, value.item() if hasattr(value, "item") else value)
    for name in self.tensor_names:
      self.register_buffer(
        name, torch.as_tensor(data[name]).detach().cpu().float().clone()
      )

  @classmethod
  def save(cls, episode, path):
    np.savez(
      path,
      **{
        name: getattr(episode, name).detach().cpu().numpy() for name in cls.tensor_names
      },
      **{name: getattr(episode, name) for name in cls.scalar_names},
    )

  age = ReferenceEpisode.age
  age_index = AGE
  goal = ReferenceEpisode.goal
  control_baseline = ReferenceEpisode.control_baseline
  target = WalkingEpisode.target
  target_at = WalkingEpisode.target_at
  command = WalkingEpisode.command
  set_velocity = WalkingEpisode.set_velocity
  advance = WalkingEpisode.advance
  phase_step = WalkingEpisode.phase_step
  sample_table = WalkingEpisode.sample_table
  gait_pose = WalkingEpisode.gait_pose
  gait_rate = WalkingEpisode.gait_rate
  poses = WalkingEpisode.poses
  reference = WalkingEpisode.reference
  reference_lengths = WalkingEpisode.reference_lengths


class TendonController(nn.Module):
  def __init__(self, actor, reference, io):
    super().__init__()
    self.actor, self.reference, self.io = actor, reference, io
    self.cfg = reference.cfg
    self.command_width = reference.state_dim
    self.frame_width = io.frame_dim
    self.state_width = self.command_width + (self.cfg.history + 1) * self.frame_width

  def forward(
    self, imu, tendon_lengths_m, root_quaternion_wxyz, target_velocity, reset, state_in
  ):
    n, f = self.command_width, self.frame_width
    command = state_in[:, :n]
    previous = state_in[:, n : n + f]
    history = state_in[:, n + f :].reshape(-1, self.cfg.history, f)
    quat = torch.nn.functional.normalize(root_quaternion_wxyz, dim=-1)
    w, x, y, z = quat.unbind(-1)
    heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    initial = torch.zeros_like(command)
    initial[:, HEADING] = heading
    initial[:, STAND] = np.ceil(self.cfg.stand_seconds / self.cfg.dt)
    initial[:, PHASE] = self.reference.start_phase
    command = torch.where(reset[:, None], initial, command)
    initial_applied = self.io.normalize_lengths(tendon_lengths_m).clamp(-1, 1)
    applied = torch.where(
      reset[:, None], initial_applied, previous[:, -self.io.actuators :]
    )

    measurement = torch.cat(
      (imu.flatten(1) / self.io.imu_scale, self.io.normalize_lengths(tendon_lengths_m)),
      -1,
    )
    frame = self.io.frame(measurement, applied, previous, reset)
    history = torch.cat((history[:, 1:], frame[:, None]), 1)
    history = torch.where(reset[:, None, None], frame[:, None], history)

    velocity = self.reference.command(command)
    command = self.reference.set_velocity(command, velocity, target_velocity)
    root_pose = torch.cat((torch.zeros_like(quat[:, :3]), quat), -1)
    _, motion_goal = self.reference.goal(command, root_pose)
    target = self.actor.act(history, motion_goal, velocity)
    applied = self.io.applied(target, applied)
    # Save this measurement with the newly applied command for the next tick.
    previous = torch.cat((frame[:, : -self.io.actuators], applied), -1)
    command = self.reference.advance(command)
    state_out = torch.cat((command, previous, history.flatten(1)), -1)
    return self.io.lengths(applied), state_out


def export_controller(directory, actor, robot):
  directory = Path(directory)
  with np.load(directory / "control_reference.npz") as data:
    reference = WalkingReference(robot, data)
  model = build_model(robot)
  io = TendonSensors(model, robot)
  if not torch.equal(io.mid, reference.tendon_mid) or not torch.equal(
    io.half_range, reference.tendon_half
  ):
    raise ValueError("Robot tendon ranges differ from the trained reference")
  gain = actor.residual_gain.detach().cpu()
  if not torch.equal(gain, io.residual_scale / io.half_range):
    raise ValueError(
      "Robot actuator gains or force limits differ from the trained policy"
    )
  controller = TendonController(copy.deepcopy(actor).cpu().eval(), reference, io).eval()
  lengths = io.mid[None]
  inputs = (
    torch.zeros(1, len(IMUS), 6),
    lengths,
    torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
    torch.zeros(1, 3),
    torch.ones(1, dtype=torch.bool),
    torch.zeros(1, controller.state_width),
  )
  torch.onnx.export(
    controller,
    inputs,
    str(directory / "controller.onnx"),
    input_names=[
      "imu",
      "tendon_lengths_m",
      "root_quaternion_wxyz",
      "target_velocity",
      "reset",
      "state_in",
    ],
    output_names=["target_lengths_m", "state_out"],
    opset_version=18,
    dynamo=False,
  )
  manifest = {
    "format": "supermimic_tendon_controller_v1",
    "dt": robot.dt,
    "state_width": controller.state_width,
    "imu_names": list(IMUS),
    "actuator_names": [model.actuator(i).name for i in range(model.nu)],
    "imu_units": ["m/s^2", "rad/s"],
    "imu_acceleration": "specific force including gravity, in each sensor's model frame",
    "root_quaternion": "wxyz; pelvis-to-world rotation, z-up, same heading frame as reference",
    "control_mode": "reference_length_residual",
    "output_unit": "m",
    "control_ranges_m": model.actuator_ctrlrange.tolist(),
    "residual_scale_m": io.residual_scale.tolist(),
    "walking_speed_max": robot.walking_speed[1],
    "yaw_rate_max": robot.yaw_rate,
  }
  (directory / "controller.json").write_text(json.dumps(manifest, indent=2) + "\n")
  runtime = ROOT / "deploy.py"
  if runtime.parent != directory.resolve():
    shutil.copy2(runtime, directory / runtime.name)
