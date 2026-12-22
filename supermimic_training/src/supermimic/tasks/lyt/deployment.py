import copy
import json
import shutil
from pathlib import Path

import torch
from torch import nn

from .config import ROOT
from .episode import slew_speed
from .policy import FORMAT, flat_policy_command
from .robot import IMUS, TendonSensors, build_model


class TendonController(nn.Module):
  def __init__(self, actor, robot, io):
    super().__init__()
    self.actor, self.cfg, self.io = actor, robot, io
    self.frame_width = io.frame_dim
    self.ramp = actor.policy_format == FORMAT
    self.state_width = (robot.history + 1) * self.frame_width + int(self.ramp)

  def forward(self, imu, tendon_lengths_m, command, reset, state_in):
    f = self.frame_width
    previous = state_in[:, :f]
    history = state_in[:, f : f * (1 + self.cfg.history)].reshape(
      -1, self.cfg.history, f
    )
    applied = torch.where(
      reset[:, None], self.io.rest_length, previous[:, -self.io.actuators :]
    )
    measurement = torch.cat(
      (imu.flatten(1) / self.io.imu_scale, self.io.normalize_lengths(tendon_lengths_m)),
      -1,
    )
    frame = self.io.frame(measurement, applied, previous, reset)
    history = torch.cat((history[:, 1:], frame[:, None]), 1)
    history = torch.where(reset[:, None, None], frame[:, None], history)

    if self.ramp:
      previous_speed = torch.where(reset, 0.0, state_in[:, -1])
      speed = slew_speed(previous_speed, command[:, 0], self.cfg)
      command = flat_policy_command(speed, command[:, 0], command[:, 2])
    target = self.actor.act(history, command)
    applied = self.io.applied(target, applied)
    # Save this measurement with the newly applied command for the next tick.
    previous = torch.cat((frame[:, : -self.io.actuators], applied), -1)
    state_out = torch.cat((previous, history.flatten(1)), -1)
    if self.ramp:
      state_out = torch.cat((state_out, speed[:, None]), -1)
    return self.io.lengths(applied), state_out


def export_controller(directory, actor, robot):
  directory = Path(directory)
  model = build_model(robot, detailed=True)
  io = TendonSensors(model, robot)
  controller = TendonController(copy.deepcopy(actor).cpu().eval(), robot, io).eval()
  lengths = io.lengths(io.rest_length)[None]
  inputs = (
    torch.zeros(1, len(IMUS), 6),
    lengths,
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
      "command",
      "reset",
      "state_in",
    ],
    output_names=["target_lengths_m", "state_out"],
    opset_version=18,
    dynamo=False,
  )
  manifest = {
    "format": "supermimic_tendon_controller_v2",
    "dt": robot.dt,
    "state_width": controller.state_width,
    "imu_names": list(IMUS),
    "actuator_names": [model.actuator(i).name for i in range(model.nu)],
    "tendon_names": list(io.tendon_names),
    "imu_units": ["m/s^2", "rad/s"],
    "imu_acceleration": "specific force including gravity, in each sensor's model frame",
    "command": ["walking_speed_mps", "turn_mode", "heading_error_rad"],
    "output_unit": "m",
    "control_ranges_m": model.actuator_ctrlrange.tolist(),
    "walking_speed_max": robot.walking_speed[1],
    "walking_speed_min": robot.walking_speed[0],
  }
  (directory / "controller.json").write_text(json.dumps(manifest, indent=2) + "\n")
  runtime = ROOT / "deploy.py"
  if runtime.parent != directory.resolve():
    shutil.copy2(runtime, directory / runtime.name)
