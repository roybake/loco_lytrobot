"""Orin controller runtime: NumPy and ONNX Runtime only; no simulator required."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


class TendonController:
  """Consume calibrated sensor samples and return target tendon lengths in metres."""

  def __init__(self, directory, providers=None):
    directory = Path(directory)
    self.manifest = json.loads((directory / "controller.json").read_text())
    if self.manifest["format"] != "supermimic_tendon_controller_v2":
      raise ValueError("Unsupported tendon controller format")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    self.session = ort.InferenceSession(
      str(directory / "controller.onnx"),
      sess_options=options,
      providers=providers or ["CPUExecutionProvider"],
    )
    self.dt = self.manifest["dt"]
    self.imu_names = tuple(self.manifest["imu_names"])
    self.actuator_names = tuple(self.manifest["actuator_names"])
    self.reset()

  def reset(self):
    self.state = np.zeros((1, self.manifest["state_width"]), dtype=np.float32)
    self.initializing = True

  def step(
    self, imu, tendon_lengths_m, speed=0.0, turning=False, heading_error_rad=0.0
  ):
    """Remaining yaw is target heading minus measured pelvis heading (left positive)."""
    imu = np.asarray(imu, dtype=np.float32)
    lengths = np.asarray(tendon_lengths_m, dtype=np.float32)
    if imu.shape != (len(self.imu_names), 6) or lengths.shape != (
      len(self.actuator_names),
    ):
      raise ValueError("Expected IMU [7,6] and tendon lengths [14]")
    if not all(
      np.isfinite(value).all() for value in (imu, lengths, [speed, heading_error_rad])
    ):
      raise ValueError("Sensor samples and commands must be finite")
    if (
      speed != 0
      and not self.manifest["walking_speed_min"]
      <= speed
      <= self.manifest["walking_speed_max"]
    ):
      raise ValueError("Straight speed is outside the trained range")
    error = (
      np.arctan2(np.sin(heading_error_rad), np.cos(heading_error_rad))
      if speed or turning
      else 0
    )
    command = np.asarray(
      [[0.0 if turning else speed, float(turning), error]], dtype=np.float32
    )
    target, state = self.session.run(
      None,
      {
        "imu": imu[None],
        "tendon_lengths_m": lengths[None],
        "command": command,
        "reset": np.asarray([self.initializing], dtype=bool),
        "state_in": self.state,
      },
    )
    if not np.isfinite(target).all() or not np.isfinite(state).all():
      raise RuntimeError("Controller produced nonfinite targets or state")
    self.state = state
    self.initializing = False
    return target[0]
