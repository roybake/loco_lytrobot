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
    if self.manifest["format"] != "supermimic_tendon_controller_v1":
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

  def step(self, imu, tendon_lengths_m, root_quaternion_wxyz, speed=0.0, turn=0.0):
    imu = np.asarray(imu, dtype=np.float32)
    lengths = np.asarray(tendon_lengths_m, dtype=np.float32)
    quat = np.asarray(root_quaternion_wxyz, dtype=np.float32)
    if (
      imu.shape != (len(self.imu_names), 6)
      or lengths.shape != (len(self.actuator_names),)
      or quat.shape != (4,)
    ):
      raise ValueError(
        "Expected IMU [7,6], tendon lengths [14], and pelvis quaternion [4]"
      )
    if not all(
      np.isfinite(value).all() for value in (imu, lengths, quat, [speed, turn])
    ):
      raise ValueError("Sensor samples and commands must be finite")
    norm = float(np.linalg.norm(quat))
    if norm < 1e-6:
      raise ValueError("Pelvis quaternion must have nonzero norm")
    if (
      not 0 <= speed <= self.manifest["walking_speed_max"]
      or abs(turn) > self.manifest["yaw_rate_max"]
    ):
      raise ValueError("Command exceeds the trained speed or yaw-rate range")
    target, state = self.session.run(
      None,
      {
        "imu": imu[None],
        "tendon_lengths_m": lengths[None],
        "root_quaternion_wxyz": (quat / norm)[None],
        "target_velocity": np.asarray([[speed, 0.0, turn]], dtype=np.float32),
        "reset": np.asarray([self.initializing], dtype=bool),
        "state_in": self.state,
      },
    )
    if not np.isfinite(target).all() or not np.isfinite(state).all():
      raise RuntimeError("Controller produced nonfinite targets or state")
    self.state = state
    self.initializing = False
    return target[0]
