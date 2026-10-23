#!/usr/bin/env python3
"""Debug observation and command content."""
import os
import sys
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
import jax
import json

checkpoint = Path("runs/amp_command/1019-17:30/best.onnx")

from loco_mujoco.lytrobot.evaluate import load_evaluation_policy
config, apply, contract = load_evaluation_policy(checkpoint)

print("=== Walking Command Info ===")
wc_info = contract.get("walking_commands", {})
print(f"Frame command: {wc_info.get('frame_command', [])}")
print(f"Speed range: {wc_info.get('speed_range_m_s', [])}")
print(f"Reference speed: {wc_info.get('reference_speed_m_s', 0)}")

# Create environment
from loco_mujoco.lytrobot.env import LYTRobot
env_config = OmegaConf.to_container(config.environment, resolve=True)
env_config["fixed_start"] = True
env_config["randomization"] = {"enabled": False}
env_config["sensors"].update(imu_noise_std=0, length_noise_std=0, imu_bias=0,
    length_bias=0, delay_max_steps=0)
env_config["control"]["delay_max_steps"] = 0
env_config.setdefault("terrain", {})["types"] = ["flat"]

env = LYTRobot(**env_config, headless=True)
env.manual_commands = True

# Reset and check observation
obs = env.reset(jax.random.PRNGKey(0))

print(f"\n=== Initial Observation (before command) ===")
print(f"Observation shape: {obs.shape}")

# Check the sensor frame structure
sensor_obs = env.obs_container.observation_types[0]  # Should be LYTWalkingSensors
print(f"Sensor type: {type(sensor_obs).__name__}")
print(f"Sensor history steps: {sensor_obs.history_steps}")
print(f"Sensor frame dim: {sensor_obs.frame_dim}")

# Extract command from last frame
frame_start = (sensor_obs.history_steps - 1) * sensor_obs.frame_dim
command_frame = obs[frame_start:frame_start + sensor_obs.frame_dim]
print(f"\nLast sensor frame (first 20): {command_frame[:20]}")
print(f"Last sensor frame (last 10): {command_frame[-10:]}")

# Now set a command
print("\n=== Setting command: speed=1.0, heading=0, yaw_rate=0 ===")
obs = env.set_walking_command(1.0, 0.0, 0.0)

# Check updated observation
frame_start = (sensor_obs.history_steps - 1) * sensor_obs.frame_dim
command_frame = obs[frame_start:frame_start + sensor_obs.frame_dim]
print(f"Last sensor frame (first 20): {command_frame[:20]}")
print(f"Last sensor frame (last 10): {command_frame[-10:]}")

# The command should be at the end of each frame
# Format: [IMU data..., tendon lengths..., last_action..., command...]
# Command format from contract: ['speed/3', 'yaw_rate_rad_s', 'sin(heading_error)', 'cos(heading_error)', 'sin(gait_phase)', 'cos(gait_phase)']
print("\n=== Expected command encoding ===")
print(f"speed/3 = {1.0/3:.4f}")
print(f"yaw_rate = 0.0")
print(f"sin(heading_error) = sin(0) = 0.0")
print(f"cos(heading_error) = cos(0) = 1.0")
print(f"gait_phase will vary")

env.stop()
