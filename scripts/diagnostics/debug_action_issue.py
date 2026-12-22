#!/usr/bin/env python3
"""Debug script to compare action scaling between training and evaluation."""
import json
import numpy as np
import onnxruntime as ort
from pathlib import Path
from omegaconf import OmegaConf
import sys
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

# Load the ONNX model
checkpoint = Path("runs/amp_command/1019-17:30/best.onnx")
session = ort.InferenceSession(str(checkpoint), providers=["CPUExecutionProvider"])
metadata = session.get_modelmeta().custom_metadata_map
config = OmegaConf.create(json.loads(metadata["config"]))

print("=== Configuration ===")
print(f"Task: {config.environment.task}")
print(f"Collision: {config.environment.collision}")
print(f"Control smoothing: {config.environment.control.get('smoothing', 0.5)}")

# Create an actual environment
from loco_mujoco.lytrobot.components import standing_tendon_lengths
from loco_mujoco.lytrobot.env import LYTRobot
env_config = OmegaConf.to_container(config.environment, resolve=True)
env_config["fixed_start"] = True
env_config["randomization"] = {"enabled": False}
env_config["sensors"].update(imu_noise_std=0, length_noise_std=0, imu_bias=0,
    length_bias=0, delay_max_steps=0)
env_config["control"]["delay_max_steps"] = 0
env_config.setdefault("terrain", {})["types"] = ["flat"]

print("\n=== Creating Environment ===")
env = LYTRobot(**env_config, headless=True)

print(f"Number of actuators: {env.model.nu}")

# Check the control function's normalization parameters
ctrl = env._control_func
print(f"\n=== Control Function Normalization ===")
print(f"norm_act_mean: {ctrl.norm_act_mean}")
print(f"norm_act_delta: {ctrl.norm_act_delta}")
print(f"Actuator control range from model:")
for i in range(env.model.nu):
    print(f"  Actuator {i}: [{env.model.actuator_ctrlrange[i, 0]:.4f}, {env.model.actuator_ctrlrange[i, 1]:.4f}]")

# Test with the environment's initial state
obs = env.reset()
print(f"\n=== Initial Observation ===")
print(f"Observation shape: {obs.shape}")
print(f"Observation min: {obs.min():.4f}, max: {obs.max():.4f}")

# Get actor indices
indices = np.asarray(json.loads(metadata["actor_indices"]), dtype=int)
inputs = np.asarray(obs, dtype=np.float32)[indices][None]

# Run inference
outputs = session.run(["actions"], {"observations": inputs})
normalized_actions = outputs[0][0]

print(f"\n=== Policy Output ===")
print(f"Normalized actions (from ONNX): {normalized_actions}")
print(f"Min: {normalized_actions.min():.4f}, Max: {normalized_actions.max():.4f}")

# Denormalize using control function's parameters
denormalized = standing_tendon_lengths(np.clip(normalized_actions, -1, 1), ctrl.action_offset, ctrl.action_scale)
print(f"\n=== Denormalized Actions ===")
print(f"Actions: {denormalized}")
print(f"Min: {denormalized.min():.4f}, Max: {denormalized.max():.4f}")

# Check if in valid range
for i in range(len(denormalized)):
    low, high = env.model.actuator_ctrlrange[i]
    if denormalized[i] < low - 1e-6 or denormalized[i] > high + 1e-6:
        print(f"  ⚠ Actuator {i}: {denormalized[i]:.4f} OUT OF RANGE [{low:.4f}, {high:.4f}]")
    else:
        print(f"  ✓ Actuator {i}: {denormalized[i]:.4f} in [{low:.4f}, {high:.4f}]")

# Compare with initial tendon lengths
print(f"\n=== Initial Tendon Lengths (for reference) ===")
tendon_ids = env.model.actuator_trnid[:, 0]
for i in range(env.model.nu):
    length = env._data.ten_length[tendon_ids[i]]
    print(f"  Tendon {i}: {length:.4f}")

env.stop()
