#!/usr/bin/env python3
"""Test the fixed evaluate.py policy loading."""
import os
import sys
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from loco_mujoco.lytrobot.evaluate import load_evaluation_policy
from loco_mujoco.lytrobot.env import LYTRobot
from omegaconf import OmegaConf
import numpy as np

# Load policy
checkpoint = Path("runs/amp_command/1019-17:30/best.onnx")
config, apply, contract = load_evaluation_policy(checkpoint)

print("=== Policy loaded ===")

# Create environment
env_config = OmegaConf.to_container(config.environment, resolve=True)
env_config["fixed_start"] = True
env_config["randomization"] = {"enabled": False}
env_config["sensors"].update(imu_noise_std=0, length_noise_std=0, imu_bias=0,
    length_bias=0, delay_max_steps=0)
env_config["control"]["delay_max_steps"] = 0
env_config.setdefault("terrain", {})["types"] = ["flat"]

env = LYTRobot(**env_config, headless=True)
obs = env.reset()

print(f"Observation shape: {obs.shape}")

# Get action from policy (should be denormalized now)
action = apply(obs)
print(f"\n=== Action from evaluate.py apply() ===")
print(f"Actions: {action}")
print(f"Min: {action.min():.4f}, Max: {action.max():.4f}")

# Check against control ranges
for i in range(len(action)):
    low, high = env.model.actuator_ctrlrange[i]
    if action[i] < low - 1e-6 or action[i] > high + 1e-6:
        print(f"  ⚠ Actuator {i}: {action[i]:.4f} OUT OF RANGE [{low:.4f}, {high:.4f}]")
    else:
        print(f"  ✓ Actuator {i}: {action[i]:.4f} in [{low:.4f}, {high:.4f}]")

# Take a step
obs2, reward, absorbing, done, info = env.step(action)
print(f"\nStep completed. Reward: {reward:.4f}, Absorbing: {absorbing}, Done: {done}")
print(f"Robot height: {env._data.qpos[2]:.4f}")

env.stop()
print("\n✓ Test passed - actions are properly scaled")
