#!/usr/bin/env python3
"""Check walking command setup."""
import os
import sys
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
import json
import jax

# Load the ONNX model
checkpoint = Path("runs/amp_command/1019-17:30/best.onnx")

from loco_mujoco.lytrobot.evaluate import load_evaluation_policy
config, apply, contract = load_evaluation_policy(checkpoint)

print("=== Walking Commands Configuration ===")
if config.environment.get("walking_commands"):
    print("Walking commands ENABLED")
    wc = config.environment.walking_commands
    for key, value in wc.items():
        print(f"  {key}: {value}")
else:
    print("Walking commands: DISABLED")

print(f"\n=== Observation Contract ===")
if "walking_commands" in contract:
    print("Walking commands info in contract:")
    for key, value in contract["walking_commands"].items():
        print(f"  {key}: {value}")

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

print(f"\n=== Environment Walking State ===")
print(f"walking_commands: {env.walking_commands}")
print(f"manual_commands: {env.manual_commands}")

# Reset
obs = env.reset(jax.random.PRNGKey(0))

# Check the observation to see command values
print(f"\n=== Observation Analysis ===")
print(f"Observation shape: {obs.shape}")
print(f"Actor observation shape: {contract['actor_dim']}")

# The walking command should be in the observation
# Let's check what the sensor state contains
if hasattr(env._additional_carry.observation_states, 'sensors'):
    sensor_state = env._additional_carry.observation_states.sensors
    print(f"\nSensor state attributes: {dir(sensor_state)}")
    if hasattr(sensor_state, 'target_speed'):
        print(f"Target speed: {sensor_state.target_speed}")
    if hasattr(sensor_state, 'reward_speed'):
        print(f"Reward speed: {sensor_state.reward_speed}")
    if hasattr(sensor_state, 'reward_heading'):
        print(f"Reward heading: {sensor_state.reward_heading}")
    if hasattr(sensor_state, 'reward_yaw_rate'):
        print(f"Reward yaw rate: {sensor_state.reward_yaw_rate}")

# Print last few elements of observation (command is usually at the end of frames)
print(f"\n=== Observation Content (last 20 elements) ===")
print(obs[-20:])

# Try setting a specific walking command
if env.walking_commands is not None:
    print("\n=== Setting Walking Command ===")
    # Set forward velocity command
    new_obs = env.set_walking_command(1.0, 0.0, 0.0)
    print(f"After setting command (speed=1.0, heading=0, yaw_rate=0):")
    print(f"Last 20 elements: {new_obs[-20:]}")

env.stop()
