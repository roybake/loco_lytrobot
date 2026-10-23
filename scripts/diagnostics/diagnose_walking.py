#!/usr/bin/env python3
"""Diagnose why the robot cannot walk properly."""
import os
import sys
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
import json

# Load the ONNX model
checkpoint = Path("runs/amp_command/1019-17:30/best.onnx")

from loco_mujoco.lytrobot.evaluate import load_evaluation_policy
config, apply, contract = load_evaluation_policy(checkpoint)

print("=== Model Configuration ===")
print(f"Task: {config.environment.task}")
print(f"Control mode: {contract.get('control_mode', 'unknown')}")
print(f"Control smoothing: {config.environment.control.get('smoothing', 'N/A')}")
print(f"Control ranges: {contract['control_ranges'][:2]}...")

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

print("\n=== Environment Setup ===")
print(f"Control function type: {type(env._control_func).__name__}")
print(f"Control function mode: {env._control_func.mode}")
print(f"Smoothing: {env._control_func.smoothing}")

# Check the control function normalization
ctrl = env._control_func
print(f"\n=== Control Function Parameters ===")
print(f"norm_act_mean: {ctrl.norm_act_mean[:4]}...")
print(f"norm_act_delta: {ctrl.norm_act_delta[:4]}...")

# Reset and get initial state
import jax
obs = env.reset(jax.random.PRNGKey(0))
initial_qpos = env._data.qpos.copy()
initial_height = env._data.qpos[2]

print(f"\n=== Initial State ===")
print(f"Robot height: {initial_height:.4f}")
print(f"Robot position: {env._data.qpos[:3]}")

# Run simulation for 100 steps
print("\n=== Running 100 steps ===")
for step in range(100):
    # Get action from policy
    raw_action = apply(obs)

    # Step environment
    obs, reward, absorbing, done, info = env.step(raw_action)

    if step % 10 == 0:
        height = env._data.qpos[2]
        x_pos = env._data.qpos[0]
        x_vel = env._data.qvel[0]
        print(f"Step {step:3d}: height={height:.4f}, x={x_pos:.4f}, vx={x_vel:.4f}, "
              f"reward={reward:.4f}, absorbing={absorbing}")

        # Show action stats
        if step == 0:
            print(f"  First action: {raw_action[:4]}...")
            print(f"  Action range: [{raw_action.min():.4f}, {raw_action.max():.4f}]")

            # Check what the control function actually applies
            print(f"  Applied ctrl: {env._data.ctrl[:4]}...")
            print(f"  Tendon lengths: {env._data.ten_length[ctrl.tendon_ids[:4]]}...")

    if absorbing:
        print(f"  -> Robot fell at step {step}!")
        break

final_height = env._data.qpos[2]
final_x = env._data.qpos[0]
distance = final_x - initial_qpos[0]

print(f"\n=== Final State ===")
print(f"Distance traveled: {distance:.4f} m")
print(f"Final height: {final_height:.4f} m (initial: {initial_height:.4f})")
print(f"Final position: {env._data.qpos[:3]}")

if distance < 0.1:
    print("\n⚠ WARNING: Robot barely moved - likely standing in place")
if absorbing:
    print("⚠ WARNING: Robot fell during simulation")

env.stop()
