#!/usr/bin/env python3
"""Compare observations with and without tendon velocity."""
import os
import sys
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")

import jax
import numpy as np
from omegaconf import OmegaConf

def test_config(include_velocity, name):
    config = OmegaConf.load("configs/amp_command.yaml")
    base_config = OmegaConf.load("configs/base.yaml")
    config = OmegaConf.merge(base_config, config)

    config.environment.sensors.include_tendon_velocity = include_velocity
    if include_velocity:
        config.environment.sensors.tendon_velocity_scale = 1.0
        config.environment.sensors.tendon_velocity_filter_alpha = 1.0

    from loco_mujoco.lytrobot.env import LYTRobot
    env_config = OmegaConf.to_container(config.environment, resolve=True)
    env_config["fixed_start"] = True
    env_config["randomization"] = {"enabled": False}
    env_config["sensors"].update(imu_noise_std=0, length_noise_std=0, imu_bias=0,
        length_bias=0, delay_max_steps=0)
    env_config["control"]["delay_max_steps"] = 0

    env = LYTRobot(**env_config, headless=True)
    obs = env.reset(jax.random.PRNGKey(0))

    print(f"\n=== {name} ===")
    print(f"Include tendon velocity: {include_velocity}")
    print(f"Observation shape: {obs.shape}")
    print(f"Observation dim: {obs.shape[0]}")

    # Calculate expected dimensions
    history_steps = 5
    num_imus = 7
    num_actuators = 14
    command_dim = 6  # walking commands

    imu_dim = num_imus * 6
    tendon_dim = num_actuators
    velocity_dim = num_actuators if include_velocity else 0
    action_dim = num_actuators

    frame_dim = imu_dim + tendon_dim + velocity_dim + action_dim + command_dim
    expected_total = history_steps * frame_dim

    print(f"\n  Frame breakdown:")
    print(f"    IMU: {imu_dim}")
    print(f"    Tendon lengths: {tendon_dim}")
    print(f"    Tendon velocity: {velocity_dim}")
    print(f"    Last action: {action_dim}")
    print(f"    Command: {command_dim}")
    print(f"    Frame total: {frame_dim}")
    print(f"  Expected total (5 frames): {expected_total}")

    if obs.shape[0] == expected_total:
        print(f"  ✓ Dimensions match!")
    else:
        print(f"  ⚠ Mismatch: expected {expected_total}, got {obs.shape[0]}")
        print(f"    Difference: {obs.shape[0] - expected_total}")

    env.stop()
    return obs.shape[0]

print("=" * 60)
print("Comparing observations WITH and WITHOUT tendon velocity")
print("=" * 60)

dim_without = test_config(False, "WITHOUT tendon velocity")
dim_with = test_config(True, "WITH tendon velocity")

print(f"\n=== Summary ===")
print(f"Observation dimension WITHOUT tendon velocity: {dim_without}")
print(f"Observation dimension WITH tendon velocity: {dim_with}")
print(f"Difference: {dim_with - dim_without} (should be {5 * 14} = 70 for 5 frames * 14 actuators)")

if dim_with - dim_without == 5 * 14:
    print("✓ SUCCESS: Tendon velocity correctly added to observations!")
else:
    print("⚠ WARNING: Dimension difference doesn't match expected value")
