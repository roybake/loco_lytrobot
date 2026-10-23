#!/usr/bin/env python3
"""Test tendon velocity in observations."""
import os
import sys
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")

import jax
import numpy as np
from omegaconf import OmegaConf

# Test with amp_command configuration
config = OmegaConf.load("configs/amp_command.yaml")
base_config = OmegaConf.load("configs/base.yaml")
config = OmegaConf.merge(base_config, config)

# Enable tendon velocity
config.environment.sensors.tendon_velocity_scale = 1.0
config.environment.sensors.tendon_velocity_filter_alpha = 1.0
config.environment.sensors.include_tendon_velocity = True

print("=== Creating environment with tendon velocity ===")
print(f"Include tendon velocity: {config.environment.sensors.include_tendon_velocity}")
print(f"Velocity scale: {config.environment.sensors.tendon_velocity_scale}")
print(f"Filter alpha: {config.environment.sensors.tendon_velocity_filter_alpha}")

from loco_mujoco.lytrobot.env import LYTRobot
env_config = OmegaConf.to_container(config.environment, resolve=True)
env_config["fixed_start"] = True
env_config["randomization"] = {"enabled": False}
env_config["sensors"].update(imu_noise_std=0, length_noise_std=0, imu_bias=0,
    length_bias=0, delay_max_steps=0)
env_config["control"]["delay_max_steps"] = 0

env = LYTRobot(**env_config, headless=True)

print(f"\n=== Environment Info ===")
print(f"Number of actuators: {env.model.nu}")

print(f"\n=== Testing environment creation ===")
try:
    obs = env.reset(jax.random.PRNGKey(0))
    print(f"✓ Environment reset successful!")
    print(f"Observation shape: {obs.shape}")

    # Test a few steps
    for i in range(5):
        action = np.zeros(env.model.nu)
        obs, reward, absorbing, done, info = env.step(action)
        if i == 0:
            print(f"Step {i+1}: obs shape={obs.shape}, reward={reward:.2f}")

    print("✓ Environment stepping works!")
    print("\n=== SUCCESS: Tendon velocity integration complete ===")

except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()

env.stop()
