#!/usr/bin/env python3
"""Test with randomization enabled like training."""
import os
import sys
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
import jax

checkpoint = Path("runs/amp_command/1019-17:30/best.onnx")

from loco_mujoco.lytrobot.evaluate import load_evaluation_policy
config, apply, contract = load_evaluation_policy(checkpoint)

print("=== Testing with TRAINING settings (randomization ON) ===\n")

# Create environment WITH randomization (like training)
from loco_mujoco.lytrobot.env import LYTRobot
env_config = OmegaConf.to_container(config.environment, resolve=True)
env_config["fixed_start"] = True  # But keep fixed start for reproducibility

env = LYTRobot(**env_config, headless=True)
env.manual_commands = True

print(f"Randomization enabled: {env_config['randomization']['enabled']}")
print(f"Sensor noise: imu_noise={env_config['sensors']['imu_noise_std']}, length_noise={env_config['sensors']['length_noise_std']}")
print(f"Control smoothing: {env_config['control']['smoothing']}")
print(f"Control delay: {env_config['control']['delay_max_steps']}\n")

# Test multiple seeds
for seed in range(3):
    print(f"--- Seed {seed} ---")

    # Reset
    obs = env.reset(jax.random.PRNGKey(seed))
    obs = env.set_walking_command(1.0, 0.0, 0.0)

    if hasattr(apply, 'reset'):
        apply.reset(0)

    fell = False

    # Run simulation
    for step in range(300):
        action = apply(obs)
        obs, reward, absorbing, done, info = env.step(action)

        if step % 75 == 0:
            height = env._data.qpos[2]
            x_pos = env._data.qpos[0]
            x_vel = env._data.qvel[0]
            print(f"  Step {step:3d}: x={x_pos:.3f}m, vx={x_vel:.3f}m/s, h={height:.3f}m, r={reward:.2f}")

        if absorbing:
            print(f"  -> Fell at step {step}")
            fell = True
            break

    final_x = env._data.qpos[0]
    final_height = env._data.qpos[2]

    print(f"  Result: distance={final_x:.3f}m, height={final_height:.3f}m, fell={fell}")

    if not fell and final_x > 2.0:
        print(f"  ✓ SUCCESS")
    else:
        print(f"  ✗ FAILED")
    print()

env.stop()
