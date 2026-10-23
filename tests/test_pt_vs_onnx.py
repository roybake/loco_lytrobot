#!/usr/bin/env python3
"""Compare PT and ONNX models."""
import os
import sys
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
import jax

print("=== Testing both PT and ONNX models ===\n")

for model_type in ["best.pt", "best.onnx"]:
    checkpoint = Path(f"runs/amp_command/1019-17:30/{model_type}")

    print(f"--- Model: {model_type} ---")

    from loco_mujoco.lytrobot.evaluate import load_evaluation_policy
    config, apply, contract = load_evaluation_policy(checkpoint)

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

    # Reset
    obs = env.reset(jax.random.PRNGKey(0))
    obs = env.set_walking_command(1.0, 0.0, 0.0)

    if hasattr(apply, 'reset'):
        apply.reset(0)

    fell = False

    # Run simulation
    for step in range(200):
        action = apply(obs)
        obs, reward, absorbing, done, info = env.step(action)

        if step % 50 == 0:
            height = env._data.qpos[2]
            x_pos = env._data.qpos[0]
            x_vel = env._data.qvel[0]
            print(f"  Step {step:3d}: x={x_pos:.3f}m, vx={x_vel:.3f}m/s, h={height:.3f}m")

            if step == 0:
                print(f"  First action: {action[:4]}...")

        if absorbing:
            print(f"  -> Fell at step {step}")
            fell = True
            break

    final_x = env._data.qpos[0]
    final_height = env._data.qpos[2]

    print(f"  Final: distance={final_x:.3f}m, height={final_height:.3f}m, fell={fell}")

    if not fell and final_x > 1.5:
        print(f"  ✓ SUCCESS\n")
    else:
        print(f"  ✗ FAILED\n")

    env.stop()
