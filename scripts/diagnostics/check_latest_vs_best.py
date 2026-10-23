#!/usr/bin/env python3
"""Compare latest and best checkpoints."""
import os
import sys
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
import jax

print("=== Comparing best vs latest checkpoints ===\n")

for ckpt_name in ["best.onnx", "latest.onnx"]:
    checkpoint = Path(f"runs/amp_command/1019-17:30/{ckpt_name}")

    print(f"--- Checkpoint: {ckpt_name} ---")

    from loco_mujoco.lytrobot.evaluate import load_evaluation_policy
    config, apply, contract = load_evaluation_policy(checkpoint)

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

    obs = env.reset(jax.random.PRNGKey(0))
    obs = env.set_walking_command(1.0, 0.0, 0.0)

    if hasattr(apply, 'reset'):
        apply.reset(0)

    fell = False
    for step in range(200):
        action = apply(obs)
        obs, reward, absorbing, done, info = env.step(action)

        if step % 50 == 0:
            height = env._data.qpos[2]
            x_pos = env._data.qpos[0]
            x_vel = env._data.qvel[0]
            print(f"  Step {step:3d}: x={x_pos:.3f}m, vx={x_vel:.3f}m/s, h={height:.3f}m")

        if absorbing:
            fell = True
            break

    final_x = env._data.qpos[0]
    print(f"  Result: distance={final_x:.3f}m, fell={fell}\n")

    env.stop()
