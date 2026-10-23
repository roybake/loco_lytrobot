#!/usr/bin/env python3
"""Test script to verify action scaling is working correctly."""
import json
import numpy as np
import onnxruntime as ort
import mujoco
from pathlib import Path
from omegaconf import OmegaConf

# Load the ONNX model
checkpoint = Path("runs/amp_command/1019-17:30/best.onnx")
session = ort.InferenceSession(str(checkpoint), providers=["CPUExecutionProvider"])

# Get metadata
metadata = session.get_modelmeta().custom_metadata_map
config = OmegaConf.create(json.loads(metadata["config"]))

# Load the robot model to get action ranges
from loco_mujoco.lytrobot.model import build_spec, ROBOT_ROOT
robot_root = Path(config.environment.get("robot_dir", ROBOT_ROOT))
spec = build_spec(config.environment.task,
                 config.environment.get("collision", "box"),
                 config.environment.get("terrain"),
                 robot_root)
model_xml = spec.to_xml()
temp_model = mujoco.MjModel.from_xml_string(model_xml)

action_mean = (temp_model.actuator_ctrlrange[:, 0] + temp_model.actuator_ctrlrange[:, 1]) / 2
action_delta = (temp_model.actuator_ctrlrange[:, 1] - temp_model.actuator_ctrlrange[:, 0]) / 2

print("Action denormalization parameters:")
print(f"Mean: {action_mean}")
print(f"Delta: {action_delta}")
print(f"Range: [{temp_model.actuator_ctrlrange[:, 0]}, {temp_model.actuator_ctrlrange[:, 1]}]")

# Test with a dummy observation
indices = np.asarray(json.loads(metadata["actor_indices"]), dtype=int)
print(f"\nActor indices: {indices}")
print(f"Number of observation features: {len(indices)}")

# Create a dummy observation (zeros)
dummy_obs = np.zeros(380, dtype=np.float32)
inputs = dummy_obs[indices][None]

# Run inference
outputs = session.run(["actions"], {"observations": inputs})
normalized_actions = outputs[0][0]

print(f"\nNormalized actions (should be in [-1, 1]): {normalized_actions}")
print(f"Min: {normalized_actions.min():.4f}, Max: {normalized_actions.max():.4f}")

# Denormalize
denormalized_actions = action_mean + np.clip(normalized_actions, -1, 1) * action_delta

print(f"\nDenormalized actions: {denormalized_actions}")
print(f"Min: {denormalized_actions.min():.4f}, Max: {denormalized_actions.max():.4f}")

# Check if denormalized actions are within valid range
in_range = ((denormalized_actions >= temp_model.actuator_ctrlrange[:, 0] - 1e-6) &
            (denormalized_actions <= temp_model.actuator_ctrlrange[:, 1] + 1e-6)).all()

print(f"\nActions within valid range: {in_range}")

if not in_range:
    print("WARNING: Some actions are out of range!")
    for i in range(len(denormalized_actions)):
        if (denormalized_actions[i] < temp_model.actuator_ctrlrange[i, 0] - 1e-6 or
            denormalized_actions[i] > temp_model.actuator_ctrlrange[i, 1] + 1e-6):
            print(f"  Actuator {i}: {denormalized_actions[i]:.4f} not in [{temp_model.actuator_ctrlrange[i, 0]:.4f}, {temp_model.actuator_ctrlrange[i, 1]:.4f}]")
else:
    print("✓ All actions are properly scaled and within valid ranges")
