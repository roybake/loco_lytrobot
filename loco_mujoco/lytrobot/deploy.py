"""Export PT/ONNX models or a standalone sensor-only NumPy runtime."""
import argparse
import json
import inspect
from pathlib import Path

import numpy as np


def export_actor(checkpoint, output, numpy_runtime=False):
    if numpy_runtime:
        return _export_numpy_actor(checkpoint, output)
    from loco_mujoco.algorithms import AMPJax, PPOJax
    from omegaconf import OmegaConf
    from .checkpoints import load_checkpoint, save_checkpoint
    from .env import LYTRobot
    from .train import observation_contract
    conf, state, metadata = load_checkpoint(checkpoint)
    config = OmegaConf.create(metadata.get("training_config", OmegaConf.to_container(conf.config, resolve=True)))
    algorithm = AMPJax if conf.config.algorithm == "amp" else PPOJax
    env = LYTRobot(**OmegaConf.to_container(conf.config.environment, resolve=True), headless=True)
    contract = observation_contract(env)
    if metadata.get("observation_contract") != contract:
        raise ValueError("Checkpoint robot/observation/action contract differs from the current model; "
                         "export a model trained with the current robot")
    output = Path(output).expanduser().resolve()
    save_checkpoint(output, "model", algorithm, conf, state, config,
                    contract, metadata)
    if env.task == "deepmimic":
        np.savez(output / "control_reference.npz", commands_m=env.reference_tendon_commands)
    (output / "control_contract.json").write_text(json.dumps({
        "mode": contract["control_mode"], "dt": env.dt,
        "control_ranges": contract["control_ranges"], "residual_scale_m": contract["residual_scale_m"],
        "reference_commands_sha256": contract["reference_commands_sha256"],
        "control": OmegaConf.to_container(config.environment.control, resolve=True),
    }, indent=2)+"\n")
    print(f"Exported model.pt, model.onnx and model_config.yaml to {output}")
    return output


def _export_numpy_actor(checkpoint, output):
    from .env import LYTRobot
    from .train import observation_contract
    from omegaconf import OmegaConf
    from .checkpoints import load_checkpoint

    conf, state, metadata = load_checkpoint(checkpoint)
    env = LYTRobot(**OmegaConf.to_container(conf.config.environment, resolve=True), headless=True)
    contract = observation_contract(env)
    if metadata.get("observation_contract") != contract:
        raise ValueError("Checkpoint robot/observation/action contract differs from the current model; "
                         "export a model trained with the current controller")
    if conf.config.experiment.activation != "tanh":
        raise ValueError("The NumPy export currently supports tanh policies")
    actor = state.train_state.params["FullyConnectedNet_0"]
    stats = state.train_state.run_stats["RunningMeanStd_0"]
    indices = np.asarray(contract["actor_indices"])
    arrays = {"mean": np.asarray(stats["mean"])[indices], "variance": np.asarray(stats["var"])[indices]}
    for i in range(len(conf.config.experiment.hidden_layers)+1):
        arrays[f"kernel_{i}"] = np.asarray(actor[f"Dense_{i}"]["kernel"])
        arrays[f"bias_{i}"] = np.asarray(actor[f"Dense_{i}"]["bias"])
    if env.task == "deepmimic":
        arrays["reference_commands_m"] = env.reference_tendon_commands
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "actor.npz", **arrays)
    sensor = env.obs_container["sensors"]
    manifest = {key: value for key, value in contract.items() if not key.endswith("indices") and key != "full_observation_dim"}
    manifest.update({"format": "lytrobot_numpy_actor_v2", "activation": "tanh", "layers": len(actor),
                     "frame_order": ["imu_accel_xyz_gyro_xyz_per_imu", "tendon_lengths", "previous_applied_action", "command"],
                     "history_order": "oldest_to_newest", "imu_units": ["m/s^2", "rad/s"],
                     "length_units": "m", "command": "target_speed/3, sin(2*pi*route_phase), cos(2*pi*route_phase); phase terms zero for AMP",
                     "control": OmegaConf.to_container(conf.config.environment.control, resolve=True),
                     "default_target_speed": float(conf.config.environment.target_speed),
                     "route_duration": float((env.th.len_trajectory(0)-1)*env.dt) if env.task == "deepmimic" else None,
                     "reference_source": env.reference_audit["clips"][0]["source"],
                     "sensor_noise_in_export": False, "imu_names": list(sensor.imu_names)})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "sensor_policy.py").write_text(
        '"""Standalone LYT inference runtime; requires NumPy only."""\n'
        'import json\nfrom pathlib import Path\nimport numpy as np\n\n'
        + inspect.getsource(SensorPolicy))
    print(f"Exported sensor-only actor to {output}")
    return output


class SensorPolicy:
    """Onboard interface; no simulator, joint encoders or terrain map required.

    IMU samples must match the model's site frames and the exported order.
    Call reset at a known route start for stairs; phase is an onboard clock.
    Outputs are commanded tendon lengths in metres, in actuator_names order.
    """
    def __init__(self, directory):
        directory = Path(directory)
        self.manifest = json.loads((directory / "manifest.json").read_text())
        with np.load(directory / "actor.npz", allow_pickle=False) as data:
            self.weights = {name: data[name].copy() for name in data.files}
        self.low, self.high = np.asarray(self.manifest["control_ranges"], dtype=np.float32).T
        self.mid, self.half = (self.high+self.low)/2, (self.high-self.low)/2
        self.control_mode = self.manifest["control_mode"]
        self.reference = self.weights.get("reference_commands_m")
        self.residual_scale = (np.asarray(self.manifest["residual_scale_m"], dtype=np.float32)
                               if self.control_mode == "reference_length_residual" else None)
        self.history = None
        self.applied = None
        self.elapsed = 0.0

    def reset(self, lengths, elapsed=0.0):
        lengths = np.asarray(lengths, dtype=np.float32)
        if lengths.shape != self.low.shape or not np.isfinite(lengths).all() or elapsed < 0:
            raise ValueError("reset requires finite tendon lengths in actuator order and elapsed >= 0")
        self.applied = np.clip((lengths-self.mid)/self.half, -1, 1)
        self.history = None
        self.elapsed = float(elapsed)

    def actor(self, history):
        x = np.asarray(history, dtype=np.float32).ravel()
        if x.shape != self.weights["mean"].shape:
            raise ValueError("Sensor history shape differs from the exported policy")
        x = (x-self.weights["mean"])/np.sqrt(self.weights["variance"]+1e-8)
        for i in range(self.manifest["layers"]):
            x = x @ self.weights[f"kernel_{i}"] + self.weights[f"bias_{i}"]
            if i+1 < self.manifest["layers"]:
                x = np.tanh(x)
        return x

    def step(self, imu, lengths, target_speed=None, elapsed=None):
        imu, lengths = np.asarray(imu, dtype=np.float32), np.asarray(lengths, dtype=np.float32)
        if imu.shape != (len(self.manifest["imu_names"]), 6) or lengths.shape != self.low.shape:
            raise ValueError("Expected IMU Nx6 (accel, gyro) and 14 tendon lengths")
        if not np.isfinite(imu).all() or not np.isfinite(lengths).all():
            raise ValueError("Sensor values must be finite")
        if self.applied is None:
            self.reset(lengths)
        target = self.manifest["default_target_speed"] if target_speed is None else float(target_speed)
        clock = self.elapsed if elapsed is None else float(elapsed)
        if not np.isfinite(target) or target < 0 or not np.isfinite(clock) or clock < 0:
            raise ValueError("Command speed and elapsed time must be finite and nonnegative")
        phase = 0.0 if self.manifest["task"] == "amp" else np.clip(clock/self.manifest["route_duration"], 0, 1)
        command = [target/3, np.sin(2*np.pi*phase), np.cos(2*np.pi*phase)] if self.manifest["task"] == "deepmimic" else [target/3, 0, 0]
        normalized_imu = imu / np.asarray([9.81, 9.81, 9.81, 10, 10, 10])
        frame = np.clip(np.concatenate((normalized_imu.ravel(), (lengths-self.mid)/self.half, self.applied, command)), -20, 20)
        if self.history is None:
            self.history = np.tile(frame, (self.manifest["history_steps"], 1))
        else:
            self.history = np.concatenate((self.history[1:], frame[None]), axis=0)
        requested = np.clip(self.actor(self.history), -1, 1)
        if self.control_mode == "reference_length_residual":
            step = min(int(round(clock/self.manifest["dt"]))+1, len(self.reference)-1)
            lengths = self.reference[step]+requested*self.residual_scale
            requested = np.clip((lengths-self.mid)/self.half, -1, 1)
        control = self.manifest["control"]
        filtered = self.applied+control["smoothing"]*(requested-self.applied)
        delta = control["max_length_rate"]*self.manifest["dt"]/self.half
        self.applied = np.clip(self.applied+np.clip(filtered-self.applied, -delta, delta), -1, 1)
        self.elapsed = clock+self.manifest["dt"]
        return np.clip(self.mid+self.half*self.applied, self.low, self.high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--output", required=True)
    parser.add_argument("--numpy-runtime", action="store_true", help="Export the legacy standalone NumPy runtime")
    args = parser.parse_args()
    export_actor(args.checkpoint, args.output, numpy_runtime=args.numpy_runtime)


if __name__ == "__main__":
    main()
