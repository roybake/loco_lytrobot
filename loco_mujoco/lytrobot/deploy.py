"""Export PT/ONNX models or a standalone sensor and clock NumPy runtime."""
import argparse
import json
import inspect
from pathlib import Path

import numpy as np

from .components import (sensor_frame, reference_at_phase, tendon_velocity_from_lengths,
                         standing_tendon_lengths, filter_tendon_action)
from .walking import (walking_policy_command, slew_walking_command, walking_turn_rate,
                      heading_turn_rate, wrap_angle, STANDING_TRANSITION_SPEED, walking_weight, walking_gait_speed,
                      walking_phase_rate, walking_reference_command)
from .reference_walking import walking_phase_step, reference_walking_policy_command


def export_actor(checkpoint, output, numpy_runtime=False):
    from loco_mujoco.algorithms import AMPJax, PPOJax
    from omegaconf import OmegaConf
    from .checkpoints import load_checkpoint, save_checkpoint
    from .env import LYTRobot
    from .train import observation_contract
    conf, state, metadata = load_checkpoint(checkpoint)
    config = OmegaConf.create(metadata.get("training_config", OmegaConf.to_container(conf.config, resolve=True)))
    algorithm = AMPJax if conf.config.algorithm == "amp" else PPOJax
    if config.environment.get("student_policy", False):
        from .amp import LYTReferenceAMPJax
        algorithm = LYTReferenceAMPJax
    elif config.environment.reference.get("recorded_commands", False):
        from .amp import LYTCommandAMPJax
        algorithm = LYTCommandAMPJax
    elif config.environment.get("walking_commands") is not None:
        from .amp import LYTWalkingAMPJax
        algorithm = LYTWalkingAMPJax
    env = LYTRobot(**OmegaConf.to_container(config.environment, resolve=True), headless=True,
                   training=config.environment.reference.get("recorded_commands", False))
    contract = observation_contract(env)
    if metadata.get("observation_contract") != contract:
        raise ValueError("Checkpoint robot/observation/action contract differs from the current model; "
                         "export a model trained with the current robot")
    output = Path(output).expanduser().resolve()
    if numpy_runtime:
        _write_sensor_runtime(output, conf, state, config, env, contract)
        print(f"Exported actor to {output}")
        return output
    walking_reference = env.walking_reference_commands if env.walking_commands and env.reference_control else None
    save_checkpoint(output, "model", algorithm, conf, state, config,
                    contract, metadata, walking_reference=walking_reference)
    if env.task == "deepmimic":
        np.savez(output / "control_reference.npz", commands_m=env.reference_tendon_commands,
                 clock_features=env.obs_container["clock"].reference_features(env))
    elif env.walking_commands is not None and env.reference_control:
        np.savez(output / "control_reference.npz", commands_m=env.walking_reference_commands,
                 standing_commands_m=env.standing_tendon_commands)
    if env.student_policy:
        np.savez(output / "control_reference.npz", normalized_commands=env._reward_function.reference_tendon_commands)
    (output / "control_contract.json").write_text(json.dumps({
        "mode": contract["control_mode"], "dt": env.dt,
        "control_ranges": contract["control_ranges"], "residual_scale_m": contract["residual_scale_m"],
        "reference_commands_sha256": contract["reference_commands_sha256"],
        "walking_commands": contract.get("walking_commands"),
        "control": dict(config.environment.control, max_length_rate=contract["max_length_rate_m_s"]),
        **{key: contract[key] for key in ("action_offset_m", "action_scale_m") if key in contract},
    }, indent=2)+"\n")
    _write_sensor_runtime(output, conf, state, config, env, contract)
    print(f"Exported model.pt, model.onnx, sensor_policy.py and control metadata to {output}")
    return output


def export_walking_controller(checkpoint, output):
    from .checkpoints import checkpoint_run_directory, resolve_checkpoint
    from .torch_policy import load_actor
    from .walking_export import write_controller_onnx

    checkpoint = resolve_checkpoint(checkpoint)
    actor, data = load_actor(checkpoint)
    with np.load(checkpoint_run_directory(checkpoint) / "control_reference.npz") as reference:
        commands = reference["commands_m"]
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = output / "controller.onnx"
    write_controller_onnx(target, actor, data["observation_contract"], commands)
    print(f"Exported controller to {target}")
    return target


def _write_sensor_runtime(output, conf, state, config, env, contract):
    from .checkpoints import actor_arrays

    recurrent = bool(config.environment.get("student_policy", False))
    arrays = actor_arrays(conf, state)
    if recurrent:
        arrays["gait_reference_commands"] = env._reward_function.reference_tendon_commands
    if env._control_func.mode == "reference_length_residual":
        arrays["reference_commands_m"] = (env.walking_reference_commands if env.walking_commands is not None
                                           else env.reference_tendon_commands)
    if env.task == "deepmimic":
        arrays["reference_clock_features"] = env.obs_container["clock"].reference_features(env)
    write_runtime_files(output, arrays, config, contract,
                        reference_source=env.reference_audit["clips"][0]["source"],
                        route_duration=(env.th.len_trajectory(0)-1)*env.dt if env.task == "deepmimic" else None,
                        recurrent_hidden_dim=conf.network.recurrent_hidden_dim if recurrent else None)


def write_runtime_files(output, arrays, config, contract, *, reference_source, route_duration=None,
                        recurrent_hidden_dim=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "actor.npz", **arrays)
    manifest = {key: value for key, value in contract.items()
                if not key.endswith("indices") and key not in ("full_observation_dim", "critic_walking_context")}
    manifest.update({"format": "lytrobot_sensor_actor_v5",
                     "activation": str(config.experiment.activation),
                     "layers": len(config.experiment.hidden_layers)+1,
                     "residual_connections": bool(config.experiment.get("residual_connections", False)),
                     "history_order": "oldest_to_newest", "imu_units": ["m/s^2", "rad/s"],
                     "length_units": "m", "command": "target_speed/3, sin(2*pi*route_phase), cos(2*pi*route_phase); phase terms zero for AMP",
                     "control": dict(config.environment.control, max_length_rate=contract["max_length_rate_m_s"]),
                     "default_target_speed": 0.0 if "walking_commands" in contract else float(config.environment.target_speed),
                     "route_duration": float(route_duration) if route_duration is not None else None,
                     "reference_source": reference_source, "sensor_noise_in_export": False})
    if "walking_commands" in contract:
        manifest["command"] = contract["walking_commands"]["frame_command"]
    if recurrent_hidden_dim is not None:
        manifest.update({"recurrent": True, "recurrent_hidden_dim": recurrent_hidden_dim,
                         "frame_order": contract["frame_order"],
                         "command": "phase sin/cos, progress=1, target_speed/3, tendon commands at 0/0.1/0.2s"})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    runtime_functions = (
        sensor_frame, reference_at_phase, tendon_velocity_from_lengths,
        standing_tendon_lengths, filter_tendon_action, walking_policy_command, walking_turn_rate,
        wrap_angle, heading_turn_rate, slew_walking_command)
    if "walking_commands" in contract and contract["control_mode"] == "reference_length_residual":
        runtime_functions += (walking_weight, walking_gait_speed, walking_phase_rate,
                              walking_reference_command, walking_phase_step, reference_walking_policy_command)
    (output / "sensor_policy.py").write_text(
        '"""Standalone LYT inference runtime; requires NumPy only."""\n'
        'import json\nimport math\nfrom pathlib import Path\nimport numpy as np\n\n'
        f'STANDING_TRANSITION_SPEED = {STANDING_TRANSITION_SPEED!r}\n\n'
        + '\n\n'.join(inspect.getsource(function) for function in (*runtime_functions, SensorPolicy)))


class SensorPolicy:
    """Onboard interface; no simulator, joint encoders or terrain map required.

    IMU samples must match the model's site frames and the exported order.
    Walking requires the pelvis yaw estimate in radians, corrected for IMU mounting.
    Supply target_heading in the same frame.
    Outputs are commanded tendon lengths in metres, in actuator_names order.
    """
    def __init__(self, directory):
        directory = Path(directory)
        self.manifest = json.loads((directory / "manifest.json").read_text())
        if self.manifest["format"] != "lytrobot_sensor_actor_v5":
            raise ValueError("The bounded actor requires a newly trained and exported policy")
        with np.load(directory / "actor.npz", allow_pickle=False) as data:
            self.weights = {name: data[name].copy() for name in data.files}
        self.low, self.high = np.asarray(self.manifest["control_ranges"], dtype=np.float32).T
        self.mid, self.half = (self.high+self.low)/2, (self.high-self.low)/2
        self.length_rates = np.asarray(self.manifest["control"]["max_length_rate"], dtype=np.float32)
        self.control_mode = self.manifest["control_mode"]
        if self.control_mode not in ("standing_length_offset", "reference_length_residual"):
            raise ValueError("Unsupported tendon control mode")
        self.walking = self.manifest.get("walking_commands")
        self.reference = self.weights.get("reference_commands_m")
        self.action_offset = (np.asarray(self.manifest["action_offset_m"], dtype=np.float32)
                              if "action_offset_m" in self.manifest else None)
        self.action_scale = (np.asarray(self.manifest["action_scale_m"], dtype=np.float32)
                             if self.control_mode == "standing_length_offset" else None)
        self.residual_scale = (np.asarray(self.manifest["residual_scale_m"], dtype=np.float32)
                               if self.control_mode == "reference_length_residual" else None)
        self.history = None
        self.applied = None
        self.elapsed = 0.0
        self.hidden = None
        self.previous_lengths = None
        self.tendon_velocity = None
        self.previous_action = None
        self.phase = 0.0
        self.walk_blend = 0.0
        self.walk_transition = bool(self.walking.get("walk_transition_enabled", False)) if self.walking else False
        self.target_heading = None
        self.command_heading = None
        self.speed = self.manifest["default_target_speed"]
        self.yaw_rate = 0.0
        self.goal_speed = self.speed
        if self.walking and self.walking["initial_stand_time_s"] > 0:
            self.speed = 0.0

    def reset(self, lengths, elapsed=0.0, *, phase=0.0, root_heading=None):
        lengths = np.asarray(lengths, dtype=np.float32)
        if (lengths.shape != self.low.shape or not np.isfinite(lengths).all()
                or not np.isfinite(elapsed) or elapsed < 0):
            raise ValueError("reset requires finite tendon lengths in actuator order and elapsed >= 0")
        if self.walking and (root_heading is None or not np.isfinite(root_heading)):
            raise ValueError("Walking reset requires a finite pelvis heading")
        if self.control_mode == "standing_length_offset" and np.any((lengths < self.low) | (lengths > self.high)):
            raise ValueError("Initial tendon lengths are outside the actuator control ranges")
        self.applied = np.clip((lengths-self.mid)/self.half, -1, 1)
        self.history = None
        self.elapsed = float(elapsed)
        self.previous_lengths = lengths.copy()
        self.tendon_velocity = np.zeros_like(lengths)
        self.previous_action = np.zeros_like(lengths)
        self.speed = self.manifest["default_target_speed"]
        self.yaw_rate = 0.0
        self.goal_speed = self.speed
        if self.walking:
            self.target_heading = float(root_heading)
            self.command_heading = float(root_heading)
            self.phase = float(phase)
            self.walk_blend = 1.0
            if self.walking["initial_stand_time_s"] > 0:
                self.speed = 0.0
                if self.walk_transition:
                    self.phase = float(self.walking.get("walking_start_phase", 0))
                    self.walk_blend = 0.0
        if self.manifest.get("recurrent", False):
            self.hidden = np.zeros(self.manifest["recurrent_hidden_dim"], dtype=np.float32)

    def actor(self, observation):
        x = np.asarray(observation, dtype=np.float32).ravel()
        recurrent = self.manifest.get("recurrent", False)
        expected = (self.weights["gru_weight_ih"].shape[0],) if recurrent else self.weights["mean"].shape
        if x.shape != expected:
            raise ValueError("Actor observation shape differs from the exported policy")
        if recurrent:
            ir, iz, candidate = np.split(x @ self.weights["gru_weight_ih"]+self.weights["gru_bias_ih"], 3)
            hr, hz, hidden_candidate = np.split(self.hidden @ self.weights["gru_weight_hh"]+self.weights["gru_bias_hh"], 3)
            reset = 1/(1+np.exp(-(ir+hr)))
            update = 1/(1+np.exp(-(iz+hz)))
            candidate = np.tanh(candidate+reset*hidden_candidate)
            self.hidden = (1-update)*candidate+update*self.hidden
            x = self.hidden
        else:
            x = (x-self.weights["mean"])/np.sqrt(self.weights["variance"]+1e-8)
        for i in range(self.manifest["layers"]):
            residual = x
            x = x @ self.weights[f"kernel_{i}"] + self.weights[f"bias_{i}"]
            if i+1 < self.manifest["layers"]:
                activation = self.manifest["activation"]
                if f"norm_scale_{i}" in self.weights:
                    x = (x-x.mean()) / np.sqrt(x.var()+1e-5)
                    x = x*self.weights[f"norm_scale_{i}"] + self.weights[f"norm_bias_{i}"]
                if activation == "gelu":
                    import math
                    x = 0.5*x*(1 + np.vectorize(math.erf)(x/np.sqrt(2)))
                elif activation == "tanh":
                    x = np.tanh(x)
                elif activation == "relu":
                    x = np.maximum(x, 0)
                elif activation == "elu":
                    x = np.maximum(x, 0)+np.expm1(np.minimum(x, 0))
                elif activation == "sigmoid":
                    x = np.exp(-np.logaddexp(0, -x))
                if self.manifest["residual_connections"]:
                    if f"skip_kernel_{i}" in self.weights:
                        residual = residual @ self.weights[f"skip_kernel_{i}"]
                    x = x+residual
        return np.tanh(x)

    def observe(self, imu, lengths, target_speed=None, elapsed=None, *,
                root_heading=None, yaw_rate=0.0, target_heading=None):
        """Build one actor input; also usable with an external ONNX session."""
        imu, lengths = np.asarray(imu, dtype=np.float32), np.asarray(lengths, dtype=np.float32)
        if imu.shape != (len(self.manifest["imu_names"]), 6) or lengths.shape != self.low.shape:
            raise ValueError("Expected IMU Nx6 (accel, gyro) and 14 tendon lengths")
        if not np.isfinite(imu).all() or not np.isfinite(lengths).all():
            raise ValueError("Sensor values must be finite")
        if self.applied is None:
            self.reset(lengths, root_heading=root_heading)
        target = self.manifest["default_target_speed"] if target_speed is None else float(target_speed)
        clock = self.elapsed if elapsed is None else float(elapsed)
        if not np.isfinite(target) or target < 0 or not np.isfinite(clock) or clock < 0:
            raise ValueError("Command speed and elapsed time must be finite and nonnegative")
        self.elapsed = clock
        phase = 0.0 if self.manifest["task"] == "amp" else np.clip(clock/self.manifest["route_duration"], 0, 1)
        command = [target/3, np.sin(2*np.pi*phase), np.cos(2*np.pi*phase)] if self.manifest["task"] == "deepmimic" else [target/3, 0, 0]
        if self.walking:
            if root_heading is None or not np.isfinite([root_heading, yaw_rate]).all():
                raise ValueError("Walking requires a finite pelvis heading and yaw-rate command")
            if target_heading is not None:
                if not np.isfinite(target_heading):
                    raise ValueError("target_heading must be finite")
                self.target_heading = float(target_heading)
            speed_delta = self.walking["acceleration_m_s2"]*self.manifest["dt"]
            turn_delta = self.walking["yaw_acceleration_rad_s2"]*self.manifest["dt"]
            tick = int(round(clock/self.manifest["dt"]))
            starting = tick < self.walking["initial_stand_steps"]
            maximum = self.walking["max_yaw_rate_rad_s"]
            if self.walking.get("heading_control") == "continuous_relative_target":
                yaw_rate = heading_turn_rate(target, self.target_heading, self.command_heading, maximum)
            turn = float(np.clip(yaw_rate, -maximum, maximum))
            goal = (float(np.clip(target, *self.walking["walking_speed_range_m_s"]))
                    if target > 0 or turn != 0 else 0.0)
            if starting:
                self.speed = goal = turn = 0.0
            self.speed, self.yaw_rate, self.goal_speed = slew_walking_command(
                self.speed, self.yaw_rate, goal, turn, self.walking["max_turn_speed_m_s"], maximum,
                speed_delta, turn_delta,
                start_speed=float(self.walking["walking_speed_range_m_s"][0]),
                launch_steps=self.walking.get("launch_steps"))
            if not self.walk_transition:
                self.walk_blend = 1.0
            if self.control_mode == "reference_length_residual":
                step = self._walking_phase_step()
                command = reference_walking_policy_command(self.speed, self.yaw_rate,
                    self.target_heading-root_heading, self.phase, step, self.reference,
                    STANDING_TRANSITION_SPEED, self.walking["turn_radius_m"], self.low, self.high,
                    blend=self.walk_blend)
            else:
                hold = starting and self.walking.get("launch_steps", 0) > 0
                heading = self.command_heading if hold else self.target_heading
                command = walking_policy_command(self.speed, self.yaw_rate, heading-root_heading)
        velocity = None
        if self.manifest["include_tendon_velocity"]:
            scale = self.manifest["tendon_velocity_scale"]
            self.tendon_velocity = tendon_velocity_from_lengths(
                lengths, self.previous_lengths, self.tendon_velocity, self.history is not None,
                self.manifest["dt"], scale, self.manifest["tendon_velocity_filter_alpha"])
            velocity = self.tendon_velocity/scale
        self.previous_lengths = lengths.copy()
        if self.manifest.get("recurrent", False):
            table = self.weights["gait_reference_commands"]
            index = int(round(clock/self.manifest["dt"])) % len(table)
            angle = 2*np.pi*index/len(table)
            offsets = np.round(np.asarray(self.manifest["gait_lookahead_seconds"])/self.manifest["dt"]).astype(int)
            command = np.concatenate(([np.sin(angle), np.cos(angle), 1.0, target/3], table[(index+offsets) % len(table)].ravel()))
        last_action = self.previous_action if self.manifest.get("recurrent", False) else self.applied
        frame = sensor_frame(imu, lengths, last_action, command, self.low, self.high,
                             tendon_velocity=velocity)
        if self.history is None:
            self.history = np.tile(frame, (self.manifest["history_steps"], 1))
        else:
            self.history = np.concatenate((self.history[1:], frame[None]), axis=0)
        observation = self.history.ravel()
        if self.manifest["task"] == "deepmimic":
            index = min(int(round(clock/self.manifest["dt"])), len(self.reference)-1)
            observation = np.concatenate((observation, self.weights["reference_clock_features"][index]))
        return observation.astype(np.float32)

    def apply_action(self, action):
        """Convert one normalized actor output to metres and advance the clock."""
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.low.shape or not np.isfinite(action).all():
            raise ValueError("Expected one finite normalized action per tendon")
        requested = np.clip(action, -1, 1)
        if self.manifest.get("recurrent", False):
            self.previous_action = requested.copy()
        if self.control_mode == "standing_length_offset":
            lengths = standing_tendon_lengths(requested, self.action_offset, self.action_scale)
            requested = np.clip((lengths-self.mid)/self.half, -1, 1)
        elif self.control_mode == "reference_length_residual":
            if self.walking:
                next_phase = self.phase+self._walking_phase_step()
                gait_speed = walking_gait_speed(self.speed, self.yaw_rate, self.walking["turn_radius_m"])
                base = walking_reference_command(self.reference, gait_speed, next_phase,
                    STANDING_TRANSITION_SPEED, blend=self.walk_blend)
            else:
                step = min(int(round(self.elapsed/self.manifest["dt"]))+1, len(self.reference)-1)
                base = self.reference[step]
            lengths = base+requested*self.residual_scale
            requested = np.clip((lengths-self.mid)/self.half, -1, 1)
        self.applied = filter_tendon_action(requested, self.applied, self.manifest["control"]["smoothing"],
            self.length_rates, self.manifest["dt"], self.half)
        if self.walking:
            if self.control_mode == "reference_length_residual":
                self.phase = next_phase % self.walking["gait_frames"]
                delta = self.manifest["dt"]/self.walking["walk_transition_time_s"]
                target_blend = float(self.speed > 0)
                if self.walk_blend <= 0 and self.speed > 0:
                    self.phase = float(self.walking["walking_start_phase"])
                self.walk_blend = float(np.clip(self.walk_blend+np.clip(
                    target_blend-self.walk_blend, -delta, delta), 0.0, 1.0))
            if self.walking.get("heading_control") == "continuous_relative_target":
                heading = self.command_heading+self.yaw_rate*self.manifest["dt"]
                self.command_heading = float(wrap_angle(heading, np))
            else:
                heading = self.target_heading+self.yaw_rate*self.manifest["dt"]
                self.target_heading = float(wrap_angle(heading, np))
        self.elapsed += self.manifest["dt"]
        return np.clip(self.mid+self.half*self.applied, self.low, self.high)

    def _walking_phase_step(self):
        return walking_phase_step(self.speed, self.yaw_rate, self.goal_speed, self.phase, self.walk_blend,
            self.walking["reference_speed_m_s"], self.walking["turn_radius_m"],
            self.walking["acceleration_m_s2"], self.manifest["dt"], self.walking["stop_phases"],
            self.walking["gait_frames"])

    def step(self, imu, lengths, target_speed=None, elapsed=None, *,
             root_heading=None, yaw_rate=0.0, target_heading=None):
        observation = self.observe(imu, lengths, target_speed, elapsed, root_heading=root_heading,
                                   yaw_rate=yaw_rate, target_heading=target_heading)
        return self.apply_action(self.actor(observation))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--output", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--numpy-runtime", action="store_true", help="Export only the standalone NumPy runtime")
    mode.add_argument("--controller-onnx", action="store_true", help="Export a single reference walking controller")
    args = parser.parse_args()
    if args.controller_onnx:
        export_walking_controller(args.checkpoint, args.output)
    else:
        export_actor(args.checkpoint, args.output, numpy_runtime=args.numpy_runtime)


if __name__ == "__main__":
    main()
