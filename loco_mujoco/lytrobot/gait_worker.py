"""Standalone CPU gait and command scoring for PPO command-walking checkpoints.

This worker only imports the local PPO LocoMuJoCo package. It evaluates the
saved sensor actor in the native MuJoCo environment and emits a rank/metrics
compatible with CommandCheckpoints.
"""
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

# Allow direct invocation as a script as well as ``python -m ...``.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from loco_mujoco.lytrobot.command_config import CommandRewardConfig, RandomizationConfig, set_checkpoint_timing
from loco_mujoco.lytrobot.command_terrain import TerrainRoute
from loco_mujoco.lytrobot.contacts import body_weight, sole_regions
from loco_mujoco.lytrobot.env import LYTRobot
from loco_mujoco.lytrobot.gait_cycle import (complete_cycles, first_landing, forward_reach,
                                             gait_features, transition_cost)
from loco_mujoco.lytrobot.torch_policy import SensorActor
from loco_mujoco.lytrobot.walking import wrap_angle, yaw


GAIT_WINDOW_SECONDS = 5.0
MIN_LEAD_GAIN = 0.05
GAIT_MAX_SHORT_FRACTION = 0.5
MAX_SPEED_ERROR = 0.10
MAX_STOP_DRIFT_M = 0.10
MAX_STAND_RMS_MPS = 0.15
MAX_HEADING_ERROR_DEG = 10.0
MAX_TRANSITION_FLIGHT_SECONDS = 0.04
MAX_START_SPEED_CHANGE_MPS = 0.25
MIDSTANCE_KNEE_TOL_DEG = 3.0
MIDSTANCE_WIDTH = 0.05
MIN_LANDING_FRACTION = CommandRewardConfig().min_landing_fraction


def _is_terrain(config):
    types = config.environment.get("terrain", {}).get("types", ["flat"])
    return list(types) == ["complex"]


def build_env(config, *, terrain_types=None):
    cfg = OmegaConf.to_container(config.environment, resolve=True)
    set_checkpoint_timing(cfg)
    if terrain_types is not None:
        terrain = dict(cfg.get("terrain", {}))
        terrain["types"] = list(terrain_types)
        if terrain_types == ["flat"]:
            terrain.pop("files", None)
        cfg["terrain"] = terrain
    cfg["fixed_start"] = True
    # Score slow walking through the speed and route metrics, without early stall termination.
    cfg["terminal"]["forward_progress_window_steps"] = cfg["horizon"] + 1
    # Compare all checkpoints under the same disturbances, independent of training stage.
    cfg["randomization"] = asdict(RandomizationConfig())
    return LYTRobot(**cfg, headless=True)


def load_policy(path):
    torch.set_num_threads(1)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    config = OmegaConf.create(checkpoint["config"])
    actor_config = dict(checkpoint["actor_config"])
    if actor_config.get("recurrent", False):
        raise ValueError("Command gait evaluation expects the feed-forward sensor actor")
    actor = SensorActor(**actor_config)
    actor.load_state_dict(checkpoint["actor_state_dict"])
    actor.eval()
    indices = np.asarray(actor_config["actor_indices"], dtype=int)

    def policy(observation):
        inputs = torch.from_numpy(np.asarray(observation, dtype=np.float32)[indices][None])
        with torch.inference_mode():
            return actor(inputs).numpy()[0]

    iteration = checkpoint["metadata"]["completed_timesteps"] // config.experiment.num_envs
    return config, policy, iteration


def _contact(env):
    regions = sole_regions(env, env._data, np)
    return (regions[:3].max(axis=0) > 0.0)


def _gait_frame(env):
    feature = env.obs_container["amp_features"]
    raw = feature.current_frame(env, env._data, env._additional_carry, np)
    return np.asarray(raw, dtype=np.float32)


def _gait_features(env):
    return np.asarray(gait_features(_gait_frame(env), np), dtype=np.float32)


def _foot_points(env):
    geoms = [env.model.geom(f"foot_{side}").id for side in ("r", "l")]
    return np.asarray(env._data.geom_xpos[geoms, :2])


def _goal_command(env, speed, angle_deg=0.0):
    return env.set_walking_command(float(speed), float(angle_deg))


def _gait_trial(env, policy, gait, preferred, knee_target, speed, angle, steps,
                seed, trial_index):
    dt = env.dt
    obs = env.reset(jax_key(seed + trial_index))
    env.manual_commands = True
    last = [None, None]
    spans, leads = [], []
    ramp_ticks = int(np.ceil(speed / (env.walking_commands["acceleration"] * dt))) if speed > 0 else 0
    cruise_ticks = max(1, steps - ramp_ticks)
    windows = max(1, round(cruise_ticks * dt / GAIT_WINDOW_SECONDS))
    landings = np.zeros(windows, dtype=int)
    short = np.zeros_like(landings)
    stride_scale = gait.stride_scale(speed, np)
    scaled_preferred = preferred * stride_scale
    required = MIN_LANDING_FRACTION * scaled_preferred
    air = np.zeros(2)
    by_side = [[], []]
    cycle_frames = []
    stance_knees = [[], []]
    knee_q = [int(env.model.jnt_qposadr[env.model.joint(f"knee_angle_{side}").id]) for side in ("r", "l")]
    foot_bodies = env.foot_body_ids
    root_id = env.model.body("pelvis").id
    distance = 0.0
    speed_ticks = 0
    turn_tick = min(round(3 / dt), steps // 2)
    start_yaw = float(yaw(env._data.qpos[3:7], np))
    target_yaw = start_yaw
    turning = False
    turn_completed = angle == 0
    failed = False
    tick = 0
    for tick in range(steps):
        turn_applied = angle if tick >= turn_tick else 0.0
        if turn_applied and not turning and not turn_completed:
            # set_walking_command stores a relative target only when the request changes.
            target_yaw = float(yaw(env._data.qpos[3:7], np)) + np.deg2rad(angle)
            turning = True
        obs = _goal_command(env, speed, turn_applied)
        if turning:
            error = float(wrap_angle(target_yaw - yaw(env._data.qpos[3:7], np), np))
            if abs(error) <= np.deg2rad(3):
                turning = False
                turn_completed = True
        direction_yaw = float(yaw(env._data.qpos[3:7], np)) if turning else target_yaw
        direction = np.array([np.cos(direction_yaw), np.sin(direction_yaw)])
        before = env._data.qpos[:2].copy()
        action = policy(obs)
        obs, _, absorbing, _, _ = env.step(action)
        cruising = tick >= ramp_ticks
        if cruising and not turning:
            distance += float((env._data.qpos[:2] - before) @ direction)
            speed_ticks += 1
        if absorbing:
            failed = True
            break
        contact = _contact(env)
        touchdown = contact & (air >= 0.04)
        touchdown &= air <= (tick - ramp_ticks) * dt
        air = np.where(contact, 0.0, air + dt)
        if not cruising:
            continue
        if angle == 0:
            forward = env._data.xmat[root_id].reshape(3, 3)[:, 0]
            foot_x = (env._data.xpos[foot_bodies] - env._data.xpos[root_id]) @ forward
            for side in np.flatnonzero(contact & (np.abs(foot_x) < MIDSTANCE_WIDTH)):
                stance_knees[int(side)].append(float(env._data.qpos[knee_q[int(side)]]))
            cycle_frames.append(_gait_features(env))
        window = (tick - ramp_ticks) * windows // cruise_ticks
        points = _foot_points(env)
        for foot in np.flatnonzero(touchdown):
            position = points[foot].copy()
            lead = float((position - points[1 - foot]) @ direction)
            if not turning:
                by_side[int(foot)].append(lead)
            leads.append(lead)
            landings[window] += 1
            short[window] += lead < required
            if last[foot] is not None:
                spans.append(float((position - last[foot]) @ direction))
            last[foot] = position

    waveform = {}
    if angle == 0:
        errors = []
        for side, angles, target_knee in zip(("right", "left"), stance_knees, knee_target):
            if angles:
                waveform[f"{side}_midstance_knee_deg"] = -float(np.rad2deg(np.median(angles)))
                errors.append(float(np.rad2deg(np.abs(np.asarray(angles) - target_knee).mean())))
            else:
                errors.append(180.0)
        waveform["midstance_knee_error_deg"] = max(errors)
        cycles, lengths = complete_cycles(np.asarray(cycle_frames, dtype=np.float32).reshape(-1, 30))
        waveform["complete_cycles"] = len(cycles)
        if len(cycles):
            standing = np.asarray(gait.standing, dtype=np.float32)
            template = standing + stride_scale * (np.asarray(gait.table, dtype=np.float32) - standing)
            delta = cycles - template[None]
            waveform["cycle_joint_rmse_deg"] = float(np.rad2deg(np.sqrt(np.mean(delta[:, :, :12] ** 2))))
            waveform["cycle_foot_rmse_m"] = float(np.sqrt(np.mean(delta[:, :, 24:] ** 2)))
            reach = forward_reach(cycles)
            expected = forward_reach(template)
            waveform["right_reach_m"], waveform["left_reach_m"] = map(float, reach.mean(axis=0))
            error = reach - expected
            waveform["reach_error_m"] = float(np.abs(error).mean(axis=0).max())
            waveform["reach_asymmetry_error_m"] = float(abs(error[:, 0].mean() - error[:, 1].mean()))
            waveform["short_cycle_fraction"] = float(
                (reach < MIN_LANDING_FRACTION * expected).mean(axis=0).max())
            expected_seconds = gait.seconds * gait.speed * stride_scale / speed
            waveform["cycle_period_relative_error"] = float(
                np.abs(lengths * dt / expected_seconds - 1).mean())

    elapsed = (tick + 1) * dt
    observed = max(0, tick - ramp_ticks) * windows // cruise_ticks + 1
    fractions = np.divide(short[:observed], landings[:observed], out=np.ones(observed),
                          where=landings[:observed] > 0)
    starts = (ramp_ticks + (np.arange(observed) * cruise_ticks + windows - 1) // windows) * dt
    worst = int(fractions.argmax())
    final_yaw = float(yaw(env._data.qpos[3:7], np))
    yaw_error = target_yaw - final_yaw
    result = {
        **waveform,
        "seconds": float(elapsed),
        "survived": float(not failed),
        "forward_mps": float(distance / (max(speed_ticks, 1) * dt)),
        "heading_error_deg": float(abs(np.rad2deg(np.arctan2(np.sin(yaw_error), np.cos(yaw_error))))),
        "turn_completed": float(not angle or (tick >= turn_tick and not turning and turn_completed)),
        "step_error_m": max(float(np.abs(np.asarray(side) - scaled_preferred).mean()) if side else scaled_preferred
                            for side in by_side),
        "asymmetry_m": float(abs(np.mean(by_side[0]) - np.mean(by_side[1]))) if all(by_side) else scaled_preferred,
        "stride_m": float(np.mean(spans)) if spans else 0.0,
        "lead_m": float(np.mean(leads)) if leads else 0.0,
        "steps_per_s": float(len(leads) / (max(1, tick + 1 - ramp_ticks) * dt)),
        "max_short_fraction": float(fractions[worst]),
        "worst_window_start_s": float(starts[worst]),
        **{f"short_fraction_from_{t:g}s": float(f) for t, f in zip(starts, fractions)},
    }
    return result


def _force_load(env, feet):
    values = np.asarray(env._data.sensordata[env.foot_force_sensor_indices], dtype=float)
    forces = values.sum(axis=1) if values.ndim == 3 else values
    weight = float(body_weight(env, env._additional_carry, np))
    return feet * np.linalg.norm(forces, axis=-1) / max(weight, 1e-8)


def _transition_trial(env, policy, speed, knee_target, wait_seconds, seed, trial_index,
                      terrain=False):
    dt = env.dt
    if terrain:
        course = env.course
        center = np.linalg.norm(course.centers - course.origin[:2], axis=1).argmin()
        target = course.centers[center]
        start = target - np.array([course.bottoms[center, 0], 0.0])
        course.fixed_route = start, TerrainRoute.start(target[None], np.array([speed]), -1.0, np)
    obs = env.reset(jax_key(seed + trial_index))
    env.manual_commands = True
    min_speed = env.walking_commands["walking_speed_range"][0]
    acceleration = env.walking_commands["acceleration"]
    stop_wait = round(env.walking_commands["resample_time"][0] / dt)
    wait = round(wait_seconds / dt)
    delta = acceleration * dt
    brake = int(np.ceil(speed / delta))
    ramp = brake
    restart_steps = 0
    if terrain:
        ramp = int(env.launch_steps) + int(np.ceil(max(0.0, speed - min_speed) / delta))
        restart_steps = ramp
        speed_window = max(1, round(0.1 / dt))
        peak_speed_change = 0.0
        first_steps = successful_starts = 0
        peak_tilt = 0.0
    hold = round(2 / dt)
    stop = wait + ramp + hold
    restart = stop + brake + stop_wait
    stand_origin = env._data.qpos[:2].copy()
    stop_origin = None
    stand_drift = stop_drift = 0.0
    stand_speeds, stop_speeds = [], []
    air = np.zeros(2)
    flight = max_flight = settled_steps = 0
    start_error = brake_error = 0.0
    peak_knee_cost = 0.0
    failed = False
    tick = 0
    direction = np.array([np.cos(float(yaw(env._data.qpos[3:7], np))),
                          np.sin(float(yaw(env._data.qpos[3:7], np)))])
    for tick in range(restart + restart_steps):
        moving = (wait <= tick < stop) or tick >= restart
        # Manual goals are slewed after physics, for the next control tick.
        next_moving = (wait <= tick + 1 < stop) or tick + 1 >= restart
        obs = _goal_command(env, speed if next_moving else 0.0, 0.0)
        sensors = env._additional_carry.observation_states.sensors
        command_speed = float(sensors.target_speed)
        if tick in (wait, restart):
            direction = np.array([np.cos(float(yaw(env._data.qpos[3:7], np))),
                                  np.sin(float(yaw(env._data.qpos[3:7], np)))])
            if terrain:
                start_until = tick + int(env.launch_steps)
                start_xy = env._data.qpos[:2].copy()
                forward_speeds = [float(env._data.qvel[:2] @ direction)]
                air.fill(0.0)
                start_feet = _foot_points(env)
                planted = _contact(env)
                first_step_ok = False
        if tick in (wait, stop, restart):
            expected = env._data.qpos[:2].copy()
            flight = 0
        if stop <= tick < restart and command_speed == 0 and stop_origin is None:
            stop_origin = env._data.qpos[:2].copy()
        obs, _, absorbing, _, _ = env.step(policy(obs))
        if absorbing:
            failed = True
            break
        if tick < wait:
            stand_drift = max(stand_drift, float(np.linalg.norm(env._data.qpos[:2] - stand_origin)))
            stand_speeds.append(float(np.linalg.norm(env._data.qvel[:2])))
        if stop_origin is not None and tick < restart:
            stop_drift = max(stop_drift, float(np.linalg.norm(env._data.qpos[:2] - stop_origin)))
            stop_speeds.append(float(np.linalg.norm(env._data.qvel[:2])))
        feet = _contact(env)
        fraction = min(command_speed / min_speed, 1.0) if min_speed > 0 else 1.0
        if fraction < 1:
            load = _force_load(env, feet)
            knee_cost = transition_cost(_gait_frame(env), load, fraction,
                                        np.asarray(env.standing_knee), np.asarray(knee_target), np)
            peak_knee_cost = max(peak_knee_cost, float(knee_cost))
        if stop + brake <= tick < restart:
            settled_steps += int(np.count_nonzero(feet & (air >= 0.04)))
        if terrain and moving and tick < start_until:
            upright = env._data.xmat[env.model.body("pelvis").id, 8]
            peak_tilt = max(peak_tilt, float(np.arccos(np.clip(upright, -1, 1))))
            speed_now = float(env._data.qvel[:2] @ direction)
            prior = forward_speeds[max(0, len(forward_speeds) - speed_window)]
            peak_speed_change = max(peak_speed_change, abs(speed_now - prior))
            forward_speeds.append(speed_now)
            travel = _foot_points(env) - start_feet
            planted, landed = first_landing(planted, feet, air, travel, direction, min_speed, np)
            first_step_ok |= bool(landed)
            first_steps += int(landed)
            if tick + 1 == start_until:
                distance = float((env._data.qpos[:2] - start_xy) @ direction)
                minimum = min(env._terminal_state_handler.min_forward_progress_speed, min_speed / 4)
                progressed = distance >= minimum * int(env.launch_steps) * dt
                successful_starts += int(first_step_ok and progressed)
        air = np.where(feet, 0.0, air + dt)
        if wait <= tick < wait + ramp or tick >= stop:
            expected += command_speed * dt * direction
            error = float(np.linalg.norm(env._data.qpos[:2] - expected))
            if moving:
                start_error = max(start_error, error)
            else:
                brake_error = max(brake_error, error)
            flight = 0 if feet.any() else flight + 1
            max_flight = max(max_flight, flight)

    metrics = {
        "gait/brake_survived": float(not failed),
        "gait/stand_drift_m": float(stand_drift),
        "gait/stop_drift_m": float(stop_drift),
        "gait/stand_rms_mps": max(
            float(np.sqrt(np.mean(np.square(samples)))) if samples else 0.0
            for samples in (stand_speeds, stop_speeds)),
        "gait/settled_steps": int(settled_steps),
        "gait/start_path_error_m": float(start_error),
        "gait/brake_path_error_m": float(brake_error),
        "gait/transition_flight_s": float(max_flight * dt),
        "gait/peak_transition_knee_cost": float(peak_knee_cost),
    }
    if terrain:
        survived_ticks = tick + int(not failed)
        metrics["gait/stands_completed"] = int(survived_ticks >= wait)
        metrics["gait/first_steps"] = int(first_steps)
        metrics["gait/transition_seconds"] = float(survived_ticks * dt)
        metrics["gait/missed_starts"] = int(2 - successful_starts)
        metrics["gait/peak_start_tilt_deg"] = float(np.rad2deg(peak_tilt))
        metrics["gait/start_speed_change_mps"] = float(peak_speed_change)
    return metrics


def _transition_metrics(env, policy, speeds, knee_target, seed, terrain=False):
    first = env.walking_commands["initial_stand_time"] if terrain else env.walking_commands["resample_time"][0]
    hold = env.walking_commands["resample_time"][0]
    waits = np.linspace(first, max(first, hold), len(speeds))
    trials = [_transition_trial(env, policy, float(speed), np.asarray(knee_target, dtype=float),
                                float(wait), seed, index, terrain)
              for index, (speed, wait) in enumerate(zip(speeds, waits))]
    aggregate = {
        "gait/brake_survived": min,
        "gait/stands_completed": sum,
        "gait/first_steps": sum,
        "gait/transition_seconds": sum,
        "gait/missed_starts": sum,
    }
    return {key: aggregate.get(key, max)([trial[key] for trial in trials]) for key in trials[0]}


def _route_trial(env, policy, speed, seed, trial_index, *, fixed=False):
    env.manual_commands = False
    course = env.course
    speeds = np.full(len(course.centers), speed, dtype=np.float32)
    course.fixed_route = None
    if fixed:
        course.fixed_route = course.origin[:2], TerrainRoute.start(course.centers, speeds, -1.0, np)
    obs = env.reset(jax_key(seed + trial_index))
    if not fixed:
        sensors = env._additional_carry.observation_states.sensors
        route = course.plan_route(env, env._data.qpos[:2], False, speeds, np.asarray(-1.0), np)
        goal_heading, goal_speed = route.target(env._data.qpos[:2], np)
        obs = env._refresh_walking_observation(sensors.replace(
            route=route, goal_heading=goal_heading, goal_speed=goal_speed))
    for tick in range(int(env.info.horizon)):
        obs, _, absorbing, done, info = env.step(policy(obs))
        if done:
            break
    complete = bool(info["route_complete"])
    route = env._additional_carry.observation_states.sensors.route
    return {"target_mps": float(speed), "seconds": float((tick + 1) * env.dt),
            "start_attempts": int(info["start_attempts"]), "first_steps": int(info["first_steps"]),
            "survived": float(not absorbing), "fell": bool(info["fell"]), "stalled": bool(info["stalled"]),
            "goals_reached": int(route.index),
            "route_fraction": float(info["route_fraction"]), "distance_m": float(route.distance_m),
            "progress_m": float(route.progress_m),
            "completed": complete}


def gait_metrics(config, policy, seed=0):
    terrain = _is_terrain(config)
    # MuJoCo's compiled heightfield scene can only be built once per process;
    # create it before any flat evaluation environment and reuse it.
    if terrain:
        transition_env = build_env(config)
    flat_env = build_env(config, terrain_types=["flat"])
    low, high = map(float, flat_env.walking_commands["walking_speed_range"])
    speeds = sorted(set(float(s) for s in np.linspace(low, high, 3)))
    low_angle, high_angle = map(float, flat_env.walking_commands["turn_angle_range"])
    angles = (0.0, high_angle / 2, high_angle, low_angle / 2, low_angle)
    steps = int(flat_env.info.horizon)
    gait = flat_env.gait
    preferred = float(gait.preferred)
    knee_target = np.asarray(gait.knee, dtype=float)

    metrics, trials, straight_leads, speed_errors = {}, [], [], []
    trial_index = 0
    for speed in speeds:
        for angle in angles:
            trial = _gait_trial(flat_env, policy, gait, preferred, knee_target,
                                speed, angle, steps, seed, trial_index)
            trial_index += 1
            course = f"{speed:g}mps_{angle:+g}deg"
            metrics.update({f"gait/{course}/{key}": value for key, value in trial.items()})
            trials.append(trial)
            speed_errors.append(abs(trial["forward_mps"] - speed))
            if angle == 0:
                straight_leads.append(trial["lead_m"])
    metrics.update({
        "gait/min_stride_m": min(t["stride_m"] for t in trials),
        "gait/max_short_fraction": max(t["max_short_fraction"] for t in trials),
        "gait/max_steps_per_s": max(t["steps_per_s"] for t in trials),
        "gait/survived": min(t["survived"] for t in trials),
        "gait/mean_trial_seconds": float(sum(t["seconds"] for t in trials) / len(trials)),
        "gait/max_speed_error": float(max(speed_errors)),
        "gait/max_heading_error_deg": float(max(t["heading_error_deg"] for t in trials)),
        "gait/turn_completed": min(t["turn_completed"] for t in trials),
        "gait/max_step_error_m": float(max(t["step_error_m"] for t in trials)),
        "gait/max_asymmetry_m": float(max(t["asymmetry_m"] for t in trials)),
        "gait/min_complete_cycles": min(t["complete_cycles"] for t in trials if "complete_cycles" in t),
    })
    if metrics["gait/min_complete_cycles"] > 0:
        straight = [t for t in trials if "complete_cycles" in t]
        for key in ("cycle_joint_rmse_deg", "cycle_foot_rmse_m", "cycle_period_relative_error",
                    "reach_error_m", "reach_asymmetry_error_m", "short_cycle_fraction"):
            metrics[f"gait/max_{key}"] = float(max(t[key] for t in straight))
    metrics["gait/max_midstance_knee_error_deg"] = float(max(
        t["midstance_knee_error_deg"] for t in trials if "midstance_knee_error_deg" in t))
    if terrain:
        transition_env._domain_randomizer.enabled = False
        nominal = _transition_metrics(transition_env, policy, speeds, knee_target, seed + 1, terrain)
        for key in ("stands_completed", "first_steps", "transition_seconds", "missed_starts",
                    "start_path_error_m", "start_speed_change_mps"):
            metrics[f"gait/nominal_{key}"] = nominal[f"gait/{key}"]
        transition_env._domain_randomizer.enabled = True
    else:
        transition_env = flat_env
    metrics.update(_transition_metrics(transition_env, policy, speeds, knee_target, seed + 1, terrain))
    if terrain:
        route = _route_trial(transition_env, policy, (low + high) / 2, seed + 1, len(speeds), fixed=True)
        metrics["gait/route_fraction"] = route["route_fraction"]
        metrics["gait/route_survived"] = route["survived"]
    if len(straight_leads) > 1:
        metrics["gait/lead_gain"] = float(straight_leads[-1] - straight_leads[0])
    return metrics


def evaluate_commands(config, policy, seed=0):
    terrain = _is_terrain(config)
    env = build_env(config)
    low, high = map(float, env.walking_commands["walking_speed_range"])
    mid = (low + high) / 2
    if terrain:
        metrics = {}
        for name, speed in (("slow", low), ("medium", mid), ("fast", high)):
            result = _route_trial(env, policy, speed, seed, {"slow": 0, "medium": 1, "fast": 2}[name])
            metrics.update({f"{name}/{key}": value for key, value in result.items()})
        return metrics
    dt = env.dt
    stand_seconds = float(env.walking_commands["initial_stand_time"])
    trials = [
        ("stand", 0.0, 0.0, 0.0),
        ("slow", low, 0.0, 0.0),
        ("medium", mid, 0.0, 0.0),
        ("fast", high, 0.0, 0.0),
        ("start_after_wait", mid, stand_seconds, 0.0),
        ("left45", mid, stand_seconds, 45.0),
        ("right90", mid, stand_seconds, -90.0),
    ]
    metrics, scores, successes = {}, [], []
    horizon = int(env.info.horizon)
    for trial_index, (name, speed, wait, turn) in enumerate(trials):
        obs = env.reset(jax_key(seed + 500 + trial_index))
        env.manual_commands = True
        start = env._data.qpos[:2].copy()
        base_heading = float(yaw(env._data.qpos[3:7], np))
        displacement = idle_drift = 0.0
        walking_steps = 0
        did_turn = False
        turn_target = None
        turning = False
        failed = False
        tick = 0
        for tick in range(horizon):
            t = tick * dt
            moving = speed > 0 and t >= wait
            angle = turn if turn and t >= wait + 3.0 else 0.0
            if angle and not did_turn:
                turn_target = float(yaw(env._data.qpos[3:7], np)) + np.deg2rad(angle)
                did_turn = True
            obs = _goal_command(env, speed if moving else 0.0, angle)
            sensors = env._additional_carry.observation_states.sensors
            goal_heading = float(sensors.goal_heading)
            command_speed = float(sensors.target_speed)
            if turn and t >= wait + 3.0 and did_turn:
                turning = abs(float(wrap_angle(goal_heading - yaw(env._data.qpos[3:7], np), np))) > np.deg2rad(3)
            else:
                turning = False
            before = env._data.qpos[:2].copy()
            obs, _, absorbing, _, _ = env.step(policy(obs))
            if absorbing:
                failed = True
                break
            if not moving:
                idle_drift = max(idle_drift, float(np.linalg.norm(env._data.qpos[:2] - start)))
            elif not turning and command_speed >= speed - 1e-6:
                h = goal_heading
                displacement += float((env._data.qpos[:2] - before) @ np.array([np.cos(h), np.sin(h)]))
                walking_steps += 1
        seconds = (tick + 1) * dt
        survived = not failed
        metrics[f"{name}/seconds"] = float(seconds)
        quality = max(0.0, 1 - idle_drift / 0.25)
        success = survived and idle_drift <= 0.15
        if speed:
            mean_speed = displacement / (max(1, walking_steps) * dt)
            error = abs(mean_speed - speed)
            metrics[f"{name}/forward_mps"] = float(mean_speed)
            quality *= max(0.0, 1 - error / speed)
            success = success and error <= MAX_SPEED_ERROR
        if turn:
            final_yaw = float(yaw(env._data.qpos[3:7], np))
            target = turn_target if did_turn else base_heading + np.deg2rad(turn)
            delta = target - final_yaw
            error_deg = abs(np.rad2deg(np.arctan2(np.sin(delta), np.cos(delta))))
            metrics[f"{name}/yaw_error_deg"] = float(error_deg)
            quality *= max(0.0, 1 - error_deg / abs(turn)) if did_turn else 0.0
            success = success and did_turn and error_deg <= MAX_HEADING_ERROR_DEG
        metrics[f"{name}/success"] = float(success)
        scores.append(quality * (tick + 1) / horizon)
        successes.append(bool(success))
    metrics.update(command_success=float(np.mean(successes)),
                   worst_command_score=float(min(scores)),
                   mean_command_score=float(np.mean(scores)))
    return metrics


def smooth_start(metrics, prefix=""):
    return (metrics[f"gait/{prefix}missed_starts"] == 0
            and metrics[f"gait/{prefix}start_speed_change_mps"] <= MAX_START_SPEED_CHANGE_MPS)


def gait_ok(metrics):
    if not metrics:
        return False
    if "gait/min_complete_cycles" in metrics:
        if not metrics["gait/min_complete_cycles"]:
            return False
        stride_ok = (
            metrics["gait/max_reach_error_m"] <= 0.10
            and metrics["gait/max_midstance_knee_error_deg"] <= MIDSTANCE_KNEE_TOL_DEG
            and metrics["gait/max_reach_asymmetry_error_m"] <= 0.10
            and metrics["gait/max_short_cycle_fraction"] <= GAIT_MAX_SHORT_FRACTION
        )
    else:
        stride_ok = metrics["gait/max_short_fraction"] <= GAIT_MAX_SHORT_FRACTION and (
            metrics.get("gait/lead_gain", MIN_LEAD_GAIN) >= MIN_LEAD_GAIN)
    return stride_ok and (
        metrics["gait/survived"] == 1.0
        and metrics.get("gait/brake_survived", 1.0) == 1.0
        and metrics.get("gait/stand_drift_m", 0.0) <= MAX_STOP_DRIFT_M
        and metrics.get("gait/stop_drift_m", 0.0) <= MAX_STOP_DRIFT_M
        and metrics.get("gait/stand_rms_mps", 0.0) <= MAX_STAND_RMS_MPS
        and metrics.get("gait/route_survived", 1.0) == 1.0
        and metrics.get("gait/route_fraction", 1.0) > 0
        and metrics.get("gait/settled_steps", 0) <= 1
        and ("gait/missed_starts" not in metrics or smooth_start(metrics))
        and ("gait/nominal_missed_starts" not in metrics or smooth_start(metrics, "nominal_"))
        and metrics.get("gait/transition_flight_s", 0) <= MAX_TRANSITION_FLIGHT_SECONDS
        and metrics["gait/turn_completed"] == 1.0
        and metrics["gait/max_heading_error_deg"] <= MAX_HEADING_ERROR_DEG
        and metrics["gait/max_speed_error"] <= MAX_SPEED_ERROR
    )


def start_rank(metrics, prefix=""):
    return (
        -metrics[f"gait/{prefix}missed_starts"],
        metrics[f"gait/{prefix}first_steps"],
        metrics[f"gait/{prefix}stands_completed"],
        metrics[f"gait/{prefix}transition_seconds"],
        smooth_start(metrics, prefix),
    )


def gait_rank(metrics, terrain, step_length_sigma_m):
    ok = bool(gait_ok(metrics))
    complete = metrics["gait/min_complete_cycles"] > 0
    score = -sum(
        metrics[key] / scale
        for key, scale in (
            ("gait/stand_drift_m", MAX_STOP_DRIFT_M),
            ("gait/stop_drift_m", MAX_STOP_DRIFT_M),
            ("gait/stand_rms_mps", MAX_STAND_RMS_MPS),
            ("gait/max_speed_error", 0.10),
            ("gait/max_heading_error_deg", 10.0),
            ("gait/max_reach_error_m", 0.10),
            ("gait/max_reach_asymmetry_error_m", 0.10),
            ("gait/max_asymmetry_m", step_length_sigma_m),
            ("gait/max_cycle_joint_rmse_deg", 10.0),
            ("gait/max_midstance_knee_error_deg", MIDSTANCE_KNEE_TOL_DEG),
            ("gait/max_cycle_foot_rmse_m", 0.05),
            ("gait/max_cycle_period_relative_error", 1.0),
            ("gait/start_path_error_m", 0.10),
            ("gait/missed_starts", 0.2),
            ("gait/start_speed_change_mps", MAX_START_SPEED_CHANGE_MPS),
            ("gait/nominal_start_path_error_m", 0.10),
            ("gait/nominal_missed_starts", 0.2),
            ("gait/nominal_start_speed_change_mps", MAX_START_SPEED_CHANGE_MPS),
            ("gait/peak_start_tilt_deg", 10.0),
            ("gait/brake_path_error_m", 0.10),
            ("gait/peak_transition_knee_cost", 1.0),
        )
        if key in metrics
    )
    if not terrain:
        return (ok, bool(complete), float(score))
    return (
        ok,
        *start_rank(metrics, "nominal_"),
        bool(complete),
        *start_rank(metrics),
        metrics["gait/mean_trial_seconds"],
        float(score + metrics["gait/route_fraction"]),
    )


def jax_key(seed):
    import jax
    return jax.random.PRNGKey(int(seed))


def evaluate(path, final):
    config, policy, iteration = load_policy(path)
    seed = int(config.get("seed", 0))
    if final:
        return {"iteration": iteration, **evaluate_commands(config, policy, seed)}
    metrics = gait_metrics(config, policy, seed)
    rank = gait_rank(metrics, _is_terrain(config), config.environment.reward.step_length_sigma_m)
    return rank, metrics


if __name__ == "__main__":
    result = evaluate(sys.argv[1], sys.argv[2] == "final")
    print(json.dumps(result, default=lambda value: value.item(), allow_nan=False))
