"""Recorded motion features and landing distances for autonomous command AMP."""

import mujoco
import numpy as np

from loco_mujoco.trajectory import TrajectoryTransitions
from .contacts import reference_ground_contacts
from .motion import load_clip
from .walking import yaw


def prepare_command_reference(env):
    feature = env.obs_container["amp_features"]
    data = mujoco.MjData(env.model)
    velocity_start = 5 + len(feature.joint_qpos)
    velocity_stop = velocity_start + 6 + len(feature.joint_qvel)
    env.command_velocity_slice = slice(velocity_start, velocity_stop)
    recordings, standing, step_targets = [], [], []
    foot_geoms = [
        env.model.body_geomadr[env.model.body(f"foot_{side}").id] for side in ("r", "l")
    ]
    for path in env.reference_expert_paths:
        with np.load(path) as source:
            count = len(source["split_points"]) - 1
        for clip in range(count):
            poses, velocities, _ = load_clip(
                path,
                env.model,
                env.dt,
                env.reference_clip_to_joint_limits,
                preserve_root_xy_velocity=True,
                clip_index=clip,
            )
            table, contacts, leads = [], [], []
            for pose, velocity in zip(poses, velocities, strict=True):
                data.qpos[:], data.qvel[:] = pose, velocity
                mujoco.mj_kinematics(env.model, data)
                table.append(feature.kinematic_features(env, data, np, np.zeros(2), ground_height=0.0))
                contacts.append(reference_ground_contacts(env, data))
                direction = np.array(
                    [np.cos(yaw(pose[3:7], np)), np.sin(yaw(pose[3:7], np))]
                )
                span = (
                    data.geom_xpos[foot_geoms[0], :2]
                    - data.geom_xpos[foot_geoms[1], :2]
                ) @ direction
                leads.append((span, -span))
            table = np.asarray(table, dtype=np.float32)
            contacts, leads = np.asarray(contacts), np.asarray(leads)
            speed = float(np.linalg.norm(poses[-1, :2] - poses[0, :2])) / (
                (len(poses) - 1) * env.dt
            )
            straight = path.stem in ("B3_walk", "walk_1p0_straight")
            recordings.append((table, speed if straight else None))
            if path.stem in (
                "B1_stand_to_walk",
                "B2_walk_to_stand",
                "B2_t2_walk_to_stand",
            ):
                supported = np.flatnonzero(contacts.all(-1))
                if not len(supported):
                    raise ValueError(f"{path}: no double-support pose for standing")
                motion = np.linalg.norm(
                    table[supported, velocity_start:velocity_stop], axis=-1
                )
                # A static hold has zero velocities at both ends of the AMP window.
                pose = table[supported[motion.argmin()]].copy()
                pose[velocity_start:velocity_stop] = 0.0
                standing.append(pose)
            if straight:
                air = np.zeros(2)
                landings = [[], []]
                for contact, lead in zip(contacts, leads, strict=True):
                    down = contact & (air >= 0.04)
                    for side in range(2):
                        if down[side] and lead[side] > 0:
                            landings[side].append(lead[side])
                    air = np.where(contact, 0.0, air + env.dt)
                if any(not side for side in landings):
                    raise ValueError(f"{path}: missing alternating landings")
                step_targets.append(
                    (speed, float(np.mean([np.median(side) for side in landings])))
                )
    if not standing or not step_targets:
        raise ValueError(
            "Command AMP requires recorded double support and straight walking"
        )
    env.command_reference = recordings
    env.command_standing = np.asarray(standing, dtype=np.float32)
    targets = np.asarray(sorted(step_targets))
    env.step_target_speeds, env.step_target_lengths = targets.T.astype(np.float32)


def command_dataset(env, rng_key):
    import jax.numpy as jnp

    rng = np.random.default_rng(np.asarray(rng_key) if rng_key is not None else 0)
    from .amp_samples import expert_windows
    features = jnp.asarray(expert_windows(
        env.command_reference, env.command_standing, env.walking_commands["walking_speed_range"],
        env.obs_container["amp_features"].history_offset, env.command_velocity_slice, env.expert_samples, rng))
    # AMP consumes the temporal feature window directly; no actor inputs or
    # reference tendon commands are constructed for demonstrations.
    zeros = jnp.zeros(len(features))
    return TrajectoryTransitions(features, features, zeros, zeros)
