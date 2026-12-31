"""Recorded motion features and landing distances for autonomous command AMP."""

import mujoco
import numpy as np

from loco_mujoco.trajectory import TrajectoryTransitions
from .contacts import reference_ground_contacts
from .command_config import STRAIGHT_WALKS
from .gait_cycle import StraightGait, first_step_distance
from .motion import load_clip
from .walking import yaw


def prepare_command_reference(env):
    feature = env.obs_container["amp_features"]
    data = mujoco.MjData(env.model)
    velocity_start = 5 + len(feature.joint_qpos)
    velocity_stop = velocity_start + 6 + len(feature.joint_qvel)
    env.command_velocity_slice = slice(velocity_start, velocity_stop)
    recordings, standing = [], []
    walk = first_step = None
    foot_geoms = [env.model.geom(f"foot_{side}").id for side in ("r", "l")]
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
            table, contacts, feet = [], [], []
            for pose, velocity in zip(poses, velocities, strict=True):
                data.qpos[:], data.qvel[:] = pose, velocity
                mujoco.mj_kinematics(env.model, data)
                table.append(feature.kinematic_features(env, data, np, np.zeros(2), ground_height=0.0))
                contacts.append(reference_ground_contacts(env, data))
                feet.append(data.geom_xpos[foot_geoms, :2])
            table = np.asarray(table, dtype=np.float32)
            contacts, feet = np.asarray(contacts), np.asarray(feet)
            headings = yaw(poses[:, 3:7].T, np)
            direction = np.stack((np.cos(headings), np.sin(headings)), axis=-1)
            speed = float(np.linalg.norm(poses[-1, :2] - poses[0, :2])) / (
                (len(poses) - 1) * env.dt
            )
            straight = path.stem in STRAIGHT_WALKS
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
            if path.stem == "B1_stand_to_walk":
                travel = (feet - feet[0]) @ direction[0]
                minimum = first_step_distance(env.walking_commands["walking_speed_range"][0])
                air = np.zeros(2)
                for tick, contact in enumerate(contacts):
                    landed = contact & (air >= 0.04) & (travel[tick] >= minimum)
                    if landed.any():
                        swing = int(landed.argmax())
                        first_step = (swing, table[:tick+1], travel[:tick+1, swing].astype(np.float32))
                        break
                    air = np.where(contact, 0.0, air + env.dt)
            if straight:
                span = ((feet[:, 0] - feet[:, 1]) * direction).sum(axis=-1)
                leads = np.stack((span, -span), axis=-1)
                air = np.zeros(2)
                landings = [[], []]
                leading, landed = None, False
                for contact, lead in zip(contacts, leads, strict=True):
                    side = 0 if lead[0] > 0 else 1
                    if side != leading:
                        leading, landed = side, False
                    if not landed and contact[side] and air[side] >= 0.04:
                        landings[side].append(abs(lead[side]))
                        landed = True
                    air = np.where(contact, 0.0, air + env.dt)
                if not all(landings):
                    raise ValueError(f"{path}: missing alternating landings")
                preferred = float(np.mean([np.median(side) for side in landings]))
                walk, walk_contacts, env.reference_speed = table, contacts, speed
    if not standing or first_step is None or walk is None:
        raise ValueError("Command AMP requires double support, a B1 first landing and B3_walk")
    env.command_reference = recordings
    env.command_standing = np.asarray(standing, dtype=np.float32)
    env.gait = StraightGait(walk, env.command_standing.mean(0), walk_contacts,
                            env.reference_speed, preferred, env.dt, first_step)


def command_dataset(env, rng_key):
    import jax.numpy as jnp

    rng = np.random.default_rng(int(np.asarray(rng_key)[-1]) if rng_key is not None else 0)
    from .amp_samples import expert_windows
    features = jnp.asarray(expert_windows(
        env.command_reference, env.command_standing, env.walking_commands["walking_speed_range"],
        env.obs_container["amp_features"].history_offset, env.command_velocity_slice, env.expert_samples, rng))
    # AMP consumes the temporal feature window directly; no actor inputs or
    # reference tendon commands are constructed for demonstrations.
    zeros = jnp.zeros(len(features))
    return TrajectoryTransitions(features, features, zeros, zeros)
