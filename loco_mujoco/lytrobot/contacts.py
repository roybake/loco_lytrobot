"""Per-environment contact geometry for CPU evaluation and MJX-Warp training."""
import mujoco
import numpy as np


CONTACT_SENSOR_PREFIX = "lyt_contact_"
FORCE_SENSOR_PREFIX = "lyt_ground_force_"
TERRAIN_FORCE_PREFIX = "lyt_terrain_force_"
FOOT_GEOM_NAMES = tuple(f"{part}_{side}" for side in ("r", "l") for part in ("foot", "toe"))


def add_contact_sensors(spec, *, command_amp=False, terrain=False):
    """Report every ground/foot contact without reading Warp's pooled buffers."""
    fields = (mujoco.mjtConDataField.mjCONDATA_FOUND,
              mujoco.mjtConDataField.mjCONDATA_DIST,
              mujoco.mjtConDataField.mjCONDATA_NORMAL)
    if command_amp:
        fields += (mujoco.mjtConDataField.mjCONDATA_POS,)
    dataspec = sum(1 << int(field) for field in fields)
    feet = [geom for geom in spec.geoms if geom.name in FOOT_GEOM_NAMES]
    for ground in spec.worldbody.geoms:
        for foot in feet:
            if not ((ground.contype & foot.conaffinity) or (foot.contype & ground.conaffinity)):
                continue
            spec.add_sensor(
                name=f"{CONTACT_SENSOR_PREFIX}{ground.name}_{foot.name}",
                type=mujoco.mjtSensor.mjSENS_CONTACT,
                objtype=mujoco.mjtObj.mjOBJ_GEOM, objname=ground.name,
                reftype=mujoco.mjtObj.mjOBJ_GEOM, refname=foot.name,
                intprm=[dataspec, 0, mujoco.mjMAXCONPAIR])
            if terrain and command_amp:
                continue
            spec.add_sensor(
                name=f"{FORCE_SENSOR_PREFIX}{ground.name}_{foot.name}",
                type=mujoco.mjtSensor.mjSENS_CONTACT,
                objtype=mujoco.mjtObj.mjOBJ_GEOM, objname=ground.name,
                reftype=mujoco.mjtObj.mjOBJ_GEOM, refname=foot.name,
                # netforce reduction returns the sum in world coordinates.
                intprm=[1 << int(mujoco.mjtConDataField.mjCONDATA_FORCE), 3, 1])

    if terrain and command_amp:
        for foot in feet:
            # SuperMimic scores all contacts. The critic needs only the force
            # exerted by the terrain on this geom, with the ground first.
            spec.add_sensor(
                name=f"{FORCE_SENSOR_PREFIX}{foot.name}",
                type=mujoco.mjtSensor.mjSENS_CONTACT,
                objtype=mujoco.mjtObj.mjOBJ_GEOM, objname=foot.name,
                intprm=[1 << int(mujoco.mjtConDataField.mjCONDATA_FORCE), 3, 1])
            spec.add_sensor(
                name=f"{TERRAIN_FORCE_PREFIX}{foot.name}",
                type=mujoco.mjtSensor.mjSENS_CONTACT,
                objtype=mujoco.mjtObj.mjOBJ_BODY, objname="world",
                reftype=mujoco.mjtObj.mjOBJ_GEOM, refname=foot.name,
                intprm=[1 << int(mujoco.mjtConDataField.mjCONDATA_FORCE), 3, 1])


def init_contact_indices(env):
    model = env.model
    env.robot_body_mass = np.where(model.body_rootid == model.body("pelvis").id, model.body_mass, 0)
    sensors = [i for i in range(model.nsensor)
               if model.sensor(i).name.startswith(CONTACT_SENSOR_PREFIX)]
    env.contact_width = int(model.sensor_dim[sensors[0]] // mujoco.mjMAXCONPAIR)
    env.contact_sensor_indices = np.concatenate([
        np.arange(model.sensor_adr[i], model.sensor_adr[i]+model.sensor_dim[i]) for i in sensors])
    env.contact_geom_pairs = np.concatenate([
        np.tile([model.sensor_objid[i], model.sensor_refid[i]],
                (model.sensor_dim[i]//env.contact_width, 1)) for i in sensors])
    env.contact_margins = model.geom_margin[env.contact_geom_pairs].sum(-1)

    def force_indices(prefix):
        return np.asarray([[
            np.arange(model.sensor_adr[i], model.sensor_adr[i]+3)
            for i in range(model.nsensor)
            if model.sensor(i).name.startswith(prefix) and model.sensor(i).name.endswith(f"_{side}")]
            for side in ("r", "l")])

    env.foot_force_sensor_indices = force_indices(FORCE_SENSOR_PREFIX)
    env.ground_reaction_indices = (force_indices(TERRAIN_FORCE_PREFIX) if env.terrain_types == ["complex"]
                                   else env.foot_force_sensor_indices)


def body_weight(env, carry, backend):
    random = carry.domain_randomizer_state
    return (backend.sum(backend.asarray(env.robot_body_mass)*random.mass)+random.payload)*random.gravity


def normalized_ground_forces(env, data, carry, backend):
    forces = backend.sum(data.sensordata[env.ground_reaction_indices], axis=1)
    return forces/body_weight(env, carry, backend)


def foot_force_ratio(env, data, carry, backend):
    forces = backend.sum(data.sensordata[env.foot_force_sensor_indices], axis=1)
    return backend.linalg.norm(forces, axis=-1)/body_weight(env, carry, backend)


def foot_impact_penalty(force_ratio, backend):
    return (backend.clip(force_ratio-1.5, 0.0, None)**2).sum(-1)


def contact_geometry(env, data, backend):
    """Return geom pairs, distances and geom1-to-geom2 normal Z components."""
    if backend == np:
        return data.contact.geom, data.contact.dist, data.contact.frame.reshape((-1, 3, 3))[:, 0, 2]
    values = data.sensordata[env.contact_sensor_indices].reshape((-1, env.contact_width))
    pairs = backend.where(values[:, :1] > 0, backend.asarray(env.contact_geom_pairs), -1)
    return pairs, values[:, 1], values[:, -1]


def reference_ground_distances(env, data):
    """Signed distance from each foot's colliders to the ground."""
    pairs = np.unique(env.contact_geom_pairs, axis=0)
    plane_z = 0.0
    if env.course is not None:
        # Recordings use a level floor at Z=0. Only compare with the parallel
        # base plane, then express its distances relative to the recording floor.
        pairs = pairs[pairs[:, 0] == env.course.plane_id]
        plane_z = env.course.plane_z
    return plane_z + np.asarray([
        min(mujoco.mj_geomDistance(env.model, data, int(ground), int(foot), 1.0, None)
            for ground, foot in pairs if env.model.geom_bodyid[foot] in bodies)
        for bodies in env.foot_contact_body_ids])


def reference_ground_contacts(env, data):
    """Label reference support within 2 mm, including positive mesh gaps."""
    return reference_ground_distances(env, data) <= 0.002


def sole_regions(env, data, backend):
    # Contact slots are ordered by MuJoCo field ID: found, distance, position, normal.
    values = data.sensordata[env.contact_sensor_indices].reshape(-1, env.contact_width)
    distance, points, normal_z = values[:, 1], values[:, 2:5], values[:, -1]
    foot_ids = env.contact_geom_pairs[:, 1]
    active = (values[:, 0] > 0) & (distance < env.contact_margins)
    touching = backend.asarray(foot_ids[:, None] == env._reward_function.foot_geom_ids) & active[:, None]
    foot, toe = touching[:, ::2], touching[:, 1::2]
    offset = points[:, None] - data.xpos[env.foot_body_ids]
    axis = data.xmat[env.foot_body_ids].reshape(2, 3, 3)[:, :, 0]
    front = (offset * axis).sum(-1) >= 0.04
    slope = backend.abs(normal_z) < np.cos(np.deg2rad(1))
    return backend.stack(((foot & ~front).any(0), (foot & front).any(0), toe.any(0),
                          ((foot | toe) & slope[:, None]).any(0))).astype(float)
