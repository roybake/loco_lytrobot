"""Per-environment contact geometry for CPU evaluation and MJX-Warp training."""
import mujoco
import numpy as np


CONTACT_SENSOR_PREFIX = "lyt_contact_"
CONTACT_WIDTH = 5  # found, distance, normal XYZ
FOOT_GEOM_NAMES = tuple(f"{part}_{side}" for side in ("r", "l") for part in ("foot", "toe"))


def add_contact_sensors(spec):
    """Report every ground/foot contact without reading Warp's pooled buffers."""
    fields = (mujoco.mjtConDataField.mjCONDATA_FOUND,
              mujoco.mjtConDataField.mjCONDATA_DIST,
              mujoco.mjtConDataField.mjCONDATA_NORMAL)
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


def init_contact_indices(env):
    model = env.model
    sensors = [i for i in range(model.nsensor)
               if model.sensor(i).name.startswith(CONTACT_SENSOR_PREFIX)]
    env.contact_sensor_indices = np.concatenate([
        np.arange(model.sensor_adr[i], model.sensor_adr[i]+model.sensor_dim[i]) for i in sensors])
    env.contact_geom_pairs = np.concatenate([
        np.tile([model.sensor_objid[i], model.sensor_refid[i]],
                (model.sensor_dim[i]//CONTACT_WIDTH, 1)) for i in sensors])


def contact_geometry(env, data, backend):
    """Return geom pairs, distances and geom1-to-geom2 normal Z components."""
    if backend == np:
        return data.contact.geom, data.contact.dist, data.contact.frame.reshape((-1, 3, 3))[:, 0, 2]
    values = data.sensordata[env.contact_sensor_indices].reshape((-1, CONTACT_WIDTH))
    pairs = backend.where(values[:, :1] > 0, backend.asarray(env.contact_geom_pairs), -1)
    return pairs, values[:, 1], values[:, 4]


def reference_ground_contacts(env, data):
    """Label reference support within 2 mm, including positive mesh gaps.

    Zero collision margins omit separated geometries from data.contact, even
    when a demonstrated stance foot lies within the support tolerance.
    """
    tolerance = 0.002
    pairs = np.unique(env.contact_geom_pairs, axis=0)
    return np.asarray([
        any(mujoco.mj_geomDistance(env.model, data, int(ground),
                                  int(foot),
                                  2*tolerance, None) <= tolerance
            for ground, foot in pairs if env.model.geom_bodyid[foot] in bodies)
        for bodies in env.foot_contact_body_ids], dtype=bool)
