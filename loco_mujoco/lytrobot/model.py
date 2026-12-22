"""Build training scenes from the local robot without editing its MJCF files."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .contacts import FOOT_GEOM_NAMES, add_contact_sensors


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROBOT_ROOT = PROJECT_ROOT / "robot"
STAIR_SCENE = "MJCFmodel_stair.xml"
IMU_NAMES = ("root", "femur_r", "tibia_r", "foot_r", "femur_l", "tibia_l", "foot_l")
LANE_Y = {"flat": 0.0, "rough": 60.0, "slope_up": 120.0, "slope_down": 140.0}
TERRAIN_FILES = {"rough": "rough.xml", "slope_up": "slope.xml", "slope_down": "slope.xml",
                 "complex": "scene_terrain.xml"}


def import_terrain(spec, path, prefix, y_offset=0.0):
    """Import the current terrain's inline heightfields and world geometry."""
    path = Path(path).resolve()
    xml = ET.parse(path)
    assets = {}
    for field in xml.findall("./asset/hfield"):
        name = prefix + "_" + field.get("name")
        spec.add_hfield(name=name, size=np.fromstring(field.get("size"), sep=" "),
                        nrow=int(field.get("nrow")), ncol=int(field.get("ncol")),
                        userdata=np.fromstring(field.get("elevation"), sep=" "))
        assets[field.get("name")] = name
    for index, geom in enumerate(xml.findall("./worldbody/geom")):
        if geom.get("name") == "floor":
            continue
        kind = geom.get("type", "sphere")
        supported = {"box": mujoco.mjtGeom.mjGEOM_BOX, "hfield": mujoco.mjtGeom.mjGEOM_HFIELD,
                     "plane": mujoco.mjtGeom.mjGEOM_PLANE}
        if kind not in supported:
            raise ValueError(f"{path}: unsupported terrain geometry {kind}")
        pos = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
        pos[1] += y_offset
        attrs = {"name": prefix + "_" + geom.get("name", str(index)), "type": supported[kind],
                 "pos": pos, "quat": np.fromstring(geom.get("quat", "1 0 0 0"), sep=" "),
                 "contype": 1, "conaffinity": 1, "group": 2, "condim": int(geom.get("condim", "3")),
                 "friction": np.fromstring(geom.get("friction", "1 0.005 0.0001"), sep=" "),
                 "rgba": np.fromstring(geom.get("rgba", "0.8 0.9 0.8 1"), sep=" ")}
        if geom.get("size"):
            attrs["size"] = np.fromstring(geom.get("size"), sep=" ")
        if kind == "hfield":
            attrs["hfieldname"] = assets[geom.get("hfield")]
            attrs["margin"] = 0.0
            attrs["gap"] = 0.0
        spec.worldbody.add_geom(**attrs)
    return str(path)


def build_spec(task="amp", collision="mesh", terrain=None, robot_dir=None, *, training=False):
    if task not in ("amp", "deepmimic"):
        raise ValueError("task must be amp or deepmimic")
    root = Path(robot_dir).resolve() if robot_dir else ROBOT_ROOT
    robot = root / ("train.xml" if training else "MJCFmodelfinal.xml")
    if task == "deepmimic":
        # Keep one staircase and solver configuration for both robot meshes.
        scene = ET.parse(root / STAIR_SCENE).getroot()
        scene.find("include").set("file", str(robot))
        spec = mujoco.MjSpec.from_string(ET.tostring(scene, encoding="unicode"))
    else:
        spec = mujoco.MjSpec.from_file(str(robot))
    # Always resolve assets independently of the working directory.
    for mesh in spec.meshes:
        mesh.file = str(root / mesh.file)
    # Use the foot mesh names for collision lookup and contact sensors.
    for geom in spec.geoms:
        if geom.type == mujoco.mjtGeom.mjGEOM_MESH and geom.meshname in FOOT_GEOM_NAMES:
            geom.name = geom.meshname
    for geom in spec.worldbody.geoms:
        geom.group = 2
    if collision != "mesh":
        raise ValueError("Plan1_Hip55 uses its foot and toe collision meshes")
    floor = spec.geom("floor")
    floor.condim = 3
    floor.friction = [1.0, 0.01, 0.001]
    terrain = dict(terrain or {})
    # The DeepMimic model already contains its staircase and platform.
    if task == "amp":
        for kind in terrain.get("types", ["flat", "slope_up", "slope_down", "rough"]):
            if kind == "flat":
                continue
            file = terrain.get("files", {}).get(kind, root / "terrains" / TERRAIN_FILES[kind])
            file = Path(file)
            if not file.is_absolute():
                file = PROJECT_ROOT / file
            if kind == "complex":
                spec.delete(floor)
                for light in list(spec.lights):
                    spec.delete(light)
                for texture in list(spec.textures):
                    if texture.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
                        spec.delete(texture)
                scene = mujoco.MjSpec.from_file(str(file))
                for geom in scene.worldbody.geoms:
                    if geom.contype or geom.conaffinity:
                        geom.priority = 1  # Use sampled ground friction even below the foot's friction.
                for field in scene.hfields:
                    field.file = str(file.parent / field.file)
                spec.attach(scene, prefix="course_", frame=spec.worldbody.add_frame())
                spec.visual.headlight = scene.visual.headlight
            else:
                import_terrain(spec, file, kind, LANE_Y[kind])
    # Robot contact geometry is restricted to the supplied feet and toes.
    for geom in spec.geoms:
        if geom.parent.name != "world" and geom.name not in FOOT_GEOM_NAMES:
            geom.contype = geom.conaffinity = 0
        # Warp MULTICCD requires zero margins for box/mesh contacts. Apply
        # after terrain assembly so CPU and GPU use the same contact surface.
        if geom.contype or geom.conaffinity:
            geom.margin = geom.gap = 0.0
    add_contact_sensors(spec)
    return spec


def heightfield_surfaces(model):
    """Static data used by JAX to query the original terrain heightfields."""
    fields = []
    for gid in range(model.ngeom):
        if model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_HFIELD:
            continue
        hid = model.geom_dataid[gid]
        rows, cols = model.hfield_nrow[hid], model.hfield_ncol[hid]
        start = model.hfield_adr[hid]
        fields.append((model.geom_pos[gid].copy(), model.hfield_size[hid].copy(),
                       model.hfield_data[start:start+rows*cols].reshape(rows, cols).copy()))
    return fields


def surface_height(x, y, fields, backend):
    height = backend.asarray(0.0)
    for pos, size, samples in fields:
        rows, cols = samples.shape
        fx = backend.clip((x-pos[0]+size[0])/(2*size[0])*(cols-1), 0, cols-1-1e-5)
        fy = backend.clip((y-pos[1]+size[1])/(2*size[1])*(rows-1), 0, rows-1-1e-5)
        ix, iy = fx.astype(int), fy.astype(int)
        dx, dy = fx-ix, fy-iy
        z = backend.asarray(samples)
        # Continuous interpolation for fall detection. Reset uses an exact
        # MuJoCo raycast, so minor triangulation differences cannot sink feet.
        value = (z[iy, ix]*(1-dx)*(1-dy)+z[iy, ix+1]*dx*(1-dy)
                 +z[iy+1, ix]*(1-dx)*dy+z[iy+1, ix+1]*dx*dy)*size[2]+pos[2]
        inside = (backend.abs(x-pos[0]) <= size[0]) & (backend.abs(y-pos[1]) <= size[1])
        height = backend.where(inside, backend.maximum(height, value), height)
    return height

