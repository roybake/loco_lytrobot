"""Build training scenes from the local robot without editing its MJCF files."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROBOT_ROOT = PROJECT_ROOT / "robot"
IMU_NAMES = ("root", "femur_r", "tibia_r", "foot_r", "femur_l", "tibia_l", "foot_l")
LANE_Y = {"flat": 0.0, "rough": 60.0, "slope_up": 120.0, "slope_down": 140.0}


def import_terrain(spec, path, prefix, y_offset=0.0, rough_transition=True):
    """Import terrain assets/geoms while ignoring foreign robot includes.

    The supplied rough/gap/pit XMLs include a G1 model that isn't in this
    project. Loading their world geometry separately preserves the LYT robot.
    """
    path = Path(path).resolve()
    xml = ET.parse(path)
    assets = {}
    for field in xml.findall("./asset/hfield"):
        if path.name == "rough.xml" and rough_transition:
            transition = path.parent / "rough_transition.bin"
            if not transition.is_file():
                raise FileNotFoundError(f"{transition}; run python -m loco_mujoco.lytrobot.prepare_terrains")
            field.set("file", str(transition))
        asset_path = (path.parent / field.get("file")).resolve()
        if not asset_path.is_file():
            # rough.xml refers to ../height_field.png; the delivered image is
            # beside the XML. Resolve the relocated asset, preserving samples.
            asset_path = path.parent / Path(field.get("file")).name
        if not asset_path.is_file():
            raise FileNotFoundError(asset_path)
        name = prefix + "_" + field.get("name")
        spec.add_hfield(name=name, file=str(asset_path), size=np.fromstring(field.get("size"), sep=" "))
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


def build_spec(task="amp", collision="box", terrain=None, robot_dir=None):
    root = Path(robot_dir).resolve() if robot_dir else ROBOT_ROOT
    spec = mujoco.MjSpec.from_file(str(root / "MJCFmodelposition.xml"))
    # Always resolve assets independently of the working directory.
    for mesh in spec.meshes:
        mesh.file = str(root / Path(mesh.file).name)
    if collision not in ("box", "mesh"):
        raise ValueError("collision must be box or mesh")
    if collision == "box":
        # Match the foot collision proxies in the supplied stair scene while
        # retaining the original meshes and their mass/inertia contributions.
        for geom in spec.geoms:
            if geom.name in ("foot_r", "foot_l", "toe_r", "toe_l"):
                geom.contype = geom.conaffinity = 0
                geom.name = "visual_" + geom.name
        for side, quat in (("r", [0.996877, 0.00187305, -0.0249271, -0.0749063]),
                           ("l", [0.996877, -0.00187305, -0.0249271, 0.0749063])):
            spec.body("foot_" + side).add_geom(
                name="foot_" + side, type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.102, 0.035, 0.02],
                pos=[0.06163, -0.002783 if side == "r" else 0.002783, -0.00899],
                quat=quat, mass=0, contype=1, conaffinity=1, condim=3,
                margin=0.0, gap=0.0,
                friction=[1, 0.01, 0.001], rgba=[0.8, 0.5, 0.1, 0.25])
    floor = spec.geom("floor")
    floor.condim = 3
    floor.friction = [1.0, 0.01, 0.001]
    terrain = dict(terrain or {})
    if task == "deepmimic":
        # Import only terrain: the stair XML contains another robot with
        # different joint limits and must never replace the physical model.
        import_terrain(spec, root / "terrains" / "stairs.xml", "stairs")
    elif task == "amp":
        for kind in terrain.get("types", ["flat", "slope_up", "slope_down", "rough"]):
            if kind == "flat":
                continue
            file = terrain.get("files", {}).get(kind, root / "terrains" / (kind + ".xml"))
            file = Path(file)
            if not file.is_absolute():
                file = PROJECT_ROOT / file
            import_terrain(spec, file, kind, LANE_Y[kind], terrain.get("smooth_ground_interfaces", True))
    else:
        raise ValueError("task must be amp or deepmimic")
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

