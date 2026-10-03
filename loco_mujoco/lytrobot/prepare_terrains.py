"""Create six degree slopes and smooth entrances/exits beside the source XMLs."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .model import ROBOT_ROOT


def smoothstep(value):
    value = np.clip(value, 0, 1)
    return value*value*(3-2*value)


def write_heightfield(folder, name, height, half_size, center, elevation):
    elevation = np.asarray(elevation, dtype="<f4")
    rows, cols = elevation.shape
    binary = folder / (name + ".bin")
    binary.write_bytes(struct.pack("<ii", rows, cols)+elevation.tobytes())
    xml = ET.Element("mujoco", model=name)
    ET.SubElement(ET.SubElement(xml, "asset"), "hfield", name=name, file=binary.name,
                  size=f"{half_size[0]:.12g} {half_size[1]:.12g} {height:.12g} 0.1")
    world = ET.SubElement(xml, "worldbody")
    ET.SubElement(world, "geom", name=name, type="hfield", hfield=name,
                  pos=" ".join(f"{x:.12g}" for x in center), condim="3", friction="1 0.01 0.001", group="2")
    ET.indent(xml, space="  ")
    ET.ElementTree(xml).write(folder / (name + ".xml"), encoding="unicode", xml_declaration=False)


def ramp_progress(t, transition=0.5, constant=4.0):
    """Integral of a grade rising from 0 to 1, staying 1, then falling to 0."""
    t = np.asarray(t)
    total = constant+2*transition
    a = np.clip(t/transition, 0, 1)
    first = transition*(a**3-0.5*a**4)
    middle = np.clip(t-transition, 0, constant)
    b = np.clip((t-transition-constant)/transition, 0, 1)
    last = transition*(b-b**3+0.5*b**4)
    return np.where(t <= 0, 0, np.where(t >= total, constant+transition, first+middle+last))


def prepare(directory=None):
    folder = Path(directory).resolve() if directory else ROBOT_ROOT / "terrains"
    folder.mkdir(parents=True, exist_ok=True)
    grade = np.tan(np.deg2rad(6.0))
    x = np.linspace(0, 15, 601)
    profile = grade*(ramp_progress(x-2)-ramp_progress(x-8))
    height = float(profile.max())
    y = np.linspace(-1.5, 1.5, 61)
    shoulder = 1-smoothstep((np.abs(y)-0.8)/0.7)
    elevations = shoulder[:, None]*profile[None, :]/height
    write_heightfield(folder, "slope_up", height, (7.5, 1.5), (7.5, 0, 0), elevations)
    # Translate the return descent to the same forward task interval as the
    # ascent. The lead-in rises before x=2; the main x=2.5..6.5 run descends.
    write_heightfield(folder, "slope_down", height, (7.5, 1.5), (1.5, 0, 0), elevations)

    # Preserve all central rough samples, taper only the perimeter. Read the
    # samples through MuJoCo so PNG orientation/normalization are unchanged.
    source = ET.parse(folder / "rough.xml").find("./asset/hfield")
    png = (folder / source.get("file")).resolve()
    if not png.exists():
        png = folder / Path(source.get("file")).name
    size = np.fromstring(source.get("size"), sep=" ")
    spec = mujoco.MjSpec()
    spec.add_hfield(name="rough", file=str(png), size=size)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="rough")
    model = spec.compile()
    rows, cols = int(model.hfield_nrow[0]), int(model.hfield_ncol[0])
    samples = model.hfield_data.reshape(rows, cols).copy()
    xx, yy = np.linspace(-size[0], size[0], cols), np.linspace(-size[1], size[1], rows)
    taper = smoothstep((size[0]-np.abs(xx))/1.5)[None, :]*smoothstep((size[1]-np.abs(yy))/1.5)[:, None]
    transitioned = samples*taper
    write_heightfield(folder, "rough_transition", float(size[2]), size[:2], (0, 0, 0), transitioned)

    manifest = {
        "slope_angle_deg": 6.0, "slope_transition_length_m": 0.5,
        "slope_constant_grade_intervals": {"up": [2.5, 6.5], "down": [2.5, 6.5]},
        "rough_source": str((folder / "rough.xml").resolve()),
        "rough_image_sha256": hashlib.sha256(png.read_bytes()).hexdigest(),
        "rough_perimeter_transition_m": 1.5, "stairs_transition": False,
        "original_terrain_files_modified": False,
    }
    (folder / "training_terrain_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared slope XMLs and smooth ground interfaces in {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory")
    args = parser.parse_args()
    prepare(args.directory)


if __name__ == "__main__":
    main()
