"""Prepare recorded straight walking references."""
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
DT = 0.01


def build_model():
    spec = mujoco.MjSpec.from_file(str(ROOT / "robot/MJCFmodelfinal.xml"))
    feet = {f"{part}_{side}" for side in ("r", "l") for part in ("foot", "toe")}
    for geom in spec.geoms:
        if geom.meshname in feet:
            geom.name = geom.meshname
        elif geom.parent.name != "world":
            geom.contype = geom.conaffinity = 0
        if geom.contype or geom.conaffinity:
            geom.margin = geom.gap = 0
    return spec.compile()


def couple(model, q):
    for kind, child, parent, coefficients in zip(
            model.eq_type, model.eq_obj1id, model.eq_obj2id, model.eq_data, strict=True):
        if kind == mujoco.mjtEq.mjEQ_JOINT and parent >= 0:
            q[..., model.jnt_qposadr[child]] = np.polynomial.polynomial.polyval(
                q[..., model.jnt_qposadr[parent]], coefficients[:5])


def velocities(model, q, periodic=False):
    v = np.empty((len(q), model.nv))
    for i in range(len(q)):
        if periodic:
            if i == len(q) - 1:
                v[i] = v[0]
                continue
            before = q[i - 1].copy() if i else q[-2].copy()
            if i == 0:
                before[:2] -= q[-1, :2] - q[0, :2]
            mujoco.mj_differentiatePos(model, v[i], 2 * DT, before, q[i + 1])
        else:
            a, b = max(0, i - 1), min(len(q) - 1, i + 1)
            mujoco.mj_differentiatePos(model, v[i], (b - a) * DT, q[a], q[b])
    return v


def read_motion(model, path, rate=1.0):
    with np.load(path) as data:
        names, raw = data["joint_names"].tolist(), data["qpos"]
        hz = float(data["frequency"]) * rate
    source = np.broadcast_to(model.qpos0, (len(raw), model.nq)).copy()
    source[:, :7] = raw[:, :7]
    for joint in range(1, model.njnt):
        name = model.joint(joint).name
        if name in names:
            source[:, model.jnt_qposadr[joint]] = raw[:, 6 + names.index(name)]
        elif not name.startswith("mtp_angle_"):
            raise ValueError(f"{path}: missing joint {name}")
    times = np.arange(len(source)) / hz
    ticks = np.minimum(np.arange(int(np.floor(times[-1] / DT + 1e-9)) + 1) * DT, times[-1])
    q = interp1d(times, source, axis=0)(ticks)
    q[:, 3:7] = Slerp(times, Rotation.from_quat(source[:, [4, 5, 6, 3]]))(
        ticks).as_quat()[:, [3, 0, 1, 2]]
    couple(model, q)
    return q


def save(model, output, name, source, rate=1.0, periodic=False, **tags):
    q = read_motion(model, source, rate)
    stop = len(q) - 1 if periodic else len(q)
    # Smooth 30 ms of the source clock, preserving joint shape and phase.
    q[:stop, 7:] = gaussian_filter1d(q[:stop, 7:], sigma=0.03 / rate / DT, axis=0,
                                    mode="wrap" if periodic else "nearest")
    couple(model, q)
    data = mujoco.MjData(model)
    floor = model.geom("floor").id
    feet = [model.geom(f"{part}_{side}").id for side in ("r", "l") for part in ("foot", "toe")]
    for pose in q[:stop]:
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        distance = min(mujoco.mj_geomDistance(model, data, floor, foot, 1., None) for foot in feet)
        pose[2] += 0.0005 - distance
    if periodic:
        displacement = q[-1, :2] - q[0, :2]
        q[-1] = q[0]
        q[-1, :2] += displacement
    joints = np.flatnonzero(model.jnt_limited)
    values = q[:, model.jnt_qposadr[joints]]
    if (values < model.jnt_range[joints, 0] - 1e-6).any() or (values > model.jnt_range[joints, 1] + 1e-6).any():
        raise ValueError("Recorded motion exceeds the robot's physical joint limits")
    np.savez_compressed(output / f"{name}.npz", qpos=q, qvel=velocities(model, q, periodic),
                        frequency=1 / DT, split_points=np.array([0, len(q)]), loop=periodic,
                        joint_names=np.array([model.joint(i).name for i in range(model.njnt)]),
                        provenance=np.asarray(f"{source.relative_to(ROOT)}; joint-curve smoothing and ground alignment"),
                        **tags)
    print(f"{name}: {len(q)} frames", flush=True)


def main():
    model = build_model()
    base = ROOT / "robot/reference_data"
    output = base / "prepared"
    output.mkdir(exist_ok=True)
    walking = base / "walk_1p0mps_40hz.npz"
    save(model, output, "walking_cycle", walking, periodic=True)
    save(model, output, "stand_walk_stand", base / "stand_walk9_stand_40hz.npz")
    for speed in range(6, 15):
        save(model, output, f"walk_{speed // 10}p{speed % 10}_straight", walking,
             rate=speed / 10, speed_m_s=speed / 10, yaw_rate_rad_s=0.)
    for speed in (0, *range(6, 15)):
        for direction in ("left", "right"):
            (output / f"walk_{speed // 10}p{speed % 10}_{direction}.npz").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
