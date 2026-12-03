# Speed-indexed straight walks: short quick steps when slow, long slower steps when fast.
# The recorded 1.0 m/s cycle is retargeted in the sagittal plane: each foot's fore-aft
# excursion in the pelvis frame is scaled and the hip, knee and ankle are re-solved (the
# pelvis is lowered for the longest steps). The root is re-fitted to the planted feet and
# the clip is time-scaled so that it travels at the requested speed.
import argparse

import mujoco
import numpy as np

from supermimic.tasks.lyt.config import (
  STRIDE_SPEEDS,
  WALKING_CYCLE,
  RobotConfig,
  step_length,
  stride_reference,
)
from supermimic.tasks.lyt.reference import align_root_to_support
from supermimic.tasks.lyt.robot import build_model

DT = 0.01
SOURCE = WALKING_CYCLE
JOINTS = ("hip_flexion", "knee_angle", "ankle_angle")
# The pelvis has to drop a little once a step gets longer than the recording's, or the
# stance leg cannot reach. Dropping it more than necessary only flexes both knees, so the
# generation uses the smallest drop that still solves.
DROP_SLOPE = 0.14
DROP_MARGIN = 0.0015
DROP_STEP = 0.002
MAX_DROP = 0.04
# Step length measured per scale on the 1.0 m/s cycle, used as the first guess.
SCALES = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2])
STEPS = np.array([0.326, 0.390, 0.454, 0.516, 0.577, 0.643, 0.685, 0.720])


def couple(model, q):
  for kind, child, parent, coefficients in zip(
    model.eq_type, model.eq_obj1id, model.eq_obj2id, model.eq_data, strict=True
  ):
    if kind == mujoco.mjtEq.mjEQ_JOINT and parent >= 0:
      q[model.jnt_qposadr[child]] = np.polynomial.polynomial.polyval(
        q[model.jnt_qposadr[parent]], coefficients[:5]
      )


class Legs:
  def __init__(self, model):
    self.model, self.data = model, mujoco.MjData(model)
    self.pelvis = model.body("pelvis").id
    self.feet = [model.body(f"foot_{side}").id for side in "rl"]
    ids = [[model.joint(f"{name}_{side}").id for name in JOINTS] for side in "rl"]
    self.address = [model.jnt_qposadr[row] for row in ids]
    self.limits = [model.jnt_range[row].T for row in ids]

  def pose(self, q, foot):
    self.data.qpos[:] = q
    mujoco.mj_kinematics(self.model, self.data)
    rotation = self.data.xmat[self.pelvis].reshape(3, 3)
    offset = self.data.xpos[self.feet[foot]] - self.data.xpos[self.pelvis]
    attitude = rotation.T @ self.data.xmat[self.feet[foot]].reshape(3, 3)
    return rotation.T @ offset, float(np.arctan2(attitude[0, 2], attitude[2, 2]))

  def residual(self, q, foot, target):
    position, pitch = self.pose(q, foot)
    error = target[1] - pitch
    return np.array(
      [
        target[0][0] - position[0],
        target[0][2] - position[2],
        np.arctan2(np.sin(error), np.cos(error)),
      ]
    )

  def solve(self, q, foot, target):
    q, address, (low, high) = q.copy(), self.address[foot], self.limits[foot]
    for _ in range(40):
      couple(self.model, q)
      residual = self.residual(q, foot, target)
      if np.abs(residual).max() < 1e-7:
        break
      jacobian = np.empty((3, 3))
      for k, a in enumerate(address):
        shifted = q.copy()
        shifted[a] += 1e-6
        couple(self.model, shifted)
        jacobian[:, k] = (self.residual(shifted, foot, target) - residual) / 1e-6
      step = -np.linalg.solve(
        jacobian.T @ jacobian + 1e-8 * np.eye(3), jacobian.T @ residual
      )
      q[address] = np.clip(q[address] + np.clip(step, -0.2, 0.2), low, high)
    couple(self.model, q)
    return q, np.abs(self.residual(q, foot, target)[:2]).max()


def retarget(legs, base, scale, drop):
  q = base.copy()
  worst = 0.0
  for foot in range(2):
    frames = [legs.pose(pose, foot) for pose in base[:-1]]
    mean = np.mean([position[0] for position, _ in frames])
    for index, (position, pitch) in enumerate(frames):
      target = position.copy()
      target[0] = mean + scale * (position[0] - mean)
      target[2] += drop
      q[index], error = legs.solve(q[index], foot, (target, pitch))
      worst = max(worst, error)
  q[-1, 7:] = q[0, 7:]
  return q, worst


def solve_drop(legs, base, scale):
  """Smallest pelvis lowering that keeps every foot target within leg reach."""
  drop = 0.0 if scale <= 1.0 else DROP_SLOPE * (scale - 1.0) + DROP_MARGIN
  q, error = retarget(legs, base, scale, 0.0)
  while error > 0.001 and drop <= MAX_DROP:
    q, error = retarget(legs, base, scale, drop)
    drop += DROP_STEP
  return q, error, max(drop - DROP_STEP, 0.0)


def gait(model, poses):
  data = mujoco.MjData(model)
  bodies = [model.body(f"foot_{side}").id for side in "rl"]
  separation = []
  for pose in poses:
    data.qpos[:] = pose
    mujoco.mj_kinematics(model, data)
    separation.append(data.xpos[bodies[0], 0] - data.xpos[bodies[1], 0])
  separation = np.asarray(separation)
  crossings = np.count_nonzero((separation[:-1] <= 0) & (separation[1:] > 0))
  seconds = (len(poses) - 1) * DT
  return (poses[-1, 0] - poses[0, 0]) / seconds, 2 * crossings / seconds


def main():
  parser = argparse.ArgumentParser(
    description="Generate speed-indexed walking references."
  )
  parser.add_argument("--speeds", type=float, nargs="*", default=STRIDE_SPEEDS)
  args = parser.parse_args()
  model = build_model(RobotConfig())
  legs = Legs(model)
  with np.load(SOURCE, allow_pickle=True) as source:
    base, names = source["qpos"].astype(np.float64), source["joint_names"]
  stride_reference(0.6).parent.mkdir(parents=True, exist_ok=True)
  for speed in args.speeds:
    target = step_length(speed)
    scale = float(np.interp(target, STEPS, SCALES))
    for _ in range(3):
      q, error, drop = solve_drop(legs, base, scale)
      q[:, :2] = q[0, :2]
      poses, velocities = align_root_to_support(model, q, DT)
      clip_speed, cadence = gait(model, poses.astype(np.float64))
      step = clip_speed / cadence
      if abs(step - target) < 0.005:
        break
      scale += (target - step) / (0.64 if scale < 1 else 0.45)
    if error > 0.003:
      raise ValueError(f"IK failed at {speed} m/s: {1000 * error:.1f} mm")
    rate = speed / clip_speed
    path = stride_reference(speed)
    np.savez_compressed(
      path,
      qpos=poses,
      qvel=velocities * rate,
      frequency=rate / DT,
      split_points=np.array([0, len(poses)]),
      loop=False,
      joint_names=names,
      provenance=np.asarray("walking_cycle.npz; sagittal foot-excursion retargeting"),
      speed_m_s=speed,
      yaw_rate_rad_s=0.0,
      step_length_m=step,
      cadence_steps_s=cadence * rate,
      stride_scale=scale,
    )
    print(
      f"v={speed:.1f} scale={scale:.3f} step={step:.3f} (target {target:.3f})"
      f" cadence={cadence * rate:.2f}/s time_rate={rate:.3f}"
      f" ik_err={1000 * error:.1f}mm {path.name}",
      flush=True,
    )


if __name__ == "__main__":
  main()
