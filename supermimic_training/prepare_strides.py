# Generate short-stride walks with limited knee flexion and smooth heel landings.
# Re-solve the legs and pelvis, fit root motion to the supporting feet, and time-scale
# each clip to its requested speed.
import argparse

import mujoco
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial import ConvexHull

from supermimic.tasks.lyt.config import (
  STRIDE_SPEEDS,
  WALKING_CYCLE,
  RobotConfig,
  step_length,
  stride_reference,
)
from supermimic.tasks.lyt.episode import ground_height
from supermimic.tasks.lyt.reference import align_root_to_support
from supermimic.tasks.lyt.robot import build_model

DT = 0.01
SOURCE = WALKING_CYCLE
JOINTS = ("hip_flexion", "knee_angle", "ankle_angle")
# Step length measured per scale on the 1.0 m/s cycle, used as the first guess.
SCALES = np.array([0.605, 0.682, 0.753, 0.825, 0.897])
STEPS = np.array([0.357, 0.399, 0.439, 0.479, 0.519])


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
    self.limits = [model.jnt_range[row].T.copy() for row in ids]
    for low, high in self.limits:
      low[1], high[1] = -np.deg2rad(35), -np.deg2rad(5)
    self.floor = model.geom("floor").id
    self.soles = [
      [model.geom(f"{part}_{side}").id for part in ("foot", "toe")] for side in "rl"
    ]
    self.vertices = {}
    for geom in sum(self.soles, []):
      mesh = model.geom_dataid[geom]
      start = model.mesh_vertadr[mesh]
      vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
      self.vertices[geom] = vertices[ConvexHull(vertices).vertices]

  def plant(self, base):
    data = mujoco.MjData(self.model)
    heights = np.array(
      [ground_height(self.model, data, pose.copy())[1] for pose in base[:-1]]
    )
    heights -= heights.min(1, keepdims=True)
    count = len(base) - 1
    self.heights = np.zeros((count, 2))
    for foot in range(2):
      forward, pitch = [], []
      for pose in base[:-1]:
        position, _ = self.pose(pose, foot)
        forward.append(position[0])
        rotation = self.data.xmat[self.feet[foot]].reshape(3, 3)
        pitch.append(np.arctan2(rotation[0, 2], rotation[2, 2]))
      forward, pitch = np.asarray(forward), np.asarray(pitch)
      departures = np.flatnonzero(
        (heights[:, foot] > 0.001)
        & (np.roll(heights[:, foot], 1) <= 0.001)
        & (forward < forward.mean())
      )
      # One 15 mm swing arc, with zero vertical velocity and acceleration at toe-off
      # and heel contact. The toes are still raised when the heel reaches the floor.
      heel_angle = -np.deg2rad(10)
      landings = np.flatnonzero(
        (np.roll(pitch, 1) < heel_angle)
        & (pitch >= heel_angle)
        & (forward > forward.mean())
      )
      for landing in landings:
        distance = (landing - departures) % count
        departure = departures[distance.argmin()]
        duration = (landing - departure) % count
        ticks = np.arange(duration + 1)
        phase = ticks / duration
        self.heights[(departure + ticks) % count, foot] = (
          0.015 * (4 * phase * (1 - phase)) ** 3
        )

  def pose(self, q, foot):
    self.data.qpos[:] = q
    mujoco.mj_kinematics(self.model, self.data)
    rotation = self.data.xmat[self.pelvis].reshape(3, 3)
    offset = self.data.xpos[self.feet[foot]] - self.data.xpos[self.pelvis]
    attitude = rotation.T @ self.data.xmat[self.feet[foot]].reshape(3, 3)
    return rotation.T @ offset, float(np.arctan2(attitude[0, 2], attitude[2, 2]))

  def residual(self, q, foot, target):
    position, pitch = self.pose(q, foot)
    error = target[2] - pitch
    return np.array(
      [
        target[0] - position[0],
        target[1] - self.clearance(foot, target[3]),
        np.arctan2(np.sin(error), np.cos(error)),
      ]
    )

  def clearance(self, foot, smoothing=0.0):
    heights = np.concatenate(
      [
        (
          self.vertices[geom] @ self.data.geom_xmat[geom].reshape(3, 3)[2]
          + self.data.geom_xpos[geom, 2]
          - self.data.geom_xpos[self.floor, 2]
        )
        for geom in self.soles[foot]
      ]
    )
    bottom = heights.min()
    # In the air, a smooth conservative sole envelope avoids ankle and knee jerks
    # when the lowest mesh vertex changes. At contact use the exact sole height.
    if smoothing > 0:
      bottom -= smoothing * np.log(np.exp((bottom - heights) / smoothing).sum())
    return bottom

  def knee_height(self, q, foot, target, knee):
    q = q.copy()
    address = self.address[foot][[0, 2]]
    q[self.address[foot][1]] = knee

    def residual(angles):
      q[address] = angles
      couple(self.model, q)
      return self.residual(q, foot, target)[[0, 2]]

    solution = least_squares(
      residual,
      q[address],
      max_nfev=30,
      ftol=1e-10,
      xtol=1e-10,
      gtol=1e-10,
    )
    residual(solution.x)
    return self.clearance(foot, target[3])

  def solve(self, q, foot, target):
    q, address, (low, high) = q.copy(), self.address[foot], self.limits[foot]
    initial = np.clip(q[address], low, high)
    initial[1] = min(initial[1], -np.deg2rad(15))

    def residual(angles):
      q[address] = angles
      couple(self.model, q)
      return self.residual(q, foot, target)

    solution = least_squares(
      residual,
      initial,
      bounds=(low, high),
      max_nfev=40,
      ftol=1e-10,
      xtol=1e-10,
      gtol=1e-10,
    )
    error = np.abs(residual(solution.x)[:2]).max()
    return q, error


def retarget(legs, base, scale):
  q = base.copy()
  worst = 0.0
  goals = []
  for foot in range(2):
    frames = [legs.pose(pose, foot) for pose in base[:-1]]
    mean = np.mean([position[0] for position, _ in frames])
    goal = []
    for index, (position, pitch) in enumerate(frames):
      angle = np.deg2rad(20)
      # Pelvis-frame x, sole clearance, pelvis-frame pitch, airborne sole smoothing.
      goal.append(
        np.array(
          [
            mean + scale * (position[0] - mean),
            legs.heights[index, foot],
            angle * np.tanh(pitch / angle),
            0.001 * (legs.heights[index, foot] / 0.015) ** 2,
          ]
        )
      )
    goals.append(goal)
  bounds = []
  for knee, reduce in ((-np.deg2rad(35), np.min), (-np.deg2rad(5), np.max)):
    heights = np.array(
      [
        [
          legs.knee_height(base[index], foot, goal, knee) - legs.heights[index, foot]
          for index, goal in enumerate(goals[foot])
        ]
        for foot in range(2)
      ]
    )
    bounds.append(base[:-1, 2] - reduce(heights, axis=0))
  floor, ceiling = bounds
  if (floor > ceiling).any():
    raise ValueError("Foot trajectory requires more than 35 degrees of knee flexion")
  # Fit a smooth, upright pelvis inside the heights reachable with 5–35 degree knees.
  target_height = ceiling - 0.002
  smoothing = (0.05 / DT) ** 4

  def objective(height):
    offset = height - target_height
    curvature = np.roll(height, 1) - 2 * height + np.roll(height, -1)
    gradient = offset + smoothing * (
      np.roll(curvature, 1) - 2 * curvature + np.roll(curvature, -1)
    )
    return (offset @ offset + smoothing * (curvature @ curvature)) / 2, gradient

  solution = minimize(
    objective,
    np.clip(target_height, floor, ceiling),
    jac=True,
    bounds=np.column_stack((floor, ceiling)),
    method="L-BFGS-B",
    options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-9},
  )
  pelvis = solution.x
  common = base[:-1, 2] - pelvis
  for foot in range(2):
    for index, target in enumerate(goals[foot]):
      target = target.copy()
      target[1] += common[index]
      q[index], error = legs.solve(q[index], foot, target)
      worst = max(worst, error)
  q[-1, 7:] = q[0, 7:]
  return q, worst


def hovering(model, poses):
  """Frames in runs of at least 30 ms where a nearly stationary foot floats 8 to 40 mm."""
  data = mujoco.MjData(model)
  bodies = [model.body(f"foot_{side}").id for side in "rl"]
  heights, positions = [], []
  for pose in poses:
    heights.append(ground_height(model, data, pose.astype(np.float64))[1])
    positions.append([data.xpos[body, :2].copy() for body in bodies])
  speed = np.linalg.norm(np.gradient(np.asarray(positions), DT, axis=0), axis=-1)
  heights = np.asarray(heights)
  air = (heights > 0.008) & (heights < 0.04) & (speed < 0.15)
  frames = 0
  for foot in range(2):
    run = 0
    for flag in np.r_[air[:, foot], False]:
      if flag:
        run += 1
      else:
        # A heel-to-toe rollover floats for a frame or two; a floating step lasts longer.
        frames += run if run >= 3 else 0
        run = 0
  return frames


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
    legs.plant(base)
  stride_reference(0.6).parent.mkdir(parents=True, exist_ok=True)
  for speed in args.speeds:
    target = step_length(speed)
    scale = float(np.interp(target, STEPS, SCALES))
    best = None
    for _ in range(5):
      q, error = retarget(legs, base, scale)
      q[:, :2] = q[0, :2]
      poses, velocities = align_root_to_support(model, q, DT)
      clip_speed, cadence = gait(model, poses.astype(np.float64))
      step = clip_speed / cadence
      # The step length can jump with scale where the support pattern changes, so the
      # loop can alternate around the target. Keep the closest iteration, not the last.
      if best is None or abs(step - target) < abs(best[0] - target):
        best = (step, scale, error, poses, velocities, clip_speed, cadence)
      if abs(step - target) < 0.005:
        break
      scale += (target - step) / (0.64 if scale < 1 else 0.45)
    step, scale, error, poses, velocities, clip_speed, cadence = best
    if error > 0.003:
      raise ValueError(f"IK failed at {speed} m/s: {1000 * error:.1f} mm")
    floating = hovering(model, poses)
    if floating > 5:
      raise ValueError(f"A planted foot floats for {floating} frames at {speed} m/s")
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
