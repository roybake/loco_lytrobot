"""Capstan tension loss along the resolved LYT tendon paths."""

from typing import Any

import mujoco
import torch
import warp as wp


@wp.kernel
def _loss(
  tendon: wp.array[int],
  max_pull: wp.array[float],
  radius: wp.array[float],
  mu: wp.array2d[float],
  start: wp.array2d[int],
  count: wp.array2d[int],
  points: wp.array3d[Any],
  objects: wp.array2d[int],
  rotation: wp.array3d[Any],
  length: wp.array2d[Any],
  velocity: wp.array2d[Any],
  force: wp.array2d[Any],
  cap: float,
  result: wp.array2d[float],
):
  world, actuator = wp.tid()
  t = tendon[actuator]
  tension = wp.clamp(-float(force[world, actuator]), 0.0, max_pull[actuator])
  coefficient = mu[world, actuator]
  result[world, t] = 0.0
  if coefficient == 0.0 or tension == 0.0:
    return

  angle = float(0.0)
  straight_length = float(0.0)
  arc_curvature = float(0.0)
  previous = wp.vec3(0.0)
  first = start[world, t]
  for i in range(first + 1, first + count[world, t]):
    delta = wp.vec3(
      float(points[world, i, 0] - points[world, i - 1, 0]),
      float(points[world, i, 1] - points[world, i - 1, 1]),
      float(points[world, i, 2] - points[world, i - 1, 2]),
    )
    geom = objects[world, i]
    if geom >= 0 and geom == objects[world, i - 1]:
      # Each LYT knee flexor/extensor route has at most one cylindrical wrap.
      # At entry the incoming tangent gives the pitch of the helical arc.
      axis = wp.vec3(
        float(rotation[world, geom, 2]),
        float(rotation[world, geom, 5]),
        float(rotation[world, geom, 8]),
      )
      pitch = wp.dot(previous, axis)
      arc_curvature = wp.max(0.0, 1.0 - pitch * pitch) / radius[geom]
      previous = wp.vec3(0.0)
    else:
      distance = wp.length(delta)
      if distance > 1.0e-8:
        direction = delta / distance
        if wp.length_sq(previous) > 0.0:
          angle += wp.atan2(
            wp.length(wp.cross(previous, direction)), wp.dot(previous, direction)
          )
        straight_length += distance
        previous = direction
  angle += arc_curvature * wp.max(0.0, float(length[world, t]) - straight_length)

  # Shortening: motor is the tight end. Lengthening: load is the tight end.
  exponent = coefficient * angle
  loss = tension * (1.0 - wp.exp(-exponent))
  if float(velocity[world, t]) > 0.0:
    # Limit the exponent before exp; any larger value already reaches the cap.
    loss = tension * (wp.exp(wp.min(exponent, wp.log(1.0 + cap / tension))) - 1.0)
  result[world, t] = wp.min(loss, cap)


_TENDON_FRICTION = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON)


@wp.kernel
def _set_solver_limits(
  rows: wp.array[int],
  kind: wp.array2d[int],
  tendon: wp.array2d[int],
  loss: wp.array2d[float],
  limit: wp.array2d[float],
):
  world, row = wp.tid()
  if row < rows[world] and kind[world, row] == _TENDON_FRICTION:
    limit[world, row] = loss[world, tendon[world, row]]


class SheathFriction:
  def __init__(self, model, data, coefficients, cap):
    wp.init()
    n = coefficients.shape[0]
    device = str(coefficients.device)
    self.mu = wp.from_torch(coefficients)
    self.loss = wp.zeros((n, model.ntendon), dtype=float, device=device)
    self.cap = cap

    def view(name, *shape):
      array = getattr(data, name)
      tensor = (
        wp.to_torch(array) if isinstance(array, wp.array) else torch.from_numpy(array)
      )
      return wp.from_torch(tensor.view(n, *shape))

    self.inputs = [
      wp.array(model.actuator_trnid[:, 0], dtype=int, device=device),
      wp.array(-model.actuator_forcerange[:, 0], dtype=float, device=device),
      wp.array(model.geom_size[:, 0], dtype=float, device=device),
      self.mu,
      view("ten_wrapadr", -1),
      view("ten_wrapnum", -1),
      view("wrap_xpos", -1, 3),
      view("wrap_obj", -1),
      view("geom_xmat", -1, 9),
      view("ten_length", -1),
      view("ten_velocity", -1),
      view("actuator_force", -1),
    ]
    if isinstance(data, mujoco.MjData):
      # Native playback reuses the same CPU buffers, including across resets.
      self.native_loss = self.compute(record_cmd=True)
      self.bounds = self.loss.numpy()[0]

  def compute(self, *, record_cmd=False):
    return wp.launch(
      _loss,
      dim=self.mu.shape,
      inputs=[*self.inputs, self.cap, self.loss],
      device=self.mu.device,
      record_cmd=record_cmd,
    )

  def update_solver(self, model, data):
    # Warp calls this after computing actuator forces and before the constraint solve.
    self.compute()
    wp.launch(
      _set_solver_limits,
      dim=(data.nworld, data.njmax),
      inputs=[data.nefc, data.efc.type, data.efc.id, self.loss, data.efc.frictionloss],
      device=self.mu.device,
    )

  def native_dynamics(self, model, data, *, integrate):
    # step1 assembles the constraint rows; step2 solves and integrates them.
    mujoco.mj_step1(model, data)
    mujoco.mj_fwdActuation(model, data)
    self.native_loss.launch()
    rows = data.efc_type == _TENDON_FRICTION
    data.efc_frictionloss[rows] = self.bounds[data.efc_id[rows]]
    if data.nisland:
      rows = data.iefc_type == _TENDON_FRICTION
      data.iefc_frictionloss[rows] = self.bounds[data.iefc_id[rows]]
    if integrate:
      mujoco.mj_step2(model, data)
    else:
      mujoco.mj_forwardSkip(model, data, mujoco.mjtStage.mjSTAGE_VEL, 0)
