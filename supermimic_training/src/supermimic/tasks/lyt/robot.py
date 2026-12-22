from xml.etree import ElementTree

import mujoco
import numpy as np
import torch
from torch import nn

from .config import ROOT

IMUS = ("root", "femur_r", "tibia_r", "foot_r", "femur_l", "tibia_l", "foot_l")
TRACKED = (
  "pelvis",
  "femur_r",
  "tibia_r",
  "foot_r",
  "toe_r",
  "femur_l",
  "tibia_l",
  "foot_l",
  "toe_l",
)
FEET = (("foot_r", "toe_r"), ("foot_l", "toe_l"))
TERRAIN_PREFIX = "terrain/"


def robot_spec(terrain=None, *, scene_name=None, detailed=False):
  filename = "MJCFmodelfinal.xml" if detailed else "train.xml"
  path = (ROOT / "robot" / filename).resolve()
  spec = mujoco.MjSpec.from_file(str(path))
  for mesh in spec.meshes:
    mesh.file = str(path.parent / mesh.file)
  spec.delete(spec.key("assembly"))
  feet = set(sum(FEET, ()))
  for geom in spec.geoms:
    if geom.meshname in feet:
      geom.name = geom.meshname
  has_terrain = terrain is not None or bool(scene_name)
  if has_terrain:
    spec.delete(spec.geom("floor"))
    for light in list(spec.lights):
      spec.delete(light)
    for texture in list(spec.textures):
      if texture.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
        spec.delete(texture)
    if scene_name:
      # The standalone scene embeds a robot; use the policy robot above.
      xml = ElementTree.parse(ROOT / "robot/terrains" / f"{scene_name}.xml").getroot()
      for parent, child in (("asset", "model"), ("worldbody", "attach")):
        xml.find(parent).remove(xml.find(f"{parent}/{child}"))
      scene = mujoco.MjSpec.from_string(ElementTree.tostring(xml, encoding="unicode"))
    else:
      scene_path = ROOT / terrain.scene_path
      scene = mujoco.MjSpec.from_file(str(scene_path))
      for field in scene.hfields:
        field.file = str(scene_path.parent / field.file)
    spec.attach(scene, prefix=TERRAIN_PREFIX, frame=spec.worldbody.add_frame())
    spec.visual.headlight = scene.visual.headlight
  contact_fields = sum(
    1 << int(field)
    for field in (
      mujoco.mjtConDataField.mjCONDATA_FOUND,
      mujoco.mjtConDataField.mjCONDATA_DIST,
    )
  )
  for foot in sum(FEET, ()):
    for kind, parameters in (
      ("contact", [contact_fields, 0, mujoco.mjMAXCONPAIR]),
      ("force", [1 << int(mujoco.mjtConDataField.mjCONDATA_FORCE), 3, 1]),
    ):
      # Terrain rewards read contact regions directly from the contact buffer.
      if kind == "contact" and has_terrain:
        continue
      spec.add_sensor(
        name=f"walking_{kind}_{foot}",
        type=mujoco.mjtSensor.mjSENS_CONTACT,
        objtype=mujoco.mjtObj.mjOBJ_GEOM,
        objname=foot if has_terrain else "floor",
        reftype=mujoco.mjtObj.mjOBJ_UNKNOWN if has_terrain else mujoco.mjtObj.mjOBJ_GEOM,
        refname="" if has_terrain else foot,
        intprm=parameters,
      )
  return spec


def build_model(cfg, *, detailed=False):
  model = robot_spec(detailed=detailed).compile()
  model.opt.timestep = cfg.timestep
  return model


def sensor_addresses(model, name):
  sensor = model.sensor(name)
  return range(int(sensor.adr[0]), int(sensor.adr[0] + sensor.dim[0]))


def tendon_length_rates(model, cfg):
  if not model.nuser_actuator:
    return cfg.length_rate
  # MJCF user[0] is the module's rated speed in m/s. Zero keeps the global limit.
  rated = model.actuator_user[:, 0]
  return np.where(rated > 0, np.minimum(rated, cfg.length_rate), cfg.length_rate)


class TendonSensors(nn.Module):
  def __init__(self, model, cfg, *, prefix="", standing_ctrl=None):
    super().__init__()
    self.cfg, self.nq, self.actuators = cfg, model.nq, model.nu
    self.imu_dim = 6 * len(IMUS)
    self.measurement_dim = self.imu_dim + model.nu
    self.frame_dim = self.measurement_dim + 2 * model.nu
    self.tendon_names = tuple(
      model.tendon(int(i)).name for i in model.actuator_trnid[:, 0]
    )
    for name, value in (
      (
        "imu",
        [
          i
          for body in IMUS
          for kind in ("acc", "gyro")
          for i in sensor_addresses(model, prefix + body + kind)
        ],
      ),
      ("tendons", model.actuator_trnid[:, 0].copy()),
    ):
      self.register_buffer(name, torch.as_tensor(value, dtype=torch.long))
    if standing_ctrl is None:
      standing_ctrl = model.key("feet_down").ctrl
    low, high = model.actuator_ctrlrange.T
    mid, half = (low + high) / 2, (high - low) / 2
    kp = model.actuator_gainprm[:, 0]
    for name, value in (
      ("mid", mid),
      ("half_range", half),
      ("max_delta", tendon_length_rates(model, cfg) * cfg.dt / half),
      ("rest_length", (np.asarray(standing_ctrl) - mid) / half),
      ("pull_range", -model.actuator_forcerange[:, 0] / (kp * half)),
      ("damping_offset", -model.actuator_biasprm[:, 2] / (kp * half)),
      ("imu_scale", np.tile((9.81, 9.81, 9.81, 10, 10, 10), len(IMUS))),
    ):
      self.register_buffer(name, torch.as_tensor(value.copy(), dtype=torch.float32))

  def policy_buffers(self):
    return {
      "rest_length": self.rest_length,
      "pull_range": self.pull_range,
      "damping_offset": self.damping_offset,
    }

  def normalize_lengths(self, length):
    return (length - self.mid) / self.half_range

  def lengths(self, normalized):
    return self.mid + self.half_range * normalized

  def applied(self, action, previous, tendon_scale=1.0):
    # Bound the requested tendon lengths and the rate at which they can change.
    requested = (action.clamp(-1, 1) * tendon_scale).clamp(-1, 1)
    change = self.cfg.control_smoothing * (requested - previous)
    return (previous + change.clamp(-self.max_delta, self.max_delta)).clamp(-1, 1)

  def measure(self, sensordata, tendon_length):
    imu = sensordata[..., self.imu] / self.imu_scale
    lengths = self.normalize_lengths(tendon_length[..., self.tendons])
    return torch.cat((imu, lengths), -1)

  def frame(self, measurement, applied, previous, reset):
    length = measurement[..., self.imu_dim :]
    old_length = previous[..., self.imu_dim : self.measurement_dim]
    old_velocity = previous[
      ..., self.measurement_dim : self.measurement_dim + self.actuators
    ]
    derivative = ((length - old_length) * self.half_range / self.cfg.dt).clamp(
      -20.0, 20.0
    )
    velocity = torch.lerp(old_velocity, derivative, self.cfg.velocity_filter)
    return torch.cat(
      (measurement, torch.where(reset[..., None], 0.0, velocity), applied), -1
    ).clamp(-20, 20)
