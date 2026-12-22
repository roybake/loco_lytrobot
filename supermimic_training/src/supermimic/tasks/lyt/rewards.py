import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_inv, quat_mul
from torch import nn

from .contact import CONTACT_SPEED_SCALE, ContactSlip, support_score
from .episode import yaw_rotation
from .policy import heading as pelvis_heading
from .robot import FEET, TRACKED

TORQUE_SCALE = 100.0
FOOT_POSITION_SIGMA = 0.075
FOOT_WIDE_SIGMA = 0.25


class WalkingReward(nn.Module):
  def __init__(self, cfg, env, joint_names, tracking=False, terrain=None):
    super().__init__()
    self.cfg, self.robot_cfg, self.dt = cfg.reward, cfg, cfg.dt
    self.tracking = tracking
    self.command_tracking = tracking and terrain is None
    self.terrain = terrain
    self.num_joints = len(joint_names)
    self.measurement_dim = self.num_joints + 10
    self.state_dim = self.num_joints + (14 if tracking else 24)
    model, device = env.sim.mj_model, env.device
    names = [
      f"{joint}_{side}"
      for side in ("r", "l")
      for joint in (
        "hip_flexion",
        "hip_adduction",
        "hip_rotation",
        "knee_angle",
        "ankle_angle",
        "subtalar_angle",
        "mtp_angle",
      )
    ]
    foot_names = [name for foot in FEET for name in foot]
    points = [model.geom(f"robot/{name}").id for name in foot_names]
    self.contact_slip = ContactSlip(env, points, terrain=terrain is not None)
    contact_addresses, force_addresses = [], []
    for name in foot_names:
      for addresses, kind in (
        (contact_addresses, "contact"),
        (force_addresses, "force"),
      ):
        sensor = model.sensor(f"robot/walking_{kind}_{name}")
        addresses.extend(range(int(sensor.adr[0]), int(sensor.adr[0] + sensor.dim[0])))
    values = {
      "joint_indices": [joint_names.index(name) for name in names],
      "joint_weights": [
        1.35
        if "knee" in name
        else 1.6
        if "ankle" in name
        else 0.8
        if "subtalar" in name
        else 0.6
        if "mtp" in name
        else 1.0
        for name in names
      ],
      "distal_indices": [
        i
        for i, name in enumerate(names)
        if any(part in name for part in ("ankle", "subtalar", "mtp"))
      ],
      "leg_actions": [
        i
        for i in range(model.nu)
        if any(part in model.actuator(i).name for part in ("knee", "ankle"))
      ],
      "smooth_joints": [
        joint_names.index(name)
        for name in names
        if any(part in name for part in ("knee", "ankle"))
      ],
      "foot_indices": [TRACKED.index(name) for name in foot_names],
      "point_geoms": points,
      "point_offsets": model.geom_pos[points],
      "contact_margin": model.geom_margin[points] + model.geom("robot/floor").margin,
      "contact_addresses": contact_addresses,
      "force_addresses": force_addresses,
      "nominal_mass": model.body_mass.copy(),
    }
    float_fields = {"joint_weights", "point_offsets", "contact_margin", "nominal_mass"}
    for name, value in values.items():
      self.register_buffer(
        name,
        torch.as_tensor(
          value,
          device=device,
          dtype=torch.float32 if name in float_fields else torch.long,
        ),
      )
    self.forward = torch.compile(
      self.forward, dynamic=True, disable=torch.device(device).type != "cuda"
    )

  def points(self, aux, positions, rotations):
    offset = (rotations[..., self.foot_indices, :, :] @ self.point_offsets[..., None])[
      ..., 0
    ]
    world = positions[..., self.foot_indices, :] + offset
    rotation = aux[..., None, 3:7].expand(*world.shape[:-1], 4)
    local = quat_apply_inverse(rotation, world - aux[..., None, :3])
    return local

  def geom_contacts(self, env):
    values = env.sim.data.sensordata[:, self.contact_addresses].reshape(
      env.num_envs, 4, -1, 2
    )
    active = (values[..., 0] > 0) & (values[..., 1] < self.contact_margin[:, None])
    return active.any(-1).float()

  def measure(self, env):
    robot = env.scene["robot"]
    torque = env.sim.data.qfrc_actuator[:, robot.indexing.joint_v_adr] / TORQUE_SCALE
    contacts = self.geom_contacts(env)
    forces = (
      env.sim.data.sensordata[:, self.force_addresses]
      .reshape(env.num_envs, 2, 2, 3)
      .sum(-2)
    )
    randomization = env.action_manager.get_term("tendons").randomization
    weight = (
      (self.nominal_mass * randomization.mass).sum(-1) + randomization.payload[:, 0]
    ) * randomization.gravity[:, 0]
    ratio = forces.norm(dim=-1) / weight[:, None]
    return torch.cat(
      (torque, contacts, ratio, self.contact_slip() / CONTACT_SPEED_SCALE), -1
    )

  def reset(self, env, env_ids):
    robot = env.scene["robot"].data
    world = env.sim.data.geom_xpos[:, self.point_geoms] - env.scene.env_origins[:, None]
    local = quat_apply_inverse(
      robot.root_link_quat_w[:, None].expand(-1, 4, -1),
      world - (robot.root_link_pos_w - env.scene.env_origins)[:, None],
    )
    initial = torch.cat(
      (
        local.flatten(1),
        local.new_zeros((env.num_envs, 2)) if self.tracking else local.flatten(1),
        robot.joint_vel,
      ),
      -1,
    )
    env.command_manager.get_term("motion").reward_state[env_ids] = initial[env_ids]

  def forward(
    self,
    aux,
    joint_pos,
    joint_vel,
    linear_velocity,
    angular_velocity,
    local,
    measurements,
    previous,
    action,
    last_action,
    targets,
    stalled,
    previous_contact=None,
  ):
    cfg = self.cfg
    (
      ref_joints,
      ref_quat,
      ref_height,
      ref_feet,
      expected,
      target_speed,
      heading,
      turn,
      speed,
    ) = targets[:9]
    old_local, gait_state, old_joint_vel = previous.split(
      (12, 2 if self.tracking else 12, self.num_joints), dim=-1
    )
    old_local = old_local.reshape(-1, 4, 3)
    ref_foot_vel = (
      targets[14]
      if self.tracking
      else (ref_feet - gait_state.reshape(-1, 4, 3)) / self.dt
    )
    next_gait_state = ref_feet.flatten(1)
    velocity = (local - old_local) / self.dt
    reference_yaw = pelvis_heading(ref_quat)
    actual_yaw = pelvis_heading(aux[..., 3:7])
    orientation_target = (
      quat_mul(yaw_rotation(actual_yaw - reference_yaw), ref_quat)
      if self.command_tracking
      else ref_quat
    )
    relative = quat_mul(quat_inv(orientation_target), aux[..., 3:7])
    angle = 2 * torch.atan2(relative[..., 1:].norm(dim=-1), relative[..., 0].abs())
    orientation = torch.exp(-angle.square() / 0.35**2)
    height = torch.exp(-(aux[..., 2] - ref_height).square() / 0.09**2)
    stability = torch.exp(
      -0.5 * (angle.square() / 0.35**2 + (aux[..., 2] - ref_height).square() / 0.09**2)
    )
    ref_joint_vel, ref_linear, ref_angular = targets[9:12]
    horizontal_error = linear_velocity[..., :2] - ref_linear[..., :2]
    linear_error = linear_velocity - ref_linear
    angular_error = angular_velocity - ref_angular
    if self.command_tracking:
      # Local pose/foot imitation supplies style; the independent command
      # controls speed and heading without warping planted reference feet.
      direction_yaw = torch.where(targets[12], actual_yaw, heading)
      direction = torch.stack((direction_yaw.cos(), direction_yaw.sin()), -1)
      horizontal_error = linear_velocity[..., :2] - speed[:, None] * direction
      heading_error = torch.atan2(
        (heading - actual_yaw).sin(), (heading - actual_yaw).cos()
      )
      turn_limit = self.robot_cfg.yaw_rate * (
        speed / self.robot_cfg.max_turn_speed
      ).clamp(0, 1)
      desired_turn = (2 * heading_error).clamp(-turn_limit, turn_limit)
      linear_error = torch.cat(
        (horizontal_error, linear_velocity[..., 2:] - ref_linear[..., 2:]), -1
      )
      angular_target = quat_apply(yaw_rotation(actual_yaw - reference_yaw), ref_angular)
      angular_target = torch.cat((angular_target[..., :2], desired_turn[..., None]), -1)
      angular_error = angular_velocity - angular_target
    elif self.tracking:
      direction = torch.stack((heading.cos(), heading.sin()), -1)
      horizontal_error = linear_velocity[..., :2] - speed[:, None] * direction
      desired_turn = ref_angular[..., 2]
    else:
      direction = torch.stack((heading.cos(), heading.sin()), -1)
      quat = aux[..., 3:7]
      actual_heading = torch.atan2(
        2 * (quat[..., 0] * quat[..., 3] + quat[..., 1] * quat[..., 2]),
        1 - 2 * (quat[..., 2].square() + quat[..., 3].square()),
      )
      w, x, y, z = ref_quat.unbind(-1)
      reference_heading = torch.atan2(
        2 * (w * z + x * y), 1 - 2 * (y.square() + z.square())
      )
      heading_error = torch.atan2(
        (reference_heading - actual_heading).sin(),
        (reference_heading - actual_heading).cos(),
      )
      turn_limit = self.robot_cfg.yaw_rate * (
        speed / self.robot_cfg.max_turn_speed
      ).clamp(0, 1)
      desired_turn = ref_angular[..., 2] + (2 * heading_error).clamp(
        -turn_limit, turn_limit
      )
      angular_error = angular_velocity - torch.stack(
        (
          ref_angular[..., 0],
          ref_angular[..., 1],
          desired_turn,
        ),
        -1,
      )
    root_velocity = 0.65 * torch.exp(
      -linear_error.square().mean(-1) / 0.75**2
    ) + 0.35 * torch.exp(-angular_error.square().mean(-1) / 1.5**2)
    forward = torch.where(
      speed > 0, (linear_velocity[..., :2] * direction).sum(-1), 0.0
    )
    scale = speed.clamp_min(cfg.standing_velocity_tracking_sigma)
    progress = (torch.minimum(forward, speed) / scale).clamp(-1, 1)
    stable_progress = progress.clamp_max(0) + progress.clamp_min(0) * stability
    sigma = cfg.standing_velocity_tracking_sigma + (speed / 0.6).clamp(0, 1) * (
      cfg.forward_velocity_tracking_sigma - cfg.standing_velocity_tracking_sigma
    )
    speed_score = torch.exp(-horizontal_error.square().sum(-1) / sigma.square())
    deficit, excess = (
      ((target_speed - forward) / sigma).clamp_min(0),
      ((forward - target_speed) / sigma).clamp_min(0),
    )
    joint_error = (
      joint_pos[..., self.joint_indices] - ref_joints[..., self.joint_indices]
    )
    # Score each leg separately so matching one side cannot hide the other.
    leg_weights = self.joint_weights.reshape(2, -1)
    pose_error = (joint_error.square().reshape(-1, 2, 7) * leg_weights).sum(
      -1
    ) / leg_weights.sum(-1)
    joint_velocity_error = (
      joint_vel[..., self.joint_indices] - ref_joint_vel[..., self.joint_indices]
    )
    velocity_error = (
      joint_velocity_error.square().reshape(-1, 2, 7) * leg_weights
    ).sum(-1) / leg_weights.sum(-1)
    pose = (
      0.7 * torch.exp(-pose_error / 0.28**2) + 0.3 * torch.exp(-pose_error / 0.1**2)
    ).mean(-1)
    joint_velocity = torch.exp(-velocity_error / 4.0**2).mean(-1)
    foot_error = (local - ref_feet).reshape(-1, 2, 2, 3).square().mean((-1, -2))
    # The wide term keeps a gradient toward the recorded stride while steps are short.
    foot = (
      0.5 * torch.exp(-foot_error / FOOT_POSITION_SIGMA**2)
      + 0.5 * torch.exp(-foot_error / FOOT_WIDE_SIGMA**2)
    ).mean(-1)
    geom_contact = (
      measurements[..., self.num_joints : self.num_joints + 4]
      .clamp(0, 1)
      .reshape(-1, 2, 2)
    )
    contact = geom_contact.amax(-1)
    contact_match = (1 - (contact - expected).abs().mean(-1)).clamp(0, 1)
    missed = (expected * (1 - contact)).mean(-1)
    swing_weights = (1 - expected).repeat_interleave(2, -1)
    swing_scores = torch.exp(-(velocity - ref_foot_vel).square().mean(-1))
    swing = (swing_scores * swing_weights).sum(-1) / swing_weights.sum(-1).clamp_min(
      1e-6
    )
    support = geom_contact.flatten(-2)
    support_count = support.sum(-1).clamp_min(1e-6)
    contact_speed = measurements[..., -4:] * CONTACT_SPEED_SCALE
    stance = support_score(
      contact_speed, geom_contact, expected, cfg.stance_foot_vel_sigma
    )
    slip_speed = (contact_speed.abs() * support).sum(-1) / support_count

    lateral_error = (local[..., 1] - ref_feet[..., 1]).square().mean(-1)
    feet, reference_feet = local.reshape(-1, 2, 2, 3), ref_feet.reshape(-1, 2, 2, 3)
    direction_actual = feet[..., 1, :2] - feet[..., 0, :2]
    direction_reference = reference_feet[..., 1, :2] - reference_feet[..., 0, :2]
    heading_difference = torch.atan2(
      direction_actual[..., 1], direction_actual[..., 0]
    ) - torch.atan2(direction_reference[..., 1], direction_reference[..., 0])
    foot_heading_error = (
      torch.atan2(heading_difference.sin(), heading_difference.cos()).square().mean(-1)
    )
    alignment = (
      lateral_error / cfg.foot_lateral_tracking_sigma**2
      + foot_heading_error / cfg.foot_heading_tracking_sigma**2
    )
    acceleration_sq = (
      (
        (joint_vel[..., self.smooth_joints] - old_joint_vel[..., self.smooth_joints])
        / self.dt
      )
      .square()
      .mean(-1)
    )
    action_delta = action.clamp(-1, 1) - last_action.clamp(-1, 1)
    torques = (
      measurements[..., : self.num_joints][..., self.joint_indices] * TORQUE_SCALE
    )
    impact = (measurements[..., -6:-4].clamp_min(0) - 1.5).clamp_min(0).square().sum(-1)
    yaw_error = angular_velocity[..., 2] - desired_turn
    forward_reward = (
      cfg.forward_velocity_reward_coef * speed_score * stability
      + cfg.forward_progress_reward_coef * stable_progress
      - cfg.forward_velocity_deficit_penalty_coef * deficit
      - cfg.forward_velocity_excess_penalty_coef * excess
    )
    reward = (
      0.05
      + cfg.reference_joint_position_reward_coef * pose
      + cfg.reference_joint_velocity_reward_coef * joint_velocity
      + 0.75 * height
      + 0.9 * orientation
      + cfg.reference_root_velocity_reward_coef * root_velocity
      + forward_reward
      + cfg.reference_foot_position_reward_coef * foot
      + cfg.foot_vel_reward_coef * swing
      + cfg.stance_foot_reward_coef * stance
      + cfg.contact_reward_coef * contact_match
      + cfg.reference_distal_velocity_reward_coef
      * torch.exp(
        -joint_velocity_error[..., self.distal_indices].square().mean(-1) / 2.0**2
      )
      - cfg.torque_penalty_coef * torques.square().mean(-1)
      - cfg.action_rate_penalty_coef * action_delta.square().mean(-1)
      - cfg.leg_action_rate_penalty_coef
      * action_delta[..., self.leg_actions].square().mean(-1)
      - cfg.gait_alignment_penalty_coef * alignment
      - cfg.joint_acceleration_penalty_coef
      * acceleration_sq
      / cfg.joint_acceleration_scale**2
      - cfg.missed_contact_penalty_coef * missed
      - cfg.foot_impact_penalty_coef * impact
      + 1.5 * torch.exp(-yaw_error.square() / 0.35**2) * stability
      - cfg.forward_progress_termination_penalty * stalled
    )
    if self.tracking:
      ref_marker_height, ref_lead, has_landing, same_step = targets[15:19]
      root_quat = aux[:, None, 3:7].expand(-1, 4, -1)
      markers = aux[:, None, :3] + quat_apply(root_quat, local)
      marker_height = markers[..., 2]
      if self.terrain is not None:
        marker_height = marker_height - self.terrain.height(markers[..., :2])
      height_error = (marker_height - ref_marker_height).reshape(-1, 2, 2)
      height_score = torch.exp(
        -height_error.square() / cfg.swing_height_sigma_m**2
      ).mean(-1)
      swinging = 1 - expected
      lift = (height_score * swinging).sum(-1) / swinging.sum(-1).clamp_min(1)

      yaw = pelvis_heading(aux[:, 3:7])
      forward_axis = torch.stack((yaw.cos(), yaw.sin()), -1)
      right_lead = ((markers[:, 0, :2] - markers[:, 2, :2]) * forward_axis).sum(-1)
      lead = torch.stack((right_lead, -right_lead), -1)
      length_score = torch.exp(-((lead - ref_lead) / cfg.step_length_sigma_m).square())
      touchdown = (contact - previous_contact.detach()).clamp_min(0)
      # Hold the measured landing score, paying per second of reference single
      # support, not per contact edge. Extra touchdowns cannot accumulate bonuses.
      next_gait_state = (
        torch.lerp(gait_state * same_step, length_score, touchdown) * has_landing
      )
      support_phase = expected * swinging.flip((-1,))
      step_score = (next_gait_state * contact * support_phase).sum(-1)
      if self.command_tracking:
        ref_axis = torch.stack((reference_yaw.cos(), reference_yaw.sin()), -1)
        ref_delta = quat_apply(ref_quat, ref_feet[:, 0] - ref_feet[:, 2])
        span_error = right_lead - (ref_delta[:, :2] * ref_axis).sum(-1)
        single_support = (
          contact * (1 - contact.flip((-1,))) * support_phase
        ).sum(-1)
        swing_span = torch.exp(-(span_error / cfg.step_length_sigma_m).square())
        step_score = 0.5 * (step_score + swing_span * single_support * (speed > 0))
      reward = (
        reward
        + cfg.swing_height_reward_coef * lift
        + cfg.step_length_reward_coef * step_score
      )
    upright = 1 - 2 * aux[..., 4:6].square().sum(-1)
    root_height = aux[..., 2]
    if self.terrain is not None:
      root_height = root_height - self.terrain.height(aux[..., :2])
    fallen = (root_height < 0.45) | (root_height > 1.55) | (upright < 0.45)
    valid = (
      torch.isfinite(aux).all(-1)
      & torch.isfinite(joint_pos).all(-1)
      & torch.isfinite(joint_vel).all(-1)
      & torch.isfinite(action).all(-1)
      & torch.isfinite(reward)
    )
    reward = torch.where(valid, reward - cfg.fall_penalty * fallen, -cfg.fall_penalty)
    state = torch.cat(
      (
        local.flatten(1),
        next_gait_state,
        joint_vel,
      ),
      -1,
    )
    quality = torch.stack(
      (
        slip_speed,
        acceleration_sq.clamp_min(1e-12).sqrt(),
        lateral_error.clamp_min(1e-12).sqrt(),
        foot_heading_error.clamp_min(1e-12).sqrt(),
      ),
      -1,
    )
    return reward, state, quality


def walking_reward(env):
  motion = env.command_manager.get_term("motion")
  robot = env.scene["robot"].data
  aux = torch.cat(
    (robot.root_link_pos_w - env.scene.env_origins, robot.root_link_quat_w), -1
  )
  world = (
    env.sim.data.geom_xpos[:, motion.reward.point_geoms]
    - env.scene.env_origins[:, None]
  )
  local = quat_apply_inverse(
    aux[:, None, 3:7].expand(-1, 4, -1), world - aux[:, None, :3]
  )
  value, motion.reward_state, motion.quality = motion.reward(
    aux,
    robot.joint_pos,
    robot.joint_vel,
    robot.root_link_lin_vel_w,
    robot.root_link_ang_vel_w,
    local,
    motion.reward.measure(env),
    motion.reward_state,
    env.action_manager.action,
    env.action_manager.prev_action,
    motion.episode.reward_targets(motion.state),
    motion.episode.stalled(motion.state),
    motion.previous_contact,
  )
  if not motion.cfg.tracking:
    active = motion.episode.command(motion.state)[:, 0] > 0
    totals = (motion.quality * active[:, None]).sum(0)
    env.extras["policy_metrics"].update(
      dict(
        zip(
          ("foot_slip", "joint_acceleration", "foot_lateral", "foot_heading"),
          totals,
          strict=True,
        )
      ),
      gait_samples=active.sum(),
    )
  return value / motion.reward.cfg.max_reward
