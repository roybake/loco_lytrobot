"""Shared walking task. Command AMP scores swing motion; SuperMimic tracks B3 strides."""


def reward_components(task, style, task_scale, style_weight):
  return (1 - style_weight) * task_scale * task, style_weight * style


def style_reward(logits, xp):
  return xp.clip(1 - 0.25 * (logits - 1) ** 2, 0.0, None)


def task_reward(
  cfg,
  xp,
  *,
  dt,
  target,
  heading,
  yaw_rate,
  max_turn_speed,
  max_yaw_rate,
  pelvis_yaw,
  upright,
  velocity_xy,
  angular_z,
  world,
  contact,
  applied,
  effort,
  impact,
  stalled,
  fallen,
  valid,
  preferred,
  cycle_similarity,
  previous,
  distal,
  walking_min=0.6,
  stance_cost=0.0,
  starting=None,
  first_step=None,
):
  """All vectors have trailing feature axes; world and previous feet are in metres."""
  old_world, old_action, old_air, old_lead, old_age, speed_history = previous
  direction = xp.stack((xp.cos(heading), xp.sin(heading)), axis=-1)
  forward = (velocity_xy * direction).sum(axis=-1)
  weight = xp.clip(target / walking_min, 0.0, 1.0)
  sigma = cfg.standing_velocity_tracking_sigma + weight * (
    cfg.forward_velocity_tracking_sigma - cfg.standing_velocity_tracking_sigma
  )
  speed_error = ((velocity_xy - target[..., None] * direction) ** 2).sum(axis=-1)
  if starting is not None:
    # The first step tracks the recorded lateral transfer separately.
    speed_error = xp.where(starting, (forward - target) ** 2, speed_error)
  speed = xp.exp(-speed_error / sigma**2)
  progress = xp.where(
    target > 0,
    xp.clip(
      xp.minimum(forward, target)
      / xp.clip(target, cfg.standing_velocity_tracking_sigma, None),
      -1.0,
      1.0,
    ),
    0.0,
  )
  orientation = xp.exp(-2 * xp.clip(1 - upright, 0.0, None) / 0.35**2)
  stability = xp.sqrt(orientation)
  error = heading - pelvis_yaw
  limit = max_yaw_rate * xp.clip(target / max_turn_speed, 0.0, 1.0)
  desired = xp.clip(
    yaw_rate + 2 * xp.arctan2(xp.sin(error), xp.cos(error)), -limit, limit
  )
  turn = xp.exp(-(((angular_z - desired) / 0.35) ** 2))
  vel = (world - old_world) / dt
  feet = xp.maximum(contact[..., ::2], contact[..., 1::2])
  down = (feet > 0) & (old_air >= 0.04)
  air = xp.where(feet > 0, 0.0, old_air + dt)
  span = ((world[..., 0, :2] - world[..., 2, :2]) * direction).sum(axis=-1)
  lead = xp.stack((span, -span), axis=-1)
  straight = (target > 0) & (xp.abs(yaw_rate) < 0.1)
  # Discard steps spanning a speed change, including a swing already in flight.
  unchanged = straight & (target == speed_history[..., 0])
  steady = xp.where(unchanged, speed_history[..., 1] + dt, 0.0)
  touchdown = down & (old_air < steady[..., None])
  landing = xp.where(touchdown, lead, old_lead)
  age = xp.where(unchanged[..., None], xp.where(touchdown, 0.0, old_age + dt), 100.0)
  stance_scores = xp.exp(
    -(vel[..., :2] ** 2).sum(axis=-1) / cfg.stance_foot_vel_sigma**2
  )
  stance = (stance_scores * contact).sum(axis=-1) / xp.clip(
    contact.sum(axis=-1), 1.0, None
  )
  support = stance_scores * contact
  support = xp.maximum(support[..., ::2], support[..., 1::2])
  if cycle_similarity is not None:
    # Keep the stance foot still without requiring both feet to stay planted at lift-off.
    stance_weight = weight if starting is None else xp.where(starting, 1.0, weight)
    stance = stance_weight * stance + (1 - stance_weight) * xp.minimum(
      support[..., 0], support[..., 1]
    )
    # At least one foot must support a walking robot, including on its first step.
    stance = stance - (1 - feet[..., 0]) * (1 - feet[..., 1])
  step = 0.0
  if cfg.step_length_reward_coef > 0:
    valid_age = age <= (2 * preferred / xp.clip(target, walking_min, None))[..., None]
    desired_lead = preferred * weight if cycle_similarity is not None else preferred
    lengths = xp.exp(
      -(((landing - desired_lead[..., None]) / cfg.step_length_sigma_m) ** 2)
    )
    landed = (lengths * valid_age).mean(axis=-1) * straight
    if cycle_similarity is None:
      other = xp.stack((support[..., 1], support[..., 0]), axis=-1)
      swing = (vel[..., ::2, :2] * direction[..., None, :]).sum(axis=-1)
      swing = (
        (1 - feet)
        * other
        * xp.clip(swing / xp.clip(target, 0.6, None)[..., None], 0.0, 1.0)
      )
      step = 0.5 * (landed + weight * swing.sum(axis=-1)) * stability
    else:
      # Compare the latest two straight landings. Two equally short steps
      # should not earn the same score as two steps of the requested length.
      paired = valid_age[..., 0] & valid_age[..., 1]
      difference = landing[..., 0] - landing[..., 1]
      length_error = landing.mean(axis=-1) - desired_lead
      pair_score = 1 / (
        1 + (difference**2 + length_error**2) / cfg.step_length_sigma_m**2
      )
      gait_score = straight * cycle_similarity
      step = weight * stability * xp.where(
        paired, 0.25 * landed + 0.25 * pair_score + 0.5 * gait_score, gait_score
      )
      if starting is not None:
        step = xp.where(starting, stability * first_step, step)
  delta = (applied - old_action) ** 2
  reward = (
    0.05
    + 0.9 * orientation
    + cfg.forward_velocity_reward_coef * speed * stability
    + cfg.forward_progress_reward_coef
    * (xp.clip(progress, None, 0.0) + xp.clip(progress, 0.0, None) * stability)
    - cfg.forward_velocity_deficit_penalty_coef
    * xp.clip((target - forward) / sigma, 0.0, None)
    - cfg.forward_velocity_excess_penalty_coef
    * xp.clip((forward - target) / sigma, 0.0, None)
    + 1.5 * turn * stability
    + cfg.stance_foot_reward_coef * (stance - stance_cost)
    - cfg.torque_penalty_coef * effort
    - cfg.action_rate_penalty_coef * delta.mean(axis=-1)
    - cfg.distal_action_rate_penalty_coef * delta[..., distal].mean(axis=-1)
    - cfg.foot_impact_penalty_coef * impact
    + cfg.step_length_reward_coef * step
    - cfg.forward_progress_termination_penalty * stalled
  )
  reward = xp.where(
    valid & xp.isfinite(reward), reward - cfg.fall_penalty * fallen, -cfg.fall_penalty
  )
  speed_history = xp.stack((target, steady), axis=-1)
  return reward, (world, applied, air, landing, age, speed_history)
