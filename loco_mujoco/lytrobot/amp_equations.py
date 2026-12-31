"""Task and discriminator rewards for PPO command AMP walking."""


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
  uphill_heel_cost,
  stalled,
  fallen,
  valid,
  preferred,
  previous,
  distal,
  walking_min,
  launching,
  starting,
  first_landing,
  route,
  lateral,
  motion_score,
  drift,
):
  """All vectors have trailing feature axes; world and previous feet are in metres."""
  old_world, old_action, old_air, old_lead, old_age = previous
  direction = xp.stack((xp.cos(heading), xp.sin(heading)), axis=-1)
  forward = (velocity_xy * direction).sum(axis=-1)
  weight = xp.clip(target / walking_min, 0.0, 1.0)
  sigma = cfg.standing_velocity_tracking_sigma + weight * (
    cfg.forward_velocity_tracking_sigma - cfg.standing_velocity_tracking_sigma
  )
  sideways = velocity_xy[..., 1] * direction[..., 0] - velocity_xy[..., 0] * direction[..., 1]
  speed = xp.exp(-((forward - target)**2 + (sideways - lateral)**2) / sigma**2)
  # A turn can initially take the robot away from the next waypoint. Only
  # penalize backward motion, and credit forward motion that closes the gap.
  approach = forward if route is None else xp.minimum(forward, xp.maximum(route.gain_m / dt, 0.0))
  progress = xp.where(
    target > 0,
    xp.clip(
      xp.minimum(approach, target)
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
  landing = xp.where(down & straight[..., None], lead, old_lead)
  age = xp.where(straight[..., None], xp.where(down, 0.0, old_age + dt), 100.0)
  stance_scores = xp.exp(
    -(vel[..., :2] ** 2).sum(axis=-1) / cfg.stance_foot_vel_sigma**2
  )
  stance = (stance_scores * contact).sum(axis=-1) / xp.clip(
    contact.sum(axis=-1), 1.0, None
  )
  support = stance_scores * contact
  support = xp.maximum(support[..., ::2], support[..., 1::2])
  step = 0.0
  if motion_score is not None:
    grounded = xp.maximum(support[..., 0], support[..., 1])
    double_support = xp.minimum(support[..., 0], support[..., 1])
    stand = double_support / (1 + (drift / 0.10)**2)
    # Only braking and rest call for settling onto both feet. A launch
    # continues past the first recorded touchdown.
    stance = xp.where(launching, stance, weight * stance + (1 - weight) * stand)
    # A stationary pose must not earn full heading and support credit for
    # a walking command. Keep upright and velocity tracking active throughout.
    swing_speed = xp.maximum(target, cfg.standing_velocity_tracking_sigma)
    engagement = xp.clip(forward / swing_speed, 0.0, 1.0)
    following = 1 - weight * (1 - engagement)
    turn = turn * following
    stance = stance * following
    speed = speed * grounded
  if motion_score is not None and cfg.step_length_reward_coef > 0:
    valid_age = age <= (2 * preferred / xp.maximum(target, walking_min))[..., None]
    reach = xp.clip(landing / preferred[..., None], 0.0, 1.0)
    excess = xp.maximum(landing - preferred[..., None], 0.0)
    lengths = reach * xp.exp(-(excess / cfg.step_length_sigma_m)**2)
    recent_landing = (lengths * valid_age).mean(axis=-1) * straight
    other = xp.stack((support[..., 1], support[..., 0]), axis=-1)
    swing = (vel[..., ::2, :2] * direction[..., None, :]).sum(axis=-1)
    # During launch, score the swing against the current command while the other foot holds.
    swing = (1 - feet) * other * xp.clip(swing / swing_speed[..., None], 0.0, 1.0)
    advance = swing.sum(axis=-1)
    # A recent landing also counts during double support, but a forward fall does not.
    evidence = xp.maximum(advance, recent_landing * grounded)
    progress = weight * (xp.minimum(progress, 0.0) + xp.maximum(progress, 0.0) * evidence)
    # The swing foot can advance before the pelvis accelerates.
    gait = xp.where(straight, motion_score * engagement, advance)
    step = weight * (0.5 * gait + 0.25 * (recent_landing * engagement + advance))
    # Reward a supported swing from lift-off, even before the pelvis gains speed.
    launch_step = 0.5 * (motion_score + advance)
    step = stability * xp.where(starting, launch_step, step) + first_landing
  base_reward = (
    0.05
    + 0.9 * orientation
    + cfg.forward_velocity_reward_coef * speed * stability
    + 1.5 * turn * stability
    + cfg.stance_foot_reward_coef * (stance - uphill_heel_cost)
  )
  progress_reward = cfg.forward_progress_reward_coef * (
      xp.clip(progress, None, 0.0) + xp.clip(progress, 0.0, None) * stability
  )
  if route is not None and cfg.goal_arrival_reward_coef > 0:
    progress_reward += cfg.goal_arrival_reward_coef * stability * route.arrived
  velocity_penalty = (
      cfg.forward_velocity_deficit_penalty_coef
      * xp.clip((target - forward) / sigma, 0.0, None)
      + cfg.forward_velocity_excess_penalty_coef
      * xp.clip((forward - target) / sigma, 0.0, None)
  )
  reward = base_reward + progress_reward - velocity_penalty + cfg.step_length_reward_coef * step
  delta = (applied - old_action) ** 2
  reward = (
    reward
    - cfg.torque_penalty_coef * effort
    - cfg.action_rate_penalty_coef * delta.mean(axis=-1)
    - cfg.distal_action_rate_penalty_coef * delta[..., distal].mean(axis=-1)
    - cfg.foot_impact_penalty_coef * impact
    - cfg.forward_progress_termination_penalty * stalled
  )
  valid = valid & xp.isfinite(reward)
  reward = xp.where(valid, reward - cfg.fall_penalty * fallen, -cfg.fall_penalty)
  return reward, (world, applied, air, landing, age)
