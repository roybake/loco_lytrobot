"""Dynamic feasibility of a retargeted reference clip.

``motion.audit_actuators`` only proves that the 14 servos can reach the
reference length. It says nothing about whether the demonstrated body motion is
producible by the plant, which is the failure mode that matters for a
kinematic-only retarget of human mocap. The conditions below are necessary for
the reference to be trackable at all and are evaluated frame by frame from
MuJoCo's own dynamics at the reference state:

``cop``      the centre of pressure implied by the whole-body motion must lie
             inside the support polygon of the feet the reference declares to be
             in contact (equilibrium and ground-wrench realizability),
``capture``  at every touchdown the capture point must lie inside the landing
             foot, i.e. the falling body must not already outrun the foot it
             places (touchdown consistency),
``torque``   the generalized force the reference needs above the free response,
             ``tau_req = M (qdd_ref - qdd_free)``, must lie in the cone of the
             tension-only, force limited tendon set; the unachievable residual
             and the feedforward that realises tau_req are reported,
``acceleration``  the implied joint-acceleration deviation
             ``|qdd_ref - qdd_free|`` must stay inside the budget the tendon set
             can deliver.

A clip is only promoted to training when all four pass. Everything here is
kinematic-input only: no policy, no reward and no learning is involved, so an
infeasible reference cannot be blamed on the learner.
"""
import numpy as np
import mujoco
from scipy.optimize import lsq_linear
from scipy.signal import savgol_filter


GRAVITY = 9.81
DEFAULT_SMOOTHING_FRAMES = 11   # ~0.11 s at 100 Hz: kills double-differencing noise
DEFAULT_TORQUE_STRIDE = 1
DEFAULT_TOLERANCES = {"cop_m": 0.005, "capture_m": 0.005,
                      "torque_Nm": 1.0, "acceleration_rad_s2": 300.0}


def moment_matrix(data, nv, nu):
    """Dense (nv, nu) tendon moment arms, with tau = moment @ tendon_force.

    MuJoCo stores the moment Jacobian sparsely per actuator. The analytic
    entries are exact, so no extra forward passes are needed to obtain the
    transmission the plant actually has.
    """
    moment = np.zeros((nv, nu))
    for i in range(nu):
        start, count = int(data.moment_rowadr[i]), int(data.moment_rownnz[i])
        moment[data.moment_colind[start:start+count], i] = data.actuator_moment[start:start+count]
    return moment


def _derivative(values, dt, window, order):
    """First/second time derivative, smoothed when the clip is long enough."""
    values = np.asarray(values, dtype=float)
    if window and window >= 4 and len(values) > window:
        return savgol_filter(values, window, 3, deriv=order, axis=0)/dt**order
    result = values
    for _ in range(order):
        result = np.gradient(result, dt, axis=0)
    return result


def reference_states(model, qpos, qvel, control=None):
    """Per-frame COM, free acceleration, moment arms and zero-force targets.

    The reference control table is ``length + kv/kp * velocity``, i.e. exactly
    zero servo force at the reference state, so every reference frame is a
    *free* state of the plant. ``control`` is that table when the pipeline
    already produced it (the environment stores it); otherwise it is
    reconstructed here. The free response is then what the plant does with no
    feedforward at all, which is the baseline tau_req is measured against.

    ``body_rotation`` maps body-frame vectors to the world and already includes
    ``body_iquat``, so the world inertia tensor is ``R diag(body_inertia) R^T``.
    """
    data = mujoco.MjData(model)
    mass = model.body_mass.copy()
    n = len(qpos)
    shapes = (("com", (n, 3)), ("body_com", (n, model.nbody, 3)),
              ("body_rotation", (n, model.nbody, 3, 3)),
              ("angular_velocity", (n, model.nbody, 3)),
              ("free_acceleration", (n, model.nv)), ("moment", (n, model.nv, model.nu)),
              ("neutral", (n, model.nu)))
    out = {key: np.empty(shape) for key, shape in shapes}
    velocity_offset = -model.actuator_biasprm[:, 2]/model.actuator_gainprm[:, 0]
    principal = np.empty((model.nbody, 3, 3))
    for body in range(model.nbody):
        mujoco.mju_quat2Mat(principal[body].ravel(), model.body_iquat[body])
    for k in range(n):
        data.qpos[:], data.qvel[:] = qpos[k], qvel[k]
        if control is not None:
            data.ctrl[:] = control[k]
        mujoco.mj_forward(model, data)
        out["body_com"][k] = data.xipos
        out["com"][k] = (data.xipos*mass[:, None]).sum(0)/mass.sum()
        out["body_rotation"][k] = data.xmat.reshape(model.nbody, 3, 3)@principal
        out["angular_velocity"][k] = data.cvel[:, :3]
        out["moment"][k] = moment_matrix(data, model.nv, model.nu)
        out["neutral"][k] = data.actuator_length+velocity_offset*data.actuator_velocity
        if control is None:
            data.ctrl[:] = out["neutral"][k]
            mujoco.mj_forward(model, data)
        out["free_acceleration"][k] = data.qacc
    out["mass"] = mass
    out["body_inertia"] = model.body_inertia.copy()
    return out


def required_joint_torque(model, qpos, qvel, free_acceleration, reference_acceleration):
    """tau_req = M (qdd_ref - qdd_free), the force the tendons must add."""
    data = mujoco.MjData(model)
    inertia = np.zeros((model.nv, model.nv))
    torque = np.empty_like(reference_acceleration)
    for k in range(len(qpos)):
        data.qpos[:], data.qvel[:] = qpos[k], qvel[k]
        mujoco.mj_forward(model, data)
        mujoco.mj_fullM(model, data, inertia)
        torque[k] = inertia@(reference_acceleration[k]-free_acceleration[k])
    return torque


def required_cop(mass, body_com, body_acceleration, body_rotation=None, body_inertia=None,
                 angular_velocity=None, angular_acceleration=None):
    """Centre of pressure the reference motion requires, i.e. the extended ZMP.

    For every body the ground reactions must supply the momentum rate
    ``M_O = sum_i m_i p_i x (vdot_i - g) + sum_i Ldot_i``, with
    ``Ldot_i = Iw @ wdot_i + w_i x (Iw @ w_i)`` and ``Iw = R diag(I) R^T``.
    The point where that resultant acts on the ground is
    ``cop = (-M_Oy, M_Ox) / F_z``. Dropping the angular term (the classic
    simplified ZMP) under-estimates the excursion whenever the limbs swing
    hard, so it is only a fallback for callers without the inertial terms.
    """
    vertical = body_acceleration[:, :, 2]+GRAVITY
    weight = mass[None, :, None]
    force = body_acceleration.copy()
    force[:, :, 2] = vertical
    moment = (weight*np.cross(body_com, force)).sum(1)
    if body_rotation is not None:
        transpose = body_rotation.swapaxes(-1, -2)
        momentum = (body_rotation@(body_inertia[:, :, None]*(transpose@angular_velocity[:, :, :, None])))[:, :, :, 0]
        rate = (body_rotation@(body_inertia[:, :, None]*(transpose@angular_acceleration[:, :, :, None])))[:, :, :, 0]
        moment = moment+np.cross(angular_velocity, momentum).sum(1)+rate.sum(1)
    vertical_force = (weight[:, :, 0]*vertical).sum(1)
    return np.stack((-moment[:, 1], moment[:, 0]), axis=1)/vertical_force[:, None], vertical_force


def capture_point(com, com_velocity):
    """Linear inverted pendulum capture point: the foot placement the body needs."""
    return com[:, :2]+com[:, 2:3]*com_velocity[:, :2]/np.sqrt(GRAVITY*com[:, 2:3])


def polygon_margin(point, polygon):
    """Signed half-plane margin to a convex polygon; positive means outside.

    The value is the depth of the violation along the closest violated edge,
    which is the conservative ZMP margin used throughout this module.
    """
    polygon = np.asarray(polygon, dtype=float)
    if len(polygon) < 3:
        return np.nan
    following = np.roll(polygon, -1, axis=0)
    edge = following-polygon
    orientation = np.sign(np.sum(polygon[:, 0]*following[:, 1]-polygon[:, 1]*following[:, 0]))
    outward = orientation*np.stack((edge[:, 1], -edge[:, 0]), axis=1)
    length = np.linalg.norm(outward, axis=1)
    keep = length > 1e-12
    if not keep.any():
        return np.nan
    normal = outward[keep]/length[keep, None]
    midpoint = (polygon[keep]+following[keep])/2
    return float(np.max(((np.asarray(point, dtype=float)-midpoint)*normal).sum(1)))


def support_margin(point, sole, contacting):
    """Margin to the union of the declared contacting feet (nan when airborne)."""
    margins = [polygon_margin(point, np.asarray(sole)[i][:, :2]) for i in np.flatnonzero(contacting)]
    margins = [value for value in margins if np.isfinite(value)]
    return min(margins) if margins else np.nan


def support_target(point, sole, contacting, inset):
    """Repair target: the nearest point of the support that lies ``inset`` inside it.

    Returns ``(target_xy, foot_index)``, or ``(None, None)`` when airborne. The
    target pulls the CoP towards the closest contacting sole, which is exactly
    the root motion a human makes when shifting weight, so the correction stays
    as small as the constraint allows.
    """
    best, best_foot = None, None
    for i in np.flatnonzero(contacting):
        polygon = np.asarray(sole)[i][:, :2]
        following = np.roll(polygon, -1, axis=0)
        edge = following-polygon
        length_squared = (edge**2).sum(1)
        weight = np.clip(((point-polygon)*edge).sum(1)/np.maximum(length_squared, 1e-12), 0, 1)
        closest = polygon+weight[:, None]*edge
        nearest = closest[np.argmin(np.linalg.norm(closest-point, axis=1))]
        if best is None or np.linalg.norm(nearest-point) < np.linalg.norm(best-point):
            direction = polygon.mean(0)-nearest
            best = nearest+inset*direction/max(np.linalg.norm(direction), 1e-9)
            best_foot = int(i)
    if best is None:
        return None, None
    return best, best_foot


def _fraction(values, predicate):
    """Fraction of finite entries satisfying a predicate (0.0 when all nan)."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(predicate(finite).mean()) if len(finite) else 0.0


def _distribution(values):
    """Percentile summary of a per-frame series, JSON safe."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {"count": 0, "median": None, "p90": None, "max": None, "worst_frame": None}
    worst = np.flatnonzero(values == finite.max())[0]
    return {"count": int(len(finite)), "median": float(np.median(finite)),
            "p90": float(np.percentile(finite, 90)), "max": float(finite.max()),
            "worst_frame": int(worst)}


def _violation_summary(values, tolerance):
    """Violation statistics for a margin series (positive = violated)."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    summary = _distribution(values)
    summary["tolerance"] = float(tolerance)
    summary["violation_fraction"] = float((finite > tolerance).mean()) if len(finite) else 0.0
    summary["violating_frames"] = int((finite > tolerance).sum())
    summary["worst_violation"] = float(max(finite.max()-tolerance, 0.0)) if len(finite) else 0.0
    return summary


def tendon_solution(moment, torque, rows, force_limit, stride=1):
    """Project tau_req onto the tension-only, force limited tendon set.

    The plant can only pull (force <= 0) and each servo is force limited, so the
    achievable generalized forces are ``{moment @ f : -Fmax <= f <= 0}``. The
    residual of the bounded least-squares projection is the torque the reference
    needs and no tendon configuration can deliver; it is zero exactly when
    tau_req is in the cone.
    """
    frames = list(range(0, len(torque), max(int(stride), 1)))
    residual = np.zeros(len(frames))
    free_residual = np.zeros(len(frames))
    activation = np.zeros(len(frames))
    force = np.zeros((len(frames), len(force_limit)))
    for index, k in enumerate(frames):
        transmission, target = moment[k][rows], torque[k][rows]
        unbounded, *_ = np.linalg.lstsq(transmission, target, rcond=None)
        bounded = lsq_linear(transmission, target, bounds=(-force_limit, np.zeros(len(force_limit))),
                             max_iter=200).x
        free_residual[index] = np.abs(transmission@unbounded-target).max()
        residual[index] = np.abs(transmission@bounded-target).max()
        activation[index] = np.abs(bounded/force_limit).max()
        force[index] = bounded
    return {"frames": frames, "residual_Nm": residual, "unbounded_residual_Nm": free_residual,
            "force_activation": activation, "force_N": force}


def touchdowns(contacts):
    """Frame indices ``(frame, foot)`` where a declared contact starts."""
    contacts = np.asarray(contacts, dtype=bool)
    return [(k+1, side) for k in range(len(contacts)-1) for side in range(contacts.shape[1])
            if contacts[k+1, side] and not contacts[k, side]]

def feedforward_control(model, neutral, force_N):
    """Control table realising a tendon force: neutral reference length + f/kp."""
    ctrl = neutral+force_N/model.actuator_gainprm[:, 0]
    low, high = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    return np.clip(ctrl, low, high), (ctrl >= low-1e-12) & (ctrl <= high+1e-12)


def audit_dynamics(model, qpos, qvel, dt, contacts, sole, control=None, tolerance=None,
                   smoothing_frames=DEFAULT_SMOOTHING_FRAMES, torque_stride=DEFAULT_TORQUE_STRIDE):
    """Evaluate the four necessary conditions of the module docstring.

    ``contacts`` is the (frames, feet) declared support of the reference and
    ``sole`` the (frames, feet, 4, 3) world sole corners, so the check is made
    against the support the reference itself claims, not a convenient one.
    ``control`` is the zero-force reference tendon table when available.
    """
    limits = {**DEFAULT_TOLERANCES, **(tolerance or {})}
    qpos, qvel = np.asarray(qpos, dtype=float), np.asarray(qvel, dtype=float)
    contacts, sole = np.asarray(contacts, dtype=bool), np.asarray(sole, dtype=float)
    frames, feet = len(qpos), contacts.shape[1]
    states = reference_states(model, qpos, qvel, control)
    reference_acceleration = _derivative(qvel, dt, smoothing_frames, 1)
    com_velocity = _derivative(states["com"], dt, smoothing_frames, 1)
    com_acceleration = _derivative(states["com"], dt, smoothing_frames, 2)
    body_acceleration = _derivative(states["body_com"], dt, smoothing_frames, 2)
    body_rates = _derivative(states["angular_velocity"], dt, smoothing_frames, 1)
    zmp, vertical_force = required_cop(states["mass"], states["body_com"], body_acceleration,
                                       states["body_rotation"], states["body_inertia"],
                                       states["angular_velocity"], body_rates)
    lipm = states["com"][:, :2]-(states["com"][:, 2:3]/GRAVITY)*com_acceleration[:, :2]
    capture = capture_point(states["com"], com_velocity)

    every_sole = np.ones(feet, dtype=bool)
    declared, generous = np.full(frames, np.nan), np.full(frames, np.nan)
    lipm_declared = np.full(frames, np.nan)
    static, correction = np.full(frames, np.nan), np.full((frames, 2), np.nan)
    for k in range(frames):
        generous[k] = support_margin(zmp[k], sole[k], every_sole) if sole[k].any() else np.nan
        if not contacts[k].any():
            continue
        declared[k] = support_margin(zmp[k], sole[k], contacts[k])
        lipm_declared[k] = support_margin(lipm[k], sole[k], contacts[k])
        static[k] = support_margin(states["com"][k, :2], sole[k], contacts[k])
        target, _ = support_target(zmp[k], sole[k], contacts[k], inset=0.0)
        if target is not None:
            correction[k] = target-zmp[k]

    landing_frames, landing_margin = [], []
    for k, side in touchdowns(contacts):
        mask = np.zeros(feet, dtype=bool)
        mask[side] = True
        landing_frames.append((k, side))
        landing_margin.append(support_margin(capture[k], sole[k], mask))
    landing_margin = np.asarray(landing_margin, dtype=float)

    rows = np.flatnonzero(np.abs(states["moment"]).sum(axis=(0, 2)) > 1e-12)
    passive = np.setdiff1d(np.arange(6, model.nv), rows)
    torque = required_joint_torque(model, qpos, qvel, states["free_acceleration"],
                                  reference_acceleration)
    solution = tendon_solution(states["moment"], torque, rows,
                              -model.actuator_forcerange[:, 0], torque_stride)
    _, reachable = feedforward_control(model, states["neutral"][solution["frames"]],
                                       solution["force_N"])
    acceleration = np.abs(reference_acceleration[:, rows]-states["free_acceleration"][:, rows])
    return _dynamics_report(model, states, solution, reachable, torque, acceleration, rows, passive,
                            declared, generous, static, correction, lipm_declared, vertical_force,
                            landing_frames, landing_margin, contacts, limits, smoothing_frames, dt)


def _dynamics_report(model, states, solution, reachable, torque, acceleration, rows, passive,
                     declared, generous, static, correction, lipm_declared, vertical_force,
                     landing_frames, landing_margin, contacts, limits, smoothing_frames, dt):
    """Assemble the JSON-safe feasibility report and the pass/fail verdict."""
    joints = [model.joint(int(model.dof_jntid[dof])).name for dof in range(model.nv)]
    names = [joints[int(dof)] for dof in rows]
    cop = _violation_summary(declared, limits["cop_m"])
    cop.update({
        "unit": "m",
        "generous_support_violation_fraction": _fraction(generous, lambda v: v > limits["cop_m"]),
        "static_com_violation_fraction": _fraction(static, lambda v: v > limits["cop_m"]),
        "median_required_correction_m": {"fore_aft": float(np.nanmedian(np.abs(correction[:, 0]))),
                                         "lateral": float(np.nanmedian(np.abs(correction[:, 1])))},
        "nonpositive_normal_force_frames": int((vertical_force <= 0).sum()),
        "cross_check_lipm": _violation_summary(lipm_declared, limits["cop_m"]),
    })
    torque_summary = {
        "unit": "N*m",
        "actuated_dofs": names,
        "unactuated_dofs": [joints[int(dof)] for dof in passive],
        "actuator_count": int(model.nu),
        "backdrive_torque_Nm": _distribution(np.abs(torque[:, rows]).max(1)),
        "unbounded_residual_Nm": _distribution(solution["unbounded_residual_Nm"]),
        "residual_Nm": {**_distribution(solution["residual_Nm"]),
                        "tolerance": float(limits["torque_Nm"]),
                        "evaluated_frames": int(len(solution["frames"])),
                        "violating_frames": int((solution["residual_Nm"] > limits["torque_Nm"]).sum()),
                        "worst_frame": int(solution["frames"][int(np.argmax(solution["residual_Nm"]))])},
        "force_activation": _distribution(solution["force_activation"]),
        "force_saturated_fraction": float((solution["force_activation"] > 1-1e-9).mean()),
        "feedforward_ctrl_in_range_fraction": float(reachable.mean()),
    }
    acceleration_summary = {
        "unit": "rad/s^2",
        "actuated_dofs": names,
        **_distribution(acceleration.max(1)),
        "tolerance": float(limits["acceleration_rad_s2"]),
        "violating_frames": int((acceleration.max(1) > limits["acceleration_rad_s2"]).sum()),
        "per_dof_mean": {name: float(value) for name, value in zip(names, acceleration.mean(0))},
    }
    capture = {
        "touchdowns": int(len(landing_margin)),
        "violating_touchdowns": int((landing_margin > limits["capture_m"]).sum()),
        "tolerance_m": float(limits["capture_m"]),
        **_distribution(landing_margin),
    }
    if len(landing_margin):
        worst = int(np.argmax(landing_margin))
        capture["worst_touchdown"] = {"frame": int(landing_frames[worst][0]),
                                      "foot": int(landing_frames[worst][1]),
                                      "margin_m": float(landing_margin[worst])}
        capture["violating_frames"] = [int(landing_frames[i][0]) for i in
                                       np.flatnonzero(landing_margin > limits["capture_m"])][:20]
    violations = []
    if cop["violating_frames"]:
        violations.append("cop")
    if capture["violating_touchdowns"]:
        violations.append("capture_point")
    if torque_summary["residual_Nm"]["violating_frames"]:
        violations.append("torque")
    if acceleration_summary["violating_frames"]:
        violations.append("acceleration")
    return {"dt": float(dt), "frames": int(len(declared)), "smoothing_frames": int(smoothing_frames),
            "contact_schedule": {"both": int((contacts.sum(1) == 2).sum()),
                                 "single": int((contacts.sum(1) == 1).sum()),
                                 "airborne": int((contacts.sum(1) == 0).sum())},
            "cop": cop, "capture_point": capture, "torque": torque_summary,
            "acceleration": acceleration_summary,
            "feasible": not violations, "violations": violations}


