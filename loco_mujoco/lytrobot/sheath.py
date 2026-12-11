"""Tension-dependent sheath friction for the Command-AMP position servos."""
import mujoco
import numpy as np
from mujoco import mjx


class TendonSheath:
    def __init__(self, model, limit_n):
        self.limit_n = limit_n
        # Work in tendon order; the XML lists the position servos in a different order.
        self.actuator = np.argsort(model.actuator_trnid[:, 0])
        self.point_offsets = np.arange(model.tendon_num.max() + 1)  # one cylinder per knee route
        column = np.arange(model.ten_J_rownnz.max())
        self.has_dof = column < model.ten_J_rownnz[:, None]
        self.jacobian = np.where(self.has_dof, model.ten_J_rowadr[:, None] + column, 0)
        self.dof = model.ten_J_colind[self.jacobian]

    def bend_angle(self, model, data, path, xp):
        # MuJoCo packs the active sites and cylinder tangent points into one array.
        count = path.ten_wrapnum[:, None]
        index = path.ten_wrapadr[:, None] + xp.minimum(self.point_offsets, count - 1)
        points = path.wrap_xpos.reshape(-1, 3)[index]
        geom = path.wrap_obj.reshape(-1)[index]
        delta = points[:, 1:] - points[:, :-1]
        distance = xp.linalg.norm(delta, axis=-1)
        direction = delta / xp.maximum(distance[..., None], 1e-12)
        arc = (geom[:, :-1] >= 0) & (geom[:, :-1] == geom[:, 1:]) & (self.point_offsets[1:] < count)
        straight = ~arc & (distance > 1e-8)
        before, after = direction[:, :-1], direction[:, 1:]
        turn = xp.arctan2(xp.linalg.norm(xp.cross(before, after), axis=-1), (before * after).sum(-1))
        angle = xp.where(straight[:, :-1] & straight[:, 1:], turn, 0.0).sum(-1)

        # The chord between tangent points is not the wrapped path. For the knee
        # cylinder integrate helix curvature: (arc_length - axial_rise²/arc_length) / radius.
        arc_length = xp.maximum(data.ten_length - xp.where(straight, distance, 0.0).sum(-1), 0.0)
        arc_segment = xp.argmax(arc, axis=1)
        tendon = np.arange(model.ntendon)
        cylinder = xp.maximum(geom[tendon, arc_segment], 0)
        axis = data.geom_xmat.reshape(-1, 3, 3)[cylinder, :, 2]
        rise = (delta[tendon, arc_segment] * axis).sum(-1)
        curved = xp.maximum(arc_length - rise**2 / xp.maximum(arc_length, 1e-12), 0.0)
        return angle + xp.where(arc.any(axis=1), curved / xp.maximum(model.geom_size[cylinder, 0], 1e-12), 0.0)

    def apply(self, model, data, mu, xp):
        # Refresh geometry at this substep's qpos before constructing friction rows.
        if xp is np:
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_tendon(model, data)
            path = data
        else:
            data = mjx.tendon(model, mjx.com_pos(model, mjx.kinematics(model, data)))
            path = data._impl
        angle = self.bend_angle(model, data, path, xp)
        velocity = xp.where(self.has_dof, path.ten_J.reshape(-1)[self.jacobian] * data.qvel[self.dof], 0.0).sum(-1)

        # Reconstruct motor-side pull from the current delayed length target and
        # randomized servo parameters. LYT uses unit gears and pull-only force limits.
        a = self.actuator
        ctrl = xp.clip(data.ctrl[a], model.actuator_ctrlrange[a, 0], model.actuator_ctrlrange[a, 1])
        bias = model.actuator_biasprm[a]
        force = model.actuator_gainprm[a, 0] * ctrl + bias[:, 0] + bias[:, 1] * data.ten_length + bias[:, 2] * velocity
        tension = xp.clip(-force, 0.0, -model.actuator_forcerange[a, 0])
        exponent = mu * angle
        # Motor is the tight end on shortening, and the slack side on backdrive.
        reverse = xp.minimum(exponent, xp.log1p(self.limit_n / xp.maximum(tension, 1e-12)))
        loss = xp.minimum(self.limit_n, tension * xp.where(velocity > 0.0, xp.expm1(reverse), -xp.expm1(-exponent)))
        if xp is np:
            model.tendon_frictionloss[:] = loss
            return model
        return model.replace(tendon_frictionloss=loss)
