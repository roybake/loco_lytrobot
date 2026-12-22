"""Labelled reference landing regions and sole overlap, shared by CPU and MJX."""
import mujoco
import numpy as np

from .contacts import contact_geometry


def stair_surfaces(model):
    steps = [model.geom(i) for i in range(model.ngeom)
             if model.geom(i).name.startswith(("stair_up_", "top_platform", "stair_down_"))]
    return sorted((g.pos[0]-g.size[0], g.pos[0]+g.size[0], g.pos[2]+g.size[2]) for g in steps)


def mesh_vertices(model, geom):
    mesh = model.geom_dataid[geom]
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    return model.mesh_vert[start:start+count]


def sole_offsets(model, foot_geoms):
    """Express the rear corners in the foot frame and the front corners in the toe frame."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("feet_down").id)
    mujoco.mj_kinematics(model, data)
    offsets = []
    for foot, toe in foot_geoms:
        edges = []
        for geom, front in ((foot, False), (toe, True)):
            rotation = data.geom_xmat[geom].reshape(3, 3)
            vertices = mesh_vertices(model, geom) @ rotation.T + data.geom_xpos[geom]
            lo, hi = vertices.min(axis=0), vertices.max(axis=0)
            x = hi[0] if front else lo[0]
            edge = np.array([[x, lo[1], lo[2]], [x, hi[1], lo[2]]])
            edges.append(((edge[::-1] if front else edge) - data.geom_xpos[geom]) @ rotation)
        offsets.append(edges)
    return np.asarray(offsets)


def sole_corners(env, data, backend):
    rotation = data.geom_xmat[env.foot_geom_ids].reshape((2, 2, 3, 3))
    offsets = backend.asarray(env.foot_sole_corners)
    corners = data.geom_xpos[env.foot_geom_ids, None] + backend.einsum("fpij,fpkj->fpki", rotation, offsets)
    return corners.reshape((2, 4, 3))


def polygon_area(vertices, backend):
    following = backend.roll(vertices, -1, axis=-2)
    return backend.abs(backend.sum(vertices[..., 0]*following[..., 1]
                                   - vertices[..., 1]*following[..., 0], axis=-1))/2


def _cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def quadrilateral_intersection_area(first, second, backend):
    """Exact convex polygon intersection with fixed shapes for JAX compilation.

    Intersection vertices are contained corners and intersections of edges.
    Sorting these around their centroid gives the intersection boundary;
    repeated vertices contribute zero area. Translation avoids cancellation
    when the robot is far from the world origin.
    """
    origin = second[..., :1, :]
    first, second = first-origin, second-origin

    def contained(points, polygon):
        edge = backend.roll(polygon, -1, axis=-2)-polygon
        orientation = backend.sign(backend.sum(_cross(polygon, backend.roll(polygon, -1, axis=-2)), axis=-1))
        distances = _cross(edge[..., None, :, :], points[..., :, None, :]-polygon[..., None, :, :])
        return backend.all(distances*orientation[..., None, None] >= -1e-9, axis=-1)

    a, b = first[..., :, None, :], second[..., None, :, :]
    da = (backend.roll(first, -1, axis=-2)-first)[..., :, None, :]
    db = (backend.roll(second, -1, axis=-2)-second)[..., None, :, :]
    denominator = _cross(da, db)
    nonparallel = backend.abs(denominator) > 1e-10
    safe_denominator = backend.where(nonparallel, denominator, 1.0)
    ta, tb = _cross(b-a, db)/safe_denominator, _cross(b-a, da)/safe_denominator
    intersections = a+ta[..., None]*da
    intersect = nonparallel & (ta >= 0) & (ta <= 1) & (tb >= 0) & (tb <= 1)
    shape = first.shape[:-2]
    candidates = backend.concatenate((first, second, intersections.reshape(shape+(16, 2))), axis=-2)
    valid = backend.concatenate((contained(first, second), contained(second, first),
                                 intersect.reshape(shape+(16,))), axis=-1)
    candidates = backend.where(valid[..., None], candidates, 0.0)
    count = backend.sum(valid, axis=-1)
    center = backend.sum(candidates, axis=-2)/backend.maximum(count[..., None], 1)
    relative = candidates-center[..., None, :]
    angle = backend.where(valid, backend.arctan2(relative[..., 1], relative[..., 0]), backend.inf)
    order = backend.argsort(angle, axis=-1)
    vertices = backend.take_along_axis(candidates, order[..., None], axis=-2)
    positions = backend.arange(24)
    following = backend.where(positions < count[..., None]-1, positions+1, 0)
    following = backend.take_along_axis(vertices, following[..., None], axis=-2)
    terms = backend.where(positions < count[..., None], _cross(vertices, following), 0.0)
    nondegenerate = (polygon_area(first, backend) > 1e-10) & (polygon_area(second, backend) > 1e-10)
    return backend.where((count >= 3) & nondegenerate, backend.abs(backend.sum(terms, axis=-1))/2, 0.0)


def tread_contacts(env, data, backend):
    """Contact mask (contact, right/left foot) and the contacted ground IDs."""
    pairs, distances, normal_z = contact_geometry(env, data, backend)
    ground = backend.any(pairs[:, :, None] == backend.asarray(env.ground_geom_ids)[None, None, :], axis=-1)
    ground_ids = backend.where(ground[:, 0], pairs[:, 0], pairs[:, 1])
    # MuJoCo's normal points from geom1 to geom2. Require an upward ground
    # normal so that touching a stair riser does not count as a landing.
    normal_z = backend.where(ground[:, 0], normal_z, -normal_z)
    active = backend.any(ground, axis=-1) & (distances <= 0.001) & (normal_z > 0.5)
    feet = backend.any(pairs[:, :, None, None] == backend.asarray(env.foot_geom_ids), axis=(1, 3))
    return feet & active[:, None], ground_ids


def reference_footsteps(corners, supports, heights):
    """During stance use this frame; during swing expose the next same-foot stance.

    The final swing has no target if that foot never lands again. All lookups
    stay inside this non-looping clip, including reference-state resets.
    """
    frames = np.full(supports.shape, -1, dtype=np.int32)
    targets = np.zeros_like(corners, dtype=np.float32)
    target_supports = np.full_like(supports, -1)
    for side in range(2):
        next_frame = -1
        for i in range(len(corners)-1, -1, -1):
            if supports[i, side] >= 0:
                next_frame = i
            if next_frame >= 0:
                frames[i, side] = next_frame
                targets[i, side] = corners[next_frame, side]
                targets[i, side, :, 2] = heights[next_frame, side]
                target_supports[i, side] = supports[next_frame, side]
    return targets, target_supports, frames


def footstep_observation(env, data, carry, backend):
    index = carry.traj_state.subtraj_step_no
    frames = backend.asarray(env.reference_footstep_frames)[index]
    valid = frames >= 0
    target = backend.asarray(env.reference_footsteps)[index]-data.qpos[None, None, :3]
    target = backend.where(valid[:, None, None], target, 0.0)
    due = valid & (frames == index)
    time_to_land = backend.where(valid, (frames-index)*env.dt, 0.0)
    # Two fixed slots: right then left. Each has four XYZ corners relative
    # to the pelvis in world axes, validity, expected stance and time to land.
    return backend.concatenate((target.reshape((2, 12)), valid[:, None],
                                due[:, None], time_to_land[:, None]), axis=-1).ravel()


def footstep_overlap(env, data, carry, backend):
    index = carry.traj_state.subtraj_step_no
    target = backend.asarray(env.reference_footsteps)[index, :, :, :2]
    sole = sole_corners(env, data, backend)[:, :, :2]
    # Use a local origin for both areas, including the denominator.
    area = polygon_area(target-target[:, :1], backend)
    overlap = quadrilateral_intersection_area(sole, target, backend)
    ratio = backend.clip(overlap/backend.maximum(area, 1e-10), 0.0, 1.0)
    contacts, ground_ids = tread_contacts(env, data, backend)
    support = backend.asarray(env.reference_footstep_supports)[index]
    same_tread = backend.any(contacts & (ground_ids[:, None] == support[None, :]), axis=0)
    due = backend.asarray(env.reference_footstep_frames)[index] == index
    return backend.where(due & same_tread & (area > 1e-10), ratio, 0.0)
