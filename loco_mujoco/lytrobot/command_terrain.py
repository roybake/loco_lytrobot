"""Waypoint commands and support heights for the command AMP terrain scene."""
import jax
import mujoco
import numpy as np
from flax import struct


@struct.dataclass
class TerrainRoute:
    goals: object
    speeds: object
    index: object
    stop_at: object  # Episode time in seconds; negative means uninterrupted walking.

    @property
    def complete(self):
        return self.index == len(self.goals)

    def target(self, xy, backend):
        i = backend.minimum(self.index, len(self.goals) - 1)
        delta = self.goals[i] - xy
        return backend.arctan2(delta[1], delta[0]), self.speeds[i]

    def advance(self, xy, radius, backend):
        last = len(self.goals)
        goal = self.goals[backend.minimum(self.index, last - 1)]
        reached = backend.sum((goal - xy)**2) <= radius**2
        return self.replace(index=backend.minimum(self.index + reached, last))


class TerrainCourse:
    def __init__(self, model, field, config):
        self.origin, size, samples = field
        self.extent = size[:2]
        self.elevations = samples * size[2] + self.origin[2]
        self.plane_id = model.geom("course_terrain_infinite_ground").id
        self.plane_z = float(model.geom_pos[self.plane_id, 2])
        self.inset, self.radius = config["spawn_inset"], config["goal_radius"]
        if not (0 < self.inset < min(self.extent) and 0 < self.radius < np.inf):
            raise ValueError("Invalid complex terrain spawn inset or goal radius")

        # MuJoCo recenters and rotates compiled meshes. Recover the actual
        # footprint and upper platform from their vertices in world coordinates.
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        platforms = []
        for i in range(model.ngeom):
            if not model.geom(i).name.startswith("course_terrain_frustum_"):
                continue
            mesh = model.geom_dataid[i]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            vertices = model.mesh_vert[start:start+count] @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i]
            low, high = vertices.min(0), vertices.max(0)
            top = vertices[np.isclose(vertices[:, 2], high[2], atol=1e-6)]
            platforms.append(((low[:2]+high[:2])/2, (high[:2]-low[:2])/2,
                              np.ptp(top[:, :2], axis=0)/2, (low[2], high[2])))
        if len(platforms) != 6:
            raise ValueError("Complex terrain requires six target platforms")
        self.centers, self.bottoms, tops, levels = map(np.asarray, zip(*platforms))
        self.ramp_width = self.bottoms - tops
        self.base_z, top_z = levels.T
        self.rise = top_z - self.base_z

    def outside(self, xy, backend):
        return backend.any(backend.abs(xy - self.origin[:2]) > self.extent)

    def height(self, xy, backend):
        return self.surface(xy, backend)[0]

    def surface(self, xy, backend):
        """Return support height and exposed ramp face (-1 off the sloped faces)."""
        xy = backend.nan_to_num(xy, nan=0.0, posinf=1e6, neginf=-1e6)
        local = (xy - self.origin[:2]) / self.extent
        rows, cols = self.elevations.shape
        grid = backend.clip((local + 1) / 2, 0, 1) * backend.asarray([cols-1, rows-1])
        cell = backend.minimum(grid.astype(int), backend.asarray([cols-2, rows-2]))
        col, row = cell[..., 0], cell[..., 1]
        dx, dy = grid[..., 0] - col, grid[..., 1] - row
        z = backend.asarray(self.elevations)
        z00, z10, z01, z11 = z[row, col], z[row, col+1], z[row+1, col], z[row+1, col+1]
        ground = backend.where(dx <= dy, z00 + dy*(z01-z00) + dx*(z11-z01),
                               z00 + dx*(z10-z00) + dy*(z11-z10))
        ground = backend.where(backend.any(backend.abs(local) > 1, axis=-1), self.plane_z, ground)
        offset = xy[..., None, :] - self.centers
        sides = (self.bottoms - backend.abs(offset)) / self.ramp_width
        fraction = backend.min(sides, axis=-1)
        ramps = self.base_z + backend.clip(fraction, 0, 1) * self.rise
        ramps = backend.where(fraction >= 0, ramps, self.plane_z)
        platform = backend.argmax(ramps, axis=-1, keepdims=True)
        axis = backend.argmin(sides, axis=-1)
        positive = backend.where(axis == 0, offset[..., 0], offset[..., 1]) > 0
        faces = 4 * backend.arange(len(self.centers)) + 2 * axis + positive
        exposed = (ramps > ground[..., None]) & (fraction > 0) & (fraction < 1)
        face = backend.take_along_axis(backend.where(exposed, faces, -1), platform, axis=-1)[..., 0]
        return backend.maximum(ground, backend.max(ramps, axis=-1)), face

    def sample(self, env, carry, backend):
        key, spawn, order, speed_key, stop, time = jax.random.split(carry.key, 6)
        xy = self.origin[:2] + backend.asarray(jax.random.uniform(spawn, (2,), minval=-1, maxval=1)) * (
            self.extent - self.inset)
        settings = env.walking_commands
        goals = backend.asarray(self.centers)[jax.random.permutation(order, len(self.centers))]
        low, high = settings["walking_speed_range"]
        speeds = jax.random.uniform(speed_key, (len(goals),), minval=low, maxval=high)
        low, high = settings["resample_time"]
        stop_at = jax.random.uniform(time, (), minval=low, maxval=high)
        stop_at = backend.where(jax.random.bernoulli(stop), stop_at, -1.0)
        route = TerrainRoute(goals, backend.asarray(speeds), backend.asarray(0, dtype=int), stop_at)
        return xy, route, carry.replace(key=key)
