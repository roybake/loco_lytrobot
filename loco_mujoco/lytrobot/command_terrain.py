"""Waypoint commands and support heights for the command AMP terrain scene."""
from itertools import permutations

import jax
import mujoco
import numpy as np
from flax import struct
from scipy.ndimage import maximum_filter, minimum_filter

from .contacts import FOOT_GEOM_NAMES
from .footsteps import mesh_vertices


@struct.dataclass
class TerrainRoute:
    goals: object
    speeds: object
    index: object
    stop_at: object  # Episode time in seconds; negative means uninterrupted walking.
    progress_m: object
    distance_m: object
    gain_m: object
    arrived: object

    @classmethod
    def start(cls, goals, speeds, stop_at, backend):
        return cls(goals, speeds, backend.asarray(0, dtype=int), stop_at,
                   progress_m=backend.asarray(0.0), distance_m=backend.asarray(0.0),
                   gain_m=backend.asarray(0.0), arrived=backend.asarray(False))

    @property
    def complete(self):
        return self.index == len(self.goals)

    @property
    def fraction(self):
        return self.index / len(self.goals)

    def target(self, xy, backend):
        i = backend.minimum(self.index, len(self.goals) - 1)
        delta = self.goals[i] - xy
        return backend.arctan2(delta[1], delta[0]), self.speeds[i]

    def advance(self, previous_xy, xy, moving, radius, backend):
        last = len(self.goals)
        goal = self.goals[backend.minimum(self.index, last - 1)]
        distance = backend.linalg.norm(goal - xy)
        # Measure both endpoints against the same waypoint before advancing.
        gain = backend.where(moving, backend.linalg.norm(goal - previous_xy) - distance, 0.0)
        travel = backend.linalg.norm(xy - previous_xy)
        reached = moving & (distance <= radius)
        return self.replace(index=backend.minimum(self.index + reached, last), gain_m=gain, arrived=reached,
                            distance_m=self.distance_m + backend.where(moving, travel, 0.0),
                            progress_m=self.progress_m + gain)


class TerrainCourse:
    def __init__(self, model, field, config, commands):
        self.origin, size, samples = field
        self.extent = size[:2]
        self.elevations = samples * size[2] + self.origin[2]
        self.plane_id = model.geom("course_terrain_infinite_ground").id
        self.plane_z = float(model.geom_pos[self.plane_id, 2])
        self.inset, self.radius = config["spawn_inset"], config["goal_radius"]
        self.fixed_route = None
        if not (0 < self.inset < min(self.extent) and 0 < self.radius < np.inf):
            raise ValueError("Invalid complex terrain spawn inset or goal radius")

        # MuJoCo recenters and rotates compiled meshes. Recover the actual
        # footprint and upper platform from their vertices in world coordinates.
        data = mujoco.MjData(model)
        mujoco.mj_fwdPosition(model, data)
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
        self.centers, self.bottoms, self.tops, levels = map(np.asarray, zip(*platforms))
        self.ramp_width = self.bottoms - self.tops
        self.base_z, top_z = levels.T
        self.rise = top_z - self.base_z
        if commands["max_yaw_rate"] <= 0:
            raise ValueError("Waypoint routes require a positive max_yaw_rate")
        self.turn_radius = commands["max_turn_speed"] / commands["max_yaw_rate"]
        self._prepare_routes()
        self._standing_starts(model, data)

    def _prepare_routes(self):
        # Group the 120 possible continuations by their first platform.
        n = len(self.centers)
        self.paths = np.array(list(permutations(range(n)))).reshape(n, -1, n)
        legs = np.diff(self.centers[self.paths], axis=-2)
        lengths = np.linalg.norm(legs, axis=-1)
        directions = legs / lengths[..., None]
        cosines = (directions[..., :-1, :] * directions[..., 1:, :]).sum(-1)
        lengths[..., 1:] += self.turn_radius * np.arccos(np.clip(cosines, -1, 1))
        self.leg_cost = lengths
        self.departures = directions[..., 0, :]

    def plan_route(self, env, xy, moving, speeds, stop_at, backend):
        delta = backend.asarray(self.centers) - xy
        distance = backend.linalg.norm(delta, axis=-1)
        # A platform under the initial pose must be visited later in the route.
        eligible = (distance > self.radius) & backend.any(backend.abs(delta) > self.tops, axis=-1)
        first = backend.argmin(backend.where(eligible, distance, backend.inf))
        incoming = delta[first] / distance[first]
        cosine = backend.asarray(self.departures)[first] @ incoming
        turn = backend.arccos(backend.clip(cosine, -1, 1))

        # Estimate time lost to the initial ramp and any brake, hold and restart.
        settings = env.walking_commands
        ramp = speeds[0] / settings["acceleration"]
        budget = env.info.horizon * env.dt
        budget -= backend.where(moving, 0.0, settings["initial_stand_time"] + ramp / 2)
        budget -= backend.where(stop_at >= 0, settings["resample_time"][0] + ramp, 0.0)
        budget -= (distance[first] - self.radius) / speeds[0]

        # Maximize arrivals before timeout. Break ties by early arrivals,
        # looking one goal ahead even when no further goal fits the budget.
        arrivals = backend.cumsum(backend.asarray(self.leg_cost)[first] / speeds[1:], axis=-1)
        arrivals = arrivals + (self.turn_radius * turn / speeds[1])[:, None]
        counts = (arrivals <= budget).sum(axis=-1)
        most = counts.max()
        cost = (arrivals * (backend.arange(arrivals.shape[-1]) <= most)).sum(axis=-1)
        choice = backend.argmin(backend.where(counts == most, cost, backend.inf))
        goals = backend.asarray(self.centers)[backend.asarray(self.paths)[first, choice]]
        return TerrainRoute.start(goals, speeds, stop_at, backend)

    @staticmethod
    def _foot_vertices(model, data):
        points = []
        for name in FOOT_GEOM_NAMES:
            geom = model.geom(name).id
            rotation = data.geom_xmat[geom].reshape(3, 3)
            points.append(mesh_vertices(model, geom) @ rotation.T + data.geom_xpos[geom])
        points = np.concatenate(points)
        points[:, :2] -= data.qpos[:2]
        points[:, 2] -= points[:, 2].min()
        return points

    def _sample_sole(self, points):
        # Sample the lowest vertex in each half-cell of the terrain grid.
        points = points[points[:, 2].argsort()]
        cells = np.floor(2 * points[:, :2] / self.spacing).astype(int)
        return points[np.unique(cells, axis=0, return_index=True)[1]]

    def _standing_starts(self, model, data):
        data.qpos[:] = model.key("feet_down").qpos
        mujoco.mj_fwdPosition(model, data)
        points = self._foot_vertices(model, data)
        radius = np.linalg.norm(points[:, :2], axis=1).max()
        rows, cols = self.elevations.shape
        self.spacing = 2 * self.extent / np.array([cols-1, rows-1])
        self.standing_sole = self._sample_sole(points)
        grid = np.stack(np.meshgrid(np.linspace(-1, 1, cols), np.linspace(-1, 1, rows)), -1)
        xy = self.origin[:2] + grid * self.extent
        height = self.height(xy, np)
        size = 2 * np.ceil(radius / self.spacing[::-1]).astype(int) + 1
        level = maximum_filter(height, size) == minimum_filter(height, size)
        inside = (np.abs(grid * self.extent) <= self.extent - max(self.inset, radius)).all(-1)
        self.starts = xy[inside & level]
        if not len(self.starts):
            raise ValueError("No level terrain patch fits the standing robot")

    def local_heights(self, xy, heading, offsets, backend):
        c, s = backend.cos(heading), backend.sin(heading)
        rotation = backend.stack((backend.stack((c, s)), backend.stack((-s, c))))
        return self.height(xy + backend.asarray(offsets) @ rotation, backend)

    def walking_sole(self, model, data):
        return self._sample_sole(self._foot_vertices(model, data))

    def prepare_spawn_soles(self, walking):
        # Row zero is standing. Repeating an edge leaves the maximum unchanged.
        soles = [self.standing_sole, *walking]
        width = max(map(len, soles))
        self.spawn_soles = np.stack([
            np.pad(sole, ((0, width-len(sole)), (0, 0)), mode="edge") for sole in soles
        ]).astype(np.float32)

    def spawn_height(self, xy, rotation, moving, phase, backend):
        sole = backend.asarray(self.spawn_soles)[backend.where(moving, phase + 1, 0)]
        return backend.max(self.local_heights(xy, rotation, sole[:, :2], backend) - sole[:, 2])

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

    def sample(self, env, moving, carry, backend):
        if self.fixed_route is not None:
            xy, route = self.fixed_route
            return xy, route, backend.asarray(0.0), carry
        key, spawn, turn, speed_key, stop, time, stand, slow = jax.random.split(carry.key, 8)
        xy = self.origin[:2] + backend.asarray(jax.random.uniform(spawn, (2,), minval=-1, maxval=1)) * (
            self.extent - self.inset)
        index = jax.random.randint(stand, (), 0, len(self.starts))
        xy = backend.where(moving, xy, backend.asarray(self.starts)[index])
        settings = env.walking_commands
        low, high = settings["walking_speed_range"]
        speeds = jax.random.uniform(speed_key, (len(self.centers),), minval=low, maxval=high)
        speeds = speeds.at[0].set(backend.where(jax.random.bernoulli(slow, 0.25), low, speeds[0]))
        low, high = settings["resample_time"]
        stop_at = jax.random.uniform(time, (), minval=low, maxval=high)
        stop_at = backend.where(jax.random.bernoulli(stop), stop_at, -1.0)
        route = self.plan_route(env, xy, moving, backend.asarray(speeds), stop_at, backend)
        # Moving resets can train a turn before reaching the first platform.
        # Leave space for the turn diameter and the yaw acceleration ramp.
        angle = jax.random.uniform(turn, (), minval=settings["turn_angle_range"][0],
                                   maxval=settings["turn_angle_range"][1])
        ramp = route.speeds[0] * settings["max_yaw_rate"] / settings["yaw_acceleration"]
        clearance = backend.min(self.extent - backend.abs(xy - self.origin[:2]))
        room = (backend.linalg.norm(route.goals[0] - xy) > 2*self.turn_radius + ramp)
        room &= clearance > self.turn_radius + ramp
        offset = backend.where(moving & room, backend.deg2rad(backend.asarray(angle)), 0.0)
        return xy, route, offset, carry.replace(key=key)
