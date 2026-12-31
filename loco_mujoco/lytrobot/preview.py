"""A live MuJoCo window whose close event can be handled by evaluation."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from runpy import run_path

import mujoco
import mujoco.viewer
import numpy as np

from .model import PROJECT_ROOT

VelocityPanel = run_path(str(PROJECT_ROOT / "robot/walking_controls.py"))["VelocityPanel"]


class PolicyViewer:
    def __init__(self, envs, key_callback=None):
        if getattr(getattr(mujoco, "GLContext", None), "__module__", "") != "mujoco.glfw":
            raise RuntimeError("Interactive MuJoCo preview and video require MUJOCO_GL=glfw "
                               "before importing MuJoCo; scripts/evaluate.py selects this automatically")
        self.envs = list(envs)
        self.env = env = self.envs[0]
        spacing = np.array([2.0, 2.0])
        ground = np.flatnonzero((env.model.geom_bodyid == 0)
                               & (env.model.geom_type != mujoco.mjtGeom.mjGEOM_PLANE))
        if len(ground):
            half_sizes = np.array([
                env.model.hfield_size[env.model.geom_dataid[i], :2]
                if env.model.geom_type[i] == mujoco.mjtGeom.mjGEOM_HFIELD else env.model.geom_size[i, :2]
                for i in ground])
            centers = env.model.geom_pos[ground, :2]
            spacing = np.maximum(spacing, (centers+half_sizes).max(axis=0)-(centers-half_sizes).min(axis=0)+1)
        columns = int(np.ceil(np.sqrt(len(self.envs))))
        self.offsets = np.array([[i//columns*spacing[0], i % columns*spacing[1], 0.0]
                                for i in range(len(self.envs))])
        self.perturb = mujoco.MjvPerturb()
        # Passive sync can modify both model and data. Keep it off the physics buffers.
        self.model = copy(env.model)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_copyData(self.data, self.model, env._data)
        self.handle = mujoco.viewer.launch_passive(
            self.model, self.data, key_callback=key_callback, show_left_ui=False, show_right_ui=False)
        with self.handle.lock():
            self.handle.cam.type = (mujoco.mjtCamera.mjCAMERA_TRACKING if len(self.envs) == 1
                                    else mujoco.mjtCamera.mjCAMERA_FREE)
            self.handle.cam.trackbodyid = env.model.body("pelvis").id
            distance, azimuth = (2.5, 135) if env.course is not None else (3.2, 90)
            self.handle.cam.distance = distance + float(np.linalg.norm(np.ptp(self.offsets, axis=0)))
            self.handle.cam.azimuth = azimuth
            self.handle.cam.elevation = -15
            self.handle.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.pending = None

    def is_running(self):
        return self.handle.is_running()

    def sync(self):
        if not self.is_running():
            return False
        # Skip a frame if the viewer still owns the previous snapshot.
        if self.pending is not None:
            if not self.pending.done():
                return True
            self.pending.result()
        mujoco.mj_copyData(self.data, self.model, self.env._data)
        if len(self.envs) > 1:
            self._update_extra_robots()
        self.pending = self.worker.submit(self.handle.sync)
        return True

    def _update_extra_robots(self):
        with self.handle.lock():
            scene = self.handle.user_scn
            scene.ngeom = 0
            for env, offset in zip(self.envs[1:], self.offsets[1:]):
                first_geom = scene.ngeom
                mujoco.mjv_addGeoms(env.model, env._data, self.handle.opt, self.perturb,
                                    mujoco.mjtCatBit.mjCAT_ALL, scene)
                for index in range(first_geom, scene.ngeom):
                    scene.geoms[index].pos[:] += offset
                    # The primary scene already supplies the infinite ground plane.
                    if scene.geoms[index].type == mujoco.mjtGeom.mjGEOM_PLANE:
                        scene.geoms[index].rgba[3] = 0.0
            positions = np.array([env._data.qpos[:3] for env in self.envs])+self.offsets
            self.handle.cam.lookat[:] = positions.mean(axis=0)+np.array([0.0, 0.0, 0.1])

    def close(self):
        self.worker.shutdown()
        self.handle.close()
        if self.pending is not None:
            self.pending.result()


class KeyboardPolicyViewer(PolicyViewer):
    def __init__(self, envs):
        settings = envs[0].walking_commands
        self.status_stride = max(1, round(0.1 / envs[0].dt))
        self.tick = 0
        self.walk_speed = settings["walking_speed_range"][0]
        self.panel = VelocityPanel(self, settings["walking_speed_range"],
                                   settings.get("turn_angle_range"))
        try:
            super().__init__(envs, self.panel.viewer_key)
        except BaseException:
            self.panel.close()
            raise

    def is_running(self):
        return not self.panel.closed and super().is_running()

    def update_commands(self):
        self.panel.root.update()
        if not self.is_running():
            return 0.0, 0.0
        settings = self.env.walking_commands
        acceleration, dt = settings["acceleration"], self.env.dt
        controls = self.panel.update(acceleration, dt)
        if self.panel.angle_range is not None:
            return controls
        up, down, turn = controls
        minimum, maximum = settings["walking_speed_range"]
        if not (up or down or turn):
            self.walk_speed = minimum
            return 0.0, 0.0
        self.walk_speed = float(np.clip(self.walk_speed + (up-down)*acceleration*dt,
                                        minimum, maximum))
        if down and not up and self.walk_speed <= minimum + 1e-9:
            return 0.0, 0.0
        return self.walk_speed, turn * settings["max_yaw_rate"]

    def sync(self):
        if self.tick % self.status_stride == 0:
            self._update_status()
        self.tick += 1
        return super().sync()

    def _update_status(self):
        command = self.env._additional_carry.observation_states.sensors
        actual = np.linalg.norm(self.env._data.qvel[:2])
        status = (f"Selected {self.walk_speed:.2f}   Target {float(command.target_speed):.2f}   "
                  f"Ground {actual:.2f} m/s")
        if self.panel.angle_range is None:
            status += (f"\nHeading {float(np.rad2deg(command.heading)):.1f} deg   "
                       f"Yaw rate {float(command.yaw_rate):.2f} rad/s")
        self.panel.status.configure(text=status)

    def close(self):
        try:
            super().close()
        finally:
            self.panel.close()
