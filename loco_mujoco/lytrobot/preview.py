"""A live MuJoCo window whose close event can be handled by evaluation."""
import mujoco
import mujoco.viewer
import numpy as np


class PolicyViewer:
    def __init__(self, envs):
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
        # Keep display data stable even if an environment reset replaces its data.
        self.data = mujoco.MjData(env.model)
        mujoco.mj_copyData(self.data, env.model, env._data)
        self.handle = mujoco.viewer.launch_passive(
            env.model, self.data, show_left_ui=False, show_right_ui=False)
        with self.handle.lock():
            self.handle.cam.type = (mujoco.mjtCamera.mjCAMERA_TRACKING if len(self.envs) == 1
                                    else mujoco.mjtCamera.mjCAMERA_FREE)
            self.handle.cam.trackbodyid = env.model.body("pelvis").id
            self.handle.cam.distance = 3.2+float(np.linalg.norm(np.ptp(self.offsets, axis=0)))
            self.handle.cam.azimuth = 90
            self.handle.cam.elevation = -15

    def is_running(self):
        return self.handle.is_running()

    def lock(self):
        return self.handle.lock()

    def sync(self):
        if not self.is_running():
            return False
        with self.handle.lock():
            mujoco.mj_copyData(self.data, self.env.model, self.env._data)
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
            if len(self.envs) > 1:
                positions = np.array([env._data.qpos[:3] for env in self.envs])+self.offsets
                self.handle.cam.lookat[:] = positions.mean(axis=0)+np.array([0.0, 0.0, 0.1])
        self.handle.sync()
        return self.is_running()

    def close(self):
        self.handle.close()
