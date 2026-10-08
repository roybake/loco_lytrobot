"""A live MuJoCo window whose close event can be handled by evaluation."""
import mujoco
import mujoco.viewer


class PolicyViewer:
    def __init__(self, env):
        if getattr(getattr(mujoco, "GLContext", None), "__module__", "") != "mujoco.glfw":
            raise RuntimeError("Interactive MuJoCo preview and video require MUJOCO_GL=glfw "
                               "before importing MuJoCo; scripts/evaluate.py selects this automatically")
        self.env = env
        # Keep display data stable even if an environment reset replaces its data.
        self.data = mujoco.MjData(env.model)
        mujoco.mj_copyData(self.data, env.model, env._data)
        self.handle = mujoco.viewer.launch_passive(
            env.model, self.data, show_left_ui=False, show_right_ui=False)
        with self.handle.lock():
            self.handle.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self.handle.cam.trackbodyid = env.model.body("pelvis").id
            self.handle.cam.distance = 3.2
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
        self.handle.sync()
        return self.is_running()

    def close(self):
        self.handle.close()
