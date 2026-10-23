"""A live MuJoCo window whose close event can be handled by evaluation."""
from contextlib import nullcontext

import glfw
import mujoco
import mujoco.viewer
import numpy as np

from .walking import SPEED_RANGE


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


class KeyboardPolicyViewer:
    """MuJoCo rendering with GLFW press/release events for held arrow keys."""
    def __init__(self, envs):
        self.envs = list(envs)
        self.env = self.envs[0]
        self.speed = self.env.target_speed
        self.yaw_rate = 0.0
        self.heading_delta = 0.0
        self.pressed = set()
        self.cursor = (0.0, 0.0)
        columns = int(np.ceil(np.sqrt(len(envs))))
        self.offsets = np.array([[i//columns*2.0, i % columns*2.0, 0.0]
                                for i in range(len(envs))])
        if not glfw.init():
            raise RuntimeError("Could not initialize GLFW for MuJoCo keyboard control")
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
        self.window = glfw.create_window(1280, 720, "MuJoCo - Walking commands", None, None)
        if not self.window:
            raise RuntimeError("Could not open the MuJoCo keyboard window")
        glfw.make_context_current(self.window)
        glfw.swap_interval(0)
        self.scene = mujoco.MjvScene(self.env.model, maxgeom=10000)
        self.context = mujoco.MjrContext(self.env.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(self.env.model, self.camera)
        self.camera.distance = 3.2+float(np.linalg.norm(np.ptp(self.offsets, axis=0)))
        self.camera.azimuth, self.camera.elevation = 90, -15
        self.options = mujoco.MjvOption()
        self.perturb = mujoco.MjvPerturb()
        glfw.set_key_callback(self.window, self.key_event)
        glfw.set_window_focus_callback(self.window, self.focus_event)
        glfw.set_cursor_pos_callback(self.window, self.mouse_move)
        glfw.set_scroll_callback(self.window, self.scroll)

    def key_event(self, window, key, scancode, action, mods):
        arrows = (glfw.KEY_UP, glfw.KEY_DOWN, glfw.KEY_LEFT, glfw.KEY_RIGHT)
        if key == glfw.KEY_ESCAPE and action == glfw.PRESS:
            glfw.set_window_should_close(window, True)
        if key not in arrows:
            return
        if action == glfw.PRESS:
            self.pressed.add(key)
            if key in (glfw.KEY_UP, glfw.KEY_DOWN):
                self.speed = float(np.clip(self.speed+(0.02 if key == glfw.KEY_UP else -0.02), *SPEED_RANGE))
            else:
                self.heading_delta += np.deg2rad(5)*(1 if key == glfw.KEY_LEFT else -1)
        elif action == glfw.RELEASE:
            self.pressed.discard(key)

    def focus_event(self, window, focused):
        if not focused:
            self.pressed.clear()
            self.heading_delta = 0.0

    def update_commands(self, dt):
        glfw.poll_events()
        settings = self.env.walking_commands
        speed_direction = int(glfw.KEY_UP in self.pressed)-int(glfw.KEY_DOWN in self.pressed)
        turn_direction = int(glfw.KEY_LEFT in self.pressed)-int(glfw.KEY_RIGHT in self.pressed)
        self.speed = float(np.clip(self.speed+speed_direction*settings["acceleration"]*dt, *SPEED_RANGE))
        desired_turn = turn_direction*settings["max_yaw_rate"]
        delta = settings["yaw_acceleration"]*dt
        self.yaw_rate = (float(self.yaw_rate+np.clip(desired_turn-self.yaw_rate, -delta, delta))
                         if turn_direction else 0.0)
        command = (self.speed, self.yaw_rate, self.heading_delta)
        self.heading_delta = 0.0
        return command

    def mouse_move(self, window, x, y):
        dx, dy = x-self.cursor[0], y-self.cursor[1]
        self.cursor = (x, y)
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) != glfw.PRESS:
            return
        height = max(glfw.get_window_size(window)[1], 1)
        mujoco.mjv_moveCamera(self.env.model, mujoco.mjtMouse.mjMOUSE_ROTATE_V,
                             dx/height, dy/height, self.scene, self.camera)

    def scroll(self, window, x, y):
        mujoco.mjv_moveCamera(self.env.model, mujoco.mjtMouse.mjMOUSE_ZOOM,
                             0.0, -0.05*y, self.scene, self.camera)

    def lock(self):
        return nullcontext()

    def is_running(self):
        return self.window is not None and not glfw.window_should_close(self.window)

    def sync(self):
        if not self.is_running():
            return False
        glfw.make_context_current(self.window)
        self.camera.lookat[:] = (np.array([env._data.qpos[:3] for env in self.envs])
                                  +self.offsets).mean(axis=0)+np.array([0.0, 0.0, 0.1])
        mujoco.mjv_updateScene(self.env.model, self.env._data, self.options, self.perturb,
                               self.camera, mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        for env, offset in zip(self.envs[1:], self.offsets[1:]):
            first = self.scene.ngeom
            mujoco.mjv_addGeoms(env.model, env._data, self.options, self.perturb,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
            for index in range(first, self.scene.ngeom):
                self.scene.geoms[index].pos[:] += offset
                if self.scene.geoms[index].type == mujoco.mjtGeom.mjGEOM_PLANE:
                    self.scene.geoms[index].rgba[3] = 0.0
        width, height = glfw.get_framebuffer_size(self.window)
        if width > 0 and height > 0:
            viewport = mujoco.MjrRect(0, 0, width, height)
            mujoco.mjr_render(viewport, self.scene, self.context)
            actual = float(np.linalg.norm(self.env._data.qvel[:2]))
            heading = float(np.rad2deg(self.env._additional_carry.observation_states.sensors.heading))
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                viewport, "Target speed\nActual speed\nHeading\nYaw rate\nUp / Down\nLeft / Right\nEsc",
                f"{self.speed:.2f} m/s [0.60, 1.28]\n{actual:.2f} m/s\n{heading:.1f} deg\n"
                f"{self.yaw_rate:.2f} rad/s\nSpeed (hold to accelerate/decelerate)\nTurn (hold for continuous turn)\nClose",
                self.context)
            glfw.swap_buffers(self.window)
        return self.is_running()

    def close(self):
        if self.window is not None:
            glfw.make_context_current(self.window)
            self.context.free()
            glfw.destroy_window(self.window)
            self.window = None
