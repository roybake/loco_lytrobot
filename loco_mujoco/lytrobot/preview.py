"""A live MuJoCo window whose close event can be handled by evaluation."""
from contextlib import nullcontext
from runpy import run_path

import glfw
import mujoco
import mujoco.viewer
import numpy as np

from .model import PROJECT_ROOT

VelocityPanel = run_path(str(PROJECT_ROOT / "robot/walking_controls.py"))["VelocityPanel"]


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
        self.speed = self.env.walking_commands["walking_speed_range"][0]
        self.yaw_rate = 0.0
        self.heading_controls = "turn_angle_range" in self.env.walking_commands
        self.panel = VelocityPanel(self, self.env.walking_commands["walking_speed_range"],
                                   self.env.walking_commands.get("turn_angle_range", (-90.0, 90.0)))
        self.pressed = set()
        columns = int(np.ceil(np.sqrt(len(envs))))
        self.offsets = np.array([[i//columns*2.0, i % columns*2.0, 0.0]
                                for i in range(len(envs))])
        if not glfw.init():
            raise RuntimeError("Could not initialize GLFW for MuJoCo keyboard control")
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
        self.window = glfw.create_window(1280, 720, "MuJoCo - Walking commands", None, None)
        if not self.window:
            raise RuntimeError("Could not open the MuJoCo keyboard window")
        if self.heading_controls:
            glfw.set_window_size_limits(self.window, 960, 540, glfw.DONT_CARE, glfw.DONT_CARE)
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
        self.cursor = glfw.get_cursor_pos(self.window)
        glfw.set_key_callback(self.window, self.key_event)
        glfw.set_window_focus_callback(self.window, self.focus_event)
        glfw.set_cursor_pos_callback(self.window, self.mouse_move)
        glfw.set_scroll_callback(self.window, self.scroll)
        if self.heading_controls:
            self.panel.resize(*glfw.get_window_size(self.window))
            glfw.set_window_size_callback(self.window, lambda _, w, h: self.panel.resize(w, h))
            glfw.set_mouse_button_callback(self.window, self.mouse_button)

    @property
    def walk_speed(self):
        return self.speed

    @walk_speed.setter
    def walk_speed(self, value):
        self.speed = float(value)

    def mouse_button(self, window, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT:
            self.cursor = glfw.get_cursor_pos(window)
            self.panel.mouse_button(*self.cursor, action == glfw.PRESS)

    def key_event(self, window, key, scancode, action, mods):
        arrows = (glfw.KEY_UP, glfw.KEY_DOWN, glfw.KEY_LEFT, glfw.KEY_RIGHT)
        if key == glfw.KEY_ESCAPE and action == glfw.PRESS:
            glfw.set_window_should_close(window, True)
        if self.heading_controls and action == glfw.PRESS:
            if key == glfw.KEY_SPACE:
                self.pressed.clear()
                self.panel.running = False
                self.panel.cancel()
                return
            if key in arrows:
                self.panel.running = False
        if key not in arrows:
            return
        if action == glfw.PRESS:
            self.pressed.add(key)
        elif action == glfw.RELEASE:
            self.pressed.discard(key)

    def focus_event(self, window, focused):
        if not focused:
            self.pressed.clear()
            self.panel.cancel()

    def update_commands(self):
        glfw.poll_events()
        settings = self.env.walking_commands
        minimum, maximum = settings["walking_speed_range"]
        if self.heading_controls:
            change = ((glfw.get_key(self.window, glfw.KEY_EQUAL) == glfw.PRESS)
                      -(glfw.get_key(self.window, glfw.KEY_MINUS) == glfw.PRESS))
            self.speed = float(np.clip(self.speed+change*settings["acceleration"]*self.env.dt,
                                       minimum, maximum))
            if self.panel.running:
                return self.speed, self.panel.angle
            if not self.pressed or glfw.KEY_DOWN in self.pressed:
                return 0.0, 0.0
            turn = (glfw.KEY_LEFT in self.pressed)-(glfw.KEY_RIGHT in self.pressed)
            large = glfw.get_key(self.window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
            angle = np.clip(turn*(90.0 if large else 45.0), *settings["turn_angle_range"])
            return self.speed, float(angle)
        if not self.pressed:
            # Restart every walk from the lower bound. The environment jumps
            # directly to it instead of ramping through 0..0.6.
            self.speed = float(minimum)
            self.yaw_rate = 0.0
            return 0.0, 0.0
        speed_direction = int(glfw.KEY_UP in self.pressed)-int(glfw.KEY_DOWN in self.pressed)
        self.speed = float(np.clip(self.speed+speed_direction*settings["acceleration"]*self.env.dt,
                                   minimum, maximum))
        # Holding Down after reaching the minimum is a stop request. The next
        # Up press restarts immediately at the minimum walking speed.
        if speed_direction < 0 and self.speed <= minimum + 1e-9:
            self.yaw_rate = 0.0
            return 0.0, 0.0
        turn_direction = int(glfw.KEY_LEFT in self.pressed)-int(glfw.KEY_RIGHT in self.pressed)
        self.yaw_rate = turn_direction*settings["max_yaw_rate"]
        return self.speed, self.yaw_rate

    def mouse_move(self, window, x, y):
        dx, dy = x-self.cursor[0], y-self.cursor[1]
        self.cursor = (x, y)
        if self.heading_controls and self.panel.move(x, y):
            return
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) != glfw.PRESS:
            return
        height = max(glfw.get_window_size(window)[1], 1)
        mujoco.mjv_moveCamera(self.env.model, mujoco.mjtMouse.mjMOUSE_ROTATE_V,
                             dx/height, dy/height, self.camera)

    def scroll(self, window, x, y):
        mujoco.mjv_moveCamera(self.env.model, mujoco.mjtMouse.mjMOUSE_ZOOM,
                             0.0, -0.05*y, self.camera)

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
            actual = float(np.linalg.norm(self.env._data.qvel[:2]))
            command = self.env._additional_carry.observation_states.sensors
            if self.heading_controls:
                panel_height = round(244*height/max(1, glfw.get_window_size(self.window)[1]))
                scene_view = mujoco.MjrRect(0, panel_height, width, max(1, height-panel_height))
                mujoco.mjr_rectangle(mujoco.MjrRect(0, 0, width, panel_height), 0.025, 0.035, 0.055, 1)
                self.panel.draw(viewport, self.context, float(command.target_speed), actual)
                mujoco.mjr_render(scene_view, self.scene, self.context)
                glfw.swap_buffers(self.window)
                return self.is_running()
            mujoco.mjr_render(viewport, self.scene, self.context)
            heading = float(np.rad2deg(command.heading))
            minimum_speed, maximum_speed = self.env.walking_commands["walking_speed_range"]
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                viewport, "Selected speed\nCommand speed\nActual speed\nHeading\nYaw rate\nUp / Down\nUp + Down\nLeft / Right\nRelease arrows\nEsc",
                f"{self.speed:.2f} m/s [{minimum_speed:.2f}, {maximum_speed:.2f}]\n"
                f"{float(command.target_speed):.2f} m/s\n{actual:.2f} m/s\n{heading:.1f} deg\n"
                f"{float(command.yaw_rate):.2f} rad/s\nAdjust speed; Down at min stops\nHold selected speed\nHold to walk and turn\nDecelerate to stand\nClose",
                self.context)
            glfw.swap_buffers(self.window)
        return self.is_running()

    def close(self):
        if self.window is not None:
            glfw.make_context_current(self.window)
            self.context.free()
            glfw.destroy_window(self.window)
            self.window = None
