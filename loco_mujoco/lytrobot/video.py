"""Render MuJoCo frames and stream them to an MP4 on an encoding worker."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from loco_mujoco.core.visuals.mp4 import MP4Writer


class EvaluationVideo:
    def __init__(self, envs, path, fps=60, width=1920, height=1080):
        if fps <= 0 or width < 2 or height < 2:
            raise ValueError("Video FPS and dimensions must be positive")
        self.path, self.fps = Path(path), fps
        self.width, self.height = width, height
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.renderer = None
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.azimuth = 90
        self.camera.elevation = -15
        self.options = mujoco.MjvOption()
        self.perturb = mujoco.MjvPerturb()
        self.set_environments(envs)
        try:
            self.writer = MP4Writer(self.path, fps, width, height, compress=False)
        except Exception:
            self._close_renderer()
            raise
        self.frames = 0
        self.elapsed = 0.0
        self._encoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="evaluation-video")
        self._pending = None
        self._closed = False

    def set_environments(self, envs):
        """Switch terrain renderers while keeping the same encoder and timeline."""
        envs = list(envs)
        env = envs[0]
        if self.renderer is not None and self.envs[0].model is not env.model:
            self._close_renderer()
        if self.renderer is None:
            env.model.vis.global_.offwidth = max(self.width, env.model.vis.global_.offwidth)
            env.model.vis.global_.offheight = max(self.height, env.model.vis.global_.offheight)
            self.renderer = mujoco.Renderer(env.model, height=self.height, width=self.width)
        self.envs = envs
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
        columns = int(np.ceil(np.sqrt(len(envs))))
        self.offsets = np.array([[i//columns*spacing[0], i % columns*spacing[1], 0.0]
                                for i in range(len(envs))])
        self.camera.distance = 3.2+float(np.linalg.norm(np.ptp(self.offsets, axis=0)))

    def _write(self, previous, frame, count):
        if previous is not None:
            previous.result()
        for _ in range(count):
            self.writer.write(frame)

    def capture(self, dt=0.0):
        self.elapsed += dt
        if self._pending is not None and self._pending.done():
            self._pending.result()
        if self.elapsed+1e-9 < self.frames/self.fps:
            return
        env = self.envs[0]
        self.camera.lookat[:] = (np.array([env._data.qpos[:3] for env in self.envs])
                                  +self.offsets).mean(axis=0)+np.array([0.0, 0.0, 0.1])
        self.renderer.update_scene(env._data, camera=self.camera, scene_option=self.options)
        scene = self.renderer.scene
        for other, offset in zip(self.envs[1:], self.offsets[1:]):
            first = scene.ngeom
            mujoco.mjv_addGeoms(other.model, other._data, self.options, self.perturb,
                                mujoco.mjtCatBit.mjCAT_ALL, scene)
            for index in range(first, scene.ngeom):
                scene.geoms[index].pos[:] += offset
                if scene.geoms[index].type == mujoco.mjtGeom.mjGEOM_PLANE:
                    scene.geoms[index].rgba[3] = 0.0
        frame = self.renderer.render()
        first_frame = self.frames
        while self.frames/self.fps <= self.elapsed+1e-9:
            self.frames += 1
        # Keep OpenGL on the calling thread. Pipe writes and video encoding
        # run in order on one worker, outside the simulation's control step.
        self._pending = self._encoder.submit(self._write, self._pending, frame,
                                             self.frames-first_frame)

    def _close_renderer(self):
        if self.renderer is not None:
            context = getattr(self.renderer, "_gl_context", None)
            if context is not None:
                context.make_current()
            self.renderer.close()
            self.renderer = None

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._encoder.shutdown(wait=True)
            if self._pending is not None:
                self._pending.result()
        finally:
            try:
                self.writer.release()
            finally:
                self._close_renderer()
