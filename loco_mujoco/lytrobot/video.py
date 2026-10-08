"""Stream offscreen MuJoCo frames to an MP4 without retaining them in RAM."""
from pathlib import Path

import mujoco
import numpy as np

from loco_mujoco.core.visuals.mp4 import MP4Writer


class EpisodeVideo:
    def __init__(self, env, path, fps=30, width=960, height=540):
        if fps <= 0 or width < 2 or height < 2:
            raise ValueError("Video FPS and dimensions must be positive")
        self.env, self.path, self.fps = env, Path(path), fps
        self.path.parent.mkdir(parents=True, exist_ok=True)
        env.model.vis.global_.offwidth = max(width, env.model.vis.global_.offwidth)
        env.model.vis.global_.offheight = max(height, env.model.vis.global_.offheight)
        self.renderer = mujoco.Renderer(env.model, height=height, width=width)
        try:
            self.writer = MP4Writer(self.path, fps, width, height)
        except Exception:
            self.renderer.close()
            raise
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance = 3.2
        self.camera.azimuth = 90
        self.camera.elevation = -15
        self.frames = 0

    def capture(self, elapsed):
        if elapsed+1e-9 < self.frames/self.fps:
            return
        self.camera.lookat[:] = self.env._data.qpos[:3]+np.array([0, 0, 0.1])
        self.renderer.update_scene(self.env._data, camera=self.camera)
        frame = self.renderer.render()
        while self.frames/self.fps <= elapsed+1e-9:
            self.writer.write(frame)
            self.frames += 1

    def close(self):
        try:
            self.writer.release()
        finally:
            context = getattr(self.renderer, "_gl_context", None)
            if context is not None:
                context.make_current()
            self.renderer.close()
