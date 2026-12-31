"""Evaluate a LYT checkpoint file or the latest checkpoint in a run folder."""
import os
from pathlib import Path
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
if sys.platform == "linux":
    # Native GUI and video must use the same OpenGL backend in this process.
    # Select it before importing MuJoCo through the package.
    if "--headless" in sys.argv:
        os.environ.setdefault("MUJOCO_GL", "egl")
    else:
        os.environ["MUJOCO_GL"] = "glfw"
        os.environ["LIBGL_ALWAYS_SOFTWARE"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loco_mujoco.lytrobot.evaluate import main

if __name__ == "__main__":
    main()
