"""Train the local LYT tendon robot with the selected algorithm."""
import os
from pathlib import Path
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loco_mujoco.lytrobot.train import main

if __name__ == "__main__":
    main()
