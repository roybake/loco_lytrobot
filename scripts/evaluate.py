"""Evaluate a LYT checkpoint file or the latest checkpoint in a run folder."""
import os
from pathlib import Path
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loco_mujoco.lytrobot.evaluate import main

if __name__ == "__main__":
    main()
