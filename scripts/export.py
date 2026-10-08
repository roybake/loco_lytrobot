"""Export PT training state, an ONNX sensor actor and configuration."""
import os
from pathlib import Path
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loco_mujoco.lytrobot.deploy import main

if __name__ == "__main__":
    main()
