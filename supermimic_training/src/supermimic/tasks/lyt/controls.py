from runpy import run_path

from .config import ROOT

VelocityPanel = run_path(str(ROOT.parent / "robot/walking_controls.py"))[
  "VelocityPanel"
]
