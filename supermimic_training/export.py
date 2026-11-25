import argparse
import shutil
from pathlib import Path

from supermimic.tasks.lyt.deployment import export_controller
from supermimic.tasks.lyt.runner import build_evaluation_policy, read_checkpoint


def main():
  parser = argparse.ArgumentParser(
    description="Export the trained tendon controller for Orin."
  )
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  checkpoint = args.checkpoint.expanduser().resolve()
  source = checkpoint if checkpoint.is_dir() else checkpoint.parent
  robot, actor = build_evaluation_policy(read_checkpoint(checkpoint), "cpu")
  output = args.output.expanduser().resolve()
  output.mkdir(parents=True, exist_ok=True)
  reference = source / "control_reference.npz"
  if source != output:
    shutil.copy2(reference, output / reference.name)
  export_controller(output, actor, robot)
  print(f"Exported controller.onnx, controller.json and deploy.py to {output}")


if __name__ == "__main__":
  main()
