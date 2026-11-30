import argparse
import math
import os
import shutil
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MJLAB_WARP_QUIET", "1")

import torch

from supermimic.scripts.train_utils import setup_device
from supermimic.tasks.lyt.config import ROOT, RobotConfig, TrainingConfig, load_config
from supermimic.tasks.lyt.runner import LytRunner, read_checkpoint, run_directory


def main():
  parser = argparse.ArgumentParser(
    description="Train official SuperMimic on the LYT tendon robot."
  )
  source = parser.add_mutually_exclusive_group()
  source.add_argument("--config", type=Path)
  source.add_argument("--resume", type=Path)
  parser.add_argument("--total-steps", type=int)
  parser.add_argument("--output", type=Path, default=ROOT / "runs")
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--wandb-project")
  args = parser.parse_args()
  if not torch.cuda.is_available() or torch.device(args.device).type != "cuda":
    parser.error("Training requires a CUDA GPU")
  device = setup_device(args.device)
  torch.cuda.set_device(device)
  checkpoint = read_checkpoint(args.resume) if args.resume else None
  robot, training = (
    (RobotConfig(**checkpoint["robot"]), TrainingConfig(**checkpoint["training"]))
    if checkpoint
    else load_config(args.config or ROOT / "config.toml")
  )
  if args.total_steps is not None:
    training = replace(training, total_steps=args.total_steps)
  if args.wandb_project:
    training = replace(training, wandb_project=args.wandb_project)
  if math.ceil(training.total_steps / training.num_envs) <= (
    checkpoint["iteration"] if checkpoint else 0
  ):
    parser.error("Total steps must allow at least one further collection iteration")
  torch.manual_seed(training.seed)
  output = run_directory(args.output)
  print(f"[训练目录] {output}", flush=True)
  runner = LytRunner(robot, training, output, device)
  if checkpoint:
    runner.restore(checkpoint)
    previous_output = args.resume if args.resume.is_dir() else args.resume.parent
    previous_best = previous_output / "best.pt"
    if previous_best.is_file():
      best = read_checkpoint(previous_best)
      score = best.get("best_walk_speed_score")
      runner.best_policy_score = tuple(score) if score is not None else None
      del best
      if score is not None:
        for name in ("best.pt", "best.onnx"):
          source = previous_output / name
          if source.is_file():
            shutil.copy2(source, output / name)
  runner.run()


if __name__ == "__main__":
  main()
