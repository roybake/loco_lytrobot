import argparse
import math
import os
import tomllib
from dataclasses import asdict, replace
from pathlib import Path

os.environ.setdefault("MJLAB_WARP_QUIET", "1")

import torch

from supermimic.scripts.train_utils import setup_device
from supermimic.tasks.lyt.config import (
  ROOT,
  RobotConfig,
  TrainingConfig,
  load_config,
)
from supermimic.tasks.lyt.runner import LytRunner, read_checkpoint, run_directory


def main(*, terrain=False):
  parser = argparse.ArgumentParser(
    description="Train official SuperMimic on the LYT tendon robot."
  )
  parser.add_argument(
    "--config",
    type=Path,
    help="With --resume, override only randomization.start_steps and ramp_steps.",
  )
  parser.add_argument("--resume", type=Path)
  parser.add_argument("--total-steps", type=int)
  if terrain:
    parser.add_argument(
      "--route-seconds", type=float, help="Maximum terrain episode duration in seconds"
    )
  parser.add_argument(
    "--output", type=Path, default=ROOT / ("terrain_runs" if terrain else "runs")
  )
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--wandb-project")
  args = parser.parse_args()
  if not torch.cuda.is_available() or torch.device(args.device).type != "cuda":
    parser.error("Training requires a CUDA GPU")
  device = setup_device(args.device)
  torch.cuda.set_device(device)
  checkpoint = read_checkpoint(args.resume, for_resume=True) if args.resume else None
  if checkpoint and "episode_return_smoothed" not in checkpoint:
    parser.error(
      "This checkpoint predates the aligned training recipe; start a new run."
    )
  if checkpoint:
    robot = RobotConfig.from_saved(checkpoint["robot"])
    training = TrainingConfig(**checkpoint["training"])
    if args.config:
      with args.config.open("rb") as stream:
        schedule = tomllib.load(stream)["randomization"]
      randomization = replace(
        robot.randomization,
        start_steps=schedule["start_steps"],
        ramp_steps=schedule["ramp_steps"],
      )
      robot = replace(robot, randomization=randomization)
  else:
    robot, training = load_config(args.config or ROOT / "config.toml", terrain=terrain)
  if checkpoint and (robot.terrain is not None) != terrain:
    parser.error(
      "Resume terrain runs with train_terrain.py and flat runs with train.py"
    )
  if not terrain and robot.terrain is not None:
    parser.error("Terrain configuration requires train_terrain.py")
  if terrain and args.route_seconds is not None:
    robot = replace(
      robot, terrain=replace(robot.terrain, route_seconds=args.route_seconds)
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
    source = args.resume / "latest.pt" if args.resume.is_dir() else args.resume
    previous_best = source.parent / "best.pt"
    settings = asdict(robot)
    best = checkpoint if checkpoint["robot"] == settings else {}
    if previous_best.is_file() and previous_best != source:
      previous = read_checkpoint(previous_best, for_resume=True)
      score = previous.get("full_domain_score", -math.inf)
      if (
        previous["iteration"] <= runner.iteration
        and previous["robot"] == settings
        and score > best.get("full_domain_score", -math.inf)
      ):
        best = previous
      del previous
    if "full_domain_score" in best:
      runner.save_best(best)
    del best, checkpoint
  runner.run()


if __name__ == "__main__":
  main()
