import argparse
import json
import os
import sys
from pathlib import Path

if "--keyboard" in sys.argv:
  os.environ["MUJOCO_GL"] = "glfw"
  os.environ["LIBGL_ALWAYS_SOFTWARE"] = "0"

import torch

from supermimic.scripts.train_utils import setup_device
from supermimic.tasks.lyt.config import RobotConfig
from supermimic.tasks.lyt.evaluation import (
  Evaluation,
  OnnxPolicy,
  SinglePolicy,
  keyboard,
)
from supermimic.tasks.lyt.runner import load_actor
from supermimic.tasks.lyt.video import render_video


def main():
  parser = argparse.ArgumentParser(
    description="Evaluate the LYT SuperMimic sensor policy."
  )
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--episodes", type=int, default=5)
  parser.add_argument("--clip", type=int)
  display = parser.add_mutually_exclusive_group()
  display.add_argument("--keyboard", action="store_true")
  display.add_argument("--video", type=Path)
  parser.add_argument("--speed", type=float, default=0.0)
  parser.add_argument("--turn", type=float, default=0.0)
  args = parser.parse_args()
  onnx = args.checkpoint.suffix == ".onnx"
  if onnx and not args.keyboard:
    parser.error("ONNX preview requires --keyboard")
  if args.keyboard and args.speed == 0 and args.turn != 0:
    parser.error("Turning requires a positive walking speed")
  if not torch.cuda.is_available() or torch.device(args.device).type != "cuda":
    parser.error("Evaluation requires a CUDA GPU")
  device = setup_device(args.device)
  torch.cuda.set_device(device)
  if args.keyboard:
    torch.compiler.set_stance("force_eager")
  if onnx:
    root = args.checkpoint.expanduser().resolve().parent
    robot = RobotConfig(**json.loads((root / "config.json").read_text())["robot"])
    motions = sorted(str(path) for path in (root / "motions").glob("*.npz"))
    policy = OnnxPolicy(args.checkpoint.expanduser())
  else:
    robot, actor, motions = load_actor(args.checkpoint, device)
    if args.keyboard:
      policy = SinglePolicy(actor)
  if not (
    0 <= args.speed <= robot.walking_speed[1]
    and -robot.yaw_rate <= args.turn <= robot.yaw_rate
  ):
    parser.error("Speed or turn exceeds the robot command limits")
  if args.episodes < 1 or (
    args.clip is not None and not 0 <= args.clip < len(motions)
  ):
    parser.error("Invalid episode count or motion clip index")
  if args.keyboard:
    import warp as wp

    wp.init()
    stream = torch.cuda.Stream(device=device, priority=-1)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
      keyboard(robot, policy, motions, device, args.speed, args.turn)
  else:
    evaluator = Evaluation(robot, actor, motions, device, args.episodes, args.clip)
    try:
      result, frames = evaluator.run(record_video=args.video is not None)
      if frames is not None:
        render_video(args.video, **frames)
      print(json.dumps(result, indent=2))
    finally:
      evaluator.close()


if __name__ == "__main__":
  main()
