import json
import os
import subprocess
import sys

import numpy as np
from omegaconf import OmegaConf

from .checkpoints import read_pt, save_command_best
from .model import PROJECT_ROOT


class CommandCheckpoints:
    def __init__(self, env, tracker, pool):
        self.tracker, self.pool = tracker, pool
        self.output = tracker.output
        self.terrain = env.course is not None
        self.randomizer = env._domain_randomizer
        self.ranks = {}
        self.global_best = None
        self.pending = None
        self.best_return = None

    def stage(self, steps):
        intensity = self.randomizer.intensity(steps, np)
        return "off" if intensity == 0 else "full" if intensity == 1 else "ramp"

    def next_save(self, completed, batch, remaining):
        interval = self.tracker.config.checkpoint_interval * self.tracker.config.experiment.num_envs
        target = (completed // interval + 1) * interval
        stage = self.stage(completed)
        if self.randomizer.enabled:
            if stage == "off":
                target = min(target, self.randomizer.start_steps + 1)
            elif stage == "ramp":
                target = min(target, self.randomizer.full_steps)
        chunk = min(remaining, (target - completed + batch - 1) // batch)
        return chunk, stage, chunk == remaining or stage != self.stage(completed + chunk * batch)

    def evaluate(self, path, final=False):
        environment = os.environ.copy()
        environment["JAX_PLATFORMS"] = "cpu"
        environment.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        result = subprocess.run(
            [sys.executable, "-m", "loco_mujoco.lytrobot.gait_worker",
             str(path), "final" if final else "gait"],
            cwd=PROJECT_ROOT, env=environment, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(f"gait worker exited with {result.returncode}\n{result.stderr.strip()}")
        if not result.stdout.strip():
            raise RuntimeError(f"gait worker produced no output: {result.stderr[-2000:]}")
        return json.loads(result.stdout.splitlines()[-1])

    def promote(self, data, stage, rank):
        rank = tuple(rank)
        if stage in self.ranks and rank <= self.ranks[stage]:
            return False
        promote = not self.terrain or self.global_best is None or rank >= self.global_best
        return_score = data["metadata"].get("episode_return")
        save_command_best(self.output, data, stage, rank, promote)
        self.ranks[stage] = rank
        if promote:
            self.global_best = rank
            self.best_return = return_score
        iteration = data["metadata"]["completed_timesteps"] // self.tracker.config.experiment.num_envs
        print(f"[最佳模型] 第 {iteration:,} 轮 | 阶段 {stage} | 合格 {int(rank[0])} | "
              f"同档评分 {rank[-1]:.3f} | 已保存 best_{stage}"
              + (" 并更新 best.pt 和 best.onnx" if promote else ""), flush=True)
        return promote

    def restore(self, source, completed):
        candidates = [source.parent / "best.pt"]
        stage = self.stage(completed)
        if self.terrain:
            candidates.extend(source.parent / f"best_{other}.pt" for other in ("off", "ramp", "full"))
        candidates.append(source)
        ranked = set()
        environment = OmegaConf.to_container(self.tracker.config.environment, resolve=True)
        for path in candidates:
            if not path.is_file():
                continue
            data = read_pt(path, mmap=True)
            meta = data["metadata"]
            step = meta["completed_timesteps"]
            if step > completed or step in ranked or data["config"]["environment"] != environment:
                continue
            stage_name = meta.get("randomization_stage", stage)
            if not self.terrain and stage_name != stage:
                continue
            rank = None if self.terrain else meta.get("gait_rank")
            if rank is None:
                try:
                    rank, _ = self.evaluate(path)
                except Exception as error:
                    print(f"[步态恢复失败] {path} | {error}", flush=True)
                    continue
            ranked.add(step)
            self.promote(data, stage_name, rank)

    def submit(self, steps, stage):
        self.pending = (steps, self.pool.submit(self.score_candidate, stage))

    def score_candidate(self, stage):
        path = self.output / "latest.pt"
        rank, metrics = self.evaluate(path)
        data = read_pt(path, mmap=True)
        self.promote(data, stage, rank)
        return {**metrics, "gait/qualified": int(rank[0]),
                "gait/score": float(rank[-1])}

    def finish(self):
        if self.pending is None:
            return
        steps, future = self.pending
        self.pending = None
        try:
            metrics = future.result()
        except Exception as error:
            print(f"[步态检查失败] 第 {steps:,} 步 | {error}", flush=True)
            metrics = {"gait/check_failed": 1}
        self.log(steps, {"gait/iteration": steps // self.tracker.config.experiment.num_envs, **metrics})

    def evaluate_best(self, steps):
        if self.ranks:
            try:
                metrics = self.evaluate(self.output / "best.pt", final=True)
            except Exception as error:
                print(f"[最终评估失败] {error}", flush=True)
                metrics = {"check_failed": 1}
            self.log(steps, {f"eval/{key}": value for key, value in metrics.items()})

    def log(self, steps, metrics):
        with (self.output / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps({"steps": steps, **metrics}) + "\n")
        if self.tracker.run is not None:
            if "gait/iteration" not in metrics:
                metrics["train/timesteps"] = steps
            self.tracker.run.log(metrics)
