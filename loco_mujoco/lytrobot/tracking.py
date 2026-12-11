"""WandB tracking for every native LYT training task."""
import json
from collections import deque
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from omegaconf import OmegaConf


def reward_breakdown(metrics, experiment, index=None):
    """Read the weighted rewards used by GAE, including rollout normalization."""
    def value(name):
        values = np.atleast_1d(np.asarray(getattr(metrics, name)))
        return float(np.mean(values) if index is None else values[index])

    task = value("mean_task_reward_weighted")
    amp = value("mean_amp_reward_weighted")
    task_std = value("std_task_reward_weighted")
    amp_std = value("std_amp_reward_weighted")
    result = {"amp_reward": value("mean_amp_reward"), "task_reward_weighted": task,
              "amp_reward_weighted": amp, "training_step_reward": task+amp,
              "task_reward_weighted_std": task_std, "amp_reward_weighted_std": amp_std}
    # Negative task return makes a positive-contribution percentage misleading.
    if task >= 0 and amp >= 0 and task+amp > 0:
        result["amp_reward_fraction"] = amp/(task+amp)
    return result


def ppo_breakdown(metrics, index=None):
    result = {}
    for name in ("policy_kl", "approx_kl", "clip_fraction", "value_loss", "action_std_mean", "action_std_max"):
        if not hasattr(metrics, name):
            continue
        values = np.atleast_1d(np.asarray(getattr(metrics, name)))
        if index is not None and index >= values.size:
            continue
        value = float(np.mean(values) if index is None else values[index])
        if np.isfinite(value):
            result[name] = value
    return result


class TrainingTracker:
    def __init__(self, config, output, contract, resume=False, timestep_offset=0):
        self.config = config
        self.output = Path(output)
        self.contract = contract
        self.resume = resume
        self.timestep_offset = int(timestep_offset)
        self.run = None
        self.window_updates = int(config.get("wandb", {}).get("smoothing_window_updates", 20))
        if self.window_updates < 1:
            raise ValueError("wandb.smoothing_window_updates must be positive")
        self.best_video_episodes = int(config.get("wandb", {}).get("best_video_episodes", 5))
        if self.best_video_episodes < 2:
            raise ValueError("wandb.best_video_episodes must be at least 2")
        self.episode_window = deque(maxlen=self.window_updates)

    def __enter__(self):
        settings = self.config.get("wandb", {})
        if not settings.get("enabled", True):
            return self
        import wandb

        mode = settings.get("mode", "online")
        if mode not in ("online", "offline", "disabled"):
            raise ValueError("wandb.mode must be online, offline or disabled")
        terrain = (list(self.config.environment.get("terrain", {}).get("types", ["flat"]))
                   if self.config.environment.task == "amp" else ["stairs"])
        group = settings.get("group") or f"{self.config.algorithm}/{'-'.join(terrain)}"
        state_path = self.output / "wandb_run.json"
        previous = json.loads(state_path.read_text()) if self.resume and state_path.is_file() else {}
        project = settings.get("project", "lytrobot")
        entity = settings.get("entity")
        restore = (mode == "online" and previous.get("project") == project
                   and previous.get("requested_entity") == entity and previous.get("mode") == mode)
        self.run = wandb.init(
            project=project, entity=entity, mode=mode, dir=str(self.output),
            name=settings.get("name") or f"{self.output.parent.name}/{self.output.name}",
            group=group, tags=list(settings.get("tags", ["lytrobot"])),
            job_type=self.config.algorithm,
            id=previous.get("id") if restore else None,
            resume="allow" if restore else None,
            config=OmegaConf.to_container(self.config, resolve=True),
            reinit="create_new",
        )
        try:
            self.run.config.update({**OmegaConf.to_container(self.config, resolve=True),
                                    "observation_contract": self.contract}, allow_val_change=True)
            self.run.define_metric("train/timesteps")
            for pattern in ("train/*", "amp/*", "eval/*"):
                self.run.define_metric(pattern, step_metric="train/timesteps")
            state_path.write_text(json.dumps({
                "id": self.run.id, "project": project, "requested_entity": entity,
                "mode": mode, "group": group,
            }, indent=2) + "\n")
        except BaseException:
            self.run.finish(exit_code=1)
            raise
        return self

    def log_updates(self, metrics, first_update, batch, elapsed_seconds):
        if self.run is None:
            return
        values = {
            "train/episode_return": np.atleast_1d(np.asarray(metrics.mean_episode_return)),
            "train/episode_length": np.atleast_1d(np.asarray(metrics.mean_episode_length)),
        }
        if hasattr(metrics, "mean_step_reward"):
            values["train/task_step_reward"] = np.atleast_1d(np.asarray(metrics.mean_step_reward))
        for name in ("mean_speed_error", "survival_rate", "route_completion_rate"):
            if hasattr(metrics, name):
                values[f"train/{name}"] = np.atleast_1d(np.asarray(getattr(metrics, name)))
        counts = (np.atleast_1d(np.asarray(metrics.completed_episodes))
                  if hasattr(metrics, "completed_episodes") else None)
        if self.config.algorithm == "amp":
            values["amp/discriminator_policy"] = np.atleast_1d(np.asarray(metrics.discriminator_output_policy))
            values["amp/discriminator_expert"] = np.atleast_1d(np.asarray(metrics.discriminator_output_expert))
        for index in range(len(values["train/episode_return"])):
            update = first_update + index + 1
            record = {"train/timesteps": self.timestep_offset + update * batch, "train/update": update}
            for name, array in values.items():
                value = float(array[index])
                if np.isfinite(value):
                    record[name] = value
            if self.config.algorithm == "amp":
                breakdown = reward_breakdown(metrics, self.config.experiment, index)
                breakdown.update(ppo_breakdown(metrics, index))
                record.update({f"train/{name}": value for name, value in breakdown.items() if np.isfinite(value)})
            if counts is not None:
                count = int(counts[index])
                ret = float(values["train/episode_return"][index])
                length = float(values["train/episode_length"][index])
                valid = count > 0 and np.isfinite(ret) and np.isfinite(length)
                self.episode_window.append((ret*count, length*count, count) if valid else (0.0, 0.0, 0))
                total_count = sum(row[2] for row in self.episode_window)
                record["train/completed_episodes"] = count
                if total_count:
                    record["train/episode_return_smoothed"] = sum(row[0] for row in self.episode_window)/total_count
                    record["train/episode_length_smoothed"] = sum(row[1] for row in self.episode_window)/total_count
            # WandB's own row counter advances consecutively, including runs
            # resumed from the old sparse-step logging format. Charts use the
            # explicit train/timesteps axis declared above.
            self.run.log(record)
        self.run.summary["elapsed_seconds"] = float(elapsed_seconds)

    def log_checkpoint(self, path, completed_timesteps):
        if self.run is None:
            return
        self.run.summary.update({"checkpoint": str(path), "completed_timesteps": int(completed_timesteps)})

    def evaluate_best_video(self, arrays, actor_indices, completed_timesteps):
        from .checkpoints import write_onnx

        video_path = self.output / "evaluation" / f"best_{completed_timesteps}.mp4"
        video_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[最佳模型评估] {self.best_video_episodes} 个完整回合；1920×1080，60 FPS", flush=True)
        with tempfile.TemporaryDirectory(prefix=".best-policy-", dir=self.output) as staging:
            checkpoint = Path(staging) / "candidate.onnx"
            write_onnx(checkpoint, arrays, str(self.config.experiment.activation),
                       OmegaConf.to_container(self.config, resolve=True), self.contract,
                       np.asarray(actor_indices).tolist())
            subprocess.run(
                [sys.executable, "-m", "loco_mujoco.lytrobot.evaluate", str(checkpoint),
                 "--headless", "--episodes", str(self.best_video_episodes),
                 "--best-video-output", str(video_path), "--training-step", str(completed_timesteps)],
                cwd=Path(__file__).resolve().parents[2],
                env={**os.environ, "JAX_PLATFORMS": "cpu", "MUJOCO_GL": "egl"}, check=True,
            )
        report = json.loads(video_path.with_suffix(".json").read_text())
        if report["best_episode"] is None:
            print("[最佳模型保留] 本次评估没有完整结束且未摔倒的回合", flush=True)
        return report["best_episode"]

    def log_best_video(self, episode, completed_timesteps):
        if self.run is None:
            return
        import wandb

        self.run.log({
            "train/timesteps": int(completed_timesteps),
            "eval/best_video": wandb.Video(episode["video"], format="mp4",
                caption=f"step={completed_timesteps}, return={episode['return']:.3f}, no falls"),
            "eval/best_video_return": episode["return"],
        })

    def __exit__(self, exc_type, exc, traceback):
        if self.run is not None:
            self.run.finish(exit_code=0 if exc_type is None else 1)
        return False
