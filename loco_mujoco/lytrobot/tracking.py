"""WandB tracking for every native LYT training task."""
import json
from collections import deque
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf


def terrain_summary(metrics):
    def display(name, spec):
        value = metrics.get(name)
        return format(value, spec) if value is not None else "无样本"

    failures = (f"跌倒率 {display('fall_rate', '.1%')} | 停滞率 {display('stall_rate', '.1%')} | "
                if "stall_rate" in metrics else "")
    return (f"{failures}首步成功率 {display('first_step_rate', '.1%')} | "
            f"步长误差(m) {display('mean_step_length_error', '.3f')} | "
            f"左右步长差(m) {display('mean_step_symmetry_error', '.3f')} | "
            f"平均到达目标数 {display('mean_goals_reached', '.2f')} | "
            f"行进距离(m) {display('mean_route_distance_m', '.3f')} | "
            f"净推进(m) {display('mean_route_progress_m', '.3f')}")


def reward_breakdown(metrics, experiment, index=None):
    """Read the weighted rewards used by GAE, including rollout normalization."""
    def value(name):
        values = np.atleast_1d(np.asarray(getattr(metrics, name)))
        return float(np.mean(values) if index is None else values[index])

    task = value("mean_task_reward_weighted")
    task_abs = value("mean_abs_task_reward_weighted")
    amp = value("mean_amp_reward_weighted")
    task_std = value("std_task_reward_weighted")
    amp_std = value("std_amp_reward_weighted")
    result = {"amp_reward": value("mean_amp_reward"), "task_reward_weighted": task,
              "amp_reward_weighted": amp, "training_step_reward": task+amp,
              "task_reward_weighted_std": task_std, "amp_reward_weighted_std": amp_std}
    # Negative task return makes a positive-contribution percentage misleading.
    if task >= 0 and amp >= 0 and task+amp > 0:
        result["amp_reward_fraction"] = amp/(task+amp)
    if experiment.get("reward_normalization") == "mean_abs" and task_abs + amp > 0:
        result["amp_abs_reward_fraction"] = amp/(task_abs+amp)
    return result


def ppo_breakdown(metrics, index=None):
    result = {}
    for name in ("policy_kl", "approx_kl", "actor_update_fraction", "actor_lr",
                 "clip_fraction", "value_loss", "action_std_mean", "action_std_max"):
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
            self.run.define_metric("gait/iteration")
            self.run.define_metric("gait/*", step_metric="gait/iteration")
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
        for name in ("mean_speed_error", "survival_rate", "route_completion_rate", "mean_route_fraction",
                     "mean_route_distance_m", "mean_route_progress_m", "first_step_rate", "start_attempts",
                     "mean_step_length_error",
                     "mean_step_symmetry_error", "mean_heading_error", "fall_rate", "stall_rate"):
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

    def __exit__(self, exc_type, exc, traceback):
        if self.run is not None:
            self.run.finish(exit_code=0 if exc_type is None else 1)
        return False
