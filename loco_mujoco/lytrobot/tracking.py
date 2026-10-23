"""WandB tracking for every native LYT training task."""
import json
from collections import deque
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf


def reward_breakdown(task_reward, amp_reward, experiment):
    """Contributions actually used in GAE; no inference from mean D output."""
    proportion = float(experiment.proportion_env_reward)
    scale = float(experiment.get("reward_scale", 1.0))
    task = scale*proportion*float(task_reward)
    amp = scale*(1-proportion)*float(experiment.get("amp_reward_coef", 1.0))*float(amp_reward)
    result = {"amp_reward": float(amp_reward), "task_reward_weighted": task,
              "amp_reward_weighted": amp, "training_step_reward": task+amp}
    # Negative task return makes a positive-contribution percentage misleading.
    if task >= 0 and amp >= 0 and task+amp > 0:
        result["amp_reward_fraction"] = amp/(task+amp)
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
                   if self.config.algorithm == "amp" else ["stairs"])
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
            for pattern in ("train/*", "amp/*"):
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
        counts = (np.atleast_1d(np.asarray(metrics.completed_episodes))
                  if hasattr(metrics, "completed_episodes") else None)
        if self.config.algorithm == "amp":
            values["amp/discriminator_policy"] = np.atleast_1d(np.asarray(metrics.discriminator_output_policy))
            values["amp/discriminator_expert"] = np.atleast_1d(np.asarray(metrics.discriminator_output_expert))
            amp_rewards = np.atleast_1d(np.asarray(metrics.mean_amp_reward))
        for index in range(len(values["train/episode_return"])):
            update = first_update + index + 1
            record = {"train/timesteps": self.timestep_offset + update * batch, "train/update": update}
            for name, array in values.items():
                value = float(array[index])
                if np.isfinite(value):
                    record[name] = value
            if self.config.algorithm == "amp":
                breakdown = reward_breakdown(values["train/task_step_reward"][index], amp_rewards[index],
                                             self.config.experiment)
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
