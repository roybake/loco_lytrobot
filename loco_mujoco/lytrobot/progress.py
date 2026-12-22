"""Live training progress without resetting episodes between PPO updates."""
from collections import deque
import json
from pathlib import Path
import threading
import time

import numpy as np


class TrainingProgress:
    def __init__(self, tracker, output, batch, total_updates, interval=10, heartbeat_seconds=30,
                 timestep_offset=0, average_window=20, task_name=""):
        if interval < 1 or heartbeat_seconds <= 0 or average_window < 1:
            raise ValueError("Progress intervals must be positive")
        self.tracker, self.output = tracker, Path(output)
        self.task_name = task_name
        self.batch, self.total_updates, self.interval = batch, total_updates, interval
        self.timestep_offset = int(timestep_offset)
        self.heartbeat_seconds = heartbeat_seconds
        self.started = time.monotonic()
        self.phase = "准备"
        self.first_update = self.completed_updates = 0
        self.stop = threading.Event()
        self.recent = deque(maxlen=average_window)

    @property
    def completed_timesteps(self):
        return self.timestep_offset+self.completed_updates*self.batch

    @property
    def total_timesteps(self):
        return self.timestep_offset+self.total_updates*self.batch

    def __enter__(self):
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        self.thread.join(timeout=1)
        self.phase = "完成" if exc_type is None else "失败"
        self._save_status()

    def _save_status(self):
        path = self.output / "training_status.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"phase": self.phase,
            "completed_timesteps": self.completed_timesteps,
            "total_timesteps": self.total_timesteps,
            "elapsed_seconds": time.monotonic()-self.started}, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(path)

    def _heartbeat(self):
        while not self.stop.wait(self.heartbeat_seconds):
            print(f"[状态] {self.phase}；已完成 {self.completed_timesteps:,} 步；"
                  f"运行 {time.monotonic()-self.started:.0f}s", flush=True)

    def begin_chunk(self, first_update, chunk):
        self.first_update = first_update
        self.completed_updates = first_update
        self.chunk = chunk

    def set_phase(self, phase):
        self.phase = phase
        self._save_status()
        print(f"[阶段] {phase}", flush=True)

    def on_update(self, local_update, metrics):
        update = self.first_update+int(local_update)
        self.completed_updates = update
        elapsed = time.monotonic()-self.started
        self.tracker.log_updates(metrics, update-1, self.batch, elapsed)
        self._save_status()
        reward = float(np.asarray(metrics.mean_episode_return))
        count = float(np.asarray(getattr(metrics, "completed_episodes", 1)))
        if np.isfinite(reward) and count > 0:
            self.recent.append((reward*count, count))
        else:
            self.recent.append((0.0, 0.0))
        if int(local_update) == 1 or update % self.interval == 0 or int(local_update) == self.chunk:
            total = sum(row[1] for row in self.recent)
            average = sum(row[0] for row in self.recent)/total if total else None
            reward_text = f"{average:.3f}" if average is not None else "等待完整回合"
            print(f"[训练] {self.task_name} {update/self.total_updates:.1%} | 轮次 {update:,}/{self.total_updates:,} | "
                  f"环境步数 {self.completed_timesteps:,}/{self.total_timesteps:,} | "
                  f"平均回报 {reward_text}（最近 {len(self.recent)} 轮） | 耗时 {elapsed:.1f}s", flush=True)
