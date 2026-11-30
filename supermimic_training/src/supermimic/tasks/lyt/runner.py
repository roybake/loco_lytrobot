import copy
import json
import math
import time
from contextlib import redirect_stdout
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch
import wandb
from mjlab.rl import RslRlVecEnvWrapper

from supermimic.envs.world_model_env import sample_start
from supermimic.learners.learner_utils import _optimize_step
from supermimic.replay_buffer import FieldSpec
from supermimic.runners.supermimic_runner import SuperMimicRunner
from supermimic.tasks.lyt.config import (
  TASK_ID,
  UPSTREAM_COMMIT,
  RobotConfig,
  TrainingConfig,
  runner_config,
)
from supermimic.tasks.lyt.environment import LytEnv, environment_config
from supermimic.tasks.lyt.evaluation import (
  SinglePolicy,
  evaluate_commands,
  evaluation_score,
)
from supermimic.tasks.lyt.policy import FORMAT, WalkingPolicy
from supermimic.tasks.lyt.progress import duration, format_metrics
from supermimic.tasks.lyt.reference import prepare_motions
from supermimic.tasks.task_spec import build_actor_obs_td


def run_directory(parent):
  parent = Path(parent).expanduser().resolve()
  stamp = datetime.now(ZoneInfo("Asia/Singapore")).strftime("%m%d-%H:%M")
  index = 0
  while True:
    path = parent / (stamp if index == 0 else f"{stamp}_{index:02d}")
    try:
      path.mkdir(parents=True)
      return path
    except FileExistsError:
      index += 1


def read_checkpoint(path):
  path = Path(path).expanduser().resolve()
  if path.is_dir():
    path /= "latest.pt"
  checkpoint = torch.load(path, map_location="cpu", weights_only=True)
  if checkpoint["format"] != FORMAT:
    raise ValueError(
      f"This checkpoint is not a command-only policy. Start a new training run: {path}"
    )
  training_fields = {field.name for field in fields(TrainingConfig)}
  checkpoint["training"] = {
    name: value
    for name, value in checkpoint["training"].items()
    if name in training_fields
  }
  return checkpoint


def export_policy(directory, actor, robot):
  import onnx

  history = torch.zeros(1, robot.history, actor.obs_dim)
  command = torch.zeros(1, 3)
  input_names = ["sensor_history", "command"]
  policy = copy.deepcopy(SinglePolicy(actor)).cpu().eval()
  torch.onnx.export(
    policy,
    (history, command),
    str(Path(directory) / "best.onnx"),
    input_names=input_names,
    output_names=["action"],
    opset_version=18,
    dynamo=False,
    dynamic_axes={name: {0: "batch"} for name in (*input_names, "action")},
  )
  path = Path(directory) / "best.onnx"
  model = onnx.load(path)
  onnx.helper.set_model_props(
    model,
    {
      "format": FORMAT,
      "command": "straight_speed_mps, turn_mode, heading_error_rad",
      "output": "normalized_absolute_tendon_target",
    },
  )
  onnx.save(model, path)


class LytRunner(SuperMimicRunner):
  def __init__(self, robot, training, output, device):
    self.robot, self.training, self.output = robot, training, Path(output)
    self.output.mkdir(parents=True, exist_ok=True)
    print("[初始化] 加载机器人、动作库与网络…", flush=True)
    print(f"[初始化日志] {self.output / 'initialization.log'}", flush=True)
    with (self.output / "initialization.log").open("w") as log, redirect_stdout(log):
      self.motions = prepare_motions(robot, self.output / "motions")
      cfg = environment_config(robot, self.motions, tracking=True)
      cfg.scene.num_envs, cfg.seed = training.num_envs, training.seed
      env = RslRlVecEnvWrapper(LytEnv(cfg, device))
      super().__init__(env, runner_config(robot, training), TASK_ID, device=device)
    print(
      f"[指令行走训练] {robot.reference_path} | {len(self.motions)} 个动作片段 | "
      f"片尾切换指令，每回合最长 {robot.episode_steps * robot.dt:g} 秒",
      flush=True,
    )
    self.iteration = self.updates = self.model_updates = 0
    self.credit = 0.0
    self.best_policy_score = None
    self.nominal_ready_step = None
    self.policy_totals = {
      name: torch.zeros((), device=self.device)
      for name in (
        "completed",
        "survived",
        "speed_error",
        "speed_samples",
        "foot_slip",
        "joint_acceleration",
        "foot_lateral",
        "foot_heading",
        "gait_samples",
      )
    }

  def _buffer_schema(self):
    return {
      **super()._buffer_schema(),
      "command_state": FieldSpec(self.motion_cmd.episode.state_dim),
      "reward_state": FieldSpec(self.motion_cmd.reward.state_dim),
    }

  def _build_sim_obs_td(
    self, rep_state, aux_state, sim_actor_obs, motion_times, sim_ctx
  ):
    sensor = self._representation.compute_actor_sensor(
      rep_state,
      sim_ctx,
      aux_state=aux_state,
      sim_actor_obs=sim_actor_obs,
      noisy=True,
    )
    return build_actor_obs_td(
      {
        "command": self.motion_cmd.episode.operator_command(
          self.motion_cmd.state, aux_state[:, 3:7]
        ),
      },
      self._collection_history(sensor),
    )

  def _step_and_store(self, actions, curr_states, actor_td, extra_fields):
    if self.model_updates < self.training.model_warmup_updates:
      # Supervise only during dynamics warmup; progressively hand collection to the actor.
      target = self.motion_cmd.episode.control_baseline(self.motion_cmd.state).clamp(
        -1, 1
      )
      actor_td.set("warmup_target", target)
      guide = 1 - self.model_updates / self.training.model_warmup_updates
      actions = (
        actions.lerp(target, guide)
        + torch.randn_like(actions) * self.training.model_warmup_action_noise_std
      ).clamp(-1, 1)
    result = super()._step_and_store(
      actions,
      curr_states,
      actor_td,
      {
        **extra_fields,
        "command_state": self.motion_cmd.state.clone(),
        "reward_state": self.motion_cmd.reward_state.clone(),
      },
    )
    for name, value in result[3].get("policy_metrics", {}).items():
      if name in self.policy_totals:
        self.policy_totals[name].add_(value)
    return result

  def _update_actor_normalization(self, actor_inputs):
    super()._update_actor_normalization(actor_inputs)
    learner = self.policy_learner
    for batch in actor_inputs:
      if "warmup_target" not in batch.keys():
        continue
      # Clone outside inference_mode: these inputs participate in backpropagation.
      history, command = batch["history"].clone(), batch["goal_command"].clone()
      action = learner.actor.act(history, command)
      error = (action - batch["warmup_target"].clone()) / learner.actor.pull_range
      loss = torch.nn.functional.smooth_l1_loss(error, torch.zeros_like(error))
      _optimize_step(learner.actor_optimizers, loss, learner.actor_params, max_norm=1.0)

  def policy_metrics(self):
    totals = dict(
      zip(
        self.policy_totals,
        torch.stack(list(self.policy_totals.values())).tolist(),
        strict=True,
      )
    )
    for value in self.policy_totals.values():
      value.zero_()
    metrics = {}
    if totals["completed"]:
      metrics["train/survival_rate"] = totals["survived"] / totals["completed"]
    if totals["speed_samples"]:
      metrics["train/mean_speed_error"] = (
        totals["speed_error"] / totals["speed_samples"]
      )
    if totals["gait_samples"]:
      for name, metric in (
        ("foot_slip", "foot_slip_mps"),
        ("joint_acceleration", "joint_acceleration_rad_s2"),
        ("foot_lateral", "foot_lateral_error_m"),
        ("foot_heading", "foot_heading_error_rad"),
      ):
        metrics[f"train/{metric}"] = totals[name] / totals["gait_samples"]
    return metrics

  def evaluate(self):
    actor = copy.deepcopy(self.policy_learner.actor).cpu().eval()
    threads = torch.get_num_threads()
    print(
      f"[评估] 第 {self.iteration:,} 轮：从静止站姿测试站立、直行、起步与转弯。",
      flush=True,
    )
    try:
      torch.set_num_threads(1)
      metrics = evaluate_commands(self.robot, actor.act)
    finally:
      torch.set_num_threads(threads)
    if self.nominal_ready_step is None and all(
      metrics[f"{case}/success"] for case in ("stand", "slow", "medium", "fast")
    ):
      self.nominal_ready_step = self.iteration * self.env.num_envs
    return {f"eval/{key}": value for key, value in metrics.items()}

  def update_randomization(self):
    randomization = self.env.unwrapped.action_manager.get_term("tendons").randomization
    cfg = self.robot.randomization
    # Keep nominal physics until the robot can stand and walk the commanded range.
    step = self.iteration * self.env.num_envs
    start = self.nominal_ready_step
    randomization.intensity = (
      0.0 if start is None else cfg.intensity(step - max(0, start - cfg.start_steps))
    )
    self._representation._proprio_noise_bounds[
      : self._representation.measurement_dim
    ].fill_(self.robot.normalized_noise_std * randomization.intensity)
    # Uniform [-2*MAE, 2*MAE] is a provisional observation-error model.
    io = self._representation.io
    self._representation._proprio_noise_bounds[io.imu_dim : io.measurement_dim] = (
      2 * self.robot.tendon_estimation_mae / io.half_range
    )
    return randomization.intensity

  def optimizer_groups(self):
    return [
      self.world_model_learner.optimizers,
      self.policy_learner.actor_optimizers,
      self.policy_learner.critic_optimizers,
    ]

  def save(self, name):
    checkpoint = {
      "format": FORMAT,
      "upstream": UPSTREAM_COMMIT,
      "robot": asdict(self.robot),
      "training": asdict(self.training),
      "runner_cfg": asdict(self.cfg),
      "iteration": self.iteration,
      "updates": self.updates,
      "model_updates": self.model_updates,
      "credit": self.credit,
      "best_walk_speed_score": self.best_policy_score,
      "nominal_ready_step": self.nominal_ready_step,
      "actor": self.policy_learner.actor.state_dict(),
      "world_model": self._wm.bundle(),
      "critic": self.policy_learner.critic.state_dict(),
      "start_sampler": self.policy_learner.start_sampler.state_dict(),
      "optimizers": [
        [op.state_dict() for op in group] for group in self.optimizer_groups()
      ],
      "torch_rng": torch.get_rng_state(),
      "cuda_rng": torch.cuda.get_rng_state(self.device),
    }
    temporary = self.output / f"{name}.tmp"
    torch.save(checkpoint, temporary)
    temporary.replace(self.output / f"{name}.pt")

  def restore(self, checkpoint):
    if checkpoint["format"] != FORMAT:
      raise ValueError(f"Resuming requires a {FORMAT} checkpoint")
    self.policy_learner.actor.load_state_dict(checkpoint["actor"])
    self._wm.load_bundle(checkpoint["world_model"])
    self.policy_learner.critic.load_state_dict(checkpoint["critic"])
    self.policy_learner.start_sampler.load_state_dict(checkpoint["start_sampler"])
    for group, states in zip(
      self.optimizer_groups(), checkpoint["optimizers"], strict=True
    ):
      for optimizer, state in zip(group, states, strict=True):
        optimizer.load_state_dict(state)
        for parameters in optimizer.param_groups:
          if torch.is_tensor(parameters["lr"]):
            parameters["lr"] = parameters["lr"].to(self.device)
    self.iteration, self.updates = checkpoint["iteration"], checkpoint["updates"]
    self.model_updates = checkpoint["model_updates"]
    self.credit = checkpoint["credit"]
    self.nominal_ready_step = checkpoint["nominal_ready_step"]
    score = checkpoint.get("best_walk_speed_score")
    self.best_policy_score = tuple(score) if score is not None else None
    torch.set_rng_state(checkpoint["torch_rng"])
    torch.cuda.set_rng_state(checkpoint["cuda_rng"], self.device)

  def write_metrics(self, metrics):
    metrics = {"train/timesteps": metrics["steps"], **metrics}
    with (self.output / "metrics.jsonl").open("a") as stream:
      stream.write(json.dumps(metrics) + "\n")
    wandb.log(metrics, commit=True)
    print(
      format_metrics(metrics, self.training.num_envs, self.cfg.max_iterations),
      flush=True,
    )

  def run(self):
    self.output.mkdir(exist_ok=True, parents=True)
    (self.output / "config.json").write_text(
      json.dumps(
        {
          "upstream": UPSTREAM_COMMIT,
          "robot": asdict(self.robot),
          "training": asdict(self.training),
          "runner_cfg": asdict(self.cfg),
        },
        indent=2,
      )
      + "\n"
    )
    run_name = f"supermimic/{self.output.name}"
    tracking = wandb.init(
      project=self.training.wandb_project,
      name=run_name,
      dir=str(self.output),
      config={
        "upstream": UPSTREAM_COMMIT,
        "robot": asdict(self.robot),
        "training": asdict(self.training),
        "runner_cfg": asdict(self.cfg),
      },
    )
    tracking.define_metric("train/timesteps")
    tracking.define_metric("*", step_metric="train/timesteps")
    print(f"[运行] {run_name}", flush=True)
    if tracking.url:
      print(f"[W&B] {tracking.url}", flush=True)
    print(
      f"[计划] {self.training.num_envs:,} 个环境 | {1 / self.robot.dt:g} Hz"
      f" | {self.cfg.max_iterations:,} 轮 | {self.training.total_steps:,} 步预算\n"
      f"       每 {self.training.log_interval} 轮日志"
      f" | 每 {self.training.checkpoint_interval:,} 轮保存续训检查点",
      flush=True,
    )
    print("[训练] 开始采集；首次学习更新需要编译 CUDA 内核。", flush=True)
    self.update_randomization()
    self.env.reset()
    self._seed_sim_history()
    cfg = self.cfg
    ratio = (
      self.env.num_envs
      * cfg.replay_ratio
      / (cfg.wm.num_batches * cfg.wm.batch_size * cfg.wm.horizon)
    )
    losses = {}
    run_started = started = time.monotonic()
    initial_iteration = previous = self.iteration
    try:
      while self.iteration < cfg.max_iterations:
        intensity = self.update_randomization()
        self.step()
        self.iteration += 1
        self.credit += ratio
        while self.credit >= 1 and self.replay_buffer.num_transitions >= max(
          cfg.wm.horizon, cfg.history_length
        ):
          self.credit -= 1
          losses.update(
            self.world_model_learner.update(
              self.replay_buffer.sample(cfg.wm.horizon, cfg.wm.batch_size)
              for _ in range(cfg.wm.num_batches)
            )
          )
          self.model_updates += 1
          if self.model_updates > self.training.model_warmup_updates:
            losses.update(
              self.policy_learner.update(
                sample_start(
                  self.replay_buffer,
                  cfg.history_length,
                  self.policy_learner.start_batch_size,
                )
                for _ in range(cfg.policy.num_batches)
              )
            )
            self.updates += cfg.policy.num_batches
        steps = self.iteration * self.env.num_envs
        final = self.iteration == cfg.max_iterations
        save_due = final or self.iteration % self.training.checkpoint_interval == 0
        if self.iteration % cfg.log_interval == 0 or save_due:
          elapsed = time.monotonic() - started
          run_elapsed = time.monotonic() - run_started
          seconds_per_iteration = run_elapsed / (self.iteration - initial_iteration)
          loss_values = torch.stack(list(losses.values())).tolist() if losses else []
          metrics = {
            "steps": steps,
            "randomization/intensity": intensity,
            "updates": self.updates,
            "elapsed_seconds": run_elapsed,
            "eta_seconds": seconds_per_iteration
            * (cfg.max_iterations - self.iteration),
            "peak_memory_mib": torch.cuda.max_memory_reserved(self.device) / 2**20,
            "steps_per_second": (self.iteration - previous)
            * self.env.num_envs
            / max(elapsed, 1e-6),
            **dict(zip(losses, loss_values, strict=True)),
            **self.logger._episode_extras(),
            **self.logger.episode_metrics(),
            **(self.policy_metrics() if save_due else {}),
          }
          self.logger.ep_extras.clear()
          if save_due and self.updates:
            metrics.update(self.evaluate())
          if not all(
            math.isfinite(value) for value in metrics.values() if value is not None
          ):
            raise FloatingPointError(metrics)
          self.write_metrics(metrics)
          started, previous = time.monotonic(), self.iteration
        if save_due:
          score = None
          if self.updates:
            score = evaluation_score(
              {
                key.removeprefix("eval/"): value
                for key, value in metrics.items()
                if key.startswith("eval/")
              },
            )
          is_best = score is not None and (
            self.best_policy_score is None or score > self.best_policy_score
          )
          if is_best:
            self.best_policy_score = score
          self.save("latest")
          print(f"[保存] latest.pt（第 {self.iteration:,} 轮）", flush=True)
          if is_best:
            self.save("best")
            export_policy(self.output, self.policy_learner.actor, self.robot)
            print(
              f"[最佳模型] 指令达标率 {score[0]:.1%}"
              f" | 最弱指令得分 {score[1]:.3f}"
              " | best.pt、best.onnx",
              flush=True,
            )
          started = time.monotonic()
      print(
        f"[完成] {self.iteration * self.env.num_envs:,} 步"
        f" | 用时 {duration(time.monotonic() - run_started)} | {self.output}",
        flush=True,
      )
    finally:
      self.env.close()
      wandb.finish()


def build_evaluation_policy(checkpoint, device):
  robot, training = (
    RobotConfig(**checkpoint["robot"]),
    TrainingConfig(**checkpoint["training"]),
  )
  state = checkpoint["actor"]
  output_layer = 3 * len(training.actor_layers)
  actor = WalkingPolicy(
    obs_dim=state["obs_normalizer._mean"].numel(),
    action_dim=state[f"mlp.{output_layer}.bias"].numel(),
    history_length=robot.history,
    hidden_dims=tuple(training.actor_layers),
    rest_length=state["rest_length"],
    pull_range=state["pull_range"],
    damping_offset=state["damping_offset"],
  ).to(device)
  actor.load_state_dict(state)
  actor.eval().requires_grad_(False)
  return robot, actor
