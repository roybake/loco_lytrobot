import copy
import json
import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch
import wandb
from mjlab.rl import RslRlVecEnvWrapper

from supermimic.envs.world_model_env import sample_start
from supermimic.replay_buffer import FieldSpec
from supermimic.runners.supermimic_runner import SuperMimicRunner
from supermimic.tasks.lyt.amp_reward import FRAME_DIM, StyleLearner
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
  gait_metrics,
  gait_ok,
)
from supermimic.tasks.lyt.gait_cycle import MIDSTANCE_KNEE_TOL_DEG
from supermimic.tasks.lyt.policy import FORMAT, WalkingPolicy
from supermimic.tasks.lyt.progress import duration, format_metrics
from supermimic.tasks.lyt.reference import prepare_motions
from supermimic.tasks.task_spec import build_actor_obs_td


def gait_objective(terrain):
  return "B3_supported_start" if terrain is None else "B3_terrain_stationary_hold"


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


def read_checkpoint(path, *, for_resume=False):
  path = Path(path).expanduser().resolve()
  if path.is_dir():
    path /= "latest.pt"
  checkpoint = torch.load(path, map_location="cpu", weights_only=True)
  if for_resume and checkpoint["format"] != FORMAT:
    raise ValueError(f"Resuming requires a {FORMAT} checkpoint: {path}")
  if for_resume and checkpoint.get("gait_objective") != gait_objective(
    checkpoint["robot"].get("terrain")
  ):
    raise ValueError(
      "This checkpoint uses a different gait objective; start a new run."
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
      "format": actor.policy_format,
      "command": (
        "ramped_speed_mps, turn_mode, heading_error_rad"
        if actor.policy_format == FORMAT
        else "walking_speed_mps, turn_mode, heading_error_rad"
      ),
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
    self.style = (
      StyleLearner(self.motion_cmd.reward) if self.motion_cmd.command_amp else None
    )
    task = (
      f"[地形训练] {robot.terrain.scene_path} | 场内随机起点，依次前往六个目标"
      if robot.terrain is not None
      else f"[指令行走训练] {robot.reference_path} | {len(self.motions)} 个专家片段 | 独立速度和航向指令"
    )
    print(f"{task}，每回合最长 {robot.max_episode_steps * robot.dt:g} 秒", flush=True)
    self.iteration = self.updates = 0
    self.credit = 0.0
    self.best_score = None
    self.gait_qualified = False
    self.gait_job = None
    self.gait_pool = ThreadPoolExecutor(max_workers=1)
    self.policy_totals = {
      name: torch.zeros((), device=self.device)
      for name in (
        "routes",
        "all_goals",
        "goals_reached",
        "completed",
        "survived",
        "speed_error",
        "speed_samples",
        "foot_slip",
        "joint_acceleration",
        "foot_lateral",
        "foot_heading",
        "gait_samples",
        "amp_task_sum",
        "amp_style_sum",
        "amp_steps",
      )
    }

  def _buffer_schema(self):
    return {
      **super()._buffer_schema(),
      "command_state": FieldSpec(self.motion_cmd.episode.state_dim),
      "reward_state": FieldSpec(self.motion_cmd.reward.state_dim),
      **({"style_frame": FieldSpec(FRAME_DIM)} if self.motion_cmd.command_amp else {}),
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
    result = super()._step_and_store(
      actions,
      curr_states,
      actor_td,
      {
        **extra_fields,
        **(
          {"style_frame": self.motion_cmd.reward.history[:, -1].clone()}
          if self.style
          else {}
        ),
        "command_state": self.motion_cmd.state.clone(),
        "reward_state": self.motion_cmd.reward_state.clone(),
      },
    )
    if self.style:
      self.style.record(self.motion_cmd.reward.pair)
    for name, value in result[3].get("policy_metrics", {}).items():
      if name in self.policy_totals:
        self.policy_totals[name].add_(value)
    return result

  def sample_policy_start(self):
    cfg = self.cfg
    if not self.style:
      return sample_start(self.replay_buffer, cfg.history_length, cfg.policy.batch_size)
    depth = self.motion_cmd.reward.offset
    window, padded = self.replay_buffer.sample_causal(
      max(depth, cfg.history_length), cfg.policy.batch_size
    )
    return (
      window[:, -1]
      .set("sensor_window", window["actor_obs"][:, -cfg.history_length :])
      .set("pad_mask", padded[:, -cfg.history_length :])
      .set("style_window", window["style_frame"][:, -depth:])
    )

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
    if totals["amp_steps"]:
      metrics["train/weighted_task_reward"] = (
        totals["amp_task_sum"] / totals["amp_steps"]
      )
      metrics["train/weighted_style_reward"] = (
        totals["amp_style_sum"] / totals["amp_steps"]
      )
      metrics["train/training_step_reward"] = (
        metrics["train/weighted_task_reward"] + metrics["train/weighted_style_reward"]
      )
    if totals["routes"]:
      metrics["train/route_success_rate"] = totals["all_goals"] / totals["routes"]
      metrics["train/mean_goals_reached"] = totals["goals_reached"] / totals["routes"]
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

  def evaluate_best(self):
    checkpoint = read_checkpoint(self.output / "best.pt")
    robot, actor = build_evaluation_policy(checkpoint, "cpu")
    iteration = checkpoint["iteration"]
    print(f"[评估] 加载 best.pt（第 {iteration:,} 轮）", flush=True)
    threads = torch.get_num_threads()
    try:
      torch.set_num_threads(1)
      metrics = evaluate_commands(robot, actor.act, actor.policy_format)
      if not all(
        math.isfinite(value) for value in metrics.values() if value is not None
      ):
        raise FloatingPointError(metrics)
    finally:
      torch.set_num_threads(threads)
    export_policy(self.output, actor, robot)
    return {"eval/iteration": iteration, **{f"eval/{k}": v for k, v in metrics.items()}}

  def gait_check(self, path):
    """Evaluate the saved policy in nominal MuJoCo, off the training thread."""
    robot, actor = build_evaluation_policy(read_checkpoint(path), "cpu")
    return gait_metrics(
      robot,
      actor.act,
      knee_target=self.motion_cmd.reward.midstance_knee.tolist()
      if self.style
      else None,
      policy_format=actor.policy_format,
      preferred=self.motion_cmd.reward.preferred if self.style else None,
      gait=self.motion_cmd.reward.gait if self.style else None,
    )

  def promote(self, source, name):
    temporary = self.output / f"{name}.tmp"
    shutil.copy2(source, temporary)
    temporary.replace(self.output / f"{name}.pt")

  def poll_gait(self, wait=False):
    """Promote the candidate to best.pt once its gait check has finished."""
    job = self.gait_job
    if job is None or not (wait or job["future"].done()):
      return {}
    self.gait_job = None
    try:
      gait = job["future"].result()
    except Exception as error:
      print(f"[步态检查失败] 第 {job['iteration']:,} 轮 | {error!r}", flush=True)
      return {"gait/iteration": job["iteration"], "gait/check_failed": 1}
    score = job["score"]
    ok = gait_ok(gait)
    if self.style:
      # Rank deployable policies by physical command and gait errors, never by training return.
      if not gait["gait/min_complete_cycles"]:
        return {"gait/iteration": job["iteration"], "gait/qualified": 0, **gait}
      score = -sum(
        gait[key] / scale
        for key, scale in (
          ("gait/max_speed_error", 0.10),
          ("gait/max_heading_error_deg", 10.0),
          ("gait/max_reach_error_m", 0.10),
          ("gait/max_reach_asymmetry_error_m", 0.10),
          ("gait/max_cycle_joint_rmse_deg", 10.0),
          ("gait/max_midstance_knee_error_deg", MIDSTANCE_KNEE_TOL_DEG),
          ("gait/max_cycle_foot_rmse_m", 0.05),
          ("gait/max_cycle_period_relative_error", 1.0),
          ("gait/start_path_error_m", 0.10),
          ("gait/brake_path_error_m", 0.10),
          ("gait/peak_transition_knee_cost", 1.0),
        )
      )
      if self.robot.terrain is not None:
        score += gait["gait/route_fraction"]
      if ok and (self.best_score is None or score > self.best_score):
        best = read_checkpoint(job["path"])
        best["gait_score"] = float(score)
        temporary = self.output / "best.tmp"
        torch.save(best, temporary)
        temporary.replace(self.output / "best.pt")
        self.best_score, self.gait_qualified = score, True
        print(
          f"[最佳模型] 第 {job['iteration']:,} 轮 | 步态与指令评分 {score:.3f}",
          flush=True,
        )
      return {
        "gait/iteration": job["iteration"],
        "gait/qualified": int(ok),
        "gait/score": score,
        **gait,
      }
    if ok and score is not None and not self.gait_qualified:
      # A gait-qualified checkpoint supersedes any best.pt chosen by return alone.
      self.gait_qualified = True
      self.best_score = None
    if not ok:
      print(
        f"[步态不合格] 第 {job['iteration']:,} 轮 | 评分 {score}"
        f" | 落脚过短比例 {gait['gait/max_short_fraction']:.0%}"
        f" | 最小步幅 {gait['gait/min_stride_m']:.2f} m"
        f" | 最大速度误差 {gait['gait/max_speed_error']:.2f} m/s"
        f" | 最大航向误差 {gait['gait/max_heading_error_deg']:.1f}°",
        flush=True,
      )
    # Until one qualifies, best.pt tracks the highest return so it always exists.
    if (
      score is not None
      and (ok or not self.gait_qualified)
      and (self.best_score is None or score > self.best_score)
    ):
      self.promote(job["path"], "best")
      self.best_score = score
      label = "最佳模型" if ok else "最佳模型（步态未达标，暂按回报）"
      print(f"[{label}] 第 {job['iteration']:,} 轮 | 本轮评分 {score}", flush=True)
    return {"gait/iteration": job["iteration"], "gait/qualified": int(ok), **gait}

  def log_gait(self, wait=False):
    metrics = self.poll_gait(wait)
    if metrics:
      with (self.output / "metrics.jsonl").open("a") as stream:
        stream.write(
          json.dumps(
            {"steps": metrics["gait/iteration"] * self.training.num_envs, **metrics}
          )
          + "\n"
        )
      wandb.log(metrics)

  def update_randomization(self):
    randomization = self.env.unwrapped.action_manager.get_term("tendons").randomization
    step = self.iteration * self.env.num_envs
    randomization.intensity = self.robot.randomization.intensity(step)
    if self.style:
      # AMP disables sensor perturbations when domain randomization is off.
      self._representation._proprio_noise_bounds.fill_(
        self.robot.normalized_noise_std * randomization.intensity
      )
      return randomization.intensity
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

  def save(self, name, episode_return=None):
    checkpoint = {
      "format": self.policy_learner.actor.policy_format,
      "upstream": UPSTREAM_COMMIT,
      "robot": asdict(self.robot),
      "training": asdict(self.training),
      "runner_cfg": asdict(self.cfg),
      "iteration": self.iteration,
      "updates": self.updates,
      "credit": self.credit,
      "episode_return_smoothed": episode_return,
      "actor": self.policy_learner.actor.state_dict(),
      "world_model": self._wm.bundle(),
      "critic": self.policy_learner.critic.state_dict(),
      "optimizers": [
        [op.state_dict() for op in group] for group in self.optimizer_groups()
      ],
      "torch_rng": torch.get_rng_state(),
      "cuda_rng": torch.cuda.get_rng_state(self.device),
    }
    if self.style:
      checkpoint["gait_objective"] = gait_objective(self.robot.terrain)
      checkpoint["style"] = {
        "prior": self.style.prior.state_dict(),
        "optimizer": self.style.optimizer.state_dict(),
        "replay": self.style.replay[: self.style.size].clone()
        if self.style.size < len(self.style.replay)
        else self.style.replay,
        "cursor": self.style.cursor,
        "fresh": self.style.fresh,
      }
    temporary = self.output / f"{name}.tmp"
    torch.save(checkpoint, temporary)
    temporary.replace(self.output / f"{name}.pt")

  def restore(self, checkpoint):
    if checkpoint["format"] != self.policy_learner.actor.policy_format:
      raise ValueError("Checkpoint and training policy formats differ")
    if self.style:
      saved = checkpoint["style"]
      self.style.prior.load_state_dict(saved["prior"])
      self.style.optimizer.load_state_dict(saved["optimizer"])
      self.style.size = len(saved["replay"])
      self.style.cursor = saved["cursor"]
      self.style.fresh = saved["fresh"]
      self.style.replay[: self.style.size].copy_(saved["replay"])

    self.policy_learner.actor.load_state_dict(checkpoint["actor"])
    self._wm.load_bundle(checkpoint["world_model"])
    self.policy_learner.critic.load_state_dict(checkpoint["critic"])
    for group, states in zip(
      self.optimizer_groups(), checkpoint["optimizers"], strict=True
    ):
      for optimizer, state in zip(group, states, strict=True):
        optimizer.load_state_dict(state)
        for parameters in optimizer.param_groups:
          if torch.is_tensor(parameters["lr"]):
            parameters["lr"] = parameters["lr"].to(self.device)
    self.iteration, self.updates = checkpoint["iteration"], checkpoint["updates"]
    self.credit = checkpoint["credit"]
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
    tracking.define_metric("gait/iteration")
    tracking.define_metric("gait/*", step_metric="gait/iteration")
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
          if self.style and self.style.fresh:
            losses["AMP/discriminator_loss"] = self.style.update()
          losses.update(
            self.policy_learner.update(
              self.sample_policy_start() for _ in range(cfg.policy.num_batches)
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
            **self.policy_metrics(),
          }
          self.logger.ep_extras.clear()
          if not all(
            math.isfinite(value) for value in metrics.values() if value is not None
          ):
            raise FloatingPointError(metrics)
          self.log_gait(wait=save_due)
          if save_due:
            score = metrics.get("train/episode_return_smoothed")
            self.save("latest", score)
            candidate = self.output / "candidate.pt"
            shutil.copy2(self.output / "latest.pt", candidate)
            self.gait_job = dict(
              future=self.gait_pool.submit(self.gait_check, candidate),
              path=candidate,
              score=score,
              iteration=self.iteration,
            )
          if final:
            self.log_gait(wait=True)
            if self.best_score is not None and not self.gait_qualified:
              print(
                "[警告] 没有步态合格的检查点，best.pt 是回报最高的版本。", flush=True
              )
            if self.best_score is None:
              print(
                "[评估] 没有达标的检查点；已保存 latest.pt，未导出 best.onnx。",
                flush=True,
              )
            else:
              metrics.update(self.evaluate_best())
          self.write_metrics(metrics)
          started, previous = time.monotonic(), self.iteration
      print(
        f"[完成] {self.iteration * self.env.num_envs:,} 步"
        f" | 用时 {duration(time.monotonic() - run_started)} | {self.output}",
        flush=True,
      )
    finally:
      self.gait_pool.shutdown()
      self.env.close()
      wandb.finish()


def build_evaluation_policy(checkpoint, device):
  robot, training = (
    RobotConfig.for_evaluation(checkpoint["robot"]),
    TrainingConfig(**checkpoint["training"]),
  )
  state = checkpoint["actor"]
  output_layer = 3 * len(training.actor_layers)
  actor = WalkingPolicy(
    obs_dim=(state["mlp.0.weight"].shape[1] - 3) // robot.history,
    action_dim=state[f"mlp.{output_layer}.bias"].numel(),
    history_length=robot.history,
    hidden_dims=tuple(training.actor_layers),
    rest_length=state["rest_length"],
    pull_range=state["pull_range"],
    damping_offset=state["damping_offset"],
    policy_format=checkpoint["format"],
  ).to(device)
  actor.load_state_dict(state)
  actor.eval().requires_grad_(False)
  return robot, actor
