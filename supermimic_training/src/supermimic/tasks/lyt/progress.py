def duration(seconds):
  minutes, seconds = divmod(max(0, int(seconds)), 60)
  hours, minutes = divmod(minutes, 60)
  return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def format_metrics(metrics, num_envs, total_iterations):
  iteration = metrics["steps"] // num_envs
  if "eval/motion_completion" in metrics:
    return (
      f"[评估] 第 {iteration:,} 轮 | 动作完成 {metrics['eval/motion_completion']:.1%}"
      f" | 速度存活 {metrics['eval/velocity_survival']:.1%}"
      f" | 速度误差 {metrics['eval/velocity_error_mps']:.3f} m/s"
      f" | 转向误差 {metrics['eval/yaw_error_rad_s']:.3f} rad/s"
    )
  progress = iteration / total_iterations
  summary = (
    f"[训练] {iteration:,}/{total_iterations:,} 轮 ({progress:.1%})"
    f" | {metrics['steps'] / 1e6:.2f}/{total_iterations * num_envs / 1e6:.2f}M 步"
    f" | {metrics['steps_per_second']:,.0f} 步/s"
    f" | 已用 {duration(metrics['elapsed_seconds'])}"
    f" | 剩余约 {duration(metrics['eta_seconds'])}"
  )
  details = [f"策略更新 {metrics['updates']:,} 次"]
  for key, label, precision in (
    ("train/episode_return", "回报", 2),
    ("train/episode_length", "回合步数", 1),
    ("Loss/state", "模型损失", 4),
    ("Policy/value_function", "价值损失", 4),
    ("Policy/grad_norm", "策略梯度", 2),
  ):
    if key in metrics:
      details.append(f"{label} {metrics[key]:.{precision}f}")
  details.append(f"峰值显存 {metrics['peak_memory_mib'] / 1024:.2f} GiB")
  return summary + "\n       " + " | ".join(details)
