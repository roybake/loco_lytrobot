def duration(seconds):
  minutes, seconds = divmod(max(0, int(seconds)), 60)
  hours, minutes = divmod(minutes, 60)
  return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def format_metrics(metrics, num_envs, total_iterations):
  iteration = metrics["steps"] // num_envs
  if "eval/fast/goals_reached" in metrics:
    goals = [
      int(metrics[f"eval/{speed}/goals_reached"])
      for speed in ("slow", "medium", "fast")
    ]
    return (
      f"[地形评估] 低、中、高速依次到达 {goals[0]}/6、{goals[1]}/6、{goals[2]}/6 个目标"
    )
  if "eval/command_success" in metrics:
    return (
      f"[评估] best.pt（第 {metrics['eval/iteration']:,} 轮）| 指令达标 {metrics['eval/command_success']:.1%}"
      f" | 静止站立 {metrics['eval/stand/seconds']:.2f} s"
      f" | 高速档 {metrics['eval/fast/forward_mps']:.2f} m/s、{metrics['eval/fast/seconds']:.2f} s"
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
