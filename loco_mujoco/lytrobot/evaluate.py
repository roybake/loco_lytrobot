"""Deterministic CPU evaluation of the six requested terrain categories."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from loco_mujoco.algorithms import AMPJax, PPOJax
from .env import LYTRobot
from .checkpoints import resolve_checkpoint


def evaluate(checkpoint, episodes=3, steps=None, render=False, randomized=False, terrain=None):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    checkpoint = resolve_checkpoint(checkpoint)
    algorithm = AMPJax if checkpoint.name.startswith("AMPJax") else PPOJax
    conf, state = algorithm.load_agent(checkpoint)
    config = conf.config
    task = config.environment.task
    terrains = ["flat", "slope_up", "slope_down", "rough"] if task == "amp" else ["stairs"]
    if terrain is not None:
        if terrain not in terrains:
            raise ValueError(f"{terrain} is not supported by this {task} checkpoint")
        terrains = [terrain]
    apply = jax.jit(lambda obs: conf.network.apply(
        {"params": state.train_state.params, "run_stats": state.train_state.run_stats}, obs)[0].mean())
    report = {"checkpoint": str(Path(checkpoint).resolve()), "task": task, "randomized": randomized, "terrains": {}}
    for kind in terrains:
        env_config = OmegaConf.to_container(config.environment, resolve=True)
        env_config["fixed_start"] = True
        if not randomized:
            env_config["randomization"] = {"enabled": False}
            env_config["sensors"].update(imu_noise_std=0, length_noise_std=0, imu_bias=0, length_bias=0, delay_max_steps=0,
                                         speed_range=[env_config["target_speed"]]*2)
            env_config["control"]["delay_max_steps"] = 0
        if task == "amp":
            env_config.setdefault("terrain", {})["types"] = [kind]
        env = LYTRobot(**env_config, headless=not render)
        results = []
        limit = steps if steps is not None else (int(env.th.len_trajectory(0))+10 if task == "deepmimic" else 1000)
        for seed in range(episodes):
            obs = env.reset(jax.random.PRNGKey(seed))
            initial = env._data.qpos[:3].copy()
            episode_return, max_x, root_error, absorbing = 0.0, float(initial[0]), [], False
            up_complete = down_complete = False
            for count in range(limit):
                action = np.asarray(apply(jnp.asarray(obs)))
                obs, reward, absorbing, done, _ = env.step(action)
                episode_return += float(reward)
                max_x = max(max_x, float(env._data.qpos[0]))
                if task == "deepmimic":
                    ref = env.th.get_current_traj_data(env._additional_carry, np)
                    root_error.append(float(np.linalg.norm(env._data.qpos[:3]-ref.qpos[:3])))
                    up_complete |= bool(env._data.qpos[0] >= 3.716708815217782 and not absorbing)
                    down_complete |= bool(up_complete and env._data.qpos[0] >= 6.873168815217782 and not absorbing)
                if render:
                    env.render()
                if done:
                    break
            final = env._data.qpos[:3].copy()
            if task == "deepmimic":
                target = np.asarray(env.th.traj.data.qpos[-1, :3])
                success = bool(not absorbing and np.linalg.norm(final-target) < 0.35
                               and env._additional_carry.traj_state.subtraj_step_no >= env.th.len_trajectory(0)-2)
            else:
                success = bool(not absorbing and final[0]-initial[0] >= 4.0 and abs(final[1]-initial[1]) < 0.5)
            results.append({"steps": count+1, "return": episode_return, "fell": bool(absorbing),
                            "distance_m": float(final[0]-initial[0]), "success": success,
                            "stairs_up_completed": up_complete if task == "deepmimic" else None,
                            "stairs_down_completed": down_complete if task == "deepmimic" else None,
                            "mean_root_tracking_error_m": float(np.mean(root_error)) if root_error else None})
        report["terrains"][kind] = {"success_rate": float(np.mean([r["success"] for r in results])), "episodes": results}
        if task == "deepmimic":
            report["terrains"]["stairs_up"] = {"completion_rate": float(np.mean([r["stairs_up_completed"] for r in results]))}
            report["terrains"]["stairs_down"] = {"completion_rate": float(np.mean([r["stairs_down_completed"] for r in results]))}
        env.stop()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--randomized", action="store_true")
    parser.add_argument("--terrain", choices=("flat", "slope_up", "slope_down", "rough", "stairs"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = evaluate(args.checkpoint, args.episodes, args.steps, args.render, args.randomized, args.terrain)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({name: {k: v for k, v in entry.items() if k != "episodes"}
                      for name, entry in result["terrains"].items()}, indent=2))


if __name__ == "__main__":
    main()
