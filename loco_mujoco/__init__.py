"""Local LYT robot training, built on LocoMuJoCo simulation and algorithms."""

__version__ = "1.1.0"

from .core import Mujoco, Mjx
from .environments import LocoEnv, LYTRobot, MjxLYTRobot
from .task_factories import TaskFactory, RLFactory


def get_registered_envs():
    return LocoEnv.registered_envs


__all__ = ["Mujoco", "Mjx", "LocoEnv", "LYTRobot", "MjxLYTRobot", "TaskFactory", "RLFactory", "get_registered_envs"]
