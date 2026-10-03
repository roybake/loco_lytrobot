"""Zero-reward fallback for the shared simulation interface."""
from .base import Reward


class NoReward(Reward):
    def __call__(self, state, action, next_state, absorbing, info, env, model, data, carry, backend):
        return 0.0, carry
