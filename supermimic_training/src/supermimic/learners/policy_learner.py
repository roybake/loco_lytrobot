"""Policy learners using a differentiable world model."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn as nn
from tensordict import TensorDict

from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.learners.learner_utils import (
  CapturedUpdate,
  _optimize_step,
  build_optimizers,
  graph_state,
)
from supermimic.learners.start_sampling import GradientStartSampler


@dataclass
class BpttPolicyLearnerCfg:
  lr: float = 2e-4
  num_batches: int = 1
  batch_size: int = 4096
  horizon: int = 32
  gamma: float = 1.0
  survival_masking: bool = True
  beta2: float = 0.95  # faster Adam EMA recovery after gradient spikes
  rollout_grad_cap: float = 10.0  # multiple of the batch median action-gradient norm


@dataclass
class ActorCriticPolicyLearnerCfg(BpttPolicyLearnerCfg):
  critic_lr: float = 2e-4
  start_candidates: int = 1
  gamma: float = 0.99
  lam: float = 0.95


def gae_returns(
  values: torch.Tensor,
  last_value: torch.Tensor,
  rewards: torch.Tensor,
  dones: torch.Tensor,
  gamma: float,
  lam: float,
) -> torch.Tensor:
  """GAE returns ``A_t + V(s_t)`` of a time-major rollout. A soft done ``p_t``
  discounts the next state by ``(1 - p_t) * gamma``."""
  returns = torch.empty_like(values)
  advantage = 0.0
  next_value = last_value
  for t in reversed(range(values.shape[0])):
    not_done = 1.0 - dones[t]
    delta = rewards[t] + not_done * gamma * next_value - values[t]
    advantage = delta + not_done * gamma * lam * advantage
    returns[t] = advantage + values[t]
    next_value = values[t]
  return returns


class BpttPolicyLearner:
  """Policy Learner using direct Backpropagation Through Time (BPTT)."""

  def __init__(
    self,
    policy: nn.Module,
    wm_env: WorldModelEnv,
    cfg: BpttPolicyLearnerCfg,
    device: str = "cpu",
  ):
    if cfg.rollout_grad_cap <= 0:
      raise ValueError("rollout_grad_cap must be positive")
    self.actor = policy
    self.wm_env = wm_env
    self.cfg = cfg
    self.actor_params = list(self.actor.parameters())
    self.actor_optimizers = build_optimizers(
      [self.actor], self.cfg.lr, betas=(0.9, self.cfg.beta2), device=device
    )
    self._rollout_actor = (
      torch.compile(self.actor) if torch.device(device).type == "cuda" else self.actor
    )
    self._captured_update = CapturedUpdate(
      self._update_from, self._graph_state, owner=wm_env.dynamics
    )

  @property
  def start_batch_size(self) -> int:
    return self.cfg.batch_size

  def _select_starts(
    self, start: TensorDict
  ) -> tuple[TensorDict, torch.Tensor | None, torch.Tensor | None]:
    return start, None, None

  def _update_start_sampling(
    self, quantiles: torch.Tensor | None, norms: torch.Tensor
  ) -> None:
    del quantiles, norms

  def update(self, starts: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
    self.actor.train()
    for module in (self.wm_env.dynamics, self.wm_env.representation):
      module.eval()
      module.requires_grad_(False)
    return self._captured_update(torch.stack(list(starts)))

  def _update_from(self, starts: TensorDict) -> dict[str, torch.Tensor]:
    totals: dict[str, torch.Tensor] = {}
    for start in starts.unbind(0):
      for k, v in self._train_batch(start).items():
        totals[k] = totals[k] + v if k in totals else v
    n = starts.shape[0]
    reward = totals.pop("return") / self.cfg.horizon / n / self.wm_env.representation.dt
    return {"Policy/reward": reward} | {f"Policy/{k}": v / n for k, v in totals.items()}

  def _train_batch(self, start: TensorDict) -> dict[str, torch.Tensor]:
    """Imagine one rollout from ``start`` and take one actor step on its return."""
    cfg = self.cfg
    start, importance, quantiles = self._select_starts(start)
    obs = self.wm_env.reset(start)
    if importance is None:
      importance = obs["critic"].new_ones(obs.shape[0])
    ret, survival = 0.0, 1.0
    rollout: list[TensorDict] = []
    actor_obs: list[TensorDict] = []
    probes: list[torch.Tensor] = []
    for t in range(cfg.horizon):
      actor_obs.append(obs.detach())
      with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
        actions = self._rollout_actor(obs).float()
      # Additive probes retain the closed-loop derivative through future actions.
      probe = torch.zeros_like(actions, requires_grad=True)
      probes.append(probe)
      next_obs, reward, term_prob = self.wm_env.step(actions + probe)
      step = {"critic": obs["critic"], "reward": reward, "done": term_prob}
      rollout.append(TensorDict(step, batch_size=reward.shape).detach())
      ret = ret + cfg.gamma**t * survival * reward
      if cfg.survival_masking:
        survival = survival * (1 - term_prob)
      obs = next_obs
    ret = ret + self._bootstrap(obs, survival, term_prob)
    action_grads = torch.autograd.grad(ret.sum(), probes)
    norms = (
      torch.stack([g.detach().square().sum(-1) for g in action_grads]).sum(0).sqrt()
    )
    weighted_norms = norms * importance
    cap = cfg.rollout_grad_cap * weighted_norms.median()
    weights = importance * (cap / weighted_norms.clamp_min(1e-12)).clamp(max=1.0)
    self._update_start_sampling(quantiles, norms)

    # Re-evaluate only the actor at the exact stored (including noisy) observations.
    # Detached action gradients already include every future policy/state path.
    loss = 0.0
    for observations, action_grad in zip(actor_obs, action_grads, strict=True):
      with torch.autocast("cuda", torch.bfloat16, enabled=observations.is_cuda):
        actions = self._rollout_actor(observations).float()
      aux_loss = getattr(self.actor, "auxiliary_loss", lambda: 0.0)()
      loss = (
        loss
        + (
          -weights * (action_grad.detach() * actions).sum(-1) + importance * aux_loss
        ).mean()
      )
    grad_norm = _optimize_step(
      self.actor_optimizers, loss, self.actor_params, max_norm=1.0
    )
    return {
      "return": (ret.detach() * importance).mean(),
      "grad_norm": grad_norm,
      "action_grad_median": weighted_norms.median(),
      "action_grad_clipped": (weighted_norms > cap).float().mean(),
      **self._fit_critic(rollout, obs, importance),
      **getattr(self.actor, "auxiliary_stats", lambda: {})(),
    }

  def _bootstrap(
    self, obs: TensorDict, survival: torch.Tensor, term_prob: torch.Tensor
  ) -> torch.Tensor | float:
    """Value of the rollout's last state, discounted into its return."""
    del obs, survival, term_prob
    return 0.0

  def _fit_critic(
    self, rollout: list[TensorDict], last_obs: TensorDict, importance: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    """Fit a critic to the rollout after the actor step."""
    del rollout, last_obs, importance
    return {}

  def _graph_state(self) -> list[torch.Tensor]:
    """What the captured update reads that Python can rebind."""
    wm = self.wm_env
    modules = [self.actor, wm.dynamics, wm.representation]
    return graph_state(modules, self.actor_optimizers)


class ActorCriticPolicyLearner(BpttPolicyLearner):
  """Actor-critic variant that adds a critic bootstrap and GAE critic update."""

  def __init__(
    self,
    policy: nn.Module,
    critic: nn.Module,
    wm_env: WorldModelEnv,
    cfg: ActorCriticPolicyLearnerCfg,
    device: str = "cpu",
  ):
    super().__init__(policy, wm_env, cfg, device)
    self.critic = critic
    if cfg.start_candidates < 1:
      raise ValueError("start_candidates must be positive")
    self.critic_optimizers = build_optimizers([critic], cfg.critic_lr, device=device)
    self._v_max = self.wm_env.max_step_reward / (1 - self.cfg.gamma)
    self.start_sampler = GradientStartSampler(device)

  @property
  def start_batch_size(self) -> int:
    return self.cfg.batch_size * self.cfg.start_candidates

  @torch.no_grad()
  def _select_starts(
    self, start: TensorDict
  ) -> tuple[TensorDict, torch.Tensor | None, torch.Tensor | None]:
    if self.cfg.start_candidates == 1:
      return super()._select_starts(start)
    values = self.critic(self.wm_env.reset(start)["critic"]).squeeze(-1)
    indices, importance, quantiles = self.start_sampler.sample(
      values, self.cfg.batch_size
    )
    return start[indices], importance, quantiles

  def _update_start_sampling(
    self, quantiles: torch.Tensor | None, norms: torch.Tensor
  ) -> None:
    if quantiles is not None:
      self.start_sampler.update(quantiles, norms)

  def _bootstrap(
    self, obs: TensorDict, survival: torch.Tensor, term_prob: torch.Tensor
  ) -> torch.Tensor:
    self.critic.requires_grad_(False)
    value = self.critic(obs["critic"]).clamp(max=self._v_max).squeeze(-1)
    alive = survival if self.cfg.survival_masking else 1.0 - term_prob
    return self.cfg.gamma**self.cfg.horizon * value * alive

  def _fit_critic(
    self, rollout: list[TensorDict], last_obs: TensorDict, importance: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    steps = torch.stack(rollout)
    with torch.no_grad():
      values = self.critic(steps["critic"])
      last_value = self.critic(last_obs["critic"])
    returns = gae_returns(
      values,
      last_value,
      steps["reward"].unsqueeze(-1),
      steps["done"].unsqueeze(-1),
      self.cfg.gamma,
      self.cfg.lam,
    ).clamp(max=self._v_max)
    obs, returns = steps["critic"].flatten(0, 1), returns.flatten(0, 1)
    weights = importance.expand(steps.shape).reshape(-1, 1)
    perm = torch.randperm(len(returns) // 4 * 4, device=returns.device)
    self.critic.requires_grad_(True)
    losses = []
    for _ in range(5):
      for idx in perm.view(4, -1):
        loss = (weights[idx] * (returns[idx] - self.critic(obs[idx])).pow(2)).mean()
        _optimize_step(
          self.critic_optimizers, loss, self.critic.parameters(), max_norm=1.0
        )
        losses.append(loss.detach())
    return {"value_function": torch.stack(losses).mean()}

  def _graph_state(self) -> list[torch.Tensor]:
    return super()._graph_state() + graph_state(
      [self.critic, self.start_sampler], self.critic_optimizers
    )
