import gc

import pytest
import torch
import torch.nn as nn
from tensordict import TensorDict

from supermimic.learners.learner_utils import (
  CapturedUpdate,
  _optimize_step,
  build_optimizers,
)
from supermimic.models import build_mlp


def _ids(params) -> list[int]:
  return [id(p) for p in params]


def test_muon_steps_the_hidden_matrices_and_adam_the_rest():
  torch.manual_seed(0)
  mlp = build_mlp(5, (8, 8, 8), 3)
  linears = [m for m in mlp if isinstance(m, nn.Linear)]
  hidden = [linears[1].weight, linears[2].weight]
  adam, muon = build_optimizers([mlp], 1e-3)
  assert isinstance(muon, torch.optim.Muon)
  assert _ids(muon.param_groups[0]["params"]) == _ids(hidden)
  rest = [p for p in mlp.parameters() if id(p) not in _ids(hidden)]
  assert _ids(adam.param_groups[0]["params"]) == _ids(rest)
  before = [p.detach().clone() for p in mlp.parameters()]
  _optimize_step([adam, muon], mlp(torch.randn(4, 5)).square().mean())
  for param, old in zip(mlp.parameters(), before, strict=True):
    assert not torch.equal(param, old)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph lifetime")
def test_capture_pool_lifetime_follows_training_session():
  @torch.no_grad()
  def session():
    model = nn.Linear(2, 1, device="cuda:0")
    update = CapturedUpdate(
      lambda inputs: {"value": model(inputs["x"])},
      lambda: list(model.parameters()),
      warmup=1,
      owner=model,
    )
    batch = TensorDict({"x": torch.ones(2, 2, device="cuda:0")}, batch_size=[2])
    expected = model(batch["x"])
    update(batch)
    result = update(batch)["value"]
    torch.testing.assert_close(result, expected)
    return result

  retained_outputs = []
  for _ in range(3):
    retained_outputs.append(session())
    gc.collect()
  assert all(value.isfinite().all() for value in retained_outputs)
