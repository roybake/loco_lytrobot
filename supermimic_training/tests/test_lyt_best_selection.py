from concurrent.futures import Future
from pathlib import Path

from supermimic.tasks.lyt.runner import LytRunner

GOOD = {
  "gait/survived": 1.0,
  "gait/max_short_fraction": 0.1,
  "gait/min_stride_m": 0.5,
  "gait/max_steps_per_s": 2.0,
  "gait/lead_gain": 0.2,
}
BAD = GOOD | {"gait/max_short_fraction": 1.0, "gait/min_stride_m": 0.1}


def make_runner():
  runner = object.__new__(LytRunner)
  runner.gait_job = None
  runner.gait_qualified = False
  runner.best_score = None
  runner.output = Path("/nonexistent")
  runner.promoted = []
  runner.promote = lambda source, name: runner.promoted.append((str(source), name))
  return runner


def submit(runner, gait, score, iteration):
  future = Future()
  future.set_result(gait)
  runner.gait_job = dict(
    future=future, path=f"candidate-{iteration}", score=score, iteration=iteration
  )
  return runner.poll_gait()


def test_best_tracks_return_until_a_gait_qualifies():
  runner = make_runner()
  submit(runner, BAD, 10.0, 1)
  submit(runner, BAD, 8.0, 2)
  submit(runner, BAD, 12.0, 3)
  assert [name for _, name in runner.promoted] == ["best", "best"]
  assert runner.best_score == 12.0
  assert not runner.gait_qualified


def test_first_qualified_checkpoint_replaces_a_higher_return_unqualified_best():
  runner = make_runner()
  submit(runner, BAD, 50.0, 1)
  submit(runner, GOOD, 20.0, 2)
  assert runner.gait_qualified
  assert runner.best_score == 20.0
  assert runner.promoted[-1] == ("candidate-2", "best")


def test_after_qualifying_only_better_qualified_checkpoints_are_promoted():
  runner = make_runner()
  submit(runner, GOOD, 20.0, 1)
  count = len(runner.promoted)
  submit(runner, BAD, 99.0, 2)
  submit(runner, GOOD, 15.0, 3)
  assert len(runner.promoted) == count
  assert runner.best_score == 20.0
  submit(runner, GOOD, 25.0, 4)
  assert runner.promoted[-1] == ("candidate-4", "best")
  assert runner.best_score == 25.0


def test_a_failed_gait_check_does_not_crash_promotion():
  runner = make_runner()
  future = Future()
  future.set_exception(RuntimeError("boom"))
  runner.gait_job = dict(future=future, path="candidate-1", score=5.0, iteration=1)
  assert runner.poll_gait() == {}
  assert runner.gait_job is None
