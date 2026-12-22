"""The PPO stability guards of the level-0 trainer: KL early stop, learning-rate decay and value clipping."""

import json
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import trainer

BASE: dict[str, Any] = {
    "seed": 3,
    "hidden": 8,
    "ppo_iterations": 10,
    "rollout_episodes": 4,
    "ppo_epochs": 4,
    "episode_seconds": 1.0,
    "checkpoint_every": 10,
    "log_every": 1,
    "exam_episodes": 4,
    # A stage that pays for the goal and the time too, so the returns are not all 0: the value starts at 0, and with a
    # return of 0 everywhere every advantage is 0 and no update moves the policy.
    "stage": "movement",
}
# The first epoch starts from the rollout's own policy: its KL is zero up to float32 rounding (the rollout and
# the update compute the log-probabilities in batches of different shapes, about 1e-9 here). One epoch's update
# moves it to about 1e-4, so a target between the two stops every update after its first epoch.
TINY_KL = 1e-6

# The tests share trained runs through module state: keep them on one worker under `--dist loadgroup`.
pytestmark = pytest.mark.xdist_group("ppo-guards")


_RUNS: dict[str, tuple[Path, list[dict[str, Any]]]] = {}


def _shared(base: Path, **settings: Any) -> tuple[Path, list[dict[str, Any]]]:
    """A run with these settings, trained once for the module: runs are deterministic and tests only read them."""
    key = json.dumps(settings, sort_keys=True)
    if key not in _RUNS:
        _RUNS[key] = _run(base, f"shared-{len(_RUNS)}", **settings)
    return _RUNS[key]


def _run(base: Path, name: str, **settings: Any) -> tuple[Path, list[dict[str, Any]]]:
    folder = base / name
    folder.mkdir()
    (folder / "config.yaml").write_text(json.dumps({**BASE, **settings}), encoding="utf-8")
    trainer.train(folder)
    lines = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    return folder, [line for line in lines if line["phase"] == "ppo"]


def _largest_difference(first: Path, second: Path) -> float:
    a, b = trainer.Trainer(first).load_params(1), trainer.Trainer(second).load_params(1)
    return max(
        float(np.max(np.abs(np.asarray(x) - np.asarray(y))))
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)
    )


@pytest.fixture(scope="module")
def shared_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("shared")


def test_without_a_kl_target_every_epoch_updates(tmp_path: Path) -> None:
    _, lines = _run(tmp_path, "run", ppo_iterations=2)
    assert [line["epochs"] for line in lines] == [4.0, 4.0]


def test_an_update_stops_once_the_kl_passes_the_target(shared_dir: Path) -> None:
    _, lines = _shared(shared_dir, ppo_iterations=1, target_kl=TINY_KL)
    assert [line["epochs"] for line in lines] == [1.0]
    assert all(line["kl"] > TINY_KL for line in lines)


def test_a_stopped_update_leaves_the_parameters_of_its_last_epoch(tmp_path: Path, shared_dir: Path) -> None:
    stopped, _ = _shared(shared_dir, ppo_iterations=1, target_kl=TINY_KL)
    one_epoch, _ = _run(tmp_path, "one", ppo_iterations=1, ppo_epochs=1)
    four_epochs, _ = _run(tmp_path, "four", ppo_iterations=1)
    # A one-epoch scan and a stopped four-epoch scan compile to different programs, which may round the last bit
    # of a parameter apart; one epoch's update is many orders of magnitude larger.
    assert _largest_difference(stopped, one_epoch) <= 1e-8
    assert _largest_difference(stopped, four_epochs) > 1e-6


def test_the_learning_rate_falls_linearly_and_then_holds(tmp_path: Path) -> None:
    _, lines = _run(tmp_path, "run", ppo_learning_rate=4e-4, ppo_lr_decay_iterations=8, ppo_lr_final_fraction=0.25)
    # The line of step N is the PPO iteration N - 1, counted from 0.
    # The log rounds to six decimal places.
    rates = {line["step"] - 1: line["learning_rate"] for line in lines}
    assert rates[0] == pytest.approx(4e-4, abs=1e-6)
    assert rates[4] == pytest.approx(4e-4 * (1 - 0.75 * 4 / 8), abs=1e-6)
    assert rates[7] == pytest.approx(4e-4 * (1 - 0.75 * 7 / 8), abs=1e-6)
    assert rates[8] == pytest.approx(1e-4, abs=1e-6)
    assert rates[9] == pytest.approx(1e-4, abs=1e-6)


def test_without_decay_the_learning_rate_is_constant(tmp_path: Path) -> None:
    _, lines = _run(tmp_path, "run", ppo_learning_rate=4e-4, ppo_iterations=2)
    assert len(lines) == 2
    assert all(line["learning_rate"] == pytest.approx(4e-4, abs=1e-6) for line in lines)


def test_value_clipping_raises_the_value_loss_once_the_value_moves(tmp_path: Path) -> None:
    # Both runs make the same first update (the value starts at the rollout's value); in the second epoch the
    # clipped loss is the larger of the plain and the clipped error.
    _, plain = _run(tmp_path, "plain", ppo_iterations=1, ppo_epochs=2)
    _, clipped = _run(tmp_path, "clipped", ppo_iterations=1, ppo_epochs=2, value_clip=1e-9)
    assert clipped[0]["value_loss"] > plain[0]["value_loss"]


def test_a_run_with_every_guard_gives_the_same_bytes_twice(tmp_path: Path) -> None:
    guards = {"target_kl": 0.001, "ppo_lr_decay_iterations": 5, "value_clip": 0.05, "ppo_iterations": 6}
    first, _ = _run(tmp_path, "first", **guards)
    second, _ = _run(tmp_path, "second", **guards)
    checkpoints = sorted(p.name for p in (first / "checkpoints").iterdir())
    assert checkpoints
    assert checkpoints == sorted(p.name for p in (second / "checkpoints").iterdir())
    for name in ("metrics.jsonl", "exams.json", *(f"checkpoints/{c}" for c in checkpoints)):
        assert (first / name).read_bytes() == (second / name).read_bytes()
