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
    "bc_steps": 10,
    "bc_episodes": 4,
    "bc_batch": 32,
    "ppo_iterations": 10,
    "rollout_episodes": 4,
    "ppo_epochs": 4,
    "episode_seconds": 1.0,
    "checkpoint_every": 10,
    "log_every": 1,
    "exam_episodes": 4,
}
# The first epoch starts from the rollout's own policy: its KL is zero up to float32 rounding (the rollout and
# the update compute the log-probabilities in batches of different shapes, about 1e-9 here). One epoch's update
# moves it to about 1e-4, so a target between the two stops every update after its first epoch.
TINY_KL = 1e-6


def _run(base: Path, name: str, **settings: Any) -> tuple[Path, list[dict[str, Any]]]:
    folder = base / name
    folder.mkdir()
    (folder / "config.yaml").write_text(json.dumps({**BASE, **settings}), encoding="utf-8")
    trainer.train(folder)
    lines = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    return folder, [line for line in lines if line["phase"] == "ppo"]


def _largest_difference(first: Path, second: Path) -> float:
    a, b = trainer.Trainer(first).load_params(11), trainer.Trainer(second).load_params(11)
    return max(
        float(np.max(np.abs(np.asarray(x) - np.asarray(y))))
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)
    )


def test_without_a_kl_target_every_epoch_updates(tmp_path: Path) -> None:
    _, lines = _run(tmp_path, "run", ppo_iterations=2)
    assert [line["epochs"] for line in lines] == [4.0, 4.0]


def test_an_update_stops_once_the_kl_passes_the_target(tmp_path: Path) -> None:
    _, lines = _run(tmp_path, "run", ppo_iterations=2, target_kl=TINY_KL)
    assert [line["epochs"] for line in lines] == [1.0, 1.0]
    assert all(line["kl"] > TINY_KL for line in lines)


def test_a_stopped_update_leaves_the_parameters_of_its_last_epoch(tmp_path: Path) -> None:
    stopped, _ = _run(tmp_path, "stopped", ppo_iterations=1, target_kl=TINY_KL)
    one_epoch, _ = _run(tmp_path, "one", ppo_iterations=1, ppo_epochs=1)
    four_epochs, _ = _run(tmp_path, "four", ppo_iterations=1)
    # A one-epoch scan and a stopped four-epoch scan compile to different programs, which may round the last bit
    # of a parameter apart; one epoch's update is many orders of magnitude larger.
    assert _largest_difference(stopped, one_epoch) <= 1e-8
    assert _largest_difference(stopped, four_epochs) > 1e-6


def test_the_learning_rate_falls_linearly_and_then_holds(tmp_path: Path) -> None:
    _, lines = _run(tmp_path, "run", ppo_learning_rate=4e-4, ppo_lr_decay_iterations=8, ppo_lr_final_fraction=0.25)
    # The line of step N is the PPO iteration N - bc_steps - 1, counted from 0.
    # The log rounds to six decimal places.
    rates = {line["step"] - 11: line["learning_rate"] for line in lines}
    assert rates[0] == pytest.approx(4e-4, abs=1e-6)
    assert rates[4] == pytest.approx(4e-4 * (1 - 0.75 * 4 / 8), abs=1e-6)
    assert rates[7] == pytest.approx(4e-4 * (1 - 0.75 * 7 / 8), abs=1e-6)
    assert rates[8] == pytest.approx(1e-4, abs=1e-6)
    assert rates[9] == pytest.approx(1e-4, abs=1e-6)


def test_without_decay_the_learning_rate_is_constant(tmp_path: Path) -> None:
    _, lines = _run(tmp_path, "run", ppo_learning_rate=4e-4)
    assert all(line["learning_rate"] == pytest.approx(4e-4, abs=1e-6) for line in lines)


def test_value_clipping_raises_the_value_loss_once_the_value_moves(tmp_path: Path) -> None:
    # Both runs make the same first update (the value starts at the rollout's value); in the second epoch the
    # clipped loss is the larger of the plain and the clipped error.
    _, plain = _run(tmp_path, "plain", ppo_iterations=1, ppo_epochs=2)
    _, clipped = _run(tmp_path, "clipped", ppo_iterations=1, ppo_epochs=2, value_clip=1e-9)
    assert clipped[0]["value_loss"] > plain[0]["value_loss"]


def test_a_run_with_every_guard_gives_the_same_bytes_twice(tmp_path: Path) -> None:
    guards = {"target_kl": 0.001, "ppo_lr_decay_iterations": 5, "value_clip": 0.05}
    first, _ = _run(tmp_path, "first", **guards)
    second, _ = _run(tmp_path, "second", **guards)
    for name in ("metrics.jsonl", "exams.json", "checkpoints/step-00000020.msgpack"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
