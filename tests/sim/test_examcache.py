from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.sim import movementstage
from mapgen.sim.examcache import SHARED_LIMIT, ScriptedReference, clear_shared_scores, context_digest
from mapgen.sim.level0env import Level0Config
from mapgen.sim.micromaps import MicroMap
from mapgen.sim.trainer import TrainConfig, Trainer


def test_scripted_scores_are_computed_once_per_split() -> None:
    calls: list[str] = []
    cache = ScriptedReference()

    def compute(split: str) -> dict[str, float]:
        calls.append(split)
        return {"return": float(len(calls))}

    first = cache.get("holdout", compute, "holdout")
    again = cache.get("holdout", compute, "holdout")
    other = cache.get("training", compute, "training")
    assert calls == ["holdout", "training"]
    assert first == again == {"return": 1.0}
    assert other == {"return": 2.0}


def test_a_caller_changing_the_scores_does_not_change_the_cache() -> None:
    cache = ScriptedReference()
    scores = cache.get("holdout", lambda: {"return": 1.0})
    scores["return"] = 99.0
    assert cache.get("holdout", lambda: {"return": 5.0}) == {"return": 1.0}


def test_each_cache_computes_its_own_scores() -> None:
    assert ScriptedReference().get("holdout", lambda: {"a": 1}) == {"a": 1}
    assert ScriptedReference().get("holdout", lambda: {"a": 2}) == {"a": 2}


def _counting() -> tuple[list[int], Callable[[], dict[str, float]]]:
    calls: list[int] = []

    def compute() -> dict[str, float]:
        calls.append(1)
        return {"return": float(len(calls))}

    return calls, compute


def test_a_stage_built_again_with_the_same_setup_reuses_the_scripted_scores() -> None:
    calls, compute = _counting()
    context = (TrainConfig(seed=901), Level0Config(region_seed=901))
    first = ScriptedReference().get("holdout", compute, context=context)
    again = ScriptedReference().get("holdout", compute, context=(TrainConfig(seed=901), Level0Config(region_seed=901)))
    assert calls == [1]
    assert first == again == {"return": 1.0}


def _region(z: float) -> MicroMap:
    centers = np.array([[0.0, 0.0, 0.0], [64.0, 0.0, z]])
    return MicroMap(shape="corridor", size=2, seed=0, centers=centers, neighbors=((1,), (0,)))


# Each pair differs in one field that changes what the scripted controller plays, including a field left out of
# the dataclass's own equality (the fixed maps) and an array inside one.
_DIFFERENT_SETUPS = [
    pytest.param((TrainConfig(seed=902),), (TrainConfig(seed=902, exam_episodes=8),), id="exam-episodes"),
    pytest.param((TrainConfig(seed=903),), (TrainConfig(seed=903, rays=8),), id="train-rays"),
    pytest.param((Level0Config(region_seed=904),), (Level0Config(region_seed=904, rays=8),), id="env-rays"),
    pytest.param(
        (Level0Config(region_seed=905),), (Level0Config(region_seed=905, urgency_value=0.5),), id="exam-urgency"
    ),
    pytest.param(
        (Level0Config(region_seed=906, fixed_maps=(_region(0.0),)),),
        (Level0Config(region_seed=906, fixed_maps=(_region(8.0),)),),
        id="fixed-map-heights",
    ),
]


@pytest.mark.parametrize(("one", "other"), _DIFFERENT_SETUPS)
def test_setups_that_differ_in_one_field_never_share_scripted_scores(
    one: tuple[object, ...], other: tuple[object, ...]
) -> None:
    calls, compute = _counting()
    first = ScriptedReference().get("training", compute, context=one)
    second = ScriptedReference().get("training", compute, context=other)
    assert calls == [1, 1]
    assert (first, second) == ({"return": 1.0}, {"return": 2.0})


def test_the_split_and_the_arguments_are_part_of_the_shared_key() -> None:
    calls: list[tuple[bool, int]] = []

    def compute(holdout: bool, seed: int) -> dict[str, float]:
        calls.append((holdout, seed))
        return {"seed": float(seed)}

    context = (TrainConfig(seed=907),)
    ScriptedReference().get("training", compute, False, 7, context=context)
    ScriptedReference().get("holdout", compute, False, 7, context=context)
    ScriptedReference().get("training", compute, False, 8, context=context)
    assert calls == [(False, 7), (False, 7), (False, 8)]


def test_a_context_the_digest_cannot_read_is_never_shared() -> None:
    calls, compute = _counting()
    ScriptedReference().get("training", compute, context=(object(),))
    ScriptedReference().get("training", compute, context=(object(),))
    assert calls == [1, 1]
    local = lambda: None  # noqa: E731 - a closure-free lambda still has no stable name
    assert context_digest(local) is None


def test_the_shared_scores_hold_at_most_the_limit() -> None:
    calls, compute = _counting()
    for n in range(SHARED_LIMIT + 1):
        ScriptedReference().get("training", compute, context=("bound", n))
    assert len(calls) == SHARED_LIMIT + 1
    ScriptedReference().get("training", compute, context=("bound", SHARED_LIMIT))
    assert len(calls) == SHARED_LIMIT + 1
    ScriptedReference().get("training", compute, context=("bound", 0))
    assert len(calls) == SHARED_LIMIT + 2


def test_clearing_the_memo_makes_the_next_exam_play_again() -> None:
    calls, compute = _counting()
    context = (TrainConfig(seed=908),)
    ScriptedReference().get("training", compute, context=context)
    clear_shared_scores()
    ScriptedReference().get("training", compute, context=context)
    assert calls == [1, 1]


_LEFT_BY_AN_EARLIER_TEST = (TrainConfig(seed=909),)


# The pair stays on one worker and in file order: the first fills the memo, the second must not see it.
@pytest.mark.xdist_group("examcache_memo")
def test_a_test_leaves_scores_in_the_memo() -> None:
    calls, compute = _counting()
    ScriptedReference().get("training", compute, context=_LEFT_BY_AN_EARLIER_TEST)
    assert calls == [1]


@pytest.mark.xdist_group("examcache_memo")
def test_the_next_test_does_not_see_an_earlier_tests_scores() -> None:
    calls, compute = _counting()
    ScriptedReference().get("training", compute, context=_LEFT_BY_AN_EARLIER_TEST)
    assert calls == [1]


def test_regions_sampled_or_not_give_the_same_key() -> None:
    config = Level0Config(region_seed=910)
    before = context_digest(config)
    config._regions[False] = ()
    assert before is not None
    assert context_digest(config) == before


_STAGE = TrainConfig(hidden=8, rollout_episodes=4, exam_episodes=2, episode_seconds=1.0, ppo_iterations=2, ppo_epochs=1)


def _scripted_bytes(env: movementstage.MovementEnvironment, state: Any) -> bytes:
    # A fresh per-environment cache, as a stage built again starts with: only the process memo can skip the play.
    env.trainer._scripted = ScriptedReference()
    entry, _replay = env.trainer._exam(state, [])
    return json.dumps({split: entry[split]["scripted"] for split in ("training", "holdout")}, sort_keys=True).encode()


def test_a_real_stage_gives_the_same_scripted_bytes_from_the_memo_and_from_two_plays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plays: list[bool] = []
    original = Trainer._scripted_scores

    def counted(self: Trainer, holdout: bool) -> dict[str, Any]:
        plays.append(holdout)
        return original(self, holdout)

    monkeypatch.setattr(Trainer, "_scripted_scores", counted)
    env = movementstage.MovementEnvironment(_STAGE, tmp_path)
    state = env.start(None)
    played = _scripted_bytes(env, state)
    assert plays == [False, True]
    from_memo = _scripted_bytes(env, state)
    assert plays == [False, True]
    clear_shared_scores()
    played_again = _scripted_bytes(env, state)
    assert plays == [False, True, False, True]
    assert from_memo == played
    assert played_again == played


def test_only_the_movement_stage_exam_reports_overfit_gaps(tmp_path: Path) -> None:
    from mapgen.sim.aimstage import AimEnvironment  # noqa: PLC0415

    movement = movementstage.MovementEnvironment(_STAGE, tmp_path)
    entry, _ = movement.trainer._exam(movement.start(None), [])
    assert set(entry["overfit"]) >= {"all", "flat"}
    assert entry["overfit"]["all"]["reach_rate_training"] == entry["training"]["policy"]["reach_rate"]
    assert entry["overfit"]["all"]["reach_rate_holdout"] == entry["holdout"]["policy"]["reach_rate"]

    aim = AimEnvironment(_STAGE.model_copy(update={"stage": "aim"}))
    aim_entry, _ = aim.trainer._exam(aim.start(None), [])
    assert "overfit" not in aim_entry
