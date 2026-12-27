"""Consolidated micro-tests: training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import serialization

from mapgen.report import site
from mapgen.sim import level2stage
from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL0_STAGE, ExamRule, StageDeclaration, StageMetric
from mapgen.sim.features import CurriculumStage
from mapgen.sim.jaxcache import drain_compiles
from mapgen.sim.level2env import RewardWeights
from mapgen.sim.level2memory import MEMBER_SCORES, ROUND_SCORES
from mapgen.sim.overfit import overfit_gaps
from mapgen.sim.trainer import level0_checkpoint

# --- test_compile_count ---


def test_a_new_program_is_counted_once_and_a_second_call_compiles_nothing() -> None:

    def counted_program(x: jax.Array) -> jax.Array:
        return x * 3 + 1

    fn = jax.jit(counted_program)
    x = jnp.ones(5)
    drain_compiles()
    fn(x)
    first = drain_compiles()
    fn(x)
    second = drain_compiles()
    assert first["compiled"] == {"jit(counted_program)": 1}
    assert first["compiles"] == 1
    assert second == {}


def test_a_new_input_shape_is_a_second_compile() -> None:
    fn = jax.jit(lambda x: x - 2)
    four, six = (jnp.ones(4), jnp.ones(6))
    fn(four)
    drain_compiles()
    fn(six)
    assert drain_compiles()["compiles"] == 1


def test_the_run_page_lists_the_timing_lines_that_compiled(tmp_path: Path) -> None:
    lines = [
        {"step": 3, "time": 1.0, "compiles": 2, "compile_seconds": 1.5, "compiled": {"jit(a)": 2}},
        {"step": 6, "time": 2.0},
        {"step": 9, "time": 3.0, "compiles": 1, "compile_seconds": 0.5, "compiled": {"jit(<b>)": 1}},
        {"phase": "setup", "step": 9, "time": 4.0},
    ]
    (tmp_path / "timing.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + '\n{"step": 1', encoding="utf-8")
    assert site.compiles(tmp_path) == [(3, 2, 1.5, {"jit(a)": 2}), (9, 1, 0.5, {"jit(<b>)": 1})]
    table = site._compile_table(tmp_path)
    assert "jit(a) x2" in table
    assert "jit(&lt;b&gt;) x1" in table


# --- test_level0_checkpoint ---


def test_a_head_stage_checkpoint_gives_the_level0_parameters_alone() -> None:
    level0 = {"Dense_0": {"kernel": np.arange(6, dtype=np.float32).reshape(2, 3)}}
    data = bytes(serialization.to_bytes({"params": {"level0": level0, "throw": {"w": np.ones(2, np.float32)}}}))
    out = serialization.msgpack_restore(level0_checkpoint(data))
    assert set(out) == {"params"}
    assert np.array_equal(out["params"]["Dense_0"]["kernel"], level0["Dense_0"]["kernel"])


def test_a_plain_level0_checkpoint_is_returned_as_it_is() -> None:
    data = bytes(serialization.to_bytes({"params": {"Dense_0": {"kernel": np.zeros((2, 3), np.float32)}}}))
    assert level0_checkpoint(data) == data


# --- test_level2_discount ---

D = level2stage.DISCOUNT_PER_SECOND

EVERY = level2stage.SECOND_TICKS

SECOND = EVERY * TICK


def test_the_rows_of_a_play_in_one_call_are_discounted_by_the_time_between_decisions() -> None:
    """Five seconds, the last one cut in half. Decisions at seconds 0, 2 and 4; the first bot kills at seconds 1, 3
    and 4, each worth 1. The values are 0 and lambda is 1, so the targets are the discounted returns."""
    brought = {name: jnp.zeros((1, 5), jnp.int32) for name in ROUND_SCORES}
    brought |= {name: jnp.zeros((1, 5, 2), jnp.int32) for name in MEMBER_SCORES}
    brought["member_kills"] = brought["member_kills"].at[0, jnp.asarray([1, 3, 4]), 0].set(1)
    _, target, _ = level2stage._learned_rows(
        brought,
        jnp.zeros((1, 5, 2), jnp.int32),
        jnp.asarray([[True, False, True, False, True]]),
        jnp.zeros((1, 5, 2), jnp.float32),
        (jnp.int32(0), jnp.int32(4 * EVERY + EVERY // 2)),
        jnp.zeros(1),
        (jnp.float32(0.0), jnp.float32(1.0)),
        players=(0, 1),
        defends=False,
        weights=RewardWeights(life=1.0),
        every=EVERY,
        objectives=1,
    )
    last = 1.0
    middle = 1.0 + D ** (2 * SECOND) * last
    first = 1.0 + D ** (2 * SECOND) * middle
    np.testing.assert_allclose(np.asarray(target)[0, [0, 2, 4], 0], [first, middle, last], rtol=1e-06)


# --- test_overfit ---


def test_gap_is_positive_when_held_out_maps_do_worse() -> None:
    training = {"reach_rate_ladder": 0.9, "fall_rate_ladder": 0.1, "reach_rate": 0.8, "fall_rate": 0.0}
    holdout = {"reach_rate_ladder": 0.6, "fall_rate_ladder": 0.3, "reach_rate": 0.7, "fall_rate": 0.0}
    gaps = overfit_gaps(training, holdout)
    assert gaps["ladder"]["reach_rate_gap"] == 0.3
    assert gaps["ladder"]["fall_rate_gap"] == 0.2
    assert gaps["all"]["reach_rate_gap"] == 0.1
    assert gaps["ladder"]["reach_rate_training"] == 0.9
    assert gaps["ladder"]["reach_rate_holdout"] == 0.6


def test_gap_is_negative_when_held_out_maps_do_better() -> None:
    gaps = overfit_gaps(
        {"reach_rate_drop": 0.5, "fall_rate_drop": 0.4}, {"reach_rate_drop": 0.75, "fall_rate_drop": 0.1}
    )
    assert gaps["drop"]["reach_rate_gap"] == -0.25
    assert gaps["drop"]["fall_rate_gap"] == -0.3


def test_a_kind_one_split_never_played_has_no_gap() -> None:
    gaps = overfit_gaps({"reach_rate_stairs": 0.5}, {})
    assert gaps["stairs"]["reach_rate_gap"] is None
    assert gaps["stairs"]["reach_rate_holdout"] is None
    assert gaps["ladder"]["reach_rate_gap"] is None


# --- test_rate_tie_band ---


def _stage(metric: str, better: Literal["lower", "higher"]) -> StageDeclaration:
    return StageDeclaration(
        CurriculumStage(name="s", features=LEVEL0_STAGE.features),
        0,
        (StageMetric(metric, metric, better),),
        (ExamRule(metric, "scripted", 0.0, count_key="episodes"),),
        (),
    )


def _exam(metric: str, policy: float, scripted: float, count: int) -> dict[str, dict[str, dict[str, float]]]:
    return {
        "holdout": {
            "policy": {metric: round(policy, 4), "episodes": float(count)},
            "scripted": {metric: round(scripted, 4)},
            "spread": {},
        }
    }


@pytest.mark.parametrize("count", [50, 53, 55, 56, 60, 77])
@pytest.mark.parametrize(
    ("metric", "better", "ref", "sign"),
    [("reach_rate_flat", "higher", 1.0, -1), ("fall_rate", "lower", 0.0, 1), ("hit_rate", "higher", 1.0, -1)],
)
def test_one_or_two_missed_episodes_are_not_measured_and_ten_fail(
    count: int, metric: str, better: Literal["lower", "higher"], ref: float, sign: int
) -> None:
    stage = _stage(metric, better)
    for misses in (1, 2):
        (result,) = stage.rule_results(_exam(metric, ref + misses * sign / count, ref, count), None)
        assert result["status"] == "not_measured"
    (many,) = stage.rule_results(_exam(metric, ref + 10 * sign / count, ref, count), None)
    assert many["status"] == "measured"
    assert many["ok"] is False
