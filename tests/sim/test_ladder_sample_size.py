from __future__ import annotations

import json

import pytest

from mapgen.report import site
from mapgen.sim import movementexam
from mapgen.sim.curriculum import movement_stage
from mapgen.sim.level0env import Level0Config, walking_policy
from mapgen.sim.micromaps import micro_map


def _ladder(*keys: str, reached: bool = True) -> dict[str, object]:
    return {
        "kind": "ladder",
        "ladders": list(keys),
        "reached": reached,
        "time": 5.0,
        "fell": False,
        "fall_lost": 0.0,
        "start_distance": 100.0,
        "final_distance": 1.0,
        "closest_distance": 1.0,
    }


def test_one_held_out_ladder_is_a_too_small_sample_and_two_are_not() -> None:
    one = movementexam.scores([_ladder("cs:1/2"), _ladder("cs:1/2")])
    two = movementexam.scores([_ladder("cs:1/2"), _ladder("cs:3/4")])
    assert (one["ladders_distinct"], one["ladder_small_sample"]) == (1.0, 1.0)
    assert (two["ladders_distinct"], two["ladder_small_sample"]) == (2.0, 0.0)


def test_ladders_are_counted_once_each_per_map() -> None:
    out = movementexam.scores(
        [_ladder("cs:1/2"), _ladder("cs:1/2", "cs:3/4"), _ladder("sac:1/2"), _ladder("micro:5/6")]
    )
    assert (out["ladders_cs"], out["ladders_sac"], out["ladders_micro"], out["ladders_distinct"]) == (
        2.0,
        1.0,
        1.0,
        4.0,
    )


def test_an_exam_without_ladder_episodes_has_no_ladder_counts() -> None:
    flat = {**_ladder(), "kind": "flat"}
    flat.pop("ladders")
    out = movementexam.scores([flat])
    assert not [k for k in out if k.startswith("ladder")]


def test_a_too_small_sample_marks_the_ladder_rules_and_keeps_their_verdict() -> None:
    stage = movement_stage(ladder_training=True)

    def exam(small: float) -> dict[str, object]:
        policy = {"episodes_ladder": 80.0, "reach_rate_ladder": 0.5, "ladder_small_sample": small}
        return {"holdout": {"policy": policy, "scripted": {"reach_rate_ladder": 1.0}, "spread": {}}}

    marked = [r for r in stage.rule_results(exam(1.0), None) if r["metric"].endswith("_ladder")]
    clear = [r for r in stage.rule_results(exam(0.0), None) if r["metric"].endswith("_ladder")]
    judged = [r for r in marked if r["status"] == "measured"]
    assert judged
    assert all(r.get("small_sample") for r in judged)
    assert not any("small_sample" in r for r in clear)
    assert [r["ok"] for r in marked if r["status"] == "measured"] == [
        r["ok"] for r in clear if r["status"] == "measured"
    ]


def test_the_ladder_keys_name_each_ladder_the_route_crosses_once() -> None:
    region = micro_map("ladder", 2, 0)
    top = next(a for (a, b), kind in region.edge_kinds.items() if kind == "ladder")
    other = next(b for (a, b), kind in region.edge_kinds.items() if kind == "ladder" and a == top)
    there_and_back = movementexam.ladder_keys(region, [top, other, top])
    assert len(there_and_back) == 1
    assert movementexam.ladder_keys(region, [other, top]) == there_and_back
    assert movementexam.ladder_keys(region, [top]) == []


@pytest.mark.parametrize("seed", [0])
def test_played_ladder_episodes_count_their_ladders_the_same_on_two_runs(seed: int) -> None:
    config = Level0Config(
        stage=movement_stage(True).stage,
        ladder_training=True,
        fixed_maps=(micro_map("ladder", 2, 0), micro_map("ladder", 2, 1)),
        batch=16,
        goal_ranges=True,
    )
    first = movementexam.scores(movementexam.play(walking_policy, config, seed))
    second = movementexam.scores(movementexam.play(walking_policy, config, seed))
    assert json.dumps(first) == json.dumps(second)
    assert first["ladders_distinct"] >= 1.0


def test_the_report_says_when_a_rule_rests_on_too_few_ladders() -> None:
    base = {"ok": True, "tie": False}
    assert "too small a sample" in site._verdict_text({**base, "small_sample": True})
    assert "too small a sample" not in site._verdict_text(base)
