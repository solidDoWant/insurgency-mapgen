"""The pickup check of level 0: reported per stage, and failed by a policy that ignores the pickup order."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import numpy as np

from mapgen.sim import pickupexam
from mapgen.sim.level0env import Level0Config, scripted_policy

STAGES_NAMED = ["movement", "turn", "static-fire", "track", "aim", "move-and-shoot"]
TRAINING = Level0Config(guns="full", episode_seconds=6.0, map_seeds=2)
BATCH = 8


def _follows_the_order(obs: Any, key: jax.Array) -> Any:
    """A policy of its own that carries out the pickup order (not the exam's own reference object)."""
    return pickupexam.following_policy(obs, key)


def _report(policy: Any) -> dict[str, Any]:
    return pickupexam.run(policy, training=TRAINING, batch=BATCH)


def test_the_stages_are_those_whose_orders_can_carry_a_pickup() -> None:
    assert list(pickupexam.STAGES) == STAGES_NAMED


def test_the_report_has_the_success_rate_and_time_to_pick_up_for_each_stage() -> None:
    report = _report(_follows_the_order)
    for who in ("policy", "benchmark"):
        assert sorted(report["results"][who]) == sorted(pickupexam.STAGES)
        for scores in report["results"][who].values():
            assert sorted(scores) == ["seconds_to_pickup", "success_rate"]


def test_a_policy_that_follows_the_pickup_order_picks_up_the_item_and_passes() -> None:
    report = _report(_follows_the_order)
    for stage in pickupexam.STAGES:
        scores = report["results"]["policy"][stage]
        assert scores["success_rate"] >= 0.75
        assert scores["seconds_to_pickup"] < 5.0
    assert report["passed"] is True


def test_a_policy_that_ignores_the_pickup_order_fails_every_stage() -> None:
    report = _report(scripted_policy)
    assert report["passed"] is False
    assert report["near_benchmark"] == dict.fromkeys(pickupexam.STAGES, False)
    for stage in pickupexam.STAGES:
        assert report["results"]["policy"][stage]["success_rate"] == 0.0


def test_the_same_inputs_give_the_same_bytes(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = pickupexam.write(_report(_follows_the_order), tmp_path / "a")
    second = pickupexam.write(_report(_follows_the_order), tmp_path / "b")
    assert first.read_bytes() == second.read_bytes()
    document = json.loads(first.read_bytes())
    assert document["schema"] == "pickup_exam"
    assert document["schema_version"] == pickupexam.SCHEMA_VERSION


def test_an_item_after_the_search_limit_is_not_a_success() -> None:
    config = replace(pickupexam.stage_config(TRAINING, "movement", BATCH), pickup_search=0.0)
    scores = pickupexam.stage_scores(_follows_the_order, config, 1)
    assert scores["success_rate"] == 0.0
    assert np.isclose(scores["seconds_to_pickup"], 0.0)
