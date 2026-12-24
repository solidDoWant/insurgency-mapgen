"""The "progress under fire" cell of the level-1 exam."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import networkx as nx
import pytest

from mapgen.sim.level1env import Level1Env, Observation
from mapgen.sim.level1exam import PROGRESS_KEY, Task, pass_rules
from mapgen.sim.level1policy import Level1Policy, ScriptedLevel1Policy
from mapgen.sim.level1progress import bootstrap_lower, progress_under_fire, rules
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.changed_policy import Changed
from tests.sim.test_level1trainer import LEVEL1, _sim, _tables

pytestmark = pytest.mark.xdist_group("level1trainer")

CONTRACT = replace(LEVEL1, contract=True, rounds=2, episode_seconds=2.0)


def test_the_bootstrap_lower_end_is_above_zero_only_for_a_real_gain() -> None:
    assert bootstrap_lower([0.2] * 10) == pytest.approx(0.2)
    assert bootstrap_lower([-1.0, 1.0] * 20) < 0.0
    assert bootstrap_lower([0.0] * 10) == 0.0
    assert bootstrap_lower([0.5, -0.1] * 20) == bootstrap_lower([0.5, -0.1] * 20)


def test_progress_must_rise_strictly_and_full_urgency_must_reach_the_benchmarks_done_rate() -> None:
    assert rules(1e-6, 0.5, 0.5) == {"progress_rises_with_urgency": True, "no_refusal_at_full_urgency": True}
    assert not rules(0.0, 0.5, 0.5)["progress_rises_with_urgency"]
    assert not rules(1e-6, 0.49, 0.5)["no_refusal_at_full_urgency"]


def _farthest(env: Level1Env, area: int) -> int:
    lengths = nx.single_source_dijkstra_path_length(env.sim_map.graph(), area, weight="distance")
    return max(sorted(lengths), key=lambda a: lengths[a])


def _hide_order(obs: Observation) -> Observation:
    return obs._replace(order_kind=None)


def _hurried(env: Level1Env, task: Task) -> Level1Policy:
    """Goes to X only at full urgency; otherwise walks away from it."""
    if task.urgency == 1.0:
        return ScriptedLevel1Policy(env, task.area)
    away = ScriptedLevel1Policy(env, _farthest(env, task.area))
    # The scripted policy plays a held order's goal, so the walk away hides the order from it.
    return Changed(away, before=_hide_order)


def _cell(policy: object, games: int = 4) -> dict[str, Any]:
    return progress_under_fire(
        policy,  # type: ignore[arg-type]
        [_sim()],
        CONTRACT,
        settings=ROUND_SERVER,
        games=games,
        seed=11,
        tables_for=lambda _m: _tables(),
    )


def test_a_policy_that_hurries_only_at_full_urgency_passes_the_progress_rule() -> None:
    report = _cell(_hurried, games=12)
    assert report["progress_gain"]["pairs"] > 0
    assert report["urgency"]["1"]["progress"] > report["urgency"]["0"]["progress"]
    assert report["rules"]["progress_rises_with_urgency"]


def test_a_policy_that_ignores_urgency_gains_nothing_and_matches_the_benchmark() -> None:
    report = _cell(lambda env, task: ScriptedLevel1Policy(env, task.area))
    # The two urgencies play the same seeds, so a policy that ignores urgency gains exactly nothing.
    assert report["progress_gain"]["mean"] == 0.0
    assert not report["rules"]["progress_rises_with_urgency"]
    assert report["urgency"]["1"]["done_rate"] == report["benchmark"]["done_rate"]
    assert report["rules"]["no_refusal_at_full_urgency"]
    # The same policy gives the same bytes.
    assert json.dumps(report, sort_keys=True) == json.dumps(
        _cell(lambda env, task: ScriptedLevel1Policy(env, task.area)), sort_keys=True
    )


def test_the_exam_pass_rules_take_the_cells_rules_when_it_is_there() -> None:
    cell_rules = {"progress_rises_with_urgency": False, "no_refusal_at_full_urgency": True}
    skill = {"win_rate": 0.9, "wilson_lower": 0.8, "exchange_ratio": 2.0}
    cells = {
        k: dict.fromkeys(("low", "mid", "high", "mixed"), skill) for k in ("policy", "initial_policy", "benchmark")
    }
    report = {
        "cells": cells,
        "elo": {"checkpoint": 1200.0, "initial_policy": 1000.0},
        "sweeps": {"points": {}},
        "inference": {"p99_ms": 1.0},
    }
    assert "progress_rises_with_urgency" not in pass_rules(report, 2.0)
    got = pass_rules({**report, PROGRESS_KEY: {"rules": cell_rules}}, 2.0)
    assert {k: got[k] for k in cell_rules} == cell_rules
