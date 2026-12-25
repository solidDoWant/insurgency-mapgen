"""The charge stage and its exam cell: the scripted bot passes. The bots that fail are in
`tests/sim/test_level1_charge_exam_fails.py`."""

from __future__ import annotations

import functools
import json
from dataclasses import replace
from typing import Any

import numpy as np

from mapgen.sim import explosives
from mapgen.sim.curriculum import LEVEL1_CHARGES
from mapgen.sim.explosive_use import C4
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.hullfield import build_field
from mapgen.sim.jaxbatch import peek
from mapgen.sim.level1chargeexam import charge_orders, rules
from mapgen.sim.level1env import Level1Config, Level1Env
from mapgen.sim.level1exam import group_inputs, scripted_benchmark
from mapgen.sim.map import SimMap
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.test_hull_clip import _box_mesh
from tests.sim.test_level1_charges import _line_map
from tests.sim.test_level1env import _region_map, _tables

# A floor under `_line_map`, which is 4000 units long.
FLOOR = (-300.0, -150.0, -16.0, 3900.0, 150.0, 0.0)


@functools.cache
def _line_world() -> SimMap:
    """A straight line of areas, far longer than the blast of a charge is wide, with a floor for a thrown charge to lie
    on. The fixture map is no place for this exam: all of it lies within one blast, so no bot there can set off a charge
    and live."""
    field = build_field(_box_mesh([FLOOR]), np.asarray([-400.0, -250.0, 4000.0, 250.0]), (-200.0, 500.0))
    return replace(_line_map(sees=True), hull_field=field)


@functools.cache
def _line_tables() -> ExplosiveTables:
    return explosives.build_tables(_line_world(), _box_mesh([FLOOR]))


def _stage_config(**kw: Any) -> Level1Config:
    kw = {"learners": 2, "opponents_count": 2, "rounds": 4, "area_rows": 6, "live_grenades": True, **kw}
    return Level1Config(stage=LEVEL1_CHARGES.stage, heads=True, contract=True, fire_rows=True, **kw)


def test_every_kit_holds_one_charge_and_no_other_explosive() -> None:
    env = Level1Env(_region_map(), _stage_config(), 3, explosive_tables=_tables())
    held = np.asarray(peek(env.batch.state, "explosive_count"))
    assert (held[..., C4] == 1).all()
    assert held.sum() == held[..., C4].sum()


def test_half_of_the_setups_are_about_a_cache_and_the_others_order_the_charge() -> None:
    tasks = [group_inputs([_region_map()], _stage_config(), g, 3)[1] for g in range(200)]
    ordered = [t for t in tasks if not t[0].cache]
    assert 70 <= len(ordered) <= 130
    assert all(t[0].utility_kind == "c4" and t[0].utility_area == t[0].area == t[1].area for t in ordered)


def charge_exam(policy: Any, **kw: Any) -> dict[str, Any]:
    report = charge_orders(
        policy,
        [_line_world()],
        _stage_config(**kw),
        settings=ROUND_SERVER,
        games=16,
        seed=5,
        tables_for=lambda _sim: _line_tables(),
    )
    print(json.dumps(report))
    return report


def test_the_scripted_bot_passes_the_charge_exam() -> None:
    assert all(charge_exam(scripted_benchmark)["rules"].values())


def test_the_fixed_bars_fail_a_policy_that_equals_a_benchmark_that_does_nothing() -> None:
    idle = {case: {"done_rate": 0.0, "deaths_per_bot": 0.0} for case in ("unguarded", "guarded")}
    assert not rules(idle, idle)["sets_its_charge_off_near_an_unguarded_area"]
    deadly = {case: {"done_rate": 1.0, "deaths_per_bot": 1.0} for case in ("unguarded", "guarded")}
    assert not rules(deadly, deadly)["survives_its_own_charge"]
