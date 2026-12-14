"""The `kit` report event and level 2's utility mask on the reported kit."""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.explosive_use import KINDS, SMOKE, ExplosiveFeatures
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.features import CurriculumStage
from mapgen.sim.jaxdrops import GRENADE, ItemTables, no_items, pickup_tick
from mapgen.sim.kitreport import KitReports, kit_events, kit_stats, reported_counts
from mapgen.sim.level2env import (
    KNOB_NAMES,
    LEVEL2_STAGES,
    POSTURE_NONE,
    CommanderKnobs,
    Level2Config,
    Level2Env,
    Orders,
)
from mapgen.sim.map import SimMap
from mapgen.sim.ordercontract import GOAL_HOLD
from mapgen.sim.screen import load_sim_map

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
SMOKE_ORDER = SMOKE + 1
RIFLE, SMG, NO_ARMOUR = 0, 1, 0


@functools.cache
def _sim() -> SimMap:
    return load_sim_map(BSP)


@functools.cache
def _tables() -> ExplosiveTables:
    return explosives.build_tables(_sim(), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


def _env(*, delay: float = 0.0, drop: float = 0.0) -> Level2Env:
    base = CommanderKnobs()
    ranges = {name: (getattr(base, name),) * 2 for name in KNOB_NAMES}
    ranges.update(report_delay=(delay, delay), report_drop=(drop, drop))
    stage = CurriculumStage("test", replace(LEVEL2_STAGES[1].features, explosives=ExplosiveFeatures(smoke=True)))
    config = Level2Config(
        stage=stage, attackers=3, defenders=3, rounds=2, kit=(("smoke", 1),), contract=True, knob_ranges=ranges
    )
    return Level2Env(_sim(), config, 4, explosive_tables=_tables())


def _smoke_orders(area: int) -> Orders:
    def full(value: float, dtype: Any) -> Any:
        return jnp.full((2, 3), value, dtype)

    return Orders(
        jnp.tile(jnp.arange(3, dtype=jnp.int32), (2, 1)),
        full(area, jnp.int32),
        full(-1, jnp.int32),
        full(POSTURE_NONE, jnp.int32),
        full(0.0, jnp.float32),
        full(-1, jnp.int32),
        full(SMOKE_ORDER, jnp.int32),
        full(area, jnp.int32),
        goal_kind=full(GOAL_HOLD, jnp.int32),
        urgency=full(0.5, jnp.float32),
        watch_group=full(-1, jnp.int32),
        watch_area=full(-1, jnp.int32),
    )


def _smoke_order_stands(env: Level2Env) -> np.ndarray[Any, Any]:
    env.set_orders(_smoke_orders(int(env.sim_map.areas[0].id)))
    stands: np.ndarray[Any, Any] = np.asarray(env.standing_orders().utility) == SMOKE_ORDER
    return stands


def _true_smokes(env: Level2Env) -> np.ndarray[Any, Any]:
    return np.asarray(env.batch.hook_state[1]["count"])[:, :3, SMOKE]


def _set_true_smokes(env: Level2Env, value: int) -> None:
    hook = env.batch.hook_state[1]
    counts = np.array(hook["count"])
    counts[:, :3, SMOKE] = value
    hook["count"] = counts


def _tick_until(env: Level2Env, seconds: float) -> None:
    while env.time < seconds - 1e-6:
        env.tick()


def test_a_bot_whose_report_is_not_delivered_yet_gets_no_smoke_order_though_it_holds_one() -> None:
    env = _env(delay=2.0)
    assert (_true_smokes(env) == 1).all()
    assert not _smoke_order_stands(env).any()
    assert (np.asarray(env.observation().kit_report)[..., SMOKE] == 0).all()
    _tick_until(env, 2.0)
    assert (np.asarray(env.observation().kit_report)[..., SMOKE] == 1).all()
    assert _smoke_order_stands(env).all()


def test_a_bot_whose_delivered_report_holds_a_smoke_gets_the_order_though_it_holds_none() -> None:
    env = _env()
    _set_true_smokes(env, 0)
    assert (_true_smokes(env) == 0).all()
    assert _smoke_order_stands(env).all()
    # A spent smoke is no report: after a tick the commander still believes in it.
    env.tick()
    _set_true_smokes(env, 0)
    assert _smoke_order_stands(env).all()


def test_with_every_report_lost_the_commander_never_learns_of_the_smoke() -> None:
    env = _env(drop=1.0)
    _tick_until(env, 1.0)
    assert (_true_smokes(env) == 1).all()
    assert not _smoke_order_stands(env).any()


def _stats(smokes: int, engagement: int = RIFLE) -> np.ndarray[Any, Any]:
    counts = np.zeros((1, 1, len(KINDS)), np.int32)
    counts[..., SMOKE] = smokes
    return kit_stats(counts, [engagement], [NO_ARMOUR])


def test_a_lost_kit_report_keeps_the_older_one() -> None:
    def view_after_pickup(drop: float) -> np.ndarray[Any, Any]:
        reports = KitReports(seed=1, side=0, rounds=1, players=1)
        no = np.zeros((1, 1), bool)
        reports.send(0.0, _stats(1), no, no, drop=0.0)
        reports.deliver(0.0, delay=0.0)
        reports.send(1.0, _stats(2), no, no, drop=drop)
        view: np.ndarray[Any, Any] = reported_counts(reports.deliver(1.0, delay=0.0))[0, 0]
        return view

    assert view_after_pickup(drop=1.0)[SMOKE] == 1
    assert view_after_pickup(drop=0.0)[SMOKE] == 2


def test_a_kit_report_arrives_exactly_after_the_report_delay() -> None:
    reports = KitReports(seed=1, side=0, rounds=1, players=1)
    no = np.zeros((1, 1), bool)
    reports.send(0.5, _stats(1), no, no, drop=0.0)
    assert reported_counts(reports.deliver(2.4, delay=2.0))[0, 0, SMOKE] == 0
    assert reported_counts(reports.deliver(2.5, delay=2.0))[0, 0, SMOKE] == 1


def test_a_grenade_pickup_sends_a_kit_report_and_a_throw_does_not() -> None:
    items = no_items()
    items = ItemTables(
        kind=items.kind.at[0].set(GRENADE),
        pos=items.pos,
        gun=items.gun,
        rounds=items.rounds,
        count=items.count.at[0].set(1),
        grenade_kind=items.grenade_kind.at[0].set(SMOKE),
    )
    guns = {
        "kit": jnp.zeros(1, jnp.int32),
        "clip": jnp.zeros(1, jnp.int32),
        "mags": jnp.zeros((1, 2), jnp.int32),
        "estimate": jnp.zeros(1, jnp.float32),
        "burst": jnp.zeros(1, jnp.int32),
        "kind": jnp.zeros(1, jnp.int32),
        "reload": jnp.zeros(1, jnp.float32),
        "wait": jnp.zeros(1, jnp.float32),
    }
    held = jnp.zeros((1, len(KINDS)), jnp.int32)
    here = jnp.asarray([[-32.0, 0.0, 0.0]], jnp.float32)
    _, _, after = pickup_tick(
        items,
        guns,
        held,
        here,
        eyes=here,
        views=jnp.asarray([[1.0, 0.0, 0.0]], jnp.float32),
        alive=jnp.ones(1, bool),
        want=jnp.ones(1, bool),
    )
    before_stats = kit_stats(np.asarray(held)[None], [RIFLE], [NO_ARMOUR])
    after_stats = kit_stats(np.asarray(after)[None], [RIFLE], [NO_ARMOUR])
    no = np.zeros((1, 1), bool)
    assert int(np.asarray(after)[0, SMOKE]) == 1
    assert kit_events(before_stats, after_stats, no, no).all()
    assert not kit_events(after_stats, before_stats, no, no).any()


def test_a_firearm_of_another_class_sends_a_kit_report() -> None:
    no = np.zeros((1, 1), bool)
    assert kit_events(_stats(1, RIFLE), _stats(1, SMG), no, no).all()
    assert not kit_events(_stats(1, RIFLE), _stats(1, RIFLE), no, no).any()


def test_a_spawn_or_a_resupply_sends_a_kit_report_with_the_same_kit() -> None:
    no, yes = np.zeros((1, 1), bool), np.ones((1, 1), bool)
    assert kit_events(_stats(1), _stats(1), yes, no).all()
    assert kit_events(_stats(1), _stats(1), no, yes).all()


def test_contract_runs_give_the_same_kit_reports_twice() -> None:
    def run() -> bytes:
        env = _env(delay=1.0, drop=0.3)
        _tick_until(env, 3.0)
        return np.asarray(env.observation().kit_report).tobytes()

    assert run() == run()
