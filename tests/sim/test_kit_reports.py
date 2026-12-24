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
from mapgen.sim.explosive_use import ALL_KINDS, FIRE, INCENDIARY, KINDS, SMOKE, ExplosiveFeatures
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.features import CurriculumStage
from mapgen.sim.jaxdrops import GRENADE, ItemTables, no_items, pickup_tick
from mapgen.sim.kitreport import (
    COMMANDER,
    KIT_REPORT_WIDTH,
    NIGHT_VISION_AT,
    KitReports,
    kit_events,
    kit_stats,
    reported_counts,
)
from mapgen.sim.level2env import (
    KNOB_NAMES,
    LEVEL2_STAGES,
    CommanderKnobs,
    Level2Config,
    Level2Env,
    Orders,
)
from mapgen.sim.map import SimMap
from mapgen.sim.ordercontract import GOAL_HOLD
from mapgen.sim.screen import load_sim_map
from tests.sim.jax_support import without_resupply

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
SMOKE_ORDER = SMOKE + 1
RIFLE, SMG, NO_ARMOUR = 0, 1, 0


@functools.cache
def _sim() -> SimMap:
    return load_sim_map(BSP)


@functools.cache
def _tables() -> ExplosiveTables:
    return explosives.build_tables(_sim(), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


def _env(*, delay: float = 0.0, drop: float = 0.0, thrown: str = "smoke") -> Level2Env:
    base = CommanderKnobs()
    ranges = {name: (getattr(base, name),) * 2 for name in KNOB_NAMES}
    ranges.update(report_delay=(delay, delay), report_drop=(drop, drop))
    kinds = ExplosiveFeatures(smoke=True, fire=thrown == "fire")
    stage = CurriculumStage("test", replace(LEVEL2_STAGES[1].features, explosives=kinds))
    config = Level2Config(stage=stage, attackers=3, defenders=3, rounds=2, kit=((thrown, 1),), knob_ranges=ranges)
    return Level2Env(_sim(), config, 4, explosive_tables=_tables())


def _smoke_orders(area: int) -> Orders:
    def full(value: float, dtype: Any) -> Any:
        return jnp.full((2, 3), value, dtype)

    return Orders(
        jnp.tile(jnp.arange(3, dtype=jnp.int32), (2, 1)),
        full(area, jnp.int32),
        full(-1, jnp.int32),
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


def _stands(env: Level2Env, utility: np.ndarray[Any, Any], area: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """R x P: which bots keep the ordered `utility` at `area`."""
    orders = _smoke_orders(int(area.flat[0]))
    env.set_orders(orders._replace(utility=utility.astype(np.int32)))
    return np.asarray(env.standing_orders().utility) == utility


def _true_smokes(env: Level2Env) -> np.ndarray[Any, Any]:
    return np.asarray(env.batch.hook_state[1]["count"])[:, :3, SMOKE]


def _set_true_smokes(env: Level2Env, value: int) -> None:
    hook = env.batch.hook_state[1]
    counts = np.array(hook["count"])
    counts[:, :3, SMOKE] = value
    hook["count"] = counts


def _commander_smokes(env: Level2Env) -> np.ndarray[Any, Any]:
    return np.asarray(env.observation().kit_report)[..., SMOKE]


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
    without_resupply(env)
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


def test_the_commander_learns_of_a_molotov_and_can_order_its_throw() -> None:
    env = _env(thrown="fire")
    _tick_until(env, 1.0)
    carried = reported_counts(env._kit_view("attack"))
    assert (carried[..., FIRE] == 1).all()
    assert carried.sum() == carried[..., FIRE].sum()
    area = np.full(carried.shape[:2], env.sim_map.areas[0].id)
    assert _stands(env, np.full(area.shape, FIRE + 1), area).all()
    # Nobody carries an incendiary, and there is no kind after it.
    assert not _stands(env, np.full(area.shape, INCENDIARY + 1), area).any()
    assert not _stands(env, np.full(area.shape, INCENDIARY + 2), area).any()


def test_the_commander_learns_which_bot_has_night_vision_goggles() -> None:
    env = _env()
    first, *others = env._sides["attack"].players
    gear = np.zeros_like(np.asarray(env.batch.state["night_vision_gear"]))
    gear[:, first] = True
    env.batch.state["night_vision_gear"] = gear
    _tick_until(env, 1.0)
    told = env._kit_view("attack")[..., NIGHT_VISION_AT]
    assert told.tolist() == [[1.0] + [0.0] * len(others)] * env.config.rounds


def test_a_new_kit_with_goggles_sends_a_report() -> None:
    no = np.zeros((1, 1), bool)
    bare = kit_stats(np.zeros((1, 1, len(KINDS))), [RIFLE], [NO_ARMOUR])
    goggles = kit_stats(np.zeros((1, 1, len(KINDS))), [RIFLE], [NO_ARMOUR], [True])
    assert kit_events(bare, goggles, no, no).all()
    assert not kit_events(goggles, goggles, no, no).any()


def test_a_report_of_a_batch_without_fire_has_no_fire_grenades() -> None:
    assert reported_counts(_stats(1))[0, 0].tolist() == [float(kind == "smoke") for kind in ALL_KINDS]


def test_a_lost_kit_report_keeps_the_older_one() -> None:
    def view_after_pickup(drop: float) -> np.ndarray[Any, Any]:
        reports = KitReports(seed=1, side=0, rounds=1, players=1)
        no = np.zeros((1, 1), bool)
        reports.send(0.0, _stats(1), no, no, drop=0.0)
        reports.deliver(COMMANDER, 0.0, delay=0.0)
        reports.send(1.0, _stats(2), no, no, drop=drop)
        view: np.ndarray[Any, Any] = reported_counts(reports.deliver(COMMANDER, 1.0, delay=0.0))[0, 0]
        return view

    assert view_after_pickup(drop=1.0)[SMOKE] == 1
    assert view_after_pickup(drop=0.0)[SMOKE] == 2


def test_a_kit_report_arrives_exactly_after_the_report_delay() -> None:
    reports = KitReports(seed=1, side=0, rounds=1, players=1)
    no = np.zeros((1, 1), bool)
    reports.send(0.5, _stats(1), no, no, drop=0.0)
    assert reported_counts(reports.deliver(COMMANDER, 2.4, delay=2.0))[0, 0, SMOKE] == 0
    assert reported_counts(reports.deliver(COMMANDER, 2.5, delay=2.0))[0, 0, SMOKE] == 1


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
        "racked": jnp.ones(1, bool),
        "uncocked": jnp.zeros(1, bool),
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
        draw=jnp.zeros(1, jnp.float32),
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


def test_a_respawn_sends_a_new_kit_report_after_the_first_was_lost() -> None:
    env = _env(drop=1.0)
    env.tick()
    assert (_commander_smokes(env) == 0).all()
    # From here on no report is lost.
    own, lost = env.batch.hook_state[env._memory], f"draw2.{env.attack_team}.kit"
    own[lost] = np.zeros_like(own[lost])
    # Nothing changed in the kit, so without a respawn no event goes out.
    env.tick()
    assert (_commander_smokes(env) == 0).all()
    state = env.batch.state
    respawns = np.array(state["respawns"])
    respawns[:, :3] += 1
    state["respawns"] = respawns
    env.tick()
    assert (_true_smokes(env) == 1).all()
    assert (_commander_smokes(env) == 1).all()


def test_kit_report_losses_are_not_drawn_from_another_level_2_stream() -> None:
    players, seed = 64, 9
    reports = KitReports(seed=seed, side=0, rounds=4, players=players)
    no = np.zeros((4, players), bool)
    stats = np.zeros((4, players, KIT_REPORT_WIDTH), np.float32)
    reports.send(0.0, stats, no, no, drop=0.5)
    lost = ~reports.queue[0][1]
    # The episode's start times and the level-2 exam draw from `[seed, 5]`.
    other = np.random.default_rng(np.random.SeedSequence([seed, 5])).random((4, players)) < 0.5
    assert not np.array_equal(lost, other)


def _two_reader_reports() -> KitReports:
    reports = KitReports(seed=3, side=1, rounds=1, players=8, readers=(COMMANDER, "allies"))
    no = np.zeros((1, 8), bool)
    one = np.repeat(_stats(1), 8, axis=1)
    two = np.repeat(_stats(2), 8, axis=1)
    reports.send(0.0, one, no, no, drop=0.5)
    reports.send(1.0, two, no, no, drop=0.5)
    return reports


def test_each_reader_gets_the_same_events_with_the_same_losses_after_its_own_delay() -> None:
    reports = _two_reader_reports()
    commander = reported_counts(reports.deliver(COMMANDER, 1.0, delay=0.0))[0, :, SMOKE].copy()
    assert (reported_counts(reports.deliver("allies", 1.0, delay=3.0)) == 0).all()
    assert len(reports.queue) == 2
    allies = reported_counts(reports.deliver("allies", 4.0, delay=3.0))[0, :, SMOKE]
    np.testing.assert_array_equal(allies, commander)
    # Some events of the batch were lost and some were not, so the views show losses, not only deliveries.
    assert len(set(commander.tolist())) > 1
    assert reports.queue == []


def test_kit_reports_save_and_load_each_readers_state() -> None:
    reports = _two_reader_reports()
    reports.deliver(COMMANDER, 1.0, delay=0.0)
    reports.deliver("allies", 0.5, delay=0.5)
    arrays: dict[str, np.ndarray[Any, Any]] = {}
    info = reports.save(arrays, "kit")
    loaded = KitReports(seed=3, side=1, rounds=1, players=8, readers=(COMMANDER, "allies"))
    loaded.load(arrays, "kit", info)
    again: dict[str, np.ndarray[Any, Any]] = {}
    assert loaded.save(again, "kit") == info
    assert sorted(again) == sorted(arrays)
    for key, value in arrays.items():
        np.testing.assert_array_equal(again[key], value)
    for reader in (COMMANDER, "allies"):
        np.testing.assert_array_equal(loaded.deliver(reader, 9.0, 0.0), reports.deliver(reader, 9.0, 0.0))


def test_a_readers_known_flag_and_report_age_follow_its_own_deliveries() -> None:
    reports = _two_reader_reports()
    reports.deliver("allies", 0.4, delay=0.5)
    assert not reports.known("allies").any()
    assert (reports.report_age("allies", 0.4) == 0).all()
    reports.deliver("allies", 3.0, delay=0.5)
    known = reports.known("allies")
    assert known.any()
    # A bot whose reports were both lost stays unknown; the others were last reported at 1.0 or at 0.0.
    ages = reports.report_age("allies", 3.0)
    assert set(ages[known].tolist()) <= {2.0, 3.0}
    assert (ages[~known] == 0).all()
    assert not reports.known(COMMANDER).any()
