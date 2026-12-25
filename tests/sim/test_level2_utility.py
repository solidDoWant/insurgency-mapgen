"""The explosive switches of `Features` and the level-2 utility order."""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import ALL_KINDS, C4, FIRE, FRAG, INCENDIARY, KINDS, LAUNCHER, SMOKE, ExplosiveFeatures
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.features import CurriculumStage, Features
from mapgen.sim.hullfield import HULL_HALF_WIDTH
from mapgen.sim.jaxexplosives import LYING, SET_OFF, JaxExplosives
from mapgen.sim.jaxresupply import JaxResupply
from mapgen.sim.level2env import (
    KNOB_RANGES,
    LEVEL2_STAGES,
    UTILITY_NONE,
    Level2Config,
    Level2Env,
    Orders,
    scripted_commander,
)
from mapgen.sim.map import SimMap
from mapgen.sim.ordercontract import GOAL_TAKE
from mapgen.sim.screen import load_sim_map
from tests.sim.jax_support import without_resupply
from tests.sim.test_grenadeexam import _box, _mesh

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
BASE = LEVEL2_STAGES[1].features
SMOKE_ORDER, FRAG_ORDER = SMOKE + 1, FRAG + 1


@functools.cache
def _sim() -> SimMap:
    return load_sim_map(BSP)


@functools.cache
def _tables() -> ExplosiveTables:
    return explosives.build_tables(_sim(), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


@functools.cache
def _tables_with_a_floor() -> ExplosiveTables:
    """A charge lies where it lands, so its world needs a ground: a flat one, at the height of the lowest area."""
    low = min(area.center[2] for area in _sim().areas)
    return explosives.build_tables(_sim(), _mesh(_box((-9000.0, -9000.0, low - 20.0), (9000.0, 9000.0, low))))


def _config(on: ExplosiveFeatures, kit: tuple[tuple[str, int], ...] = (("frag", 1), ("smoke", 1))) -> Level2Config:
    stage = CurriculumStage("test", replace(BASE, explosives=on))
    # A utility order is judged by the `kit` reports, so none is late or lost here.
    ranges = {**KNOB_RANGES, "report_delay": (0.0, 0.0), "report_drop": (0.0, 0.0)}
    return Level2Config(stage=stage, attackers=3, defenders=3, rounds=2, kit=kit, knob_ranges=ranges)


def _env(on: ExplosiveFeatures, kit: tuple[tuple[str, int], ...] = (("frag", 1), ("smoke", 1))) -> Level2Env:
    return Level2Env(_sim(), _config(on, kit), 4, explosive_tables=_tables())


def _full(value: float, dtype: Any) -> Any:
    return jnp.full((2, 3), value, dtype)


def _utility_orders(env: Level2Env, kind: int, area: int) -> Orders:
    return Orders(
        _full(0, jnp.int32),
        _full(-1, jnp.int32),
        _full(-1, jnp.int32),
        _full(0.0, jnp.float32),
        _full(-1, jnp.int32),
        _full(kind, jnp.int32),
        _full(area, jnp.int32),
        _full(GOAL_TAKE, jnp.int32),
        _full(1.0, jnp.float32),
        _full(-1, jnp.int32),
        _full(-1, jnp.int32),
    )


def _reachable_area(env: Level2Env) -> int:
    """An area some attacker's throw reaches, as an id."""
    ids = [a.id for a in env.sim_map.areas]
    here = [ids.index(int(a)) for a in env.batch.area_ids[0, :3]]
    for i, area in enumerate(ids):
        if all(_tables().throw_reaches(h, i) for h in here):
            return area
    raise AssertionError("no area every attacker can throw to")


def _count(env: Level2Env, kind: int) -> np.ndarray[Any, Any]:
    return np.asarray(env.batch.hook_state[1]["count"])[:, :3, kind]


def _nobody_dies(env: Level2Env) -> None:
    """The enemies shoot, and a dead bot throws nothing."""
    env.batch.state["health"] = np.full_like(np.asarray(env.batch.state["health"]), 10000.0)


def _play_a_decision(env: Level2Env) -> None:
    for _ in range(6):
        env.tick()


def test_the_switches_are_off_by_default_and_change_no_scenario() -> None:
    features = Features()
    assert not any(features.explosives.enabled())
    assert not features.flash
    assert not features.loadout_variety
    # The explosives hook is the environment's: the switches leave a scenario as it is.
    on = Features(explosives=ExplosiveFeatures(frag=True, smoke=True, launcher=True), flash=True, loadout_variety=True)
    assert on != features


def test_a_stage_with_no_explosive_on_plays_the_same_bytes_and_has_no_explosives_hook() -> None:
    def run(stage: CurriculumStage) -> tuple[bytes, bool]:
        env = Level2Env(_sim(), Level2Config(stage=stage, attackers=3, defenders=3, rounds=2), 5)
        env.play(scripted_commander(env.sim_map), seconds=6.0)
        return env.batch.positions.tobytes() + repr(env.outcomes()).encode(), any(
            isinstance(hook, JaxExplosives) for hook in env.batch.hooks
        )

    plain = run(LEVEL2_STAGES[1])
    explicit = run(CurriculumStage("x", replace(BASE, explosives=ExplosiveFeatures(), flash=False)))
    assert plain == explicit
    assert not plain[1]


def test_a_utility_order_is_masked_off_when_the_stage_has_no_such_explosive() -> None:
    env = _env(ExplosiveFeatures())
    area = int(env.sim_map.areas[0].id)
    env.set_orders(_utility_orders(env, SMOKE_ORDER, area))
    assert (np.asarray(env.standing_orders().utility) == UTILITY_NONE).all()
    only_frag = _env(ExplosiveFeatures(frag=True))
    only_frag.set_orders(_utility_orders(only_frag, SMOKE_ORDER, area))
    assert (np.asarray(only_frag.standing_orders().utility) == UTILITY_NONE).all()
    only_frag.set_orders(_utility_orders(only_frag, FRAG_ORDER, area))
    assert (np.asarray(only_frag.standing_orders().utility) == FRAG_ORDER).all()


def test_a_utility_order_is_masked_off_when_no_member_carries_the_kind() -> None:
    env = _env(ExplosiveFeatures(frag=True, smoke=True), kit=(("frag", 1),))
    area = _reachable_area(env)
    env.set_orders(_utility_orders(env, SMOKE_ORDER, area))
    assert (np.asarray(env.standing_orders().utility) == UTILITY_NONE).all()
    _play_a_decision(env)
    assert (_count(env, KINDS.index("smoke")) == 0).all()
    assert (np.asarray(env.batch.hook_state[1]["command_state"]) != 1).all()


def test_one_utility_order_makes_each_member_throw_once_at_the_area() -> None:
    env = _env(ExplosiveFeatures(frag=True, smoke=True))
    without_resupply(env)
    area = _reachable_area(env)
    index = [a.id for a in env.sim_map.areas].index(area)
    assert (_count(env, SMOKE) == 1).all()
    env.set_orders(_utility_orders(env, SMOKE_ORDER, area))
    _play_a_decision(env)
    assert (_count(env, SMOKE) == 0).all()
    assert (_count(env, FRAG) == 1).all()
    own = env.batch.hook_state[1]
    state = np.asarray(own["command_state"])
    thrown = (state > 0) & (np.asarray(own["command_kind"]) == SMOKE)
    assert (thrown.sum(axis=1) == 3).all()
    assert (np.asarray(own["command_target"])[thrown] == index).all()
    # The order is spent: it does not throw again at the next decision.
    assert (np.asarray(env.standing_orders().utility) == UTILITY_NONE).all()
    _play_a_decision(env)
    assert (np.asarray(env.batch.hook_state[1]["command_state"]) > 0).sum() == thrown.sum()


def test_a_grenade_that_is_not_cooked_lies_there_for_the_rest_of_its_fuse() -> None:
    env = _env(ExplosiveFeatures(frag=True), kit=(("frag", 1),))
    hook = env.batch.hooks[1]
    assert isinstance(hook, JaxExplosives)
    hook.uncooked = (True, False, False) * 2
    env.set_orders(_utility_orders(env, FRAG_ORDER, _reachable_area(env)))
    env.tick()
    own = env.batch.hook_state[1]
    throws = slice(hook._static_slots, hook._static_slots + 3)
    release = np.asarray(own["land_release"])[0, throws]
    lies = np.asarray(own["blast_tick"])[0, throws] - release - np.asarray(own["land_air"])[0, throws] / TICK
    # The cook of the other two ends with the flight.
    assert release[0] < release[1] == release[2]
    assert lies[0] > 20
    assert (np.abs(lies[1:]) <= 1.0).all()


@pytest.mark.parametrize("kind", [FIRE, INCENDIARY])
def test_an_order_for_a_fire_grenade_makes_each_bot_throw_its_own_and_it_burns_there(kind: int) -> None:
    config = _config(ExplosiveFeatures(fire=True, fuse_timing=True), ((ALL_KINDS[kind], 1),))
    env = Level2Env(_sim(), config, 4, explosive_tables=_tables_with_a_floor())
    without_resupply(env)
    _nobody_dies(env)
    area = _reachable_area(env)
    env.set_orders(_utility_orders(env, kind + 1, area))
    for _ in range(12):
        _play_a_decision(env)
    assert (_count(env, kind) == 0).all()
    burns = np.asarray(env.batch.state["fire_start"]) >= 0
    assert burns.any(axis=(1, 2)).all()
    assert (np.asarray(env.batch.state["fire_kind"])[burns] == kind).all()
    center = np.asarray(next(a.center for a in env.sim_map.areas if a.id == area))
    gaps = np.linalg.norm(np.asarray(env.batch.state["fire_center"])[burns][:, :2] - center[:2], axis=-1)
    assert gaps.min() < 150.0


def test_a_launcher_order_in_a_stage_with_launchers_fires_a_round_that_flies() -> None:
    env = _env(ExplosiveFeatures(frag=True, smoke=True, launcher=True), kit=(("launcher", 1),))
    without_resupply(env)
    area = _reachable_area(env)
    env.set_orders(_utility_orders(env, LAUNCHER + 1, area))
    for _ in range(4):
        _play_a_decision(env)
    own = env.batch.hook_state[1]
    fired = (np.asarray(own["command_state"]) > 0) & (np.asarray(own["command_kind"]) == LAUNCHER)
    assert fired.any()
    assert (_count(env, LAUNCHER)[fired.any(axis=1)] == 0).any()
    # A flown round has a stop point off the origin.
    assert (np.abs(np.asarray(own["launch_point"])[fired]).sum(axis=-1) > 0).all()


def test_an_order_for_a_charge_lays_it_and_sets_it_off_once_the_bot_is_out_of_its_blast() -> None:
    config = _config(ExplosiveFeatures(c4=True), (("c4", 1),))
    config = replace(config, knob_ranges={**config.knob_ranges, "latency": (0.0, 0.0)})
    env = Level2Env(_sim(), config, 4, explosive_tables=_tables_with_a_floor())
    # The bots start in their spawn zone: with no resupply there, a bot that laid its charge has none left.
    resupply = next(i for i, hook in enumerate(env.batch.hooks) if isinstance(hook, JaxResupply))
    env.batch.hook_state[resupply]["next_tick"][:] = 10**6
    ids = [a.id for a in env.sim_map.areas]
    here = [ids.index(int(a)) for a in env.batch.area_ids[0, :3]]
    hook = env.batch.hooks[1]
    assert isinstance(hook, JaxExplosives)
    reach = np.asarray(hook.throw_reach(C4))[0]
    area = next(a for i, a in enumerate(ids) if all(reach[h, i] for h in here))
    _nobody_dies(env)
    env.set_orders(_utility_orders(env, C4 + 1, area))
    for _ in range(4):
        _play_a_decision(env)
    own = env.batch.hook_state[1]
    assert (_count(env, C4) == 0).all()
    assert (np.asarray(own["charge_state"])[:, :3] == LYING).all(), "each bot stands in its own blast"
    own["charge_at"][:, 0] = np.asarray(env.batch.positions)[:, 0] + np.asarray([5000.0, 0.0, 0.0])
    _play_a_decision(env)
    assert np.asarray(env.batch.hook_state[1]["charge_state"])[:, :3].tolist() == [[SET_OFF, LYING, LYING]] * 2


def test_a_stock_team_learns_where_a_thrown_grenade_lies_until_it_goes_off() -> None:
    config = replace(_config(ExplosiveFeatures(frag=True), (("frag", 1),)), stock_defenders=True)
    env = Level2Env(_sim(), config, 4, explosive_tables=_tables())
    # A cooked grenade goes off as it lands.
    hook = env.batch.hooks[1]
    assert isinstance(hook, JaxExplosives)
    hook.uncooked = (True,) * 6
    _nobody_dies(env)
    area = _reachable_area(env)
    env.set_orders(_utility_orders(env, FRAG_ORDER, area))
    lies = []
    for _ in range(80):
        env.tick()
        lies.append(np.asarray(env.batch.state["danger_at"])[0, :3])
    there = ~np.isnan(np.stack(lies)[:, :, 0])
    # Each of the three attackers' grenades lies there for some ticks, and none is left at the end.
    assert there.any(axis=0).all()
    assert not there[-1].any()
    # Two lie in the asked area. The third thrower has a teammate in the line of the throw: it flies off them.
    centre = np.asarray(next(a.center for a in env.sim_map.areas if a.id == area)[:2])
    places = np.nanmedian(np.stack(lies)[..., :2], axis=0)
    short = np.linalg.norm(places - centre, axis=-1) > 1.0
    assert short.tolist() == [False, False, True]
    third = hook._static_slots + 2
    own = env.batch.hook_state[1]
    touch = np.asarray(own["land_from"])[0, third, :2] - np.asarray(env.batch.positions)[0, 1, :2]
    np.testing.assert_allclose(np.abs(touch).max(), HULL_HALF_WIDTH, atol=1.0)
    np.testing.assert_allclose(places[2], np.asarray(own["land_point"])[0, third, :2], atol=1.0)


def test_a_stock_team_learns_where_a_dying_thrower_drops_its_grenade() -> None:
    features = ExplosiveFeatures(frag=True, fuse_timing=True)
    config = replace(_config(features, (("frag", 1),)), stock_defenders=True)
    env = Level2Env(_sim(), config, 4, explosive_tables=_tables())
    env.set_orders(_utility_orders(env, FRAG_ORDER, _reachable_area(env)))
    for _ in range(5):
        env.tick()
    # Still in the hand.
    assert np.isnan(np.asarray(env.batch.state["danger_at"])[0, :3]).all()
    fell = np.asarray(env.batch.state["positions"])[0, 0]
    alive = np.array(env.batch.state["alive"])
    alive[0, 0] = False
    env.batch.state["alive"] = jnp.asarray(alive)
    env.tick()
    np.testing.assert_allclose(np.asarray(env.batch.state["danger_at"])[0, 0, :2], fell[:2], atol=30.0)
