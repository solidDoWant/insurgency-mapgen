"""Level-2 rounds and training over learned lower levels: small untrained checkpoints that these tests write."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import level2lower
from mapgen.sim.explosive_use import BUNDLE, C4, FIRE, INCENDIARY
from mapgen.sim.explosives import build_tables
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.jaxexplosives import CACHE_MIDDLE, JaxExplosives
from mapgen.sim.jaxresupply import JaxResupply
from mapgen.sim.level0hook import Level0Hook
from mapgen.sim.level1heads import head_masks
from mapgen.sim.level1pin import Level0Spec
from mapgen.sim.level2env import GOAL_TAKE, Level2Env, Orders, no_orders, scripted_commander
from mapgen.sim.level2load import load_lower
from mapgen.sim.level2lower import LowerLevelError
from mapgen.sim.level2pin import LowerLevels
from mapgen.sim.settings import Darkness
from tests.sim.lower_levels import level0_checkpoint, level1_checkpoint
from tests.sim.parity_world import CarriesOutOrders
from tests.sim.test_hull_clip import _box_mesh
from tests.sim.test_level0hook import _fixture_field
from tests.sim.test_level2_cache import CACHE, CACHE_STAGE, SPAWN
from tests.sim.test_level2_cache import _sim as cache_sim
from tests.sim.test_level2env import CONFIG, _sim


@pytest.fixture(scope="module")
def level0(tmp_path_factory: pytest.TempPathFactory) -> Level0Spec:
    return level0_checkpoint(tmp_path_factory.mktemp("lower"))


@pytest.fixture(scope="module")
def level1(tmp_path_factory: pytest.TempPathFactory, level0: Level0Spec) -> Level0Spec:
    return level1_checkpoint(tmp_path_factory.mktemp("lower"), level0=level0)


def _env(lower: LowerLevels | None, **config: Any) -> Level2Env:
    return Level2Env(_sim(), replace(CONFIG, lower=lower, **config), 5, hull_field=_fixture_field())


def _walked(env: Level2Env, seconds: int) -> np.ndarray[Any, Any]:
    """How far each bot goes along x and y in `seconds` under orders to the end of the map that is farther away along
    x: a bot that is told to stay does not play the move of its network."""
    before = np.asarray(env.batch.positions)[..., :2].copy()
    ends = sorted(env.sim_map.areas, key=lambda area: float(area.center[0]))

    def away(players: slice) -> Any:
        x = before[:, players, 0]
        goal = np.where(x > 0.0, ends[0].id, ends[-1].id).astype(np.int32)
        blank = [np.broadcast_to(leaf, (len(x), *np.shape(leaf))) for leaf in no_orders(x.shape[1])]
        orders = Orders(*blank)._replace(area=goal, goal_kind=np.full_like(goal, GOAL_TAKE))
        return lambda _obs: orders

    attack, defend = away(slice(0, 3)), away(slice(3, None))
    for _ in range(seconds):
        env.step(attack, defend)
    return np.asarray(env.batch.positions)[..., :2] - before


@pytest.mark.parametrize("over", ["scripted", "learned"])
def test_a_learned_level_0_moves_the_bots_of_both_commanded_sides(
    over: str, level0: Level0Spec, level1: Level0Spec, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A fresh level-1 network may tell its bots to stay, so a stand-in carries out the orders in its place.
    monkeypatch.setattr(level2lower.PlayedLower, "act", lambda lower, obs: CarriesOutOrders(lower.level1, _sim())(obs))
    # This level 0 walks along x whatever its order, which no scripted motor does.
    lower = LowerLevels(level1 if over == "learned" else Level0Spec(), level0)
    walked = _walked(_env(lower, opponent_commanded=True), 2)
    sides = np.abs(walked).max(axis=0)
    assert (sides[:3, 0] > 20.0).any()
    assert (sides[3:, 0] > 20.0).any()
    assert sides[:, 1].max() < 5.0


def test_a_learned_level_0_under_the_scripted_level_1_plays_a_stage_with_explosives(level0: Level0Spec) -> None:
    # An order of such a stage has more fields than one without throws, and the first one needs them too.
    no_mesh = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
    config = replace(CONFIG, stage=CACHE_STAGE, lower=LowerLevels(level0=level0))
    env = Level2Env(
        cache_sim(), config, 5, hull_field=_fixture_field(), explosive_tables=build_tables(cache_sim(), no_mesh)
    )
    assert any(env.explosives.enabled())
    env.step(scripted_commander(env.sim_map, tables=env.tables))
    assert env.batch.tick > 0
    assert np.isfinite(np.asarray(env.batch.positions)).all()


def test_a_level_1_checkpoint_reads_each_order_from_its_start_time(
    level1: Level0Spec, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _env(LowerLevels(level1=level1))
    read = []
    act = level2lower.PlayedLower.act

    def watch(self: Any, obs: Any) -> Any:
        read.append(bool(np.asarray(obs.order_kind).any()))
        return act(self, obs)

    monkeypatch.setattr(level2lower.PlayedLower, "act", watch)
    orders = scripted_commander(env.sim_map)(env.observation("attack"))
    assert np.asarray(orders.goal_kind).any()
    env.set_orders(orders._replace(start_delay=np.full(np.shape(orders.goal_kind), 1.0, np.float32)))
    for _ in range(12):
        env.tick()
    # One decision each tenth of a second; the order comes into the observation when it starts, not when it is given.
    assert len(read) == 12
    assert read[:9] == [False] * 9
    assert read[-1]


def test_the_same_seed_gives_the_same_round_over_learned_levels(level0: Level0Spec, level1: Level0Spec) -> None:
    first, second = (_walked(_env(LowerLevels(level1, level0)), 2) for _ in range(2))
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("over", ["scripted", "learned"])
def test_drawn_kits_are_the_same_over_every_lower_level(over: str, level0: Level0Spec, level1: Level0Spec) -> None:
    lower = LowerLevels(level1 if over == "learned" else Level0Spec(), level0)
    plain, env = _env(None, drawn_kits=True), _env(lower, drawn_kits=True)
    assert env.kits is not None
    assert plain.kits is not None
    np.testing.assert_array_equal(env.kits.lives, plain.kits.lives)
    for _ in range(2):
        plain.tick()
        env.tick()
    # The bots play level 2's kits and hold a gun of theirs (a learned level 1 may switch), and level 0 has the gun list
    # of the engagement.
    kit = np.asarray(env.batch.state["kit_row"])
    np.testing.assert_array_equal(kit, np.asarray(plain.batch.state["kit_row"]))
    held = np.asarray(env.batch.state["gun_row"])
    assert (env.kits.kit_guns[kit] == held[..., None]).any(axis=-1).all()
    hook = env.batch.hooks[0]
    assert isinstance(hook, Level0Hook)
    assert hook.gun_catalogue == tuple(env.kits.names)


def test_the_stock_bots_keep_their_aim_punch_over_a_learned_level_1(level1: Level0Spec) -> None:
    env = _env(LowerLevels(level1=level1), stock_defenders=True)
    engagement = next(hook for hook in env.batch.hooks if isinstance(hook, JaxEngagement))
    np.testing.assert_array_equal(np.asarray(engagement._punched), [False] * 3 + [True] * 3)


def test_the_stock_bots_keep_their_grenade_rules_over_a_learned_level_1(level1: Level0Spec) -> None:
    no_mesh = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
    config = replace(CONFIG, stage=CACHE_STAGE, stock_defenders=True)
    rules = []
    for lower in (None, LowerLevels(level1=level1)):
        env = Level2Env(
            cache_sim(),
            replace(config, lower=lower),
            5,
            hull_field=_fixture_field(),
            explosive_tables=build_tables(cache_sim(), no_mesh),
        )
        hook = next(hook for hook in env.batch.hooks if isinstance(hook, JaxExplosives))
        rules.append((hook.uncooked, hook.bots_flee))
    stock = tuple(bool(team != env.attack_team) for team in env.batch.team)
    assert rules == [(stock, True)] * 2


@pytest.mark.parametrize("over", ["scripted", "learned"])
def test_the_low_light_of_level_2_plays_over_every_lower_level(
    over: str, level0: Level0Spec, level1: Level0Spec, monkeypatch: pytest.MonkeyPatch
) -> None:
    lit = replace(_sim(), areas=tuple(replace(a, light=float(100 * (k % 2))) for k, a in enumerate(_sim().areas)))
    monkeypatch.setitem(_env.__globals__, "_sim", lambda: lit)
    lower = LowerLevels(level1 if over == "learned" else Level0Spec(), level0)
    dark = Darkness(full_light=77.0)
    plain, env = _env(None, low_light=dark), _env(lower, low_light=dark)
    assert env.batch.low_light == plain.batch.low_light == dark
    first, second = (np.asarray(e.batch.state["low_light_strength"]) for e in (plain, env))
    np.testing.assert_array_equal(first, second)
    assert _env(lower, low_light=None).batch.low_light is None


def test_a_learned_level_1_reads_the_cache_of_the_stage_its_round_plays(level1: Level0Spec) -> None:
    def cached(stage: Any) -> Any:
        return replace(stage, objective=replace(stage.objective, kind="cache"))

    sim = replace(_sim(), stages=tuple(cached(s) for s in _sim().stages[:2]))
    no_mesh = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
    config = replace(CONFIG, stage=CACHE_STAGE, lower=LowerLevels(level1=level1), rounds=3)
    env = Level2Env(sim, config, 5, hull_field=_fixture_field(), explosive_tables=build_tables(sim, no_mesh))
    assert env.level1 is not None
    # The last round is past the last stage: it has no cache.
    env.batch.state["stage"] = np.asarray([0, 1, 2], np.int32)
    obs = env.level1.observation()
    objectives = [stage.objective for stage in sim.stages]
    np.testing.assert_array_equal(np.asarray(obs.cache_stands), [True, True, False])
    np.testing.assert_array_equal(np.asarray(obs.cache_area), [*(o.nav_areas[0] for o in objectives if o), -1])
    players = np.flatnonzero(env.batch.team == env.attack_team)
    for r, objective in enumerate(objectives):
        assert objective is not None
        middle = np.asarray(objective.position) + np.asarray([0.0, 0.0, CACHE_MIDDLE])
        away = middle - np.asarray(env.batch.positions)[r, players]
        np.testing.assert_allclose(np.asarray(obs.cache_position)[r], away, atol=0.01)
    assert not np.asarray(obs.cache_position)[2].any()
    # The spawn zones are those of each round's stage, and only the bots that a commander leads resupply there.
    zones = [stage.attacker_spawn for stage in sim.stages]
    assert all(zones)
    last = zones[-1]
    expected = [tuple(z.nav_areas) for z in (*zones, last) if z]
    assert [tuple(z) for z in env.level1._resupply_zones(env.attack_team)] == expected
    resupply = next(hook for hook in env.batch.hooks if isinstance(hook, JaxResupply))
    assert resupply.who == tuple(int(t) == env.attack_team for t in env.batch.team)


def test_a_learned_level_1_under_level_2_can_order_its_lights(level1: Level0Spec) -> None:
    env = _env(LowerLevels(level1=level1))
    level = env.level1
    assert level is not None
    obs = level.observation(env.attack_team)
    assert obs.own_lights is not None
    masks = head_masks(obs._replace(own_lights=jnp.ones_like(jnp.asarray(obs.own_lights))))
    assert np.asarray(masks["siderail"])[..., 1].all()
    assert np.asarray(masks["night_vision"])[..., 1].all()


def test_a_learned_level_1_has_the_kinds_and_the_reaches_of_the_stages_throws(level1: Level0Spec) -> None:
    sim = cache_sim()
    ids = [a.id for a in sim.areas]
    low = min(a.center[2] for a in sim.areas)
    ground = _box_mesh([(-9000.0, -9000.0, low - 20.0, 9000.0, 9000.0, low)])
    config = replace(CONFIG, stage=CACHE_STAGE, lower=LowerLevels(level1=level1))
    # A whole map has a table of the areas that an order can name, with a column for each of them.
    named = np.asarray([ids.index(SPAWN), ids.index(CACHE)], np.int64)
    others = np.setdiff1d(np.arange(len(ids)), named)
    reach = []
    for targets in (None, named):
        tables = build_tables(sim, ground, targets=targets)
        env = Level2Env(sim, config, 5, hull_field=_fixture_field(), explosive_tables=tables)
        level = env.level1
        assert level is not None
        rows = np.broadcast_to(np.asarray(ids), (CONFIG.rounds, CONFIG.attackers, len(ids)))
        reach.append([np.asarray(level._reaches(env.attack_team, rows, k)) for k in (C4, BUNDLE, FIRE, INCENDIARY)])
    for every, some in zip(*reach, strict=True):
        assert every[..., named].any()
        np.testing.assert_array_equal(some[..., named], every[..., named])
        assert not some[..., others].any()
    # Level 2 names a throw by its number, and level 1 holds an order of the same kind.
    kinds = np.asarray([[C4, FIRE, INCENDIARY]] * CONFIG.rounds)
    nowhere = np.full(kinds.shape, -1)
    orders = level2lower.goal_orders(
        kind=np.zeros(kinds.shape, np.int32),
        area=nowhere,
        urgency=np.zeros(kinds.shape),
        routes=nowhere[..., None],
        watch=np.zeros((*kinds.shape, 3)),
        has_watch=np.zeros(kinds.shape, bool),
        throw=kinds + 1,
        throw_area=np.full(kinds.shape, CACHE),
        known=set(ids),
    )
    level.set_order(orders, env.attack_team)
    np.testing.assert_array_equal(np.asarray(level.remembers[f"utility.{env.attack_team}.kind"]), kinds)


def test_a_checkpoint_that_cannot_be_played_says_why(tmp_path: Path, level1: Level0Spec) -> None:
    assert level1.path is not None
    with pytest.raises(LowerLevelError, match="but the config names"):
        load_lower(LowerLevels(level1=Level0Spec(level1.path, "0" * 64)))
    with pytest.raises(LowerLevelError, match="cannot be read"):
        load_lower(LowerLevels(level0=Level0Spec(tmp_path / "gone.msgpack", "0" * 64)))
    moved = tmp_path / "checkpoints" / level1.path.name
    moved.parent.mkdir()
    moved.write_bytes(level1.path.read_bytes())
    with pytest.raises(LowerLevelError, match=r"needs the config\.yaml"):
        load_lower(LowerLevels(level1=Level0Spec(moved, level1.sha256)))
    config = json.loads((level1.path.parent.parent / "config.yaml").read_text(encoding="utf-8"))
    config["level1"]["contract"] = False
    (tmp_path / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    load_lower.cache_clear()
    with pytest.raises(LowerLevelError, match="reads no orders"):
        load_lower(LowerLevels(level1=Level0Spec(moved, level1.sha256)))
