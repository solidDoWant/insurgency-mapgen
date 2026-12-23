"""Who a round of levels 1 and 2 can hit, when it leaves the gun, and who gets the kill."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import armour, bullet_damage, bullet_hits, fireperception, speedfactors, theater_values
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.fireperception import open_point
from mapgen.sim.guns import GUNS
from mapgen.sim.hullfield import CELL
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxbullets import BulletHits, Hits
from mapgen.sim.level0hook import Level0Hook
from mapgen.sim.settings import ROUND_SERVER
from mapgen.sim.sightfield import line_clear, view_grid_of
from mapgen.sim.wall_penetration import Surface, health_lost_behind
from tests.sim import parity_world as world
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_bullet_damage import MEASURED_ARMOURED_LOSS, MEASURED_LOSS

CHEST = bullet_damage.HIT_GROUPS.index("chest")
GOLDEN = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text("utf-8"))["values"]
SHARE = next(value for value in GOLDEN if value["name"] == "friendly_fire.bullet.share")


def _hits(
    weapon: str,
    places: list[tuple[float, float, float]],
    *,
    mates: list[int],
    friendly: float = 0.25,
    walls: Any = None,
    worn: str = "none",
) -> Hits:
    """One round of agent 0 at the last of `places`, where the agents stand; `mates` are its teammates."""
    count = len(places)
    bullets = BulletHits([weapon] * count, [0.2] * count, aim_spread=[0.0] * count)
    team = np.zeros((count, count), bool)
    team[0, mates] = True
    last = jnp.asarray([count - 1] + [0] * (count - 1))
    return bullets.tick(
        key=jax.random.key(0),
        shots=jnp.asarray([1] + [0] * (count - 1)),
        target=last,
        distance=jnp.full(count, float(np.linalg.norm(np.subtract(places[-1], places[0])))),
        stance=jnp.zeros(count, jnp.int32),
        aim_group=jnp.full(count, CHEST),
        spread_tan=jnp.zeros(count),
        positions=jnp.asarray(places, jnp.float32),
        bodies=~jnp.eye(count, dtype=jnp.bool_),
        friendly=jnp.where(jnp.asarray(team), friendly, 1.0),
        mates=jnp.asarray(team),
        walls=walls,
        armour=jnp.asarray([[armour.group_factor(worn, g) for g in bullet_damage.HIT_GROUPS]] * count),
    )


def test_a_teammate_takes_a_quarter_of_the_damage_before_the_cap() -> None:
    # An mp5 at 100 units does 59.84 (theater) times 0.6 (ammo, chest) times 3 (player, chest): 107.7.
    # A quarter of it is 26.9.
    hit = _hits("weapon_mp5", [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0)], mates=[1])
    assert float(hit.lost[1]) == 27.0
    # A friendly hit is no hit for the shooter's accuracy.
    assert int(hit.landed[0]) == 0


@pytest.mark.parametrize("weapon", ["weapon_ak74", "weapon_m9"])
def test_a_teammate_loses_the_share_of_a_bullet_that_the_game_measured(weapon: str) -> None:
    # Far away and in light armour: the round does not take all the health of an enemy.
    places = [(0.0, 0.0, 0.0), (2000.0, 0.0, 0.0)]
    factor = ROUND_SERVER.friendly_fire_damage
    enemy, mate = (
        float(_hits(weapon, places, mates=mates, friendly=factor, worn="ins_light_armor").lost[1])
        for mates in ([], [1])
    )
    assert 0.0 < enemy < bullet_damage.FULL_HEALTH
    assert mate / enemy == pytest.approx(float(SHARE["expected"]), abs=float(SHARE["tolerance"]))


@pytest.mark.parametrize("mates", [[], [1]], ids=["enemy", "teammate"])
@pytest.mark.parametrize("behind", [(-262.0, 0.0, 0.0), (-526.0, 20.0, 0.0)])
def test_a_round_hits_nobody_behind_the_shooter(behind: tuple[float, float, float], mates: list[int]) -> None:
    hits = _hits("weapon_m14", [(0.0, 0.0, 0.0), behind, (250.0, 0.0, 0.0)], mates=mates)
    assert float(hits.lost[1]) == 0.0
    assert float(hits.lost[2]) > 0.0


def test_a_round_misses_a_target_that_the_shooter_looks_away_from() -> None:
    # The last player is the target. The rounds of a shooter that looks the other way leave half a turn off it.
    for turned in (180.0, 179.0, 91.0):
        group = bullet_hits.jax_hit_group(
            jnp.ones((3, 200, 200), jnp.int32),
            left=-100.0,
            bottom=-100.0,
            step=1.0,
            shooter=jnp.zeros(1, jnp.int32),
            stance=jnp.zeros(1, jnp.int32),
            distance=jnp.asarray([300.0]),
            aim_height=jnp.zeros(1),
            yaw_error=jnp.radians(jnp.asarray([turned])),
            pitch_error=jnp.zeros(1),
        )
        assert int(group[0]) == bullet_hits.MISS


def test_a_round_of_a_teammate_slows_the_player_it_hits_as_much_as_that_of_an_enemy() -> None:
    line = [(0.0, 0.0, 0.0), (300.0, 0.0, 0.0)]
    enemy, mate = (_hits("weapon_ak74", line, mates=mates) for mates in ([], [1]))
    assert 0.0 < float(mate.lost[1]) < float(enemy.lost[1])
    slowed = [float(speedfactors.after_hit(jnp.ones(2), hits.group)[1]) for hits in (enemy, mate)]
    assert slowed[0] == slowed[1] < 1.0


def test_a_teammate_takes_power_from_the_round_that_goes_on() -> None:
    line = [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (200.0, 0.0, 0.0)]
    clear = _hits("weapon_m14", [line[0], line[2]], mates=[])
    behind = _hits("weapon_m14", line, mates=[1], friendly=0.0)
    assert float(behind.lost[1]) == 0.0
    assert 0.0 < float(behind.lost[2]) < float(clear.lost[1])
    assert int(behind.landed[0]) == 1


@pytest.mark.parametrize(
    ("theater", "row"),
    [("stock", (weapon, "none", *rest)) for weapon, *rest in MEASURED_LOSS]
    + [("tug", row) for row in MEASURED_ARMOURED_LOSS],
)
def test_the_bullets_of_the_levels_take_the_health_the_engine_measured(
    theater: str, row: tuple[str, str, str, float, int]
) -> None:
    weapon, worn, group, distance, lost = row
    model = BulletHits([weapon], [0.1], theater=theater)
    taken = bullet_hits.jax_health_taken(
        jnp.asarray([bullet_damage.HIT_GROUPS.index(group)]),
        distances=model.distances,
        damages=model.damages,
        factors=model.factors,
        shooter=jnp.asarray([0]),
        distance=jnp.asarray([float(distance)]),
        armour=jnp.asarray([[armour.group_factor(worn, g) for g in bullet_damage.HIT_GROUPS]]),
    )
    assert float(taken[0]) == lost


def _corridor(agents: list[AgentSpec], weapon: str, *, health: float, rounds: int, reactions: list[float]) -> JaxBatch:
    count = len(agents)
    engagement = JaxEngagement(
        ["rifle"] * count,
        reactions=reactions,
        guns=[GUNS[weapon]] * count,
        bullet_weapons=[weapon] * count,
        team_kill_credit=True,
    )
    # The bots stand on the end of their routes: an arrival must not end the round.
    batch = JaxBatch(
        corridor_map(), agents, seed=2, rounds=rounds, time_limit=30.0, hooks=(engagement,), ends_on_arrival=False
    )
    batch.state["health"] = np.full((rounds, count), health, np.float32)
    return batch


def test_a_round_through_two_weak_enemies_is_two_kills_for_its_shooter() -> None:
    # The two enemies stand on one spot, so a round that hits one goes on through the other.
    agents = [AgentSpec(ATTACK, ((8,),)), AgentSpec(DEFEND, ((10,),)), AgentSpec(DEFEND, ((10,),))]
    batch = _corridor(agents, "weapon_m14", health=5.0, rounds=16, reactions=[0.1, 1e6, 1e6])
    while not np.asarray(batch.state["shots_fired"]).any():
        batch.step()
    alive, own = np.asarray(batch.alive), batch.hook_state[0]
    both = ~alive[:, 1] & ~alive[:, 2]
    assert both.any()
    assert (np.asarray(own["kills"])[both, 0] == 2).all()
    assert (np.asarray(own["killer"])[both, 1:] == 0).all()


def test_the_credited_kills_are_the_deaths_by_bullets() -> None:
    agents = [AgentSpec(ATTACK, ((4,),))] * 3 + [AgentSpec(DEFEND, ((8,),))] * 3
    batch = _corridor(agents, "weapon_mp5", health=100.0, rounds=32, reactions=[0.1] * 6)
    for _ in range(60):
        batch.step()
    own = batch.hook_state[0]
    credited = np.asarray(own["kills"]).sum(axis=1) + np.asarray(own["team_kills"]).sum(axis=1)
    np.testing.assert_array_equal(credited, (~np.asarray(batch.alive)).sum(axis=1))
    # The kills of both teams together do not lean to the players of the lower numbers.
    kills = np.asarray(own["kills"]).sum(axis=0)
    assert kills[2] + kills[5] > 0.15 * kills.sum()


def _own_view(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    """A learner that holds the trigger and never turns its view, which starts along +x."""
    return world._hold_trigger(params, carry, own, order)


def test_an_enemy_that_walks_into_the_line_of_fire_is_hit_at_once() -> None:
    source = world.yard(sees=True)
    field = world.field_of(source)
    env = world.level1_env(source, world.FLOOR_START, _own_view, field=field)
    stay = world.move_to_area(env, world.nearest_area(source, world.FLOOR_START))
    behind, ahead = np.add(world.FLOOR_START, (0.0, 200.0, 0.0)), np.add(world.FLOOR_START, (150.0, 0.0, 0.0))

    def step(enemy: Any) -> float:
        places = np.asarray(env.batch.state["positions"]).copy()
        places[0, 1] = enemy
        env.batch.state["positions"] = places
        env.batch.state["health"] = np.full((1, 2), 1e6, np.float32)
        env.step(stay)
        return 1e6 - float(np.asarray(env.batch.state["health"])[0, 1])

    beside, fired = [], 0
    while fired == 0 and len(beside) < 60:  # the gun fires when its draw is over
        beside.append(step(behind))
        fired = int(np.asarray(env.batch.state["shots_fired"])[0, 0])
    assert fired > 0
    assert set(beside) == {0.0}
    # Its reaction time is longer than two steps; the rounds that leave anyway hit.
    assert step(ahead) + step(ahead) > 0.0


def test_a_later_round_of_a_tick_leaves_with_the_kick_of_the_first() -> None:
    env = world.level1_env(world.yard(sees=True), world.FLOOR_START, _own_view)
    stay = world.move_to_area(env, world.nearest_area(world.yard(sees=True), world.FLOOR_START))

    def look() -> float:
        return float(np.asarray(env.batch.state["view"])[0, 0, 1])

    for _ in range(60):
        env.step(stay)
        if int(np.asarray(env.batch.state["shots_fired"])[0, 0]) > 1:
            break
    kicks, before = np.asarray(env.batch.state["kick_between"])[0, 0, :, 1], look()
    env.step(stay)
    assert kicks[0] == 0.0
    # The view takes the same kick in the next tick, with that of the last round.
    assert 0.0 < kicks[1] < look() - before


def test_a_blind_shot_is_heard_and_ends_at_the_first_wall() -> None:
    source = world.yard(sees=False)
    env = world.level1_env(source, world.FLOOR_START, _own_view)
    stay = world.move_to_area(env, world.nearest_area(source, world.FLOOR_START))
    for _ in range(60):
        env.step(stay)
        if int(np.asarray(env.batch.state["shots_fired"])[0, 0]) > 0:
            break
    assert int(np.asarray(env.batch.state["fired_at"])[0, 0]) >= 0
    grid = tuple(jnp.asarray(x) for x in (world.field_of(source).floors, world.field_of(source).free))
    grid = (*grid, jnp.asarray(world.field_of(source).origin))
    # The yard has no wall along +x at the learner's height, so the round leaves the map and ends nowhere; the plateau
    # behind the learner stops one.
    eye = jnp.asarray(np.add(world.FLOOR_START, (0.0, 0.0, 64.0)), jnp.float32)
    assert np.isnan(np.asarray(open_point(grid, eye, eye + jnp.asarray([0.0, 0.0, 5000.0])))).all()
    low = jnp.asarray(np.add(world.FLOOR_START, (0.0, 0.0, 40.0)), jnp.float32)
    stop = np.asarray(open_point(grid, low, low - jnp.asarray([5000.0, 0.0, 0.0])))
    assert world.EDGE - 10.0 <= stop[0] <= world.EDGE + 10.0
    shots = fireperception.shots_of(
        jnp.asarray([True, False]), jnp.zeros((2, 3)), jnp.full((2, 3), jnp.nan), fireperception.UNSILENCED_DB
    )
    heard = fireperception.observe_fire(
        fireperception.empty_buffers(1),
        shots,
        now=1.0,
        players=jnp.asarray([1]),
        positions=jnp.zeros((2, 3)),
        yaw=jnp.zeros(1),
        alive=jnp.asarray([True]),
        impact_visible=jnp.ones((1, 2), jnp.bool_),
        origin_visible=jnp.zeros((1, 2), jnp.bool_),
        key=jax.random.key(0),
    )
    assert not np.isnan(np.asarray(heard.heard_time)[0, 0])
    assert np.isnan(np.asarray(heard.seen_fire_time)[0, 0])


# The plateau's edge hides a bot on the floor from one that stands back on the plateau.
UP = (48.0, 48.0, world.PLATEAU)


def _held_fire(
    level: str,
    source: Any,
    field: Any,
    path: Any,
    monkeypatch: pytest.MonkeyPatch,
    *,
    wait: int = 0,
    steady: bool = False,
) -> tuple[Any, Any]:
    """The level's world in which the first bot stands at `UP` and holds its trigger after `wait` steps, aimed at the
    enemy, which stands at one place of `path` in each step and has 1e6 health at its start. A `steady` gun
    neither kicks nor spreads. Gives the world and its step."""
    motor = Level0Hook.tick

    def tick(self: Any, batch: Any, core: Any, own: Any, **kw: Any) -> Any:
        """The hook's own step, then the enemy on `path` and the first bot aiming at it with its trigger held."""
        core, own = motor(self, batch, core, own, **kw)
        enemy = jnp.asarray(path)[jnp.clip(kw["tick"] - 1, 0, len(path) - 1)]
        places = core["positions"].at[0].set(jnp.asarray(UP)).at[1].set(enemy)
        way = enemy - places[0]
        look = jnp.asarray([jnp.arctan2(way[1], way[0]), jnp.arctan2(way[2], jnp.hypot(way[0], way[1]))])
        core = {
            **core,
            "positions": places,
            "shot_from": places,
            "view": core["view"].at[0].set(jnp.degrees(look)),
            "shot_error": jnp.zeros_like(core["shot_error"]),
            "own_trigger": jnp.asarray([kw["tick"] > wait, False]),
            "fire_hold": jnp.asarray([False, True]),
            # The order asks for a reload while no enemy is in sight, and a gun that reloads fires nothing.
            "reload_request": jnp.zeros(2, jnp.bool_),
            "climbing": jnp.zeros(2, jnp.bool_),
            "eye_offset": jnp.zeros((2, 3), jnp.float32).at[:, 2].set(64.0),
            "health": jnp.full(2, 1e6, jnp.float32),
        }
        if steady:
            core |= {name: jnp.zeros_like(core[name]) for name in ("kick_ahead", "kick_between", "aim_punch")}
        return core, own

    monkeypatch.setattr(Level0Hook, "tick", tick)
    if level == "level1":
        env: Any = world.level1_env(source, world.FLOOR_START, field=field)
        stay = world.move_to_area(env, world.nearest_area(source, world.FLOOR_START))
    else:
        env, stay = world.level2_env(source, world.FLOOR_START, world.FLOOR_START, field=field), None
    if steady:
        engagement = world.level1_engagement(env)
        engagement._guns = engagement._guns._replace(spread_tan=jnp.zeros_like(engagement._guns.spread_tan))
    return env, env.tick if stay is None else lambda: env.step(stay)


# What the height of an eye follows from.
EYE_STATE = ("positions", "eye_offset", "eye_z", "alive", "crouched", "prone")


def peek(level: str, out: bool, monkeypatch: pytest.MonkeyPatch) -> tuple[np.ndarray[Any, Any], ...]:
    """The first bot holds its trigger on an enemy that steps out from under the edge, or back under it. For each step:
    whether a round hits, whether a round leaves, and whether the line at the new places is open. The gun is steady,
    so only the line decides."""
    source = world.yard(sees=True)
    field = world.field_of(source)
    path = np.asarray([[160.0 + 20.0 * k, 48.0, 0.0] for k in range(16)], np.float32)
    # The enemy waits at its first place until the gun is drawn.
    path = path if out else path[::-1]
    wait = 60
    path = np.concatenate([np.repeat(path[:1], wait, axis=0), path])
    env, step = _held_fire(level, source, field, path, monkeypatch, wait=wait, steady=True)
    guns = next(i for i, own in enumerate(env.batch.hook_state) if "gun_shots" in own)
    hit, shot, free = [], [], []
    grid = view_grid_of(field)  # what the bots look through
    for _ in path:
        step()
        hit.append(float(np.asarray(env.batch.state["health"])[0, 1]) < 1e6)
        shot.append(int(np.asarray(env.batch.hook_state[guns]["gun_shots"])[0, 0]) > 0)
        state = {
            name: jnp.asarray(np.asarray(env.batch.state[name])[0]) for name in EYE_STATE if name in env.batch.state
        }
        eyes = env.batch._eyes(state)
        free.append(bool(line_clear(grid, eyes[0], eyes[1])))
    return np.asarray(hit), np.asarray(shot), np.asarray(free)


@pytest.mark.parametrize("level", ["level1", "level2"])
@pytest.mark.parametrize("out", [True, False], ids=["steps_out", "steps_back"])
def test_a_hit_needs_an_open_line_at_the_places_after_the_move(
    level: str, out: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    hit, _, free = peek(level, out, monkeypatch)
    assert 0 < free.sum() < len(free)
    assert not (hit & ~free).any()
    # The first open step already lets a round through, in both directions.
    assert hit[free.argmax()] or not out
    assert hit.any()


WOOD, BRICK = ord("W"), ord("R")
RIFLE = "weapon_m14"


@pytest.mark.parametrize("level", ["level1", "level2"])
@pytest.mark.parametrize(
    ("material", "cells"),
    [(WOOD, 1), (BRICK, 12)],
    ids=["thin_wood", "thick_brick"],
)
def test_a_round_goes_through_a_thin_wall_and_loses_damage(
    level: str, material: int, cells: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    for side in ("attacker", "defender"):
        monkeypatch.setattr(f"mapgen.sim.{level}env.{side}_weapons", lambda n: [RIFLE] * n, raising=False)
    source = world.yard(sees=True)
    field = world.field_of(source)
    # A wall across the yard between the two bots, higher than both.
    wall = slice(round((260.0 - field.origin[0]) / CELL), round((260.0 - field.origin[0]) / CELL) + cells)
    floors, free = field.floors.copy(), field.free.copy()
    floors[wall], free[wall] = -np.inf, 0.0
    floors[wall, :, 0], free[wall, :, 0] = 300.0, 1000.0
    codes = np.full(floors.shape, WOOD, np.uint8)
    codes[wall] = material
    # Far enough from the plateau that the line meets no edge of it.
    place = (480.0, 48.0, 0.0)
    assert field.sight is not None
    solid = field.sight.solid.copy()
    low, high = ((260.0 + CELL * k - field.sight.origin[0]) / field.sight.origin[3] for k in (0, cells))
    solid[round(low) : round(high)] = 0xFFFFFFFF
    # The world has one grid only, the one with the wall.
    walled = replace(
        field,
        floors=floors,
        free=free,
        materials=codes,
        sight=replace(field.sight, solid=solid, view=None),
        rounds=None,
    )
    env, step = _held_fire(level, source, walled, [place], monkeypatch)
    lost = []
    for _ in range(80):
        step()
        # A tick with two rounds takes the sum of two losses, so it says nothing about one round.
        if int(np.asarray(env.batch.state["shots_fired"])[0, 0]) == 1:
            lost.append(1e6 - float(np.asarray(env.batch.state["health"])[0, 1]))
    assert lost
    if material == BRICK:
        assert max(lost) == 0.0
        assert float(np.asarray(env.batch.state["suppression"]).max()) == 0.0
        return
    away = float(np.linalg.norm(np.subtract(place, UP)))
    # The line falls from the plateau, so it is a little longer in the wall than the wall is thick.
    way = Surface("char_tex_wood", away / 2, CELL * cells * away / (place[0] - UP[0]))
    rule = {
        min(health_lost_behind(theater_values.load(), RIFLE, group, away, [way]), 100)
        for group in bullet_damage.HIT_GROUPS
    }
    hits = {x for x in lost if x > 0.0}
    assert hits
    assert all(min(abs(x - r) for r in rule) <= 1.0 for x in hits)


def test_a_teammate_behind_a_wall_stops_the_round_and_loses_nothing() -> None:
    line = [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (200.0, 0.0, 0.0)]
    walls = jnp.asarray([[0.0, 60.0, 60.0], [0.0] * 3, [0.0] * 3])
    assert float(_hits("weapon_m14", line, mates=[], walls=walls).lost[2]) > 0.0
    assert np.asarray(_hits("weapon_m14", line, mates=[1], walls=walls).lost).tolist() == [0.0, 0.0, 0.0]
