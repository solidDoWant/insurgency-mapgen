"""Consolidated micro-tests: weapons slow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import (
    aimexam,
    explosives,
    guns,
    kit_table,
    level0env,
    level0order,
    level0recoil,
    shootexam,
    weapon_stats,
)
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.bullet_damage import HIT_GROUPS
from mapgen.sim.bullet_pierce import BODY_SHARE_FRONT, pierce_table
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import KINDS, ExplosiveCommand, ExplosiveFeatures
from mapgen.sim.grenadeenv import MOLOTOV_RELEASE, RELEASE
from mapgen.sim.guns import GUNS, Gun, stat_row, takes_magazines_of
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies, JaxTeam, next_power_of_two
from mapgen.sim.jaxbullets import BulletHits
from mapgen.sim.jaxdrops import drop_on_death, no_items, pickup_taking, plain_rules
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.jaxguns import NONE, gun_state, gun_tables, gun_tick
from mapgen.sim.jaxkits import JaxKits
from mapgen.sim.jaxmotor import IntentArrays, command, idle_intents
from mapgen.sim.kit_draw import DrawnGun, DrawnKit, Pool
from mapgen.sim.kits import kit_guns, secondary_guns, secondary_of
from mapgen.sim.ladders import MOUNT_UP_SECONDS
from mapgen.sim.level0env import Level0Config, Observation, Policy, rollout, scripted_policy
from mapgen.sim.level0exam import SETTINGS
from mapgen.sim.level0hook import Level0Hook, Level0Switches
from mapgen.sim.level0order import to_intents
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, no_action
from mapgen.sim.settings import Level0Knobs
from tests.sim import parity_puppets as puppets
from tests.sim import parity_world
from tests.sim import parity_world as world
from tests.sim import test_step_together as together
from tests.sim.extrapolating import extrapolating_policy
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_fire_perception import _idle

# --- test_chosen_guns_seen ---

GUN = "weapon_m16a4"

ROUNDS, AGENTS = (2, 3)


def _kit(*upgrades: str) -> DrawnKit:
    return DrawnKit("template_rifleman_security_coop", "security", (DrawnGun(GUN, upgrades),))


def _placed(*upgrades: str) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """How far off (R x slots: degrees, and units) a player places the shots of a teammate 300 units away, in its sight.
    The round starts with plain guns only. The teammate's next life has the kit with `upgrades`."""
    pool = Pool.live()
    pellets = max(weapon_stats.pellets_of(pool.stats, name) for name in pool.stats["ammo"])
    lives = np.zeros((ROUNDS, AGENTS, kit_table.LIVES), np.int32)
    first = kit_table.padded(kit_table.table(pool, [_kit()], lives, np.zeros((ROUNDS, AGENTS), np.int32)), pellets)
    wardrobe = kit_table.Wardrobe(pool, first, room=4)
    kits = JaxKits(wardrobe.table, changes=True, armour_classes=kit_table.armour_classes(wardrobe.table))
    fight = JaxEngagement(["rifle"] * AGENTS, kit_table=wardrobe.table)
    sim_map = corridor_map(sight=4)
    agents = [AgentSpec(ATTACK, ((6,),)), AgentSpec(ATTACK, ((3,),)), AgentSpec(DEFEND, ((10,),))]
    team = JaxTeam(_idle, lambda players: jnp.zeros(players, jnp.float32), jnp.float32(0))
    views = JaxPolicies(sim_map, {ATTACK: team, DEFEND: team}, [3], fire_perception=True)
    batch = JaxBatch(
        sim_map, agents, seed=5, rounds=ROUNDS, time_limit=30.0, hooks=(kits, fight, views), ends_on_arrival=False
    )
    assert fight._guns is not None
    assert not np.asarray(fight._guns.tracer).any()
    assert "light_shows" in batch.state
    batch.step()
    (row,), _, new = wardrobe.add([_kit(*upgrades)])
    kits.refill(wardrobe.table)
    fight.refill(wardrobe.table, new)
    views.refill(fight.gun_names)
    rows, respawns = (np.array(batch.hook_state[0]["rows"]), np.array(batch.state["respawns"]))
    rows[:, 0], respawns[:, 0] = (row, respawns[:, 0] + 1)
    batch.hook_state[0]["rows"], batch.state["respawns"] = (rows, respawns)
    for _ in range(30):
        batch.state["health"] = np.full((ROUNDS, AGENTS), 100.0, np.float32)
        batch.state["alive"] = np.ones((ROUNDS, AGENTS), bool)
        batch.step()
    assert (np.asarray(batch.state["kit_row"])[:, 0] == row).all()
    own, at = (batch.hook_state[2], np.asarray(batch.state["positions"]))
    away = at[:, 0] - at[:, 1]
    true = np.degrees(np.arctan2(away[:, 1], away[:, 0]))[:, None]
    heard = np.asarray(own[f"perceived.heard_yaw.{ATTACK}"])[:, 1]
    distance = np.asarray(own[f"perceived.heard_distance.{ATTACK}"])[:, 1]
    off = np.abs((heard - true + 180.0) % 360.0 - 180.0)
    return (off, np.abs(distance - np.linalg.norm(away, axis=1)[:, None]))


def test_the_line_of_a_tracer_gun_chosen_during_a_round_is_seen() -> None:
    line, plain = (_placed("ammo_tracer_m16a4"), _placed())
    for with_line, without in zip(line, plain, strict=True):
        assert np.isfinite(without).all()
        assert (with_line <= without + 0.001).all()
        assert (with_line < 0.9 * without).any()


# --- test_gun_after_ladder ---

WEAPONS = ("weapon_m4a1", "weapon_m9")

ON, AFTER = (30, 120)


def _guns() -> list[guns.Gun]:
    doc = weapon_stats.load()
    return [weapon_stats.gun(doc, weapon_stats.configure(doc, weapon)) for weapon in WEAPONS]


def _play(*, trigger_on_ladder: bool = True) -> dict[str, np.ndarray[Any, Any]]:
    """Both guns, ready and short of rounds, with a reload under way as their bots mount a ladder. They stay `ON` ticks
    on it, then hold the trigger and ask for a reload in every tick of `AFTER` more."""
    held = _guns()
    tables = gun_tables(held)
    state = {name: jnp.asarray(value[0]) for name, value in gun_state(held, tables, 1).items()}
    count = len(held)
    yes, no = (jnp.ones(count, bool), jnp.zeros(count, bool))

    def one(g: Any, tick: Any) -> Any:
        on = tick < ON
        g = gun_tick(
            tables,
            g,
            alive=yes,
            aiming=jnp.where(on, no | trigger_on_ladder, yes),
            live=yes,
            tick=jnp.int32(1),
            target=jnp.zeros(count, jnp.int32),
            key=jax.random.key(0),
            on_ladder=yes & on,
            reload_request=jnp.where(on, no, tick < ON + 5),
        )
        return (g, {name: g[name] for name in ("shots", "kind", "clip", "mags")})

    start = {**state, "wait": jnp.zeros(count), "clip": state["clip"] - 5, "kind": jnp.ones(count, jnp.int32)}
    start["reload"] = jnp.full(count, 1.0, jnp.float32)
    _, out = jax.jit(lambda g: jax.lax.scan(one, g, jnp.arange(ON + AFTER)))(start)
    return {name: np.asarray(value) for name, value in out.items()}


def test_each_gun_fires_its_own_draw_time_after_the_ladder() -> None:
    draws = [float(g.draw or 0.0) for g in _guns()]
    assert abs(draws[0] - draws[1]) > 2 * TICK
    out = _play()
    assert not out["shots"][:ON].any()
    for bot, draw in enumerate(draws):
        first = int(np.argmax(out["shots"][ON:, bot] > 0))
        assert out["shots"][ON:, bot].any()
        assert first * TICK == pytest.approx(draw, abs=TICK)


def test_a_reload_under_way_stops_at_the_ladder_and_none_starts_in_the_draw() -> None:
    out = _play()
    start = _play()["clip"][0]
    assert (out["kind"][:ON] == NONE).all()
    assert (out["clip"][ON - 1] == start).all()
    assert (out["kind"][ON : ON + 5] == NONE).all()
    assert (out["mags"][ON + 5] == out["mags"][0]).all()


def test_the_move_type_is_the_ladders_from_the_end_of_the_mount_to_the_end_of_the_climb() -> None:
    ends = jnp.asarray([[(0.0, 0.0, 0.0), (0.0, 0.0, 120.0)]])
    dt = 0.1
    steps = jnp.arange(20)
    on = np.asarray(level0env.on_the_ladder(ends, jnp.zeros(20, jnp.int32), steps, dt))
    seconds = np.arange(20) * dt
    assert (on == (seconds >= MOUNT_UP_SECONDS) & (seconds < MOUNT_UP_SECONDS + 1.0)).all()
    assert not np.asarray(level0env.on_the_ladder(ends, jnp.full(20, -1), steps, dt)).any()


# --- test_gun_in_hand ---

RIFLE, SMG = ("weapon_m4a1", "weapon_mp5")

FIRES_AT = 40


class Seen(NamedTuple):
    """What the level 0 keeps: its steps so far and the weapon input of the last one."""

    steps: Any
    weapon: Any


def _hold(params: Any, carry: Seen, own: Any, order: Any) -> tuple[Any, Seen]:
    """Stand still, look ahead, and hold the trigger from step `FIRES_AT` on."""
    del params
    intents = level0order.to_intents(order)._replace(
        fire=carry.steps >= FIRES_AT,
        view_change=jnp.zeros(2, jnp.float32),
        move_to=jnp.int32(-1),
        has_move_point=jnp.bool_(False),
    )
    return (intents, Seen(carry.steps + 1, own.own_weapon))


def _played(monkeypatch: pytest.MonkeyPatch, guns: tuple[str, str], *, switch: bool) -> tuple[Any, list[float]]:
    """The weapon input when the learner starts to fire, and its view pitch after each of the next ticks."""
    primary, secondary = guns
    monkeypatch.setattr("mapgen.sim.level1env.attacker_weapons", lambda count: [primary] * count)
    for where in ("mapgen.sim.kits.secondary_of", "mapgen.sim.level1env.secondary_of"):
        monkeypatch.setattr(where, lambda weapon, doc=None: secondary)
    source = parity_world.yard(sees=True)
    env = parity_world.level1_env(
        source,
        parity_world.FLOOR_START,
        _hold,
        switches=Level0Switches(loadout_guns="full"),
        carry=Seen(jnp.int32(0), jnp.zeros(len(weapon_stats.LAYOUT), jnp.float32)),
        secondary_gun=True,
        ahead=True,
    )
    stay = parity_world.move_to_area(env, parity_world.nearest_area(source, parity_world.FLOOR_START))
    orders = jax.tree.map(lambda x: jnp.broadcast_to(x, (1, *x.shape)), no_action(1, heads=True).orders)
    hook: Any = env.batch.hooks[0]
    weapon, pitch = (None, [])
    for k in range(FIRES_AT + 6):
        asks = jnp.full((1, 1), 1 if switch and k == 0 else -1, jnp.int32)
        env.step(stay._replace(orders=orders._replace(active=jnp.ones((1, 1), bool), switch_to=asks)))
        if k == FIRES_AT:
            own = env.batch.hook_state[0]
            tree = jax.tree.unflatten(hook._tree, [own[name] for name in hook._names])
            weapon = np.asarray(tree["carry"].net.weapon)[0, 0]
        if k >= FIRES_AT:
            pitch.append(float(np.asarray(env.batch.state["view"])[0, 0, 1]))
    return (weapon, pitch)


def test_after_a_switch_the_weapon_input_and_the_recoil_are_those_of_the_gun_in_hand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    switched, climb = _played(monkeypatch, (RIFLE, SMG), switch=True)
    spawned, spawned_climb = _played(monkeypatch, (SMG, RIFLE), switch=False)
    kept, kept_climb = _played(monkeypatch, (RIFLE, SMG), switch=False)
    assert switched.tolist() == spawned.tolist()
    assert climb == spawned_climb
    assert switched.tolist() != kept.tolist()
    assert climb != kept_climb
    assert climb[-1] != climb[0]


def test_the_gun_of_a_class_kit_kicks_with_the_grip_that_its_class_buys(monkeypatch: pytest.MonkeyPatch) -> None:
    source = parity_world.yard(sees=True)

    def climb(weapon: str) -> Any:
        monkeypatch.setattr("mapgen.sim.level1env.attacker_weapons", lambda count: [weapon] * count)
        carry = Seen(jnp.int32(0), jnp.zeros(len(weapon_stats.LAYOUT), jnp.float32))
        env = parity_world.level1_env(source, parity_world.FLOOR_START, _hold, carry=carry)
        hook: Any = env.batch.hooks[0]
        bare = level0recoil.table_of(weapon)
        return np.asarray(hook.recoil_tables.vertical)[0] / np.asarray(bare.vertical)

    np.testing.assert_allclose(climb("weapon_mk18"), 0.7, rtol=1e-05)
    np.testing.assert_allclose(climb("weapon_m14"), 1.0, rtol=1e-05)


# --- test_gun_waits_after_throw ---

WEAPON = "weapon_m4a1"

_gun_waits_after_throw_GOLDEN = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text(encoding="utf-8")
)

DRAW = float(
    next(
        v["expected"]
        for v in _gun_waits_after_throw_GOLDEN["values"]
        if v["name"] == f"rack.{WEAPON}.pickup.wait.ready"
    )
)

THROW_TICK = 40


def _shots(kind: str | None, *, held: int = 1, until: int = 150) -> list[int]:
    """The rounds of each tick of a bot with an enemy in sight all the time, which throws `kind` at `THROW_TICK`."""
    sim = corridor_map(sight=10)
    tables = explosives.build_tables(sim, CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    commands = [] if kind is None else [ExplosiveCommand(0, THROW_TICK, 0, kind, 3)]
    features = ExplosiveFeatures(frag=True, smoke=True, flash=True, fire=True)
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((6,),))]
    guns = JaxEngagement(["rifle", "rifle"], rate_scales=[0.0, 0.0], guns=[GUNS[WEAPON]] * 2)
    throws = JaxExplosives(tables, [{} if kind is None else {kind: held}, {}], commands, features=features)
    batch = JaxBatch(sim, agents, seed=3, rounds=1, time_limit=30.0, hooks=(throws, guns), ends_on_arrival=False)
    batch.hook_state[-1]["gun_clip"][:] = 10000
    shots = []
    for _ in range(until):
        batch.step()
        shots.append(int(np.asarray(batch.hook_state[-1]["gun_shots"])[0, 0]))
    return shots


@pytest.mark.parametrize("kind", ["frag", "smoke", "flash", "fire"])
def test_a_thrower_with_the_trigger_held_fires_only_once_its_gun_is_drawn(kind: str) -> None:
    shots = _shots(kind)
    assert sum(shots[THROW_TICK - 3 : THROW_TICK - 1]) > 0
    fired = [i + 1 for i, n in enumerate(shots) if n > 0 and i + 1 > THROW_TICK]
    release = MOLOTOV_RELEASE if kind == "fire" else RELEASE[0]
    ready = THROW_TICK * TICK + release + DRAW
    assert fired[0] * TICK >= ready - TICK / 2
    if kind != "flash":
        assert fired[0] * TICK <= ready + 2 * TICK


def test_a_refused_throw_costs_no_gun_time() -> None:
    assert _shots("frag", held=0, until=60) == _shots(None, until=60)


def _fires_and_throws(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    """Holds the trigger whatever its order says, and throws all its frags at the area in its carry."""
    del params, own
    frag = jnp.int32(KINDS.index("frag"))
    return (to_intents(order)._replace(fire=jnp.bool_(True), throw_kind=frag, throw_area=carry), carry)


def test_a_level0_that_always_fires_waits_for_its_gun_after_a_throw() -> None:
    source = world.yard(sees=True)
    env = world.level1_env(source, world.FLOOR_START, _fires_and_throws, carry=jnp.int32(-1))
    stay = world.move_to_area(env, world.nearest_area(source, world.FLOOR_START))
    throws: Any = next(h for h in env.batch.hooks if isinstance(h, JaxExplosives))
    puppets.step_level1(env, stay)
    here = int(np.asarray(env.batch.state["area_index"])[0, 0])
    frag = int(throws._land_kind[KINDS.index("frag")])
    can = np.asarray(throws._throw)[0, here] & np.asarray(throws._land_valid)[0, here, :, frag]
    area = np.flatnonzero(np.asarray(throws._area_index) == np.flatnonzero(can)[-1])[0]
    world.set_carry(env, jnp.full((1, 1), area, jnp.int32))
    shots, busy = ([], [])
    for tick in range(2, 60):
        puppets.step_level1(env, stay)
        free_at = float(np.asarray(env.batch.state["hands_free_at"])[0, 0])
        shots.append(int(np.asarray(env.batch.state["shots_fired"])[0, 0]))
        busy.append(free_at > 0 and free_at + DRAW / 2 > tick * TICK)
    first, last = (busy.index(True), len(busy) - 1 - busy[::-1].index(True))
    assert (last - first + 1) * TICK >= RELEASE[0]
    assert not any(shots[first : last + 1])
    assert any(shots[last + 1 :])


# --- test_pickup_magazines ---

_pickup_magazines_GOLDEN = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text(encoding="utf-8")
)

LOADED = {
    row["name"]: bool(row["expected"])
    for row in _pickup_magazines_GOLDEN["values"]
    if row["name"].startswith("ammo_pickup.")
}


def _spares_after(picked: Gun, carried: Gun) -> tuple[Any, Any]:
    """The spare rows of an agent with `carried` before and after it takes `picked` from an agent that died there."""
    guns = [picked, carried]
    tables = gun_tables(guns)
    g = {k: jnp.asarray(v[0]) for k, v in gun_state(guns, tables, 1).items()}
    before = np.asarray(g["mags"])[1]
    at, view = (jnp.zeros((2, 3)), jnp.asarray([[0.0, 0.0, -1.0]] * 2))
    dead, alive = (jnp.asarray([True, False]), jnp.asarray([False, True]))
    items, g, held = drop_on_death(no_items(), g, jnp.zeros(2, jnp.int32), at, dead)
    _, g, _, _ = pickup_taking(
        items,
        g,
        held,
        at,
        eyes=at + jnp.asarray([0.0, 0.0, 64.0]),
        views=view,
        alive=alive,
        want=alive,
        draw=tables.draw,
        rules=plain_rules(len(guns), 2, tables.fits),
    )
    assert int(g["kit"][1]) == 0
    return (before, np.asarray(g["mags"])[1])


@pytest.mark.parametrize("name", sorted(LOADED))
def test_an_agent_keeps_the_magazines_that_the_engine_loads_into_the_gun_it_picks_up(name: str) -> None:
    picked, carried = name.removeprefix("ammo_pickup.").removesuffix(".loaded").split(".")
    before, after = _spares_after(stat_row(picked), stat_row(carried))
    assert before.sum() > 0
    assert after.tolist() == (before if LOADED[name] else np.zeros_like(before)).tolist()


def test_a_shotgun_takes_the_loose_shells_of_another_and_not_the_magazines_of_a_rifle() -> None:
    before, after = _spares_after(stat_row("weapon_m590"), stat_row("weapon_toz"))
    assert after.tolist() == before.tolist()
    assert not takes_magazines_of(stat_row("weapon_m590"), stat_row("weapon_m4a1"))
    assert takes_magazines_of(stat_row("weapon_mk18"), stat_row("weapon_mk18"))


# --- test_reload_order_exam ---

CONFIG = Level0Config(
    batch=32, episode_seconds=12.0, guns="full", start_rounds=0.5, orders=True, order_stage="move-and-shoot"
)


def _fires_every_step(obs: Observation, key: Array) -> IntentArrays:
    """Holds the trigger, so every gun runs dry and the order asks for a reload."""
    base = scripted_policy(obs, key)
    return base._replace(fire=jnp.ones_like(base.fire))


def _never_asks(obs: Observation, key: Array) -> IntentArrays:
    """Holds the trigger and never asks for a reload with its own intent."""
    base = _fires_every_step(obs, key)
    return base._replace(reload=jnp.zeros_like(base.reload))


def _scores(policy: Policy) -> dict[str, float]:
    played = rollout(jax.random.key(1), CONFIG, policy)
    return shootexam.reload_order_scores(played, CONFIG.dt)


def test_an_ordered_reload_runs_to_its_end_in_the_guns_reload_time() -> None:
    scores = _scores(_fires_every_step)
    assert scores["reload_order_done"] >= 0.4
    assert 1.0 <= scores["reload_order_seconds"] <= 4.5


def test_a_policy_cannot_drop_the_ordered_reload() -> None:
    assert _scores(_never_asks) == _scores(_fires_every_step)


def test_the_exam_rule_fails_an_ordered_reload_left_undone_or_late() -> None:
    other = {"hit_rate_in_sight": 0.5, "path_error": 1.0, "return": 1.0}
    bench = {**other, **_scores(_fires_every_step)}
    assert np.isfinite(bench["reload_order_seconds"])
    for broken in (
        {**bench, "reload_order_done": 0.0},
        {**bench, "reload_order_seconds": bench["reload_order_seconds"] + 2 * shootexam.RELOAD_MARGIN},
    ):
        results = {"policy": dict.fromkeys(SETTINGS, broken), "benchmark": dict.fromkeys(SETTINGS, bench)}
        rules = shootexam._rules({**results, "warm_start": results["benchmark"]})
        assert not any(rules["reload_order"].values())


# --- test_second_gun_bullets ---

STRONG = "weapon_m14"

WEAK = "weapon_mp5"

RANGE = 3000.0


def _fire(bullets: BulletHits, rows: Any = None, *, alone: bool = False) -> np.ndarray[Any, Any]:
    """The health lost by three agents when agent 0 fires one round at agent 1, with agent 2 in line behind it. With
    `alone`, agent 1 is away and the round is fired at agent 2."""
    lost, *_ = bullets.tick(
        key=jax.random.key(0),
        shots=jnp.asarray([1, 0, 0], jnp.int32),
        target=jnp.asarray([2 if alone else 1, 0, 0], jnp.int32),
        distance=jnp.asarray([RANGE + 100.0 if alone else RANGE, 1.0, 1.0]),
        stance=jnp.zeros(3, jnp.int32),
        aim_group=jnp.full(3, HIT_GROUPS.index("stomach"), jnp.int32),
        spread_tan=jnp.zeros(3),
        positions=jnp.asarray([[0.0, 0.0, 0.0], [RANGE, 0.0, 0.0], [RANGE + 100.0, 0.0, 0.0]], jnp.float32),
        bodies=jnp.asarray([[False, not alone, True], [False] * 3, [False] * 3]),
        weapon_rows=rows,
    )
    return np.asarray(lost)


@pytest.mark.xdist_group("heavy-sim-files")
def test_a_round_of_the_gun_in_hand_takes_that_guns_damage_and_power() -> None:
    held = BulletHits([WEAK] * 3, [0.1] * 3, aim_spread=[0.0] * 3, spare_weapons=[STRONG], spare_cycles=[0.1])
    own = BulletHits([STRONG] * 3, [0.1] * 3, aim_spread=[0.0] * 3)
    switched = _fire(held, jnp.asarray([3, 1, 2], jnp.int32))
    assert switched.tolist() == _fire(own).tolist()
    assert switched[2] > 0
    primary = _fire(held)
    assert 0 < primary[1] < switched[1]
    assert 0 < primary[2] < switched[2]
    alone = _fire(held, alone=True)
    assert alone[1] == 0
    assert primary[2] == pytest.approx(BODY_SHARE_FRONT * alone[2], abs=1.0)


@pytest.mark.xdist_group("heavy-sim-files")
def test_secondary_guns_with_bullet_damage_need_the_name_of_each_secondary() -> None:
    weapons = ["weapon_mk18", "weapon_akm"]
    guns, secondaries = (kit_guns(weapons), secondary_guns(weapons))
    with pytest.raises(ValueError, match="weapon name of each secondary"):
        JaxEngagement(["rifle"] * 2, guns=guns, secondaries=secondaries, bullet_weapons=weapons)
    names = [secondary_of(w) for w in weapons]
    engagement = JaxEngagement(
        ["rifle"] * 2, guns=guns, secondaries=secondaries, bullet_weapons=weapons, secondary_weapons=names
    )
    assert engagement._bullets is not None
    assert set(names) <= set(engagement._bullets.weapons)
    with pytest.raises(ValueError, match="no damage curve for weapon_none_such"):
        JaxEngagement(
            ["rifle"] * 2,
            guns=guns,
            secondaries=secondaries,
            bullet_weapons=weapons,
            secondary_weapons=["weapon_none_such", names[1]],
        )
    with pytest.raises(ValueError, match="no penetration power for weapon_m9"):
        pierce_table(["weapon_m9"], theater="stock")


# --- test_weapon_reset_programs ---


def _text(**changes: Any) -> str:
    """The program that `reset` compiles for a small batch with these config values, not compiled."""
    config = Level0Config(batch=2, episode_seconds=1.0, map_seeds=1, guns="full", **changes)
    program: Any = level0env._compiled_reset(config)
    arguments = (level0env.map_tables(config), level0env.knob_range_array(config), level0env.weapon_tables(config))
    return program.lower(jax.random.key(0), *arguments).as_text()


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ({"weapon": "weapon_m4a1"}, {"weapon": "weapon_m16a4"}),
        ({"launcher": "weapon_rpg7"}, {"launcher": "weapon_at4"}),
        ({"weapon": "weapon_mp5", "target_health": True}, {"weapon": "weapon_akm", "target_health": True}),
    ],
)
def test_the_resets_of_two_weapons_are_one_program(one: dict[str, Any], other: dict[str, Any]) -> None:
    assert _text(**one) == _text(**other)


# --- test_extrapolating_lead ---

BATCH = 32


def _mixed_lead(look_ahead: float) -> float | None:
    lead: float | None = aimexam._leads(
        extrapolating_policy(look_ahead), Level0Config(batch=BATCH), BATCH, aimexam.EXAM_SEED
    )["mixed"]
    return lead


def test_an_extrapolating_controller_leads_the_moving_target_on_the_micro_map() -> None:
    lead = _mixed_lead(0.1)
    assert lead is not None
    assert lead > 0.0


def test_the_exam_reports_a_lead_for_the_extrapolating_controller_and_none_for_the_scripted_one() -> None:
    report = aimexam.run(
        extrapolating_policy(0.1),
        benchmark=scripted_policy,
        warm_start=scripted_policy,
        training=Level0Config(batch=BATCH),
        batch=BATCH,
    )
    assert report["leads_moving_target"] is True
    scripted = aimexam.run(
        scripted_policy,
        benchmark=scripted_policy,
        warm_start=scripted_policy,
        training=Level0Config(batch=BATCH),
        batch=BATCH,
    )
    assert scripted["leads_moving_target"] is False


# --- test_trigger_after_reaction ---

QUICK, SLOW = (0.15, 0.375)

TICKS = 9


def _fires(obs: Any, state: Any, params: Any, key: Any) -> Any:
    """Aim at the other bot and hold the trigger, from the first tick on."""
    other = 1 - jnp.asarray(obs.players, jnp.int32)
    intents = idle_intents(obs.alive.shape[0])
    return (command(intents._replace(aim_at=other, fire=jnp.ones(other.shape, jnp.bool_))), state)


@pytest.mark.parametrize("quick", [0, 1])
def test_no_round_leaves_before_the_bot_has_turned_to_its_target(quick: int) -> None:
    ids = (1, 2, 5, 9)
    sim = together._region(ids)
    team = JaxTeam(_fires, jnp.zeros, together._PARAMS)
    knobs = [Level0Knobs(reaction_time=QUICK if i == quick else SLOW) for i in range(2)]
    hook = Level0Hook(
        JaxPolicies(sim, {LEARNER_TEAM: team, OPPONENT_TEAM: team}, list(ids)),
        LEARNER_TEAM,
        None,
        (),
        scripted_teams=(LEARNER_TEAM, OPPONENT_TEAM),
        latency=0,
        knobs=knobs,
    )
    agents = [AgentSpec(t, tuple((i,) for i in ids)) for t in (LEARNER_TEAM, OPPONENT_TEAM)]
    batch = JaxBatch(
        sim, agents, seed=7, rounds=1, time_limit=40.0, hooks=(hook,), ends_on_arrival=False, bucket=next_power_of_two
    )
    batch.place(np.ones((1, 2), bool), np.asarray([[2, 1]]))
    held, views = ([], [])
    for _ in range(TICKS):
        batch.step()
        held.append(np.asarray(batch.state["fire_hold"])[0].copy())
        views.append(np.asarray(batch.state["view"])[0].copy())
    turned = (np.asarray(views) != views[0]).any(axis=-1)
    assert turned.any(axis=0).all(), "a bot never turned"
    np.testing.assert_array_equal(np.asarray(held), ~turned)
    first = turned.argmax(axis=0)
    assert first[quick] < first[1 - quick]
