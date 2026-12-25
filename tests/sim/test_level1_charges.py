"""The C4 in the level-1 stages: every stage plays it with one input width, and the scripted bot runs from a seen charge
that is not its own and takes back one of its own that cannot take the cache."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.chargeuse import ChargeTables, charge_tables, leave_and_trigger
from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL1, LEVEL1_CACHE
from mapgen.sim.explosive_use import C4, GONE_OFF, ExplosiveFeatures
from mapgen.sim.features import CurriculumStage
from mapgen.sim.hullfield import build_field
from mapgen.sim.jaxbatch import peek
from mapgen.sim.jaxexplosives import LYING, NO_CHARGE, OWNERLESS_SECONDS, JaxExplosives
from mapgen.sim.jaxstock import COVER_FOR
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, UTILITY_LATE, Level1Env
from mapgen.sim.level1learned import flat_input
from mapgen.sim.level1order import GoalOrder
from mapgen.sim.level1policy import IdleLevel1Policy, ScriptedLevel1Policy
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.movement import RUN_SPEED
from mapgen.sim.ordercontract import CHARGE_DEADLINE
from mapgen.sim.skillknobs import TeamSkills
from mapgen.sim.utilityorder import item_went_off, ordered_item_went_off
from tests.sim.jax_support import ATTACK, DEFEND
from tests.sim.support import with_rays_like_nav
from tests.sim.test_hull_clip import _box_mesh
from tests.sim.test_level1env import _config, _region_map, _tables
from tests.sim.test_live_grenades import _charge, _facing, _look, _own, _set_state, _stand

SWITCHES = {"heads": True, "area_rows": 6, "live_grenades": True, "fire_rows": True}
LAST = next(i for i, d in enumerate(LEVEL1) if d is LEVEL1_CACHE)


def test_every_level_1_stage_plays_the_charge() -> None:
    assert all(declared.stage.features.explosives.c4 for declared in LEVEL1)


def _width(explosives: Any, flash: bool) -> int:
    config = _config(LAST, **SWITCHES)
    features = replace(config.stage.features, explosives=explosives, flash=flash, objectives="none")
    config = replace(config, stage=replace(config.stage, features=features))
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables())
    return int(flat_input(env.observation()).shape[-1])


def test_the_input_of_the_last_level_1_stages_is_that_of_every_level_2_stage() -> None:
    own = LEVEL1[LAST].stage.features
    # The cache stage and those after it.
    widths = {_width(d.stage.features.explosives, d.stage.features.flash) for d in LEVEL1[LAST:]}
    for stage in LEVEL2_STAGES:
        features = stage.features
        # A level-2 stage without explosives gives its level 1 the switches that level learned with (`level2lower`).
        plays = any(replace(features.explosives, flash=features.flash).enabled())
        widths.add(_width(*((features.explosives, features.flash) if plays else (own.explosives, own.flash))))
    assert len(widths) == 1, widths


def _start(env: Level1Env) -> None:
    """Half a second of the scripted bots, who shoot, in which nobody dies."""
    health = np.array(env.batch.state["health"])
    env.batch.state["health"] = np.full_like(health, 1e6)
    env.play(None, seconds=0.5)
    env.batch.state["health"] = health


def _seen_env(**fields: Any) -> tuple[Level1Env, np.ndarray[Any, Any]]:
    # Without low light: in the dark a bot can miss the charge. Nobody stays beside it by choice.
    config = _config(1, low_light=None, opponents="goals", **SWITCHES, **fields)
    config = replace(config, team_skills=TeamSkills(charge_stays=0.0))
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables())
    _start(env)
    at = np.asarray(peek(env.batch.state, "positions"))[0, int(env._players[0])]
    # The others stand behind the learner: a body on the line to the charge would hide it.
    area = int(peek(env.batch.state, "area_index")[0, int(env._players[0])])
    for other in range(1, 4):
        _stand(env, other, at - np.asarray([300.0, 0.0, 0.0]), 180.0, area)
    return env, at + np.asarray([100.0, 0.0, 0.0])


@pytest.mark.parametrize("owner", [1, 2])
def test_the_scripted_bot_runs_from_a_seen_charge_of_a_mate_or_an_enemy(owner: int) -> None:
    env, spot = _seen_env()
    learner = int(env._players[0])
    area = int(peek(env.batch.state, "area_index")[0, learner])
    _charge(env, int(env._players[1]) if owner == 1 else owner, spot, area)
    _facing(env, learner, spot, area=area)
    goal = int(env.sim_map.areas[area].id)  # its standing order is where it stands
    policy = ScriptedLevel1Policy(env, goal)
    centres = {a.id: np.asarray(a.center) for a in env.sim_map.areas}
    obs = _look(env)
    assert np.asarray(obs.grenade_in_view)[:, 0, 0].all()
    ways = np.asarray(policy(obs).area)[:, 0]
    for way in ways:
        assert np.linalg.norm(centres[int(way)] - spot) > np.linalg.norm(centres[goal] - spot)
    # It goes on that way when the charge is out of its view.
    blind = obs._replace(grenade_in_view=obs.grenade_in_view & False)
    assert np.asarray(policy(blind).area)[:, 0].tolist() == ways.tolist()


def test_the_scripted_bot_with_a_charge_order_does_not_run_from_the_charge_of_an_enemy() -> None:
    """Most charges that lie fell from the dead, and it cannot tell them from live ones: it would never do its order."""
    env, spot = _seen_env(contract=True)
    learner = int(env._players[0])
    area = int(peek(env.batch.state, "area_index")[0, learner])
    _charge(env, 2, spot, area)
    _facing(env, learner, spot, area=area)
    goal = int(env.sim_map.areas[area].id)
    obs = _look(env)
    assert np.asarray(obs.grenade_in_view)[:, 0, 0].all()
    assert obs.utility_kind is not None
    assert obs.explosives_held is not None
    ordered = obs._replace(
        utility_kind=jnp.zeros_like(obs.utility_kind).at[..., C4].set(1),
        utility_center=jnp.zeros_like(obs.utility_center),
        explosives_held=obs.explosives_held.at[..., C4].set(1),
    )
    assert (np.asarray(ScriptedLevel1Policy(env, goal)(ordered).area)[:, 0] == goal).all()
    unarmed = ordered._replace(explosives_held=obs.explosives_held.at[..., C4].set(0))
    assert (np.asarray(ScriptedLevel1Policy(env, goal)(unarmed).area)[:, 0] != goal).all()


def test_the_share_of_scripted_bots_that_stay_beside_a_charge_is_a_knob() -> None:
    env, spot = _seen_env()
    # A chance of each bot's own from 0 to 0.6, so 0.3 of the bots stay.
    env.config = replace(env.config, team_skills=TeamSkills(charge_stays=0.3))
    learner = int(env._players[0])
    area = int(peek(env.batch.state, "area_index")[0, learner])
    _charge(env, int(env._players[1]), spot, area)
    _facing(env, learner, spot, area=area)
    obs = _look(env)
    went = []
    for seed in range(40):
        env.seed = seed
        policy = ScriptedLevel1Policy(env, env.sim_map.areas[0].id)
        policy(obs)
        went.append(np.asarray(policy._parts[2]["to"])[:, 0] >= 0)
    assert 0.55 < np.mean(went) < 0.85


def test_the_scripted_bot_stays_by_its_own_charge() -> None:
    env, spot = _seen_env()
    learner = int(env._players[0])
    area = int(peek(env.batch.state, "area_index")[0, learner])
    _charge(env, learner, spot, area)
    _facing(env, learner, spot, area=area)
    goal = int(env.sim_map.areas[area].id)
    action = ScriptedLevel1Policy(env, goal)(_look(env))
    assert (np.asarray(action.area)[:, 0] == goal).all()


# A straight way of ten areas, long enough to get out of a blast on either side.
LINE_STEP = 400.0


def _line_map(sees: bool = False) -> SimMap:
    half = LINE_STEP / 2
    areas = tuple(
        SimArea(
            i, (x, 0.0, 0.0), 0, ((x - half, -40, 0), (x + half, -40, 0), (x + half, 40, 0), (x - half, 40, 0)), None
        )
        for i, x in ((n + 1, n * LINE_STEP) for n in range(10))
    )
    edges = tuple(
        SimEdge(a, b, LINE_STEP, LINE_STEP / RUN_SPEED, "walk")
        for a in range(1, 11)
        for b in (a - 1, a + 1)
        if 1 <= b <= 10
    )
    stage = SimStage(
        0,
        SimObjective("capture_zone", (areas[2].center[0], 0.0, 0.0), (3,)),
        SimZone("a", ATTACK, (areas[9].center,), (10,)),
        SimZone("d", DEFEND, (areas[0].center,), (1,)),
    )
    # Unless `sees`, no area sees another: nobody shoots the owner of the charge before it is set off. A blast passes
    # only between areas that see each other, on a map without walls.
    ids = [a.id for a in areas]
    seen: dict[int, list[int]] = {a: ids if sees else [] for a in ids}
    return with_rays_like_nav(SimMap("line", ATTACK, areas, edges, visibility_matrix(ids, seen), (stage,)))


def test_the_scripted_bot_is_out_of_the_blast_when_the_charge_goes_off() -> None:
    sim = _line_map()
    tables = explosives.build_tables(sim, CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    # The learner is one that runs, not one that stays by choice.
    config = replace(_config(1, **SWITCHES), episode_seconds=20.0, opponents="goals")
    config = replace(config, team_skills=TeamSkills(charge_stays=0.0))
    env = Level1Env(sim, config, 3, explosive_tables=tables)
    _start(env)
    learner, enemy = int(env._players[0]), 2
    start = np.asarray(sim.areas[5].center)
    spot = start + np.asarray([100.0, 0.0, 0.0])
    _facing(env, learner, spot, area=5)
    # The walk the batch had before the bot was moved here ends here, as after a placement.
    for key, value in (("goal", 5), ("walk", -1), ("route_length", 0)):
        _set_state(env, key, {learner: value})
    # The others stand out of the way: a body on the straight way holds a bot up.
    for other in range(1, 4):
        if other != learner:
            _stand(env, other, sim.areas[0].center, 0.0, 0)
    _charge(env, enemy, spot, 5)
    policy = ScriptedLevel1Policy(env, sim.areas[5].id)  # its standing order is where it stands
    idle = IdleLevel1Policy(env)
    radius = env.charge_blast[1]
    # The seconds the way out takes at 0.6 of the bot's walk speed, with a second to see the charge and turn.
    speed = float(np.asarray(env.batch.speeds)[learner])
    seconds = (radius - float(np.linalg.norm(spot - start))) / (0.6 * speed) + 1.0
    assert seconds < COVER_FOR
    _look(env)  # the bot takes the charge in while it still faces it
    until = float(np.asarray(env.observation().time)[0]) + seconds
    while float(np.asarray(env.observation().time)[0]) < until:
        assert not env.done
        env.step(policy(env.observation()), idle(env.observation(OPPONENT_TEAM)))
    health = np.asarray(peek(env.batch.state, "health"))[:, learner].copy()
    away = np.linalg.norm(np.asarray(peek(env.batch.state, "positions"))[:, learner] - spot, axis=-1)
    assert (away > radius).all(), away
    action = idle(env.observation(OPPONENT_TEAM))
    fires = jnp.zeros_like(action.orders.detonate).at[:, 0].set(True)
    trigger = action._replace(orders=action.orders._replace(detonate=fires, throw_only=fires))
    # The order takes its latency to arrive, and the owner its time to press.
    for _ in range(20):
        env.step(policy(env.observation()), trigger)
        if (np.asarray(_own(env)["charge_state"])[:, enemy] == NO_CHARGE).all():
            break
    assert (np.asarray(_own(env)["charge_state"])[:, enemy] == NO_CHARGE).all()
    np.testing.assert_array_equal(np.asarray(peek(env.batch.state, "health"))[:, learner], health)


def _cache_env() -> Level1Env:
    """An attack on a cache that stands so high that no charge on the ground can take it."""
    config = replace(_config(LAST, **SWITCHES), episode_seconds=12.0)
    there = _region_map().areas[-1]
    above = (there.center[0], there.center[1], there.center[2] + 2000.0)
    stage = SimStage(0, SimObjective("cache", above, (there.id,)), None, None)
    sim = replace(_region_map(), attacking_team=LEARNER_TEAM, stages=(stage,))
    return Level1Env(sim, config, 3, explosive_tables=_tables())


def test_the_scripted_bot_takes_back_a_charge_that_cannot_take_the_cache() -> None:
    env = _cache_env()
    _start(env)
    learner = int(env._players[0])
    at = np.asarray(peek(env.batch.state, "positions"))[:, learner]
    area = np.asarray(peek(env.batch.state, "area_index"))[:, learner]
    held = np.asarray(peek(env.batch.state, "explosive_count"))[:, learner, C4].copy()
    own = _own(env)
    own["charge_state"][:, learner] = LYING
    own["charge_at"][:, learner] = at + np.asarray([40.0, 0.0, 0.0])
    own["charge_area"][:, learner] = area
    policy = ScriptedLevel1Policy(env, attacks_cache=True)
    for _ in range(8):
        env.step(policy(env.observation()))
        if (np.asarray(_own(env)["charge_state"])[:, learner] == NO_CHARGE).all():
            break
    assert (np.asarray(_own(env)["charge_state"])[:, learner] == NO_CHARGE).all()
    assert (np.asarray(peek(env.batch.state, "explosive_count"))[:, learner, C4] > held).all()


def test_a_charge_order_is_done_by_the_blast_alone_on_the_device_and_on_the_host() -> None:
    ids = np.asarray([7, 9])
    # One player, one command slot: it planted a charge at area 9 at tick 20, as the slot says after a plant.
    own = {
        "command_state": np.asarray([GONE_OFF]),
        "command_tick": np.asarray([20]),
        "command_kind": np.asarray([C4]),
        "command_target": np.asarray([1]),
        "blast_tick": np.asarray([25]),
    }

    def both(blast_tick: int, near: bool, area: int) -> bool:
        state = own | {"charge_blast_tick": np.asarray([blast_tick]), "charge_near": np.asarray([near])}
        args = (np.asarray([10]), np.asarray([C4]), np.asarray([area]))
        device, _ = item_went_off(
            {k: jnp.asarray(v) for k, v in state.items()},
            jnp.asarray(ids),
            1,
            jnp.asarray([0]),
            jnp.asarray([9]),
            *(jnp.asarray(a) for a in args),
        )
        rows = {k: v[None] for k, v in state.items()}
        host, _ = ordered_item_went_off(rows, ids, 1, np.asarray([0]), np.asarray([[9]]), *(a[None] for a in args))
        assert bool(device[0]) == bool(host[0, 0])
        return bool(device[0])

    assert not both(-1, False, 9)  # laid and never set off
    assert not both(9, True, 9)  # it exploded before the order came
    assert both(30, True, 9)
    assert not both(30, False, 9)  # too far away or behind a wall


def _carry_charge(env: Level1Env, agent: int) -> None:
    """One charge in the kit of `agent`, and no other explosive."""
    for state, name in ((_own(env), "count"), (env.batch.state, "explosive_count")):
        counts = np.array(state[name])
        counts[:, agent] = 0
        counts[:, agent, C4] = 1
        state[name] = counts


def _ordered_line(y: int, sim: SimMap | None = None) -> tuple[Level1Env, int]:
    """The learner stands at one end of the line and is ordered to use its charge at the area with id `y`."""
    sim = _line_map() if sim is None else sim
    tables = explosives.build_tables(sim, CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    # Longer than the deadline of the order: the clock stands still after the last step of a round.
    config = replace(_config(1, contract=True, **SWITCHES), episode_seconds=CHARGE_DEADLINE + 10.0, opponents="goals")
    env = Level1Env(sim, config, 3, explosive_tables=tables)
    _carry_charge(env, int(env._players[0]))
    env.set_order(GoalOrder("hold", sim.areas[0].id, utility_kind="c4", utility_area=y))
    _start(env)
    learner = int(env._players[0])
    _stand(env, learner, sim.areas[0].center, 0.0, 0)
    return env, learner


def test_a_charge_that_is_thrown_and_never_set_off_does_not_do_the_order() -> None:
    env, learner = _ordered_line(1)
    idle, foes = IdleLevel1Policy(env), IdleLevel1Policy(env)
    action = idle(env.observation())
    shape = action.orders.detonate.shape
    throws = action._replace(
        orders=action.orders._replace(
            throw_kind=jnp.full(shape, -1, jnp.int32).at[:, 0].set(C4),
            throw_area=jnp.full(shape, -1, jnp.int32).at[:, 0].set(1),
            throw_only=jnp.zeros(shape, bool).at[:, 0].set(True),
        )
    )
    env.step(throws, foes(env.observation(OPPONENT_TEAM)))
    while float(np.asarray(env.observation().time)[0]) < CHARGE_DEADLINE + 1.0:
        assert not env.done
        env.step(idle(env.observation()), foes(env.observation(OPPONENT_TEAM)))
    assert (np.asarray(_own(env)["charge_state"])[:, learner] == LYING).all()
    assert np.isnan(env.utility_done_seconds()[:, 0]).all()
    assert (env.utility_failed()[:, 0] == UTILITY_LATE).all()


def _sets_off(env: Level1Env, learner: int) -> None:
    """The learner presses its trigger until its charge is gone, and one step more for what follows from the blast."""
    idle, foes = IdleLevel1Policy(env), IdleLevel1Policy(env)
    for _ in range(20):
        action = idle(env.observation())
        fires = jnp.zeros_like(action.orders.detonate).at[:, 0].set(True)
        trigger = action._replace(orders=action.orders._replace(detonate=fires, throw_only=fires))
        env.step(trigger, foes(env.observation(OPPONENT_TEAM)))
        if (np.asarray(_own(env)["charge_state"])[:, learner] == NO_CHARGE).all():
            break
    env.step(idle(env.observation()), foes(env.observation(OPPONENT_TEAM)))
    assert (np.asarray(_own(env)["charge_blast_tick"])[:, learner] >= 0).all()


def _order_done(env: Level1Env, done: bool) -> None:
    assert np.isfinite(env.utility_done_seconds()[:, 0]).tolist() == [done] * len(env.utility_done_seconds())


@pytest.mark.parametrize(("y", "done"), [(6, True), (4, True), (1, False)])
def test_a_charge_that_is_set_off_does_the_order_where_its_blast_reaches_y(y: int, done: bool) -> None:
    env, learner = _ordered_line(y, _line_map(sees=True))
    # 2000 units from its owner, who is out of the blast; area 4 comes to 600 units of it, area 1 to 1800.
    _charge(env, learner, np.asarray(env.sim_map.areas[5].center), 5)
    _sets_off(env, learner)
    _order_done(env, done)


@pytest.mark.parametrize(("beyond", "done"), [(-30.0, True), (5.0, False)])
def test_a_charge_does_the_order_up_to_the_distance_at_which_it_kills(beyond: float, done: bool) -> None:
    env, learner = _ordered_line(4, _line_map(sees=True))
    kill = next(h for h in env.batch.hooks if isinstance(h, JaxExplosives)).kill_distance()
    assert 600.0 < kill < 1200.0
    # From the near end of area 4, at x = 1400, on along the line.
    _charge(env, learner, np.asarray([1400.0 + kill + beyond, 0.0, 0.0]), 6)
    _sets_off(env, learner)
    _order_done(env, done)


@pytest.mark.parametrize(("wall", "done"), [(False, True), (True, False)])
def test_a_charge_behind_a_wall_from_y_does_not_do_the_order(wall: bool, done: bool) -> None:
    boxes: list[tuple[float, ...]] = [(-300.0, -150.0, -16.0, 3900.0, 150.0, 0.0)]
    if wall:
        boxes.append((1650.0, -150.0, 0.0, 1670.0, 150.0, 400.0))
    field = build_field(_box_mesh(boxes), np.asarray([-400.0, -250.0, 4000.0, 250.0]), (-200.0, 500.0))
    env, learner = _ordered_line(4, replace(_line_map(sees=True), hull_field=field))
    _charge(env, learner, np.asarray(env.sim_map.areas[5].center), 5)
    _sets_off(env, learner)
    _order_done(env, done)


@pytest.mark.parametrize("named", [True, False])
def test_a_charge_that_destroys_the_cache_of_y_does_the_order_however_far_y_lies(named: bool) -> None:
    config = replace(_config(LAST, contract=True, **SWITCHES), episode_seconds=12.0, opponents="goals")
    there = _region_map().areas[-1]
    # So high over its area that a charge at it is out of the killing distance of every point on the ground.
    above = (there.center[0], there.center[1], there.center[2] + 2000.0)
    stage = SimStage(0, SimObjective("cache", above, (there.id,)), None, None)
    env = Level1Env(
        replace(_region_map(), attacking_team=LEARNER_TEAM, stages=(stage,)), config, 3, explosive_tables=_tables()
    )
    y = there.id if named else _region_map().areas[0].id
    _carry_charge(env, int(env._players[0]))  # an order that finds no charge in the kit has failed
    env.set_order(GoalOrder("hold", there.id, utility_kind="c4", utility_area=y))
    _start(env)
    learner = int(env._players[0])
    _charge(env, learner, np.asarray(above), len(env.sim_map.areas) - 1)
    _sets_off(env, learner)
    _order_done(env, named)


def test_the_scripted_bot_throws_walks_out_of_its_blast_and_sets_it_off() -> None:
    # Whether this is in time for the order is not asked: on open ground the walk alone takes most of the deadline.
    env, learner = _ordered_line(2)
    policy, foes = ScriptedLevel1Policy(env, env.sim_map.areas[0].id), IdleLevel1Policy(env)
    health = np.asarray(peek(env.batch.state, "health"))[:, learner].copy()
    while float(np.asarray(env.observation().time)[0]) < CHARGE_DEADLINE:
        assert not env.done
        env.step(policy(env.observation()), foes(env.observation(OPPONENT_TEAM)))
    assert (np.asarray(_own(env)["charge_blast_tick"])[:, learner] >= 0).all()
    np.testing.assert_array_equal(np.asarray(peek(env.batch.state, "health"))[:, learner], health)


def test_the_scripted_bot_presses_at_once_when_no_area_is_out_of_the_blast() -> None:
    # Two areas, both far inside the blast of a charge in the first one.
    ids, centers = jnp.asarray([1, 2]), jnp.asarray([[0.0, 0.0, 0.0], [300.0, 0.0, 0.0]])
    tables = ChargeTables(ids, centers, jnp.ones((2, 2), bool), jnp.float32(1000.0), jnp.ones(2, bool))
    here, asked = jnp.zeros((1, 3)), jnp.full(1, jnp.nan)
    out = leave_and_trigger(tables, jnp.ones(1, bool), jnp.ones(1, bool), here, here, jnp.zeros(1), asked)
    assert (bool(out.detonate[0]), int(out.flee[0])) == (True, -1)


@pytest.mark.parametrize("owner", [1, 2])
def test_bots_that_stay_do_stay_beside_a_lying_charge_of_a_mate_or_an_enemy(owner: int) -> None:
    # Nothing makes a learned bot run: what stands in for it on both sides stays where it stands.
    env, spot = _seen_env()
    learner = int(env._players[0])
    area = int(peek(env.batch.state, "area_index")[0, learner])
    charged = int(env._players[1]) if owner == 1 else owner
    _charge(env, charged, spot, area)
    _facing(env, learner, spot, area=area)
    before = np.array(peek(env.batch.state, "positions"))
    idle, foes = IdleLevel1Policy(env), IdleLevel1Policy(env)
    env.step(idle(env.observation()), foes(env.observation(OPPONENT_TEAM)))
    for _ in range(10):
        env.step(idle(env.observation()), foes(env.observation(OPPONENT_TEAM)))
    moved = np.linalg.norm(np.asarray(peek(env.batch.state, "positions")) - before, axis=-1)
    assert (moved < 32.0).all(), moved  # within the width of a player
    assert (np.asarray(_own(env)["charge_state"])[:, charged] == LYING).all()


def test_a_bot_that_sets_off_its_charge_beside_itself_can_and_dies() -> None:
    env, learner = _ordered_line(1)
    _charge(env, learner, np.asarray(env.sim_map.areas[0].center), 0)
    _sets_off(env, learner)
    assert not np.asarray(peek(env.batch.state, "alive"))[:, learner].any()


def test_a_charge_whose_owner_dies_first_is_gone_without_a_blast() -> None:
    env, learner = _ordered_line(1)
    _charge(env, learner, np.asarray(env.sim_map.areas[0].center), 0)
    idle, foes = IdleLevel1Policy(env), IdleLevel1Policy(env)
    env.step(idle(env.observation()), foes(env.observation(OPPONENT_TEAM)))
    rows = len(env.observation().own_charge)
    for name, value in (("health", 0.0), ("alive", False)):
        state = np.array(env.batch.state[name])
        state[:, learner] = value
        env.batch.state[name] = state
    for _ in range(round(OWNERLESS_SECONDS / TICK)):
        env.step(idle(env.observation()), foes(env.observation(OPPONENT_TEAM)))
    assert (np.asarray(_own(env)["charge_state"])[:, learner] == NO_CHARGE).all()
    assert (np.asarray(_own(env)["charge_blast_tick"])[:, learner] < 0).all()
    assert not np.asarray(env._hear()).any(), "somebody still sees it"
    assert rows
    assert not np.asarray(env.observation().own_charge)[:, 0].any()


def test_the_scripted_bot_waits_with_the_trigger_while_a_mate_is_in_the_blast() -> None:
    env, learner = _ordered_line(2)
    mate = int(env._players[1])
    # The mate holds its place next to the charge; the owner is out of the blast and sees neither (the line map).
    charge = np.asarray(env.sim_map.areas[0].center) + np.asarray([100.0, 0.0, 0.0])
    _stand(env, learner, env.sim_map.areas[9].center, 0.0, 9)
    _stand(env, mate, charge, 0.0, 0)
    _charge(env, learner, charge, 0)
    policy = ScriptedLevel1Policy(env, env.sim_map.areas[0].id)
    action = policy(env.observation())
    assert not np.asarray(action.orders.detonate)[:, 0].any()
    _stand(env, mate, env.sim_map.areas[8].center, 0.0, 8)
    action = policy(env.observation())
    assert np.asarray(action.orders.detonate)[:, 0].all()


def test_the_way_out_of_an_own_blast_leads_out_of_a_mates_too() -> None:
    # Two bots whose charges lie at the two ends of the middle of a line: each goes where neither blast gets to.
    sim = _line_map()
    tables = charge_tables(sim, None, 1200.0)
    centers = jnp.asarray(tables.centers)
    charges = centers[jnp.asarray([3, 5])]
    time, asked = jnp.zeros(2), jnp.full(2, jnp.nan)
    out = leave_and_trigger(tables, jnp.ones(2, bool), jnp.ones(2, bool), charges, charges, time, asked)
    assert not np.asarray(out.detonate).any()
    for way in np.asarray(out.flee):
        row = list(np.asarray(tables.ids)).index(way)
        assert (np.linalg.norm(np.asarray(centers[row] - charges), axis=-1) >= 1200.0).all()


def test_a_bot_that_level_2_leads_gets_out_of_its_blast_and_sets_its_charge_off() -> None:
    sim = _line_map()
    # The blast passes along the line although no eye does, so nobody shoots the owner on its way.
    tables = explosives.build_tables(_line_map(sees=True), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    stage = CurriculumStage("test", replace(LEVEL2_STAGES[1].features, explosives=ExplosiveFeatures(c4=True)))
    config = Level2Config(stage=stage, attackers=3, defenders=1, rounds=1, kit=(("c4", 1),))
    env = Level2Env(sim, config, 4, explosive_tables=tables)
    env.tick()
    own = next(o for h, o in zip(env.batch.hooks, env.batch.hook_state, strict=True) if isinstance(h, JaxExplosives))
    at = np.asarray(sim.areas[5].center, np.float32)
    # On the defender's side, so that the way out leads to the team and not to the defender, who would shoot the bot.
    charge = at - np.asarray([200.0, 0.0, 0.0], np.float32)
    for state, key, value in (
        (env.batch.state, "positions", at),
        (env.batch.state, "area_index", 5),
        (env.batch.state, "goal", 5),
        (env.batch.state, "walk", -1),
        (env.batch.state, "route_length", 0),
        (own, "charge_state", LYING),
        (own, "charge_at", charge),
        (own, "charge_area", 5),
    ):
        leaf = np.array(state[key])
        leaf[:, 0] = value
        state[key] = leaf
    health = float(np.asarray(env.batch.state["health"])[0, 0])
    for _ in range(round(25.0 / TICK)):
        env.tick()
        own = next(
            o for h, o in zip(env.batch.hooks, env.batch.hook_state, strict=True) if isinstance(h, JaxExplosives)
        )
        if int(np.asarray(own["charge_blast_tick"])[0, 0]) >= 0:
            break
    assert int(np.asarray(own["charge_blast_tick"])[0, 0]) >= 0
    assert float(np.asarray(env.batch.state["health"])[0, 0]) == health
    kill = next(h for h in env.batch.hooks if isinstance(h, JaxExplosives)).kill_distance()
    assert np.linalg.norm(np.asarray(env.batch.state["positions"])[0, 0] - charge) > kill


def _two_charges(env: Level1Env, learner: int) -> int:
    """The learner's two charges lie at the far end of the line; returns the column of the older one."""
    older = learner + len(env.batch.team)
    for column, area in ((learner, 8), (older, 9)):
        _charge(env, column, np.asarray(env.sim_map.areas[area].center), area)
    return older


def test_one_press_sets_off_both_charges_of_a_player_one_tick_apart() -> None:
    env, learner = _ordered_line(9, _line_map(sees=True))
    older = _two_charges(env, learner)
    idle, foes = IdleLevel1Policy(env), IdleLevel1Policy(env)
    out = []
    for _ in range(30):
        action = idle(env.observation())
        fires = jnp.zeros_like(action.orders.detonate).at[:, 0].set(True)
        trigger = action._replace(orders=action.orders._replace(detonate=fires, throw_only=fires))
        env.step(trigger, foes(env.observation(OPPONENT_TEAM)))
        state = np.asarray(_own(env)["charge_state"])[:, [learner, older]]
        out.append((state != NO_CHARGE).sum(axis=1).tolist())
        if not any(out[-1]):
            break
    # Both lie or are set off, then one is left for a tick, then none.
    assert out[-1] == [0, 0]
    assert out[-2] == [1, 1]
    assert out[-3] == [2, 2]


def test_both_charges_of_a_player_who_dies_are_gone() -> None:
    env, learner = _ordered_line(9)
    older = _two_charges(env, learner)
    for name, value in (("health", 0.0), ("alive", False)):
        _set_state(env, name, {learner: value})
    idle, foes = IdleLevel1Policy(env), IdleLevel1Policy(env)
    for _ in range(round(OWNERLESS_SECONDS / TICK)):
        env.step(idle(env.observation()), foes(env.observation(OPPONENT_TEAM)))
    assert (np.asarray(_own(env)["charge_state"])[:, [learner, older]] == NO_CHARGE).all()
    assert (np.asarray(_own(env)["charge_blast_tick"])[:, learner] < 0).all()
