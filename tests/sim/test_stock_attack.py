"""How a stock bot moves in an attack: its firing position, its advance, its fight in place and the search after a lost
enemy (`mapgen.sim.jaxstock._fight`)."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import jaxstock
from mapgen.sim.fireperception import BOT_ATTACK_MOVES, BOT_ATTACK_RANGES
from mapgen.sim.hullfield import HullField, build_field, mesh_triangles
from mapgen.sim.policy import STANCES
from tests.sim.test_jax_stock import ATTACKER, CENTRES, QUIET, READS, _Bots, _hold_map
from tests.sim.test_sight_field import SPAN, _mesh

J = jaxstock
CROUCH = STANCES.index("crouch")
STEP = 0.1


def _walls(x: float, *boxes: tuple[float, ...]) -> HullField:
    """The field of these walls, around the place `x` of the corridor."""
    return build_field(mesh_triangles(_mesh(*boxes)), np.array([x - 100.0, -100.0, x + 100.0, 100.0]), SPAN)


def _doing(bots: _Bots) -> int:
    return int(bots.state.fight[0])


def _plays(bots: _Bots, start: float, seconds: float, **call: Any) -> list[tuple[Any, int]]:
    """The orders of each decision of these seconds, and what the first bot then does."""
    count = round(seconds / STEP)
    return [(bots.call(start + i * STEP, **call), _doing(bots)) for i in range(count)]


def _sees(**more: Any) -> dict[str, Any]:
    return {"seen_by": (0,), "attacks": "rifle_controlled_fire", **more}


def _waits(bots: _Bots) -> None:
    """The first decision, and no walk after it: a walk to a place to look at would go on through an attack."""
    bots.call(QUIET)
    bots.state = bots.state._replace(walk_to=jnp.full(3, -1, jnp.int32))


def _calm(bots: _Bots) -> None:
    """No arousal: what this file asks about is the attack, not the retreat."""
    bots.state = bots.state._replace(arousal=jnp.zeros(3))


def test_the_attack_plays_the_numbers_read_from_the_game() -> None:
    assert READS["attack"] == {
        "moves": {name: list(values) for name, values in BOT_ATTACK_MOVES.items()},
        "spot": {"tries": J.COVER_TRIES, "cone": 45.0, "free": J.SPOT_FREE, "kept": J.SPOT_KEPT},
        "cover": {"eye": J.COVER_EYE, "ways": {str(bit): list(way) for bit, way in J.COVER_WAYS.items()}},
        "into_cover": {"stands": J.WAY_STANDS},
        "from_cover": {"first": J.COVER_FIRST, "posture": list(J.COVER_POSTURE), "low": J.COVER_LOW},
        "advance": {"every": J.LEG_EVERY, "ends": J.LEG_ENDS},
        "in_place": {"seconds": list(J.IN_PLACE), "asks": J.PLACE_ASKS},
        "idle": {"seconds": J.ATTACK_IDLE, "fired": J.IDLE_FIRED},
    }
    assert math.isclose(J.ATTACK_CONE, math.cos(math.radians(45.0)), rel_tol=1e-6)


def test_the_cover_direction_of_a_point_is_the_nearest_of_its_quarter_but_for_one_quarter() -> None:
    def at(degrees: float) -> int:
        turn = math.radians(degrees)
        return int(J.cover_direction(jnp.asarray([500 * math.cos(turn), 500 * math.sin(turn), 0.0])))

    assert [at(d) for d in (1, 45, 89)] == [0x04, 0x08, 0x10]
    assert [at(d) for d in (-1, -45, -89)] == [0x04, 0x02, 0x01]
    assert [at(d) for d in (-91, -135, -179)] == [0x01, 0x80, 0x40]
    assert [at(d) for d in (91, 135, 179)] == [0x20, 0x20, 0x20]
    # The middle counts from 24.3 to 65.7 degrees.
    assert [at(d) for d in (24, 25, 65, 66)] == [0x04, 0x08, 0x08, 0x10]


def test_a_hiding_spot_has_cover_where_a_wall_stands_near_a_crouched_eye() -> None:
    sim = _hold_map(spots={7: (1,)})
    x = CENTRES[7]
    # East of the spot a wall as high as the eye, north of it one that ends below.
    high, low = (x + 30, -20, 0, x + 40, 20, 60), (x - 20, 30, 0, x + 20, 40, 24)
    walls = _walls(x, high, low, (x - 90, -90, -8, x + 90, 90, 0))
    counts, covers = J._spot_covers(replace(sim, hull_field=walls))
    row = sorted(CENTRES).index(7)
    assert (int(counts[row]), int(counts.sum())) == (1, 1)
    assert int(covers[row]) == 0x04
    # Without walls nothing is known, and every spot counts.
    assert int(J._spot_covers(sim)[1][row]) == 0xFF


def test_a_bot_sprints_to_its_firing_position_without_a_shot_and_fires_from_there() -> None:
    bots = _Bots(_hold_map(zone=(5,), spots={3: (1,)}), nav=(2, 6, 6))
    _waits(bots)
    # 3000 units to the enemy: beyond the desired 1200.
    now, _ = bots.begins(QUIET + 0.1, **_sees(attacker=5))
    way = _plays(bots, now + STEP, 2.0, **_sees(attacker=5))
    assert {f for _, f in way} == {J.INTO_COVER}
    assert {int(o.move_area[0]) for o, _ in way} == {3}
    assert all(float(o.hurry_over[0]) == 0.0 for o, _ in way)
    assert not any(bool(o.fire[0]) for o, _ in way)
    bots.nav[0] = 3
    there = _plays(bots, now + STEP + 2.0, 9.0, **_sees(attacker=5))
    assert there[0][1] == J.FROM_COVER
    assert all(float(o.hurry_over[0]) == np.inf for o, _ in there)
    assert any(bool(o.fire[0]) for o, _ in there)
    stances = [int(o.stance[0]) for o, f in there if f == J.FROM_COVER]
    # It crouches for 1.5 s and then stands up for at least 5.
    first = stances.index(0)
    assert set(stances[:first]) == {CROUCH}
    assert first == round(J.COVER_FIRST / STEP)
    assert set(stances[first : first + 49]) == {0}


def test_within_the_desired_range_a_bot_fires_on_the_way_to_its_position() -> None:
    bots = _Bots(_hold_map(zone=(5,), spots={3: (1,)}), nav=(2, 6, 6))
    _waits(bots)
    shots = []
    # 1700 units to the enemy, and the desired range is 1800.
    near = _sees(attacker=4, moved=-300.0, attacks="sniper_rifle")
    now, _ = bots.begins(QUIET + 0.1, **near)
    for i in range(1, 50):
        # The bot is on its way: it does not stand still.
        orders = bots.call(now + i * STEP, **near)
        bots.state = bots.state._replace(still_since=jnp.full(3, now + i * STEP))
        assert _doing(bots) == J.INTO_COVER
        assert (int(orders.move_area[0]), float(orders.hurry_over[0])) == (3, np.inf)
        shots.append(bool(orders.fire[0]))
    assert any(shots)


@pytest.mark.parametrize(
    ("spots", "nav", "attacker"),
    [
        ({1: (1,)}, (2, 3, 4), 4),  # behind the bot
        ({5: (1,)}, (2, 3, 4), 4),  # behind the enemy
        ({3: (1,)}, (2, 3, 4), 4),  # a teammate stands on it
    ],
)
def test_a_spot_that_does_not_fit_is_no_firing_position(
    spots: dict[int, tuple[int, ...]], nav: tuple[int, ...], attacker: int
) -> None:
    bots = _Bots(_hold_map(zone=(5,), spots=spots), nav=nav)
    _waits(bots)
    bots.begins(QUIET + 0.1, **_sees(attacker=attacker))
    assert _doing(bots) == J.ADVANCE


def test_a_bot_takes_the_farthest_position_that_fits_and_gets_the_same_one_for_5_seconds() -> None:
    def next_attack(hidden: float) -> tuple[float, int]:
        """How long after its first attack the bot begins the next one, and the position it takes then, when its enemy
        was out of sight for `hidden` seconds in between."""
        # Two spots fit, 500 and 1500 units ahead of the bot; the enemy is 2500 away.
        bots = _Bots(_hold_map(zone=(5,), spots={2: (1,), 3: (1,)}), nav=(7, 6, 6))
        bots.call(QUIET)
        now, orders = bots.begins(QUIET + 0.1, **_sees(attacker=4))
        assert (_doing(bots), int(orders.move_area[0])) == (J.INTO_COVER, 3)
        # A teammate stands on it now, which only a new choice would ask about.
        bots.nav[1] = 3
        _plays(bots, now + STEP, 1.0, **_sees(attacker=4))
        # It goes after its enemy at once, and attacks again when it sees them.
        _plays(bots, now + STEP + 1.0, hidden, attacker=4, attacks="rifle_controlled_fire")
        assert int(bots.state.chased[0]) == ATTACKER
        again, _ = bots.begins(now + STEP + 1.0 + hidden, **_sees(attacker=4))
        assert _doing(bots) == J.INTO_COVER
        return again - now, int(bots.state.fight_at[0])

    (soon, same), (late, other) = next_attack(1.0), next_attack(5.0)
    assert soon < J.SPOT_KEPT < late
    assert (same, other) == (3, 2)


def test_a_spot_without_cover_towards_the_enemy_or_a_line_to_it_is_no_firing_position() -> None:
    nav = (2, 6, 6)
    sim = _hold_map(zone=(5,), spots={3: (1,)}, hidden=(3, 4))
    bots = _Bots(sim, nav=nav)
    _waits(bots)
    bots.begins(QUIET + 0.1, **_sees(attacker=4))
    assert _doing(bots) == J.ADVANCE
    x = CENTRES[3]
    for wall, does in (((x + 30, -20, 0, x + 40, 20, 60), J.INTO_COVER), ((x - 40, -20, 0, x - 30, 20, 60), J.ADVANCE)):
        sim = replace(_hold_map(zone=(5,), spots={3: (1,)}), hull_field=_walls(x, wall))
        bots = _Bots(sim, nav=nav)
        _waits(bots)
        bots.begins(QUIET + 0.1, **_sees(attacker=4))
        assert _doing(bots) == does


@pytest.mark.parametrize(
    ("gun", "attacker", "does", "sprints"),
    [
        ("rifle_controlled_fire", 4, J.ADVANCE, False),
        ("rifle_controlled_fire", 3, J.PLACE, False),
        ("rifle_automatic_fire", 3, J.ADVANCE, False),
        ("lmg", 3, J.ADVANCE, False),
        ("smg", 3, J.ADVANCE, True),
        ("shotgun", 3, J.ADVANCE, True),
        ("pistol", 3, J.ADVANCE, True),
        ("sniper_rifle", 4, J.PLACE, False),
    ],
)
def test_without_a_position_a_bot_advances_beyond_the_desired_range_of_its_gun(
    gun: str, attacker: int, does: int, sprints: bool
) -> None:
    bots = _Bots(_hold_map(zone=(5,)))
    _waits(bots)
    away = CENTRES[attacker] - CENTRES[2]
    assert (away > BOT_ATTACK_RANGES[gun][1]) == (does == J.ADVANCE or gun == "sniper_rifle")
    now, _ = bots.begins(QUIET + 0.1, **_sees(attacker=attacker, attacks=gun))
    calls = _plays(bots, now + STEP, 3.0, **_sees(attacker=attacker, attacks=gun))
    assert {f for _, f in calls} == {does}
    assert {int(o.move_area[0]) for o, _ in calls} == {attacker if does == J.ADVANCE else 2}
    assert {float(o.hurry_over[0]) for o, _ in calls} == {0.0 if sprints else np.inf}
    assert any(bool(o.fire[0]) for o, _ in calls) != sprints


def test_an_advance_goes_leg_after_leg_and_an_automatic_rifleman_stays_within_its_range() -> None:
    bots = _Bots(_hold_map(zone=(5,)))
    _waits(bots)
    now, _ = bots.begins(QUIET + 0.1, **_sees(attacker=4))
    assert float(bots.state.fight_leg[0]) == 1200.0
    # It came 1000 units on: 1000 units to the enemy, and 200 of the leg left.
    bots.nav[0] = 3
    assert int(bots.call(now + 0.5, **_sees(attacker=4)).move_area[0]) == 4
    # A leg that is over: the next one is .15 of the distance, asked within a second.
    bots.state = bots.state._replace(fight_from=bots.state.fight_from - 500.0)
    after = _plays(bots, now + 0.6, 1.1, **_sees(attacker=4))
    assert {int(o.move_area[0]) for o, _ in after} == {3, 4}
    assert float(bots.state.fight_leg[0]) == pytest.approx(150.0)
    bots = _Bots(_hold_map(zone=(5,)))
    _waits(bots)
    near = _sees(attacker=3, moved=-500.0, attacks="rifle_automatic_fire")
    now, _ = bots.begins(QUIET + 0.1, **_sees(attacker=4, attacks="rifle_automatic_fire"))
    bots.state = bots.state._replace(fight_from=bots.state.fight_from - 9000.0)
    stays = _plays(bots, now + STEP, 2.5, **near)
    assert {int(o.move_area[0]) for o, _ in stays[12:]} == {2}
    assert stays[-1][1] == J.ADVANCE


def test_a_bot_near_its_enemy_stops_and_fires_in_place() -> None:
    bots = _Bots(_hold_map(zone=(5,)))
    _waits(bots)
    now, _ = bots.begins(QUIET + 0.1, **_sees(attacker=4))
    bots.call(now + STEP, **_sees(attacker=2, moved=150.0))
    assert _doing(bots) == J.PLACE


def test_a_bot_walks_on_while_it_fires_at_the_place_of_a_lost_enemy() -> None:
    def fires(attacks: str) -> tuple[_Bots, float, int]:
        """The bot attacks an enemy in area 3, loses them, and fires at the place: when, and where its legs go then."""
        bots = _Bots(_hold_map(zone=(5,)), suppress_for=5.0)
        _waits(bots)
        now, _ = bots.begins(QUIET + 0.1, **_sees(attacker=3, attacks=attacks, suppresses=480.0))
        for i in range(1, 16):
            bots.call(now + i * STEP, **_sees(attacker=3, attacks=attacks, suppresses=480.0))
        for i in range(16, 40):
            orders = bots.call(now + i * STEP, attacker=5, attacks=attacks, suppresses=480.0)
            if not np.isnan(orders.suppress_at[0, 0]):
                return bots, now + i * STEP, int(orders.move_area[0])
        raise AssertionError("it never fires at the place")

    # 1,000 units are more than the desired range of a pistol: such a bot is on the way to its enemy.
    bots, now, goes = fires("pistol")
    assert goes == 3
    lost: dict[str, Any] = {"attacker": 5, "attacks": "pistol", "suppresses": 480.0}
    assert int(bots.call(now + STEP, **lost).move_area[0]) == 3
    # The leg of its advance is over: it stands and fires on.
    bots.state = bots.state._replace(fight_from=bots.state.fight_from - 9000.0)
    orders = bots.call(now + 2 * STEP, **lost)
    assert (int(orders.move_area[0]), bool(np.isnan(orders.suppress_at[0, 0]))) == (2, False)


@pytest.mark.parametrize(("attacks", "goes"), [("rifle_controlled_fire", 2), ("pistol", 4)])
def test_an_attack_in_place_ends_the_walk_under_way_and_an_advance_does_not(attacks: str, goes: int) -> None:
    bots = _Bots(_hold_map(zone=(5,)))
    _waits(bots)
    # On its way to a cover, which no walk of a fight replaces.
    cover, rank = jnp.full(3, 4, jnp.int32), jnp.full(3, J.WALK_COVER, jnp.int8)
    bots.state = bots.state._replace(walk_to=cover, walk_rank=rank)
    _, orders = bots.begins(QUIET + 0.1, **_sees(attacker=3, attacks=attacks))
    assert int(orders.move_area[0]) == goes


def test_a_fight_goes_after_its_enemy_only_when_a_walk_of_a_higher_rank_is_over() -> None:
    state = J.stock_state(1, 2)._replace(walk_to=jnp.asarray([4]), walk_rank=jnp.asarray([J.WALK_LOOK], jnp.int8))
    fight = J._Fight(*(getattr(state, name) for name in J._Fight._fields))

    def goes(rank: int, here: int = 2, ends: bool = False) -> int:
        asked: dict[str, Any] = {"asks": jnp.asarray([3]), "rank": jnp.asarray([rank]), "leg": jnp.full(1, jnp.inf)}
        walk = J._walk(state, jnp.asarray([here]), jnp.zeros((1, 3)), **asked, fight=fight, ends=jnp.asarray([ends]))
        return int(walk.walk_to[0])

    assert (goes(J.WALK_TASK), goes(J.WALK_LOOK), goes(J.WALK_COVER)) == (4, 3, 3)
    assert (goes(J.WALK_TASK, here=4), goes(J.WALK_TASK, ends=True)) == (3, 3)


def test_after_its_time_in_place_a_bot_neither_fires_nor_moves_until_a_new_attack_begins() -> None:
    bots = _Bots(_hold_map(zone=(5,)))
    _waits(bots)
    now, _ = bots.begins(QUIET + 0.1, **_sees(attacker=3))
    does, orders = [], []
    for i in range(260):
        orders.append(bots.call(now + (i + 1) * STEP, **_sees(attacker=3)))
        does.append(_doing(bots))
        _calm(bots)
    over = does.index(J.OVER)
    assert J.IN_PLACE[0] <= (over + 1) * STEP + 1e-3 <= J.IN_PLACE[1] + STEP
    again = over + does[over:].index(J.PLACE)
    # Its fight thinks once more between the two attacks.
    assert set(does[over:again]) <= {J.OVER, J.NO_FIGHT}
    shots = [i for i, o in enumerate(orders) if bool(o.fire[0])]
    assert not [i for i in shots if over <= i < again]
    last = max(i for i in shots if i < over)
    assert (again - last) * STEP == pytest.approx(J.IDLE_FIRED + J.ATTACK_IDLE, abs=2.5 * STEP)
    assert {int(o.move_area[0]) for o in orders} == {2}


def test_a_bot_walks_to_a_firing_position_while_it_waits_for_an_enemy_it_never_saw() -> None:
    # It heard of them more than a second before it recognises them, else it would go after them at once.
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,), 3: (1,)}), nav=(2, 6, 6), recognise=2.0)
    moves = []
    for step in range(90):
        now = QUIET + step * STEP
        known_at, where = bots.state.known_at.at[0, ATTACKER].set(now), bots.state.where.at[0, ATTACKER].set(4)
        bots.state = bots.state._replace(known_at=known_at, where=where)
        orders = bots.call(now, attacker=4, attacks="rifle_controlled_fire")
        moves.append((_doing(bots), int(orders.move_area[0])))
    chases = [int(m == (J.NO_FIGHT, 4)) for m in moves].index(1)
    assert set(moves[chases - 40 : chases]) == {(J.SEARCH, 3)}


def test_the_retreat_of_a_scared_bot_comes_before_the_choice() -> None:
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,), 3: (1,)}, hidden=(1, 4)), nav=(2, 6, 6))
    _waits(bots)
    bots.state = bots.state._replace(arousal=jnp.full(3, 9.0), aroused_at=jnp.full(3, QUIET))
    for step in range(1, 6):
        orders = bots.call(QUIET + step * STEP, **_sees(attacker=4))
    assert (_doing(bots), int(orders.move_area[0])) == (J.NO_FIGHT, 1)


def test_a_new_life_begins_without_the_attack_of_the_old_one() -> None:
    bots = _Bots(_hold_map(zone=(5,)))
    _waits(bots)
    bots.begins(QUIET + 0.1, **_sees(attacker=4))
    assert _doing(bots) == J.ADVANCE
    bots.call(QUIET + 1.0, attacker=4, respawned=(0,))
    assert _doing(bots) == J.NO_FIGHT


def test_every_gun_with_a_range_but_the_launcher_and_the_knife_has_its_moves() -> None:
    assert set(BOT_ATTACK_RANGES) - set(BOT_ATTACK_MOVES) == {"launcher", "melee"}
