"""When the game's own bots reload, hold their fire and break off (`mapgen.sim.jaxstock`)."""

import itertools
import math
from typing import Any

import jax.numpy as jnp
import pytest

from mapgen.sim import jaxstock
from tests.sim.test_jax_stock import FRAG, FRAGS, QUIET, READS, _Bots, _hold_map, _named


@pytest.mark.parametrize(("stands", "runs_off"), [(1, False), (2, True)])
def test_a_bot_with_little_left_and_no_enemy_in_sight_reloads_in_cover_or_retreats_first(
    stands: int, runs_off: bool
) -> None:
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}), nav=(stands, 3, 3))
    # 4 of 30 rounds: more than the limit at which it leaves an attack. It knows of its enemy only by the shot at it, so
    # it waits before it goes after them.
    reloads = []
    for step in range(30):
        hurt = (60.0, 100.0, 100.0) if step else (100.0, 100.0, 100.0)
        orders = bots.call(QUIET + step / 10, attacker=3, rounds=4.0, health=hurt, fires_at=1 if step < 2 else None)
        reloads.append((bool(orders.reload[0]), bool(bots.state.runs_off[0]), int(orders.move_area[0])))
        if reloads[-1][0]:
            break
    print(reloads, bots.mode, bots.state.chased, bots.state.chase_at, bots.state.foe, bots.state.known_at[0])
    assert reloads[-1][0]
    assert any(run for _, run, _ in reloads) == runs_off
    # In its cover it reloads where it stands, without a step of its own.
    assert runs_off or reloads[-1][2] == stands


def test_a_suppressed_bot_drops_decisions_to_fire() -> None:
    def presses(suppression: float) -> int:
        bots = _Bots(_hold_map())
        ends = []
        for step in range(60):
            bots.call(QUIET + step / 10, attacker=3, seen_by=(0,), suppression=suppression)
            ends.append(float(bots.state.burst_end[0]))
        return sum(now != before for before, now in itertools.pairwise(ends[20:]))

    calm, pinned = presses(10.0), presses(95.0)
    # At the normal difficulty it keeps 0.2 + (0.7 - 0.2) / 3 of them.
    assert calm > 25
    assert pinned < 0.6 * calm


def test_the_fire_at_a_lost_enemys_place_goes_on_after_a_throw() -> None:
    bots = _Bots(_hold_map(zone=(6,)), nav=(2, 1, 1), suppress_for=5.0)
    call: dict[str, Any] = {"attacker": 3, "grenades": FRAGS, "suppresses": 480.0}
    for step in range(16):
        bots.call(QUIET + step / 10, seen_by=(0,), **call)
    bots.state = _named(bots.state, 2, 3, QUIET + 20.0)
    kinds, fires, until = [], [], []
    for step in range(90):
        orders = bots.call(QUIET + 1.6 + step / 10, **call)
        kinds.append(int(orders.throw_kind[0]))
        fires.append(not bool(jnp.isnan(orders.suppress_at[0, 0])))
        until.append(float(bots.state.suppress_until[0]))
        if kinds[-1] == FRAG:
            # The fire that the throw pauses has to last longer than the throw.
            bots.state = bots.state._replace(suppress_until=bots.state.suppress_until + 5.0)
    throw = kinds.index(FRAG)
    # It is paused until the frag leaves the hand, and goes on at once.
    left = throw + math.ceil(10 * jaxstock._throw_seconds()[FRAG] - 1e-3)
    assert left - throw >= 5
    assert not any(fires[throw:left])
    assert until[throw + 10] > QUIET + 1.6 + (throw + 10) / 10
    assert fires[left]


def test_the_bots_get_new_paths_in_turns_and_stand_until_then() -> None:
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}, hidden=(1, 4)), nav=(2, 2, 2))
    bots.call(QUIET)
    bots.state = bots.state._replace(arousal=jnp.full(3, 8.0, jnp.float32))
    call: dict[str, Any] = {"attacker": 4, "seen_by": (0, 1, 2), "halt": -1}
    for step in range(30):
        bots.call(QUIET + 0.1 + step / 10, **call)
    # All three run to cover, then all lose that walk at once and ask for it again.
    assert [int(a) for a in bots.state.walk_to] == [1, 1, 1]
    start = QUIET + 3.0
    bots.state = bots.state._replace(walk_to=jnp.full(3, -1, jnp.int32))
    moves = [[int(a) for a in bots.call(start + step / 20, turns=True, **call).move_area] for step in range(1, 45)]
    assert all(move in (-1, 1) for row in moves for move in row)
    first = sorted([row[bot] for row in moves].index(1) / 20 for bot in range(3))
    # With three bots the turns are 2.2 / 4 s apart, and each bot has one in every 2.2 s.
    assert READS["path_rate"]["seconds"] == jaxstock.PATH_EVERY
    gaps = [later - earlier for earlier, later in itertools.pairwise(first)]
    assert min(gaps) >= jaxstock.PATH_EVERY / 4 - 0.05 - 1e-6
    assert first[-1] <= jaxstock.PATH_EVERY + 1e-6
