"""What a level-1 bot remembers of the explosives that lie somewhere (`mapgen.sim.level1known`)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mapgen.sim import level1heads, level1known, thrown
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import C4, FRAG, GONE_OFF
from mapgen.sim.jaxbatch import as_held
from mapgen.sim.jaxdrops import FIREARM, GRENADE, ITEM
from mapgen.sim.jaxexplosives import LYING, SET_OFF
from mapgen.sim.level1env import Level1Env, Observation, StepInfo
from mapgen.sim.level1learned import flat_input
from tests.sim.test_live_grenades import _charge, _charge_env, _env, _facing, _look, _offset, _own, _throw

_ROW = ("known", "position", "first_ago", "seen_ago", "in_view", "kind", "values")


def _at(env: Level1Env, tick: int) -> Observation:
    """The tick `tick` is recorded and observed."""
    env.batch.tick = tick
    return _look(env)


def _rows(obs: Observation, bot: int = 0, round_: int = 0) -> list[dict[str, Any]]:
    fields = {name: np.asarray(getattr(obs, f"grenade_{name}"))[round_, bot] for name in _ROW}
    return [{name: fields[name][i] for name in _ROW} for i in range(level1known.ROWS) if fields["known"][i]]


def _away(env: Level1Env, agent: int, spot: Any) -> None:
    """`agent` turns its back on `spot`, still within earshot."""
    _facing(env, agent, spot, area=0, yaw=180.0, back=-100.0)


def _dropped(env: Level1Env, items: list[tuple[Any, int]]) -> None:
    """Grenades that lie as dropped items: a place and a kind each."""
    rounds = env.batch.state["positions"].shape[0]
    size = max(len(items), 1)
    pos = np.zeros((size, 3), np.float32)
    kind, nade = np.zeros(size, np.int32), np.zeros(size, np.int32)
    for i, (place, grenade) in enumerate(items):
        pos[i], kind[i], nade[i] = place, GRENADE, grenade
    world = {"pos": pos, "area": np.zeros(size, np.int32), "kind": kind, "grenade_kind": nade}
    env.__dict__["_feeds_items"] = True
    env.__dict__["_world_items"] = lambda: {k: np.broadcast_to(v, (rounds, *v.shape)) for k, v in world.items()}


def test_each_bot_counts_from_when_it_first_saw_the_grenade() -> None:
    env = _env()
    spot = _throw(env, thrower=2, target=0, fuse_left=4000)
    now, two = int(env.batch.tick), round(2.0 / TICK)
    _facing(env, 0, spot, area=0)
    _away(env, 1, spot)
    obs = _at(env, now)
    assert len(_rows(obs, 0)) == 1
    assert not _rows(obs, 1)
    _facing(env, 1, spot, area=0)
    obs = _at(env, now + two)
    early, late = _rows(obs, 0)[0], _rows(obs, 1)[0]
    np.testing.assert_allclose([early["first_ago"], late["first_ago"]], [two * TICK, 0.0], atol=1e-5)
    np.testing.assert_allclose([early["seen_ago"], late["seen_ago"]], [0.0, 0.0])


def test_a_row_out_of_view_stays_and_its_times_run() -> None:
    env = _env()
    spot = _throw(env, thrower=2, target=0, fuse_left=4000)
    now = int(env.batch.tick)
    _facing(env, 0, spot, area=0)
    _at(env, now)
    _away(env, 0, spot)
    row = _rows(_at(env, now + 100))[0]
    assert not row["in_view"]
    np.testing.assert_allclose([row["first_ago"], row["seen_ago"]], [100 * TICK] * 2, atol=1e-5)
    np.testing.assert_allclose(row["position"], [100.0, 0.0, 0.0], atol=1e-3)


def test_a_blast_that_is_heard_ends_the_row() -> None:
    env = _env()
    spot = _throw(env, thrower=2, target=0, fuse_left=40)
    now = int(env.batch.tick)
    _facing(env, 0, spot, area=0)
    assert _rows(_at(env, now))
    _away(env, 0, spot)
    assert _rows(_at(env, now + 30))
    # It goes off between two records.
    _own(env)["command_state"][:] = np.where(_own(env)["blast_tick"] == now + 40, GONE_OFF, _own(env)["command_state"])
    assert not _rows(_at(env, now + 42))


def test_a_dropped_grenade_seen_again_is_still_there_until_it_is_not() -> None:
    env = _env()
    spot = np.asarray(_throw(env, thrower=2, target=0, fuse_left=0))
    now, later = int(env.batch.tick), round(10.0 / TICK)
    _dropped(env, [(spot, FRAG)])
    _facing(env, 0, spot, area=0)
    _at(env, now)
    _away(env, 0, spot)
    _at(env, now + later)
    _facing(env, 0, spot, area=0)
    row = _rows(_at(env, now + 2 * later))[0]
    assert row["in_view"]
    np.testing.assert_allclose(row["first_ago"], 2 * later * TICK, atol=1e-4)
    # Taken away while the bot looks elsewhere: the row stands until the bot sees the place.
    _away(env, 0, spot)
    _dropped(env, [])
    assert _rows(_at(env, now + 3 * later))
    _facing(env, 0, spot, area=0)
    assert not _rows(_at(env, now + 3 * later + 6))


def test_a_row_not_seen_for_long_is_forgotten() -> None:
    env = _env()
    spot = _throw(env, thrower=2, target=0, fuse_left=100000)
    now = int(env.batch.tick)
    _facing(env, 0, spot, area=0)
    _at(env, now)
    _away(env, 0, spot)
    assert _rows(_at(env, now + level1known.FORGET_TICKS - 1))
    assert not _rows(_at(env, now + level1known.FORGET_TICKS))


def _seen_alike(rows: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return [tuple(np.asarray(row[name]).tolist() for name in _ROW) for row in rows]


def test_a_live_grenade_and_a_dropped_one_give_equal_rows() -> None:
    live, dropped = _env(), _env()
    spot = _throw(live, thrower=2, target=0, fuse_left=4000)
    _dropped(dropped, [(spot, FRAG)])
    got = []
    for env in (live, dropped):
        now = int(env.batch.tick)
        _facing(env, 0, spot, area=0)
        _at(env, now)
        got.append(_seen_alike(_rows(_at(env, now + 40))))
    assert got[0]
    assert got[0] == got[1]


def test_a_charge_pressed_or_not_and_a_dropped_c4_give_equal_rows() -> None:
    got = []
    for state in (LYING, SET_OFF, None):
        env = _charge_env()
        spot = np.asarray(_throw(env, thrower=2, target=0, fuse_left=0))
        now = int(env.batch.tick)
        if state is None:
            _dropped(env, [(spot, C4)])
        else:
            _charge(env, 2, spot, 0)
            _own(env)["charge_state"][:, 2] = state
        _facing(env, 0, spot, area=0)
        _at(env, now)
        got.append(_seen_alike(_rows(_at(env, now + 40))))
    assert got[0]
    assert got[0] == got[1] == got[2]


def test_a_pile_of_dropped_grenades_does_not_push_a_live_one_out() -> None:
    env = _env()
    spot = np.asarray(_throw(env, thrower=2, target=0, kind=FRAG, fuse_left=4000))
    pile = [(_offset(spot, 40.0 + 20.0 * i, 30.0), FRAG) for i in range(level1known.KEPT + 4)]
    _dropped(env, pile)
    _facing(env, 0, spot, area=0, back=200.0)
    rows = _rows(_at(env, int(env.batch.tick)))
    assert len(rows) == level1known.ROWS
    assert any(np.allclose(row["position"], [200.0, 0.0, 0.0], atol=1e-3) for row in rows)


def test_the_values_of_a_recognised_thing_tell_two_apart_and_an_unrecognised_one_is_all_zero() -> None:
    names = ("frag", "smoke")
    light = level1known.explosive_values(names, (4.0, 2.0), (300.0, 0.0), (150.0, 0.0))
    heavy = level1known.explosive_values(names, (4.0, 2.0), (500.0, 0.0), (150.0, 0.0))
    assert not np.array_equal(light[FRAG], heavy[FRAG])
    np.testing.assert_array_equal(light[C4], 0.0)


def test_two_frags_of_one_kind_with_other_theater_entries_are_remembered_differently() -> None:
    env = _env()
    names = thrown.frag_names()
    _own(env)["land_item"] = np.full(_own(env)["command_agent"].shape, -1, np.int32)
    slots = _own(env)["command_agent"].shape[1] - env.batch.team.shape[0]
    spots = []
    for thrower, target, name in ((2, 0, "weapon_m67"), (3, 1, "weapon_m26a2")):
        spots.append(np.asarray(_throw(env, thrower=thrower, target=target, fuse_left=4000)))
        _own(env)["land_item"][:, slots + thrower] = names.index(name)
    now = int(env.batch.tick)
    read = []
    for bot, spot in enumerate(spots):
        _facing(env, bot, spot, area=bot)
    obs = _at(env, now)
    for bot, spot in enumerate(spots):
        rows = [r for r in _rows(obs, bot) if np.linalg.norm(r["position"]) < 150.0]
        read.append(dict(zip(level1known.VALUES, rows[0]["values"], strict=True)))
    m67, m26a2 = read
    assert (m67["contact"], m26a2["contact"]) == (0.0, 1.0)
    assert m67["fuse"] == pytest.approx(thrown.frag("weapon_m67").fuse / 5.0, abs=1e-3)
    assert m26a2["fuse"] == 0.0
    assert m67["radius"] == m26a2["radius"] == pytest.approx(0.75)


def _put(env: Level1Env, items: list[tuple[int, Any, int]]) -> None:
    """The engagement's own dropped items, in every round: a kind of item, a place and a grenade kind each."""
    own = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
    leaves = {k: np.array(as_held(own, ITEM + k)) for k in ("kind", "pos", "grenade_kind", "area", "count")}
    for i, (kind, place, grenade) in enumerate(items):
        leaves["kind"][:, i], leaves["pos"][:, i], leaves["grenade_kind"][:, i] = kind, place, grenade
        leaves["area"][:, i], leaves["count"][:, i] = 0, 1
    for name, value in leaves.items():
        own[ITEM + name] = value


def _first_sight(env: Level1Env, spot: Any) -> Observation:
    before = env._world_items()
    _facing(env, 0, spot, area=0)
    env._feed_items(before)
    return _look(env)


def test_at_first_sight_the_inputs_of_a_live_grenade_and_a_dropped_one_are_equal() -> None:
    live, dropped = _env(contract=True), _env(contract=True)
    # It landed before the bot looks: a landing that is heard is a sound, not something the look tells.
    spot = _throw(live, thrower=2, target=0, landed_ago=200, fuse_left=4000)
    _put(dropped, [(GRENADE, spot, FRAG)])
    a, b = (_first_sight(env, spot) for env in (live, dropped))
    assert len(_rows(a)) == 1
    # The dropped one is on no item row, which would tell it apart.
    assert not np.asarray(b.item_known).any()
    np.testing.assert_array_equal(np.asarray(flat_input(a)), np.asarray(flat_input(b)))


def test_a_dropped_grenade_beside_a_dropped_gun_differs_from_a_live_one_only_by_its_place() -> None:
    live, dropped = _env(contract=True), _env(contract=True)
    spot = _throw(live, thrower=2, target=0, landed_ago=200, fuse_left=4000)
    gun = (FIREARM, _offset(spot, 0.0, 30.0), 0)
    _put(live, [gun])
    _put(dropped, [gun, (GRENADE, spot, FRAG)])
    a, b = (_first_sight(env, spot) for env in (live, dropped))
    assert np.asarray(b.item_known)[0, 0].sum() == 1
    np.testing.assert_array_equal(np.asarray(flat_input(a)), np.asarray(flat_input(b)))


def test_a_remembered_grenade_masks_no_choice_and_pays_nothing() -> None:
    bare, near = _env(contract=True, heads=True, area_rows=6), _env(contract=True, heads=True, area_rows=6)
    spot = np.asarray(_throw(bare, thrower=2, target=0, fuse_left=0))
    _put(near, [(GRENADE, spot, FRAG)])
    a, b = (_first_sight(env, spot) for env in (bare, near))
    assert _rows(b)
    assert not _rows(a)
    masks = [level1heads.head_masks(obs) for obs in (a, b)]
    assert masks[0].keys() == masks[1].keys()
    for name in masks[0]:
        np.testing.assert_array_equal(np.asarray(masks[0][name]), np.asarray(masks[1][name]), err_msg=name)
    # What the reward side reads of the step is the same too.
    for name, one, other in zip(StepInfo._fields, bare.step(None), near.step(None), strict=True):
        np.testing.assert_array_equal(np.asarray(one), np.asarray(other), err_msg=name)
