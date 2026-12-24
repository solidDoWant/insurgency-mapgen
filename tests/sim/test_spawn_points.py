"""Every player spawns at a spawn point of its own, and looks the way that point faces."""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.model.bsp_entities import CheckpointEntity, Volume
from mapgen.sim.jaxbatch import _SPAWN_STREAM, JaxBatch, JaxCheckpointRules
from mapgen.sim.jaxplay import ATTACK, DEFEND, spawn_agents
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.map import SimMap, SimZone
from mapgen.sim.spawnplaces import PLAYER_WIDTH, TurnList, zone_places
from mapgen.sim.spawnpoints import (
    FacingZone,
    SpawnPointError,
    points_of_bsp,
    read_points,
    with_points,
    write_points,
    zone_points,
)
from tests.sim.jax_support import corridor_map
from tests.sim.support import on_motor

# Four points for the attackers' three bots, all in area 1; the defenders' zone has one point for three bots.
POINTS = ((20.0, 20.0, 0.0), (20.0, 80.0, 0.0), (80.0, 20.0, 0.0), (80.0, 80.0, 0.0))


def _map() -> SimMap:
    sim = corridor_map()
    zone = SimZone("a", ATTACK, POINTS, (1,))
    return replace(sim, stages=tuple(replace(s, attacker_spawn=zone) for s in sim.stages))


def _least_gap(places: Any) -> float:
    return min(math.dist(a[:2], b[:2]) for i, a in enumerate(places) for b in places[:i])


def _batch(sim: SimMap, rounds: int) -> JaxBatch:
    motor = on_motor(scripted_policies(sim, attackers=ATTACK, defenders=DEFEND), (ATTACK, DEFEND))
    hooks = (motor, JaxCheckpointRules(sim))
    return JaxBatch(sim, spawn_agents(sim, 3, 3), seed=3, rounds=rounds, time_limit=60.0, hooks=hooks)


def test_a_zone_with_too_few_points_gives_the_others_a_place_inside_its_areas() -> None:
    sim = _map()
    stage = sim.stages[0]
    assert [p.point for p in zone_places(sim, stage.attacker_spawn, 3)] == list(POINTS)
    few = zone_places(sim, stage.defender_spawn, 5)
    assert few[0].point == (950.0, 50.0, 0.0)
    assert len(few) == 5
    assert {p.area for p in few} == {10}
    assert _least_gap([p.point for p in few]) >= PLAYER_WIDTH


@pytest.fixture(scope="module")
def batch() -> JaxBatch:
    return _batch(_map(), 16)


def test_players_start_at_random_spawn_points_and_never_two_at_one(batch: JaxBatch) -> None:
    start = np.asarray(batch.state["positions"])
    for one in start:
        assert {tuple(p) for p in one[:3].tolist()} <= set(POINTS)
        assert _least_gap(one[:3]) >= PLAYER_WIDTH
        assert _least_gap(one[3:]) >= PLAYER_WIDTH
    # Of 16 rounds one or more points may be missing for one player, never for all three together.
    assert len({tuple(p) for p in start[:, 0].tolist()}) > 1
    assert {tuple(p) for p in start[:, :3].reshape(-1, 3).tolist()} == set(POINTS)


def test_the_dead_come_back_at_free_points(batch: JaxBatch) -> None:
    rules = next(h for h in batch.hooks if isinstance(h, JaxCheckpointRules))
    core = {k: jax.numpy.asarray(np.asarray(v)[0]) for k, v in batch.state.items()}
    standing = core["positions"].at[0].set(jax.numpy.asarray(POINTS[2]))
    core = {**core, "positions": standing, "alive": jax.numpy.asarray([True, False, False, True, True, True])}
    seen = set()
    for seed in range(12):
        back = rules._respawn_dead(batch, core, 1, True, 0, ~rules._attacks, jax.random.key(seed))
        at = [tuple(p) for p in np.asarray(back["positions"])[:3].tolist()]
        assert np.asarray(back["alive"]).all()
        assert at[0] == POINTS[2]
        assert len(set(at)) == 3
        assert set(at) <= set(POINTS)
        seen.add(at[1])
    # One to three places after the last point taken, or the first free one after that.
    last = int(core["last_point"])
    nexts = (range(last + step, last + step + 4) for step in (1, 2, 3))
    assert seen == {POINTS[next(k % 4 for k in ks if k % 4 != 2)] for ks in nexts}


def _in_turn(row: list[int], listed: int, last: int, steps: list[int], stood_on: set[int]) -> tuple[list[int], int]:
    """`CTeam::SpawnPlayer`, one list place at a time: the place in `row` that each player takes, and the last one."""
    open_places, taken = {turn: j for j, turn in enumerate(row) if j not in stood_on}, []
    for step in steps:
        last = (last + step) % listed
        while last not in open_places:
            last = (last + 1) % listed
        taken.append(open_places.pop(last))
    return taken, last


def test_the_attackers_take_their_points_in_the_order_of_the_teams_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forty points of a list of 90, which more than one whole number holds, for five players, over the list's end."""
    rng = np.random.default_rng(4)
    row = sorted(int(v) for v in rng.choice(90, 40, replace=False))
    order = TurnList((tuple(row),), 90)
    rules = object.__new__(JaxCheckpointRules)
    rules._set_turns(order, np.array([True, False, True, True, True, True]), 40)
    rules._places = jax.numpy.arange(40)[None, None]
    comes, players = np.array([True, True, True, False, True, True]), [0, 2, 4, 5]
    for seed in range(30):
        stood_on = set(rng.choice(40, 12, replace=False).tolist())
        last, key = int(rng.integers(90)), jax.random.key(seed)
        taken = jax.numpy.asarray([j in stood_on for j in range(40)])
        monkeypatch.setattr(rules, "_open_places", lambda *_, t=taken: (40, jax.numpy.zeros((40, 4)), t))
        at, _, end = rules._places_in_turn({"last_point": jax.numpy.int32(last)}, 0, jax.numpy.asarray(comes), key)
        draws = np.asarray(jax.random.uniform(jax.random.fold_in(key, _SPAWN_STREAM), (5, 2)))[[0, 1, 3, 4], 0]
        wanted, left_at = _in_turn(row, 90, last, [1 + int(d * 3) for d in draws], stood_on)
        assert np.asarray(at)[players].tolist() == wanted
        assert int(end) == left_at


def test_a_round_starts_with_the_attackers_in_turn() -> None:
    # Eight points, so that three players never come round to one that is taken.
    order, first = TurnList((tuple(range(4, 12)),), 12), set()
    for seed in range(100):
        taken, last = order.starts(3, np.random.default_rng(seed))
        steps = [(b - a) % 8 for a, b in itertools.pairwise(taken)]
        assert all(1 <= step <= 3 for step in steps)
        assert last == 4 + taken[-1]
        first.add(taken[0])
    assert len(first) == 8


def _entity(classname: str, team: int, *, name: str | None = None, at: Any = (0.0, 0.0, 0.0), x: Any = None) -> Any:
    """A spawn point at `at`, or a zone over the range `x`, 100 units deep and high."""
    volume = None
    if x is not None:
        sides = [(-1, 0, 0, -x[0]), (1, 0, 0, x[1]), (0, -1, 0, 0), (0, 1, 0, 100), (0, 0, -1, 0), (0, 0, 1, 100)]
        volume = Volume((np.array(sides, np.float64),))
    return CheckpointEntity(classname, name, team, True, at, None, volume=volume)


def test_a_point_in_the_zones_of_two_stages_serves_in_both() -> None:
    first, both, second = (10.0, 50.0, 10.0), (90.0, 50.0, 10.0), (150.0, 50.0, 10.0)
    entities = (
        _entity("ins_spawnzone", ATTACK, name="Zone_1", x=(0, 100)),
        _entity("ins_spawnzone", ATTACK, name="Zone_2", x=(80, 200)),
        _entity("ins_spawnzone", DEFEND, name="Zone_2", x=(0, 100)),
        *(_entity("ins_spawnpoint", ATTACK, at=at) for at in (second, first, both)),
    )
    found = zone_points(entities, {first: 0.0, both: 90.0, second: 180.0})
    assert found == {
        ("zone_1", ATTACK): ((*first, 0.0, 1), (*both, 90.0, 2)),
        ("zone_2", ATTACK): ((*both, 90.0, 2), (*second, 180.0, 0)),
        ("zone_2", DEFEND): (),
    }


def test_the_points_of_a_compiled_map_come_back_from_their_file(tmp_path: Path) -> None:
    points = points_of_bsp(Path(__file__).parents[1] / "fixtures/fixture_checkpoint/fixture_checkpoint.bsp")
    assert any(points.values())
    write_points(points, "a" * 64, tmp_path / "m.json")
    assert read_points(tmp_path / "m.json", "a" * 64) == points
    with pytest.raises(SpawnPointError):
        read_points(tmp_path / "m.json", "b" * 64)


def test_a_player_looks_along_its_point_at_the_start_and_after_a_respawn() -> None:
    # The defenders are at the far end of the corridor, along x. The attackers' points face the other ways.
    faced = dict(zip(POINTS, (90.0, 135.0, 180.0, 225.0), strict=True))
    sim = with_points(corridor_map(), {("a", ATTACK): tuple((*at, yaw) for at, yaw in faced.items())})
    assert {type(s.attacker_spawn) for s in sim.stages} == {FacingZone}
    batch = _batch(sim, 8)
    start = np.asarray(batch.state["positions"])[:, :3]
    batch.step()
    wanted = np.array([[faced[tuple(p)] for p in one] for one in start.tolist()])
    off = (np.asarray(batch.state["view"])[:, :3, 0] - wanted + 180.0) % 360.0 - 180.0
    assert np.abs(off).max() < 45.0

    rules = next(h for h in batch.hooks if isinstance(h, JaxCheckpointRules))
    core = {k: jax.numpy.asarray(np.asarray(v)[0]) for k, v in batch.state.items()}
    core = {**core, "alive": jax.numpy.asarray([True, False, False, True, True, True])}
    back = rules._respawn_dead(batch, core, 1, True, 0, ~rules._attacks, jax.random.key(0))
    at = [tuple(p) for p in np.asarray(back["positions"])[1:3].tolist()]
    assert np.asarray(back["spawn_yaw"])[1:3].tolist() == [faced[p] for p in at]
