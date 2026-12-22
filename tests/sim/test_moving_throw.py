"""A player's throw in the batch carries the thrower's own motion: the landing point moves with it, up to a wall."""

from __future__ import annotations

import functools
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import ExplosiveFeatures
from mapgen.sim.jaxbatch import JaxBatch, JaxPolicies, JaxTeam, next_power_of_two
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.movement import RUN_SPEED
from mapgen.sim.policy import TeamObservations, TeamOrders
from tests.sim.jax_support import ATTACK, DEFEND
from tests.sim.support import with_rays_like_nav

FRAG = 0
# The command slot of the thrower: the hook keeps one slot for scripted commands before the players' own.
SLOT = 1
OPEN_FIELD = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
COLUMNS, ROWS, SIDE = 8, 14, 100.0


def _id(column: int, row: int) -> int:
    return column * ROWS + row + 1


# The thrower runs up the first column (+y) and throws at a target 600 units to its side (+x).
START, END, TARGET = _id(0, 0), _id(0, ROWS - 1), _id(6, 2)


def _map(blind_from: int | None = None) -> SimMap:
    """A field of square areas, all in sight of each other. With `blind_from`, no area of a lower row sees one of that
    row or a higher one: a wall between them."""
    places = {_id(c, r): (c, r) for c in range(COLUMNS) for r in range(ROWS)}
    areas = []
    for area, (c, r) in places.items():
        x, y = c * SIDE, r * SIDE
        corners = ((x, y, 0.0), (x + SIDE, y, 0.0), (x + SIDE, y + SIDE, 0.0), (x, y + SIDE, 0.0))
        areas.append(SimArea(area, (x + SIDE / 2, y + SIDE / 2, 0.0), 0, corners, None))
    edges = tuple(
        SimEdge(_id(0, r), _id(0, s), SIDE, SIDE / RUN_SPEED, "walk")
        for r in range(ROWS)
        for s in (r - 1, r + 1)
        if 0 <= s < ROWS
    )
    limit = ROWS if blind_from is None else blind_from
    sees = {a: [b for b in places if b != a and (places[a][1] < limit) == (places[b][1] < limit)] for a in places}
    sight = visibility_matrix(sorted(places), sees)
    return with_rays_like_nav(SimMap("code_field", ATTACK, tuple(areas), edges, sight, ()))


@functools.cache
def _field(blind_from: int | None) -> tuple[SimMap, explosives.ExplosiveTables]:
    """The map and its throw tables, which take about a second to build. Nothing changes them. It has no default
    arguments: the cache would keep a call with a default and one without it apart."""
    sim = _map(blind_from)
    return sim, explosives.build_tables(sim, OPEN_FIELD)


def _go_and_throw(obs: TeamObservations, state: Any, params: Any, key: Any) -> tuple[TeamOrders, Any]:
    n = obs.alive.shape[0]
    orders = TeamOrders(
        jnp.full(n, params[0], jnp.int32),
        jnp.zeros(n, jnp.int32),
        jnp.full(n, -1, jnp.int32),
        jnp.zeros(n, bool),
        throw_kind=jnp.full(n, FRAG, jnp.int32),
        throw_area=jnp.full(n, params[1], jnp.int32),
    )
    return orders, state


def _team(goal: int, target: int) -> JaxTeam:
    """A team that goes to the area `goal` (-1: stands still) and always asks for a frag at `target`. The two are
    parameters of one policy, not two policies, so that all batches of one size share their compiled steps."""
    return JaxTeam(_go_and_throw, jnp.zeros, jnp.asarray([goal, target], jnp.int32))


def _batch(
    goal: int, *, blind_from: int | None = None, bucket: bool = False, target: int = TARGET, throwers: int = 1
) -> tuple[JaxBatch, explosives.ExplosiveTables]:
    """A round of throwers, who each ask for their one frag at `target` from the area they start in, and one enemy."""
    sim, tables = _field(blind_from)
    agents = [*[AgentSpec(ATTACK, ((START,),))] * throwers, AgentSpec(DEFEND, ((_id(7, 13),),))]
    hooks = (
        JaxPolicies(sim, {ATTACK: _team(goal, target)}, [START, END]),
        JaxExplosives(
            tables, [*[{"frag": 1}] * throwers, {}], features=ExplosiveFeatures(frag=True), policy_throws=True
        ),
    )
    batch = JaxBatch(
        sim,
        agents,
        seed=3,
        rounds=1,
        time_limit=20.0,
        hooks=hooks,
        ends_on_arrival=False,
        bucket=next_power_of_two if bucket else None,
    )
    return batch, tables


def _left(batch: JaxBatch) -> int:
    """The frags the thrower still has."""
    return int(np.asarray(batch.hook_state[1]["count"])[0, 0, FRAG])


@functools.cache
def _thrown(
    goal: int, blind_from: int | None, bucket: bool
) -> tuple[np.ndarray[Any, Any], int, np.ndarray[Any, Any], float]:
    """The landing point and area of the thrower's frag, its velocity over the tick of the release, and the seconds the
    table keeps the frag in the air."""
    batch, tables = _batch(goal, blind_from=blind_from, bucket=bucket)
    places = [np.asarray(batch.positions)[0, 0].copy()]
    release = None
    for _ in range(60):
        batch.step()
        places.append(np.asarray(batch.positions)[0, 0].copy())
        if release is None and int(np.asarray(batch.hook_state[1]["land_release"])[0, SLOT]) >= 0:
            release = int(np.asarray(batch.hook_state[1]["land_release"])[0, SLOT])
    own = batch.hook_state[1]
    landed = np.array(np.asarray(own["land_point"])[0, SLOT])
    landed.setflags(write=False)  # the tests share it
    assert _left(batch) == 0
    assert release is not None
    # The hook runs on the places at the start of its tick.
    moved = (places[release - 1] - places[release - 2]) / TICK
    table = tables.landing
    assert table is not None
    seconds = float(table.air[0, sorted(a.id for a in _field(None)[0].areas).index(TARGET), FRAG])
    return (
        landed,
        int(np.asarray(batch.geometry.ids)[int(np.asarray(own["command_target"])[0, SLOT])]),
        moved,
        seconds,
    )


@pytest.mark.parametrize("bucket", [False, True])
def test_a_player_who_runs_sideways_lands_its_grenade_sideways(bucket: bool) -> None:
    still, still_area, stood, _ = _thrown(-1, None, bucket)
    moving, moving_area, velocity, seconds = _thrown(END, None, bucket)
    assert still_area == TARGET
    assert float(np.abs(stood).max()) == 0.0
    # It runs along +y at the release, at right angles to the throw.
    assert abs(float(velocity[0])) < 1.0
    assert float(velocity[1]) > 0.8 * RUN_SPEED
    assert seconds > 0.4
    np.testing.assert_allclose(moving - still, [0.0, float(velocity[1]) * seconds, 0.0], atol=0.5)
    # The blast is over the area it moved to, so that area decides whom it reaches.
    assert moving_area == _id(6, int(moving[1] // SIDE))
    assert moving_area != TARGET


def test_two_grenades_that_leave_on_the_same_tick_both_move_with_their_throwers() -> None:
    batch, _ = _batch(END, throwers=2)
    for _ in range(60):
        batch.step()
    own = batch.hook_state[1]
    released = np.asarray(own["land_release"])[0, SLOT : SLOT + 2]
    assert released[0] == released[1] >= 0
    # The table's point is at y = 250, the centre of the target.
    assert (np.asarray(own["land_point"])[0, SLOT : SLOT + 2, 1] > 310.0).all()


def test_a_wall_stops_the_grenade_of_a_moving_thrower() -> None:
    free, _, _, _ = _thrown(END, None, False)
    # The wall is at y = 300, the far side of the target's row.
    stopped, area, _, _ = _thrown(END, 3, False)
    assert float(free[1]) > 310.0
    assert 285.0 <= float(stopped[1]) <= 300.0
    assert area == TARGET


@pytest.mark.parametrize(("prone", "target", "left"), [(False, TARGET, 0), (True, TARGET, 1), (True, _id(3, 0), 0)])
def test_a_prone_player_keeps_the_frag_that_only_a_standing_one_can_throw_so_far(
    prone: bool, target: int, left: int
) -> None:
    batch, _ = _batch(-1, target=target)
    batch.state["prone"] = np.array([[prone, False]])
    for _ in range(40):
        batch.step()
    assert _left(batch) == left


def test_a_prone_player_cannot_reach_what_a_standing_one_reaches() -> None:
    sim, tables = _field(None)
    ids = sorted(a.id for a in sim.areas)
    here, far, near = ids.index(START), ids.index(TARGET), ids.index(_id(4, 0))
    assert tables.landing_prone is not None
    assert tables.throw_prone is not None
    reach = np.unpackbits(tables.throw_prone, axis=1, count=len(ids)).astype(bool)
    assert tables.throw_reaches(here, far)
    assert not reach[here, far]
    assert reach[here, near]
