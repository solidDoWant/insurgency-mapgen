"""A player's throw on the run: the aim leads for the thrower's own motion, so the grenade lands at the target. A throw
with no arc from where it leaves the hand moves with the thrower, up to a wall."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import ExplosiveFeatures
from mapgen.sim.grenadeenv import ENTITIES, EYE_HEIGHT, GRAVITIES, OPEN, Episode, aimed, landing_time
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
# A floor under the whole field: a molotov breaks on it.
CORNERS = [(-5e3, -5e3, 0.0), (5e3, -5e3, 0.0), (5e3, 5e3, 0.0), (-5e3, 5e3, 0.0)]
OPEN_FIELD = CollisionMesh(np.array(CORNERS), np.array([[0, 1, 2], [0, 2, 3]]))
COLUMNS, ROWS, SIDE = 8, 14, 100.0


def _id(column: int, row: int) -> int:
    return column * ROWS + row + 1


# The thrower runs up the first column (+y) and throws at a target 600 units to its side (+x).
START, END, TARGET = _id(0, 0), _id(0, ROWS - 1), _id(6, 2)
# Two targets on its way.
NEAR, FAR = _id(0, 6), _id(0, 13)
ON = ExplosiveFeatures(frag=True, fire=True)
# A molotov has no cook, so it does not go off on its way to a target that is farther away than at the press.
MOLOTOV = ON.kinds().index("fire")
COLUMN = list(ENTITIES).index("molotov")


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
        throw_kind=jnp.full(n, params[2], jnp.int32),
        throw_area=jnp.full(n, params[1], jnp.int32),
    )
    return orders, state


def _team(goal: int, target: int, kind: int) -> JaxTeam:
    """A team that goes to the area `goal` (-1: stands still) and always asks for a `kind` at `target`. They are
    parameters of one policy, not several policies, so that all batches of one size share their compiled steps."""
    return JaxTeam(_go_and_throw, jnp.zeros, jnp.asarray([goal, target, kind], jnp.int32))


def _batch(
    goal: int,
    *,
    blind_from: int | None = None,
    bucket: bool = False,
    target: int = TARGET,
    throwers: int = 1,
    stuck: bool = False,
    kind: int = MOLOTOV,
) -> tuple[JaxBatch, explosives.ExplosiveTables]:
    """A round of throwers, who each ask for their one `kind` at `target` from the area they start in, and one enemy.
    With `stuck`, there is an arc from that area only, so none from where a runner is at the release."""
    sim, tables = _field(blind_from)
    if stuck:
        assert tables.landing is not None
        valid = np.zeros_like(tables.landing.valid)
        valid[START - 1] = tables.landing.valid[START - 1]
        tables = replace(tables, landing=tables.landing._replace(valid=valid))
    agents = [*[AgentSpec(ATTACK, ((START,),))] * throwers, AgentSpec(DEFEND, ((_id(7, 13),),))]
    hooks = (
        JaxPolicies(sim, {ATTACK: _team(goal, target, kind)}, [START, END]),
        JaxExplosives(tables, [*[{"frag": 1, "fire": 1}] * throwers, {}], features=ON, policy_throws=True),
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


def _left(batch: JaxBatch, kind: int) -> int:
    """How many of `kind` the thrower still has."""
    return int(np.asarray(batch.hook_state[1]["count"])[0, 0, kind])


@functools.cache
def _thrown(
    goal: int, blind_from: int | None, bucket: bool, stuck: bool
) -> tuple[np.ndarray[Any, Any], int, np.ndarray[Any, Any], float]:
    """The landing point and area of the thrower's molotov, its velocity over the tick of the release, and how far
    the thrower's motion carries it: its way from the press to the release, and that velocity for the seconds
    the table keeps it in the air."""
    batch, tables = _batch(goal, blind_from=blind_from, bucket=bucket, stuck=stuck)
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
    assert _left(batch, MOLOTOV) == 0
    assert release is not None
    # The hook runs after the move of its tick.
    moved = (places[release] - places[release - 1]) / TICK
    table = tables.landing
    assert table is not None
    seconds = float(table.air[0, sorted(a.id for a in _field(None)[0].areas).index(TARGET), COLUMN])
    return (
        landed,
        int(np.asarray(batch.geometry.ids)[int(np.asarray(own["command_target"])[0, SLOT])]),
        moved,
        moved[1] * seconds + places[release][1] - places[0][1],
    )


@pytest.mark.parametrize("bucket", [False, True])
def test_a_player_who_runs_sideways_still_lands_its_grenade_at_the_target(bucket: bool) -> None:
    still, still_area, stood, _ = _thrown(-1, None, bucket, False)
    moving, moving_area, velocity, _ = _thrown(END, None, bucket, False)
    assert float(np.abs(stood).max()) == 0.0
    # It runs along +y at the release, at right angles to the throw.
    assert abs(float(velocity[0])) < 1.0
    assert float(velocity[1]) > 0.8 * RUN_SPEED
    assert still_area == moving_area == TARGET
    # The aim goes through a point 8 units over the target, so each throw lands about 20 units behind the centre.
    np.testing.assert_allclose(moving, [650.0, 250.0, 0.0], atol=25.0)
    np.testing.assert_allclose(still, [650.0, 250.0, 0.0], atol=25.0)


@pytest.mark.parametrize("target", [NEAR, FAR])
def test_a_player_who_runs_at_the_target_lands_its_grenade_there_after_the_flight_of_level_0(target: int) -> None:
    batch, _ = _batch(END, target=target)
    places = [np.asarray(batch.positions)[0, 0].copy()]
    for _ in range(40):
        batch.step()
        places.append(np.asarray(batch.positions)[0, 0].copy())
    own = batch.hook_state[1]
    release = int(np.asarray(own["land_release"])[0, SLOT])
    # The hook runs after the move of its tick.
    here, before = places[release], places[release - 1]
    goal = np.asarray(batch.geometry.centers)[target - 1]
    np.testing.assert_allclose(np.asarray(own["land_point"])[0, SLOT, :2], goal[:2], atol=25.0)
    origin = here + np.array([0.0, 0.0, EYE_HEIGHT])
    rise = goal - origin
    throw = Episode(
        grenade=np.array([COLUMN]),
        geometry=np.array([OPEN]),
        map_id=np.array([0]),
        origin=origin[None],
        target=goal[None],
        bearing=np.arctan2(rise[1:2], rise[:1]),
        distance=np.linalg.norm(rise[None, :2], axis=1),
        rise=rise[2:],
        prone=np.array([False]),
        velocity=(here - before)[None] / TICK,
    )
    seconds = float(landing_time(throw, aimed(throw, 0))[0])
    assert float(np.asarray(own["land_air"])[0, SLOT]) == pytest.approx(seconds, abs=0.06)
    assert abs(int(np.asarray(own["blast_tick"])[0, SLOT]) - release - seconds / TICK) <= 1.0


def test_the_fuse_of_a_runners_frag_runs_from_the_pin() -> None:
    ends = []
    for goal in (-1, END):
        batch, _ = _batch(goal, kind=FRAG)
        for _ in range(60):
            batch.step()
        ends.append(int(np.asarray(batch.hook_state[1]["blast_tick"])[0, SLOT]))
    assert ends[0] == ends[1] > 0


def _released(change: Any, goal: int = -1, steps: int = 40) -> dict[str, np.ndarray[Any, Any]]:
    """The thrower's molotov after it left the hand, with an arc from the area of the press alone. The thrower goes to
    `goal` (-1: stands still). `change` changes the batch before each step."""
    batch, _ = _batch(goal, stuck=True)
    for _ in range(steps):
        change(batch)
        batch.step()
    own = batch.hook_state[1]
    return {k: np.asarray(own[k])[0, SLOT] for k in ("land_point", "land_air", "land_from", "press_at")}


def test_a_grenade_leaves_the_hand_where_a_leaning_thrower_holds_it() -> None:
    lean = np.array([0.0, -27.0, -11.0], np.float32)

    def leaning(batch: JaxBatch) -> None:
        shot = np.array(batch.state["positions"])
        shot[:, 0] += lean
        batch.state["shot_from"] = shot

    upright = _released(lambda batch: None)["land_from"]
    np.testing.assert_allclose(_released(leaning)["land_from"] - upright, lean, atol=1e-3)


def test_a_falling_throwers_grenade_of_the_press_lands_shorter() -> None:
    fall = 100.0  # units a second

    def thrower(flies: bool) -> Any:
        def change(batch: JaxBatch) -> None:
            batch.state["airborne"] = np.full(np.shape(batch.state["positions"])[:2], flies)
            # Where it stood a tick ago, as much higher as it fell since.
            own = batch.hook_state[1]
            stood = np.array(own["stood_at"])
            stood[:, 0, 2] = np.asarray(batch.state["positions"])[:, 0, 2] + (fall * TICK if flies else 0.0)
            own["stood_at"] = stood

        return change

    still, falls = _released(thrower(False), END), _released(thrower(True), END)
    shorter = 2.0 * fall / GRAVITIES[COLUMN]
    assert float(still["land_air"] - falls["land_air"]) == pytest.approx(shorter, abs=1e-3)
    # The runner runs along +y, so along x the way is that of the throw alone.
    share = 1.0 - shorter / float(still["land_air"])
    way = still["land_point"][0] - still["press_at"][0]
    assert float(falls["land_point"][0] - falls["press_at"][0]) == pytest.approx(float(way * share), abs=2.0)


def test_a_grenade_with_no_arc_from_the_release_moves_with_its_thrower() -> None:
    still, still_area, _, _ = _thrown(-1, None, False, True)
    moving, moving_area, velocity, carried = _thrown(END, None, False, True)
    assert still_area == TARGET
    assert float(velocity[1]) > 0.8 * RUN_SPEED
    np.testing.assert_allclose(moving - still, [0.0, carried, 0.0], atol=0.5)
    # The blast is over the area it moved to, so that area decides whom it reaches.
    assert moving_area == _id(6, int(moving[1] // SIDE))
    assert moving_area != TARGET


def test_two_grenades_that_leave_on_the_same_tick_both_move_with_their_throwers() -> None:
    batch, _ = _batch(END, throwers=2, stuck=True)
    for _ in range(60):
        batch.step()
    own = batch.hook_state[1]
    released = np.asarray(own["land_release"])[0, SLOT : SLOT + 2]
    assert released[0] == released[1] >= 0
    # The table's point is at y = 250, the centre of the target.
    assert (np.asarray(own["land_point"])[0, SLOT : SLOT + 2, 1] > 310.0).all()


def test_a_wall_stops_the_grenade_of_a_moving_thrower() -> None:
    free, _, _, _ = _thrown(END, None, False, True)
    # The wall is at y = 300, the far side of the target's row.
    stopped, area, _, _ = _thrown(END, 3, False, True)
    assert float(free[1]) > 310.0
    assert 285.0 <= float(stopped[1]) <= 300.0
    assert area == TARGET


@pytest.mark.parametrize(("prone", "target", "left"), [(False, TARGET, 0), (True, TARGET, 1), (True, _id(3, 0), 0)])
def test_a_prone_player_keeps_the_frag_that_only_a_standing_one_can_throw_so_far(
    prone: bool, target: int, left: int
) -> None:
    batch, _ = _batch(-1, target=target, kind=FRAG)
    batch.state["prone"] = np.array([[prone, False]])
    for _ in range(40):
        batch.step()
    assert _left(batch, FRAG) == left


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
