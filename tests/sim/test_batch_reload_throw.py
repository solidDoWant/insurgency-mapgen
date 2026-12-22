"""A learned policy's reload and throw orders take effect in the batch core; scripted policies are untouched."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import KINDS, ExplosiveFeatures
from mapgen.sim.grenadeenv import FUSE_START, FUSES
from mapgen.sim.guns import Gun
from mapgen.sim.jaxbatch import IGNORED_GOALS, JaxBatch, JaxEngagement, JaxPolicies, JaxTeam
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.jaxguns import EMPTY, NONE, TACTICAL
from mapgen.sim.map import with_water
from mapgen.sim.policy import TeamObservations, TeamOrders
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

RIFLE = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=2.0, empty=3.0, rack=0.0)
# A player's throw is level 0's: the grenade is cooked so it goes off as it lands, which is the start of the fuse after
# the press plus the fuse, whatever the flight.
FRAG_FUSE = round((FUSE_START[0] + FUSES[0]) / TICK)
FRAG, SMOKE = KINDS.index("frag"), KINDS.index("smoke")


def _team(*, reload: bool | None = None, kind: int | None = None, area: int = -1, to: int = -1) -> JaxTeam:
    """A team of one that stands still and asks for what the arguments say; `None` leaves the order out."""

    def fn(obs: TeamObservations, state: Any, params: Any, key: Any) -> tuple[TeamOrders, Any]:
        n = obs.alive.shape[0]
        extra: dict[str, Any] = {}
        if reload is not None:
            extra["reload"] = jnp.full(n, reload, bool)
        if kind is not None:
            extra["throw_kind"] = jnp.full(n, kind, jnp.int32)
            extra["throw_area"] = jnp.full(n, area, jnp.int32)
        orders = TeamOrders(
            jnp.full(n, to, jnp.int32), jnp.zeros(n, jnp.int32), jnp.full(n, -1, jnp.int32), jnp.zeros(n, bool), **extra
        )
        return orders, state

    return JaxTeam(fn, jnp.zeros, jnp.float32(0))


def _batch(
    team: JaxTeam,
    *,
    counts: list[dict[str, int]] | None = None,
    sight: int = 10,
    seconds: float = 12.0,
    defender: int = 6,
    water: float = 0.0,
) -> JaxBatch:
    sim = corridor_map(sight=sight)
    if water:
        sim = with_water(sim, [((-9000.0, -9000.0, -50.0), (9000.0, 9000.0, water))])
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((defender,),))]
    hooks: list[Any] = [JaxPolicies(sim, {ATTACK: team}, [1])]
    if counts is not None:
        tables = explosives.build_tables(sim, CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
        hooks.append(
            JaxExplosives(tables, counts, features=ExplosiveFeatures(frag=True, smoke=True), policy_throws=True)
        )
    hooks.append(JaxEngagement(["rifle", "rifle"], rate_scales=[0.0, 0.0], guns=[RIFLE, RIFLE]))
    return JaxBatch(sim, agents, seed=3, rounds=2, time_limit=seconds, hooks=tuple(hooks), ends_on_arrival=False)


def _guns(batch: JaxBatch) -> dict[str, Any]:
    return {k.removeprefix("gun_"): v for k, v in batch.hook_state[-1].items() if k.startswith("gun_")}


def _spend(batch: JaxBatch, rounds: int = 30) -> None:
    """The attacker has fired 18 rounds, so a reload can add rounds."""
    own = batch.hook_state[-1]
    clip = np.asarray(own["gun_clip"]).copy()
    clip[:, 0] = 12
    own["gun_clip"] = jnp.asarray(clip)
    estimate = np.asarray(own["gun_estimate"]).copy()
    estimate[:, 0] = 12.0
    own["gun_estimate"] = jnp.asarray(estimate)


def test_a_policys_reload_request_starts_a_reload_that_takes_the_guns_time() -> None:
    batch = _batch(_team(reload=True))
    _spend(batch)
    started = finished = None
    for tick in range(1, 400):
        batch.step()
        kind = np.asarray(_guns(batch)["kind"])[:, 0]
        if started is None and (kind == TACTICAL).all():
            started = tick
        if started is not None and finished is None and (kind == NONE).all():
            finished = tick
    assert started is not None
    assert finished is not None
    # The gun is full again after the tactical time of the gun.
    assert abs((finished - started) * TICK - float(RIFLE.tactical or 0)) <= 2 * TICK
    # The rounds loaded are more than the 12 the gun held (it fires again once the reload ends).
    assert (np.asarray(_guns(batch)["clip"])[:, 0] > 12).all()


def test_a_policy_that_asks_for_no_reload_does_not_reload_even_out_of_sight() -> None:
    batch = _batch(_team(reload=False), sight=0)
    _spend(batch)
    for _ in range(300):
        batch.step()
        assert (np.asarray(_guns(batch)["kind"])[:, 0] == NONE).all()
    assert (np.asarray(_guns(batch)["clip"])[:, 0] == 12).all()


def test_a_scripted_policy_keeps_its_automatic_reload() -> None:
    batch = _batch(_team(), sight=0)
    _spend(batch)
    kinds = set()
    for _ in range(20):
        batch.step()
        kinds |= set(np.asarray(_guns(batch)["kind"])[:, 0].tolist())
    assert TACTICAL in kinds
    assert EMPTY not in kinds


def test_a_policys_reload_request_works_at_the_magazine_size_and_not_with_a_chambered_round_above_it() -> None:
    for rounds, kind in ((RIFLE.magazine, TACTICAL), (RIFLE.capacity, NONE)):
        batch = _batch(_team(reload=True), sight=0)
        own = batch.hook_state[-1]
        own["gun_clip"][:, 0] = own["gun_estimate"][:, 0] = rounds
        for _ in range(2):
            batch.step()
            assert (np.asarray(_guns(batch)["kind"])[:, 0] == kind).all()


def _alive_after(batch: JaxBatch, ticks: int) -> list[list[bool]]:
    out = []
    for _ in range(ticks):
        batch.step()
        out.append([bool(v) for v in np.asarray(batch.alive)[0]])
    return out


def test_a_policys_throw_request_lands_a_frag_that_kills_in_the_target_area() -> None:
    batch = _batch(_team(kind=FRAG, area=6), counts=[{"frag": 1}, {}])
    alive = _alive_after(batch, FRAG_FUSE + 10)
    asked = next(i for i, row in enumerate(alive) if not row[1])
    # The frag goes off at the cooked blast time after the decision step that asked for it, the first tick.
    assert alive[0] == [True, True]
    assert asked == FRAG_FUSE
    assert all(row[0] for row in alive)
    assert int(np.asarray(batch.hook_state[1]["count"])[0, 0, FRAG]) == 0


def test_a_player_with_the_eyes_under_water_throws_nothing() -> None:
    """The same order in water to the knees still throws, so it is the water over the eyes that stops it."""
    left = []
    for water in (10.0, 300.0):
        batch = _batch(_team(kind=FRAG, area=6), counts=[{"frag": 1}, {}], water=water)
        # The first order comes in the first tick: the player is under water by then.
        batch.state["under_water"] = jnp.full_like(batch.state["under_water"], TICK if water > 100.0 else 0.0)
        for _ in range(FRAG_FUSE + 20):
            batch.step()
        left.append(np.asarray(batch.hook_state[1]["count"])[:, 0, FRAG].tolist())
    assert left == [[0, 0], [1, 1]]


def test_a_player_with_the_eyes_under_water_fires_no_round_without_a_level_0_of_its_own() -> None:
    fired = []
    for water in (10.0, 300.0):
        batch = _batch(_team(), water=water)
        batch.state["under_water"] = jnp.full_like(batch.state["under_water"], TICK if water > 100.0 else 0.0)
        before = np.asarray(_guns(batch)["clip"]).copy()
        for _ in range(20):
            batch.step()
        fired.append((before - np.asarray(_guns(batch)["clip"])).max())
    assert fired[0] > 0
    assert fired[1] == 0


def test_a_policys_throw_of_a_kind_it_does_not_hold_does_nothing() -> None:
    batch = _batch(_team(kind=FRAG, area=6), counts=[{"smoke": 1}, {}])
    alive = _alive_after(batch, FRAG_FUSE + 20)
    assert all(row == [True, True] for row in alive)
    expected = [1 if kind == SMOKE else 0 for kind in range(len(KINDS))]
    assert np.asarray(batch.hook_state[1]["count"])[0, 0].tolist() == expected


def test_a_policys_throw_at_an_area_that_is_not_on_the_map_does_nothing() -> None:
    batch = _batch(_team(kind=FRAG, area=99), counts=[{"frag": 1}, {}])
    alive = _alive_after(batch, FRAG_FUSE + 20)
    assert all(row == [True, True] for row in alive)
    assert int(np.asarray(batch.hook_state[1]["count"])[0, 0, FRAG]) == 1


def test_a_policy_throws_each_kind_it_holds_once_per_decision_while_none_is_in_the_air() -> None:
    batch = _batch(_team(kind=SMOKE, area=6), counts=[{"smoke": 3}, {}], seconds=30.0)
    for _ in range(200):
        batch.step()
    # One smoke per decision step, and each lands before the next is thrown: the count goes down one at a time.
    left = int(np.asarray(batch.hook_state[1]["count"])[0, 0, SMOKE])
    assert left == 0


def test_the_same_seed_gives_the_same_bytes_with_policy_requests() -> None:
    def play() -> bytes:
        batch = _batch(_team(reload=True, kind=FRAG, area=6), counts=[{"frag": 1}, {}])
        _spend(batch)
        batch.run()
        return dumps(batch.document())

    assert play() == play()


@pytest.mark.parametrize(("to", "counted"), [(1, False), (-1, False), (4, True)])
def test_a_goal_without_a_row_in_the_walk_table_is_counted(to: int, counted: bool) -> None:
    # The table holds area 1 alone, where the bot stands.
    batch = _batch(_team(to=to))
    for _ in range(20):
        batch.step()
    count = np.asarray(batch.hook_state[0][f"{IGNORED_GOALS}.{ATTACK}"])
    assert (count > 0).tolist() == [counted] * 2
