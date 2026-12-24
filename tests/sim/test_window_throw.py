"""Grenades go through windows: a whole one breaks and takes speed (static read of the server library,
`CBaseGrenade::VPhysicsCollision`: the grenade keeps half of it), and a broken one takes nothing."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import grenadetable
from mapgen.sim.constants import TICK
from mapgen.sim.explosives import build_tables
from mapgen.sim.grenadeenv import ENTITIES, fly, scripted_policy
from mapgen.sim.jaxexplosives import JaxExplosives
from tests.sim import parity_squads as squads
from tests.sim import parity_world as world
from tests.sim.reached import reached_areas
from tests.sim.test_parity_guard import cases, check

FRAG = list(ENTITIES).index("frag")
MOLOTOV = list(ENTITIES).index("molotov")
LEVELS = ("level1", "level2")


def _yard() -> tuple[Any, CollisionMesh, int, int]:
    source = world.window_yard(world.WINDOW)
    index = {a.id: i for i, a in enumerate(source.sim.areas)}
    here, there = (index[world.nearest_area(source, p)] for p in (squads.INSIDE, squads.OUTSIDE))
    return source.sim, squads.window_mesh(), here, there


def _table(mesh: CollisionMesh, sim: Any) -> grenadetable.LandingTable:
    return grenadetable.build([a.center for a in sim.areas], mesh)


@pytest.mark.parametrize(("rule", "level"), cases(("window_throw",)))
def test_a_level_gives_the_outcome_level_0_gives_for_the_same_situation(rule: str, level: str) -> None:
    check(rule, level)


@pytest.mark.parametrize("level", LEVELS)
def test_a_grenade_breaks_the_window_it_is_thrown_at(level: str) -> None:
    assert squads.window_throw(level)[0].broken


def test_the_table_holds_a_throw_through_a_window_whole_and_broken() -> None:
    sim, mesh, here, there = _yard()
    table = _table(mesh, sim)
    row = np.flatnonzero((table.through.here == here) & (table.through.there == there) & (table.through.kind == FRAG))
    assert len(row) == 1
    assert table.valid[here, there, FRAG]
    np.testing.assert_allclose(table.landing[here, there, FRAG], squads.window_throw("level0")[0].blast, atol=1e-3)
    np.testing.assert_allclose(table.through.landing[row[0]], squads.window_throw("level0")[1].blast, atol=1e-3)
    # It meets the one window, on the glass.
    panes = table.through.panes[row[0]]
    assert np.isnan(panes[1:]).all()
    assert world.WINDOW.mins[0] - 0.1 <= panes[0, 0] <= world.WINDOW.maxs[0] + 0.1


def test_a_frag_with_a_contact_fuse_breaks_the_window_and_goes_off_behind_it() -> None:
    sim, mesh, here, there = _yard()
    tables = build_tables(sim, mesh)
    table = tables.landing
    assert table is not None
    through, glass = table.through, float(world.WINDOW.maxs[0])
    row = int(np.flatnonzero((through.here == here) & (through.there == there) & (through.kind == MOLOTOV))[0])
    # The molotov has the same arc and goes off at the pane. The frag flies on slower than past a broken window.
    assert float(through.after[row, 0]) < float(through.past_seconds[row])
    assert glass < float(through.past[row, 0]) < float(through.landing[row, 0]) + 1.0
    env, _ = squads._window_env("level1")
    hook = next(h for h in env.batch.hooks if isinstance(h, JaxExplosives))
    whole = {"breaking_taken": jnp.zeros(env.batch.state["breaking_taken"].shape[1])}
    entry = (0, here, there, MOLOTOV)
    _, frag, _, release, blast, pane = hook._entry(env.batch, whole, entry, (0, 0, 0), jnp.bool_(True))
    np.testing.assert_allclose(frag, through.past[row], atol=1e-2)
    assert int(blast - release) == round(float(through.past_seconds[row]) / TICK)
    assert int(pane) >= 0, "it breaks the pane on its way"
    _, molotov, *_ = hook._entry(env.batch, whole, entry, (0, 0, 0), jnp.bool_(False))
    assert float(molotov[0]) < glass + 1.0


def test_a_grenade_that_strays_into_a_pane_has_both_landings() -> None:
    """A throw whose arc is clear of the glass, and that slides into it."""
    sim, mesh, _, _ = _yard()
    table, clear = _table(mesh, sim), _table(_as_wall(mesh), sim)
    through = table.through
    strays = np.flatnonzero(clear.valid[through.here, through.there, through.kind])
    assert len(strays) > 0
    centers = np.array([a.center for a in sim.areas], np.float64)
    for row in strays[:4]:
        here, there, kind = (int(leaf[row]) for leaf in (through.here, through.there, through.kind))
        eye, aim = centers[[here]] + (0.0, 0.0, EYE_HEIGHT), centers[[there]] + (0.0, 0.0, grenadetable.LAND_HEIGHT)
        episode = grenadetable._episode(kind, table.geometry[[here], there, kind], eye, aim, prone=False)
        gone = fly(episode, scripted_policy(episode, 0), {0: grenadetable.without_panes(mesh)})
        np.testing.assert_allclose(through.landing[row], gone.blast[0], atol=1e-2)


def _as_wall(mesh: CollisionMesh) -> CollisionMesh:
    """The glass of `mesh` never breaks."""
    return CollisionMesh(mesh.vertices, mesh.faces, glass_faces=mesh.glass_faces)


def test_a_map_without_panes_has_no_second_landings_and_glass_that_never_breaks_is_a_wall() -> None:
    sim, mesh, here, there = _yard()
    table = _table(_as_wall(mesh), sim)
    assert len(table.through.here) == 0
    assert not table.valid[here, there].any()


def test_a_throw_that_a_whole_window_stops_short_opens_with_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    sim, mesh, here, there = _yard()
    monkeypatch.setattr(grenadetable, "WHOLE_ERROR", 5.0)
    tables = build_tables(sim, mesh)
    assert not tables.throw_reaches(here, there)
    assert tables.landing is not None
    assert not tables.landing.valid[here, there, FRAG]
    monkeypatch.setattr(squads, "_window_tables", lambda: tables)
    env, _ = squads._window_env("level1")
    hook = next(h for h in env.batch.hooks if isinstance(h, JaxExplosives))
    entry = (0, here, there, FRAG)
    # Whether there is a throw does not depend on who throws: the times are read as the table has them.
    as_listed = (0, 0, 0)
    whole = {"breaking_taken": jnp.zeros(env.batch.state["breaking_taken"].shape[1])}
    broken = {"breaking_taken": jnp.full(env.batch.state["breaking_taken"].shape[1], jnp.inf)}
    assert not bool(hook._entry(env.batch, whole, entry, as_listed)[0])
    assert bool(hook._entry(env.batch, broken, entry, as_listed)[0])
    # What level 1 tells a bot about its throws follows.
    env._throw_tables = tables
    env.batch.state["breaking_taken"] = np.stack([np.asarray(whole["breaking_taken"]), broken["breaking_taken"]])
    assert reached_areas(env, here)[:, there].tolist() == [False, True]
