"""Training rounds of level 1 whose goal is a weapon cache: the attackers destroy it from a distance, or lose."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.cacheattack import NEAREST_CACHE_THROW
from mapgen.sim.explosives import build_tables
from mapgen.sim.level1cache import cache_round, cache_sites
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Config, Level1Env, Level1EnvError
from mapgen.sim.level1exam import Outcome, Task, give_orders, group_inputs, outcome_entries, scripted_benchmark
from mapgen.sim.level1policy import ScriptedLevel1Policy
from mapgen.sim.map import SimMap
from tests.sim.film_by_steps import FilmSteps
from tests.sim.level0_shared import quick_compiles
from tests.sim.test_level1env import _config, _region_map, _tables

SECONDS = 25.0
NO_MESH = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))


def _cache_config(**kw: Any) -> Level1Config:
    config = _config(0, heads=True, contract=True, area_rows=6, combat=False, **kw)
    return replace(config, episode_seconds=SECONDS, opponents="passive")


def _wider(sim: SimMap, times: float) -> SimMap:
    """`sim` with every distance on the ground `times` as long, so that the shooter of a rocket stands clear of it."""

    def far(point: Any) -> Any:
        return (point[0] * times, point[1] * times, point[2])

    return replace(
        sim,
        areas=tuple(replace(a, center=far(a.center), corners=tuple(map(far, a.corners))) for a in sim.areas),
        edges=tuple(replace(e, distance=e.distance * times, seconds=e.seconds * times) for e in sim.edges),
    )


def _tasks(sim: SimMap | None = None) -> tuple[Task, Task]:
    site = cache_sites(_region_map() if sim is None else sim)[-1]
    return Task("take", site, 0.5, cache=True), Task("hold", site, 0.5, cache=True)


def _game(env: Level1Env, tasks: tuple[Task, Task], *, attack: bool = True) -> tuple[Outcome, np.ndarray[Any, Any]]:
    """The scripted attackers against defenders that hold still and never shoot. Returns what happened and how near the
    attackers came to the cache in each round while it stood."""
    give_orders(env, tasks, 5)
    own = scripted_benchmark(env, tasks[0]) if attack else ScriptedLevel1Policy(env, tasks[0].area)
    steps = FilmSteps(env, outcome_entries(env))
    objective = env.sim_map.stages[0].objective
    assert objective is not None
    nearest = np.full(env.config.rounds, np.inf)
    mine = env.batch.team == LEARNER_TEAM
    while not env.done:
        standing = env.cache_stands()
        env.step(own(env.observation()))
        away = np.linalg.norm(env.batch.positions[:, mine] - np.asarray(objective.position), axis=-1).min(axis=1)
        nearest = np.where(standing, np.minimum(nearest, away), nearest)
        steps.step()
    return Outcome(env, tasks, steps.film()), nearest


def _hand_kit_game(kit: tuple[tuple[str, int], ...], *, attack: bool = True) -> tuple[Outcome, np.ndarray[Any, Any]]:
    """A game on the small map with `kit` alone: a rocket there also kills who fires it."""
    tasks = _tasks()
    sim, config = cache_round(_region_map(), _cache_config(kit=kit), tasks)
    with pytest.MonkeyPatch.context() as patch, quick_compiles():
        patch.setattr("mapgen.sim.level1env.CACHE_KIT", ())
        return _game(Level1Env(sim, config, 5, explosive_tables=_tables()), tasks, attack=attack)


def test_attackers_destroy_a_cache_from_a_distance_and_win() -> None:
    outcome, nearest = _hand_kit_game((("frag", 2),))
    score, _, _ = outcome.scores()
    assert (score == 1.0).all()
    assert not outcome.env.cache_stands().any()
    # They threw from where they stood, not at the foot of the cache.
    assert (nearest > NEAREST_CACHE_THROW / 2).all()
    # The game ends with the cache: nobody plays on.
    assert outcome.env.time < SECONDS


def test_attackers_destroy_a_cache_with_rockets_and_live() -> None:
    wide = _wider(_region_map(), 2.5)
    tasks = _tasks(wide)
    # No frag: only the launcher round that each attacker of a cache round carries, and the new ones from its zone.
    config = replace(_cache_config(kit=(("smoke", 1),)), episode_seconds=90.0, rounds=8)
    sim, config = cache_round(wide, config, tasks)
    with quick_compiles():
        env = Level1Env(sim, config, 5, explosive_tables=build_tables(wide, NO_MESH))
        outcome, nearest = _game(env, tasks)
    score, _, _ = outcome.scores()
    alive = np.asarray(env.batch.state["alive"])[:, env.batch.team == LEARNER_TEAM].all(axis=-1)
    # A rocket flies hundreds of units off its aim at this distance, so not every round is won in time.
    assert score.mean() >= 0.5
    assert alive.mean() >= 0.75
    assert (nearest > 1000.0).all()


def test_attackers_without_an_explosive_lose_even_when_they_stand_at_the_cache() -> None:
    outcome, _ = _hand_kit_game((("smoke", 1),), attack=False)
    score, _, _ = outcome.scores()
    assert outcome.env.cache_stands().all()
    assert (score == 0.0).all()


def test_an_attacker_with_nothing_left_gets_a_new_kit_in_its_spawn_zone() -> None:
    """A bot asks for a kit only while it sees no enemy, so nobody sees into another area here. The server gives none of
    the quick resupplies at the start of a life, so the next one is a whole delay away."""
    tasks = _tasks()
    config = _cache_config()
    config = replace(config, settings=replace(config.settings, resupply_grace=0.0, resupply_grace_initial=0.0))
    sim, config = cache_round(_region_map(), config, tasks)
    own_area = np.packbits(np.eye(len(sim.areas), dtype=np.uint8), axis=1)
    sim = replace(sim, ray_visibility=own_area)
    zone = sim.stages[0].attacker_spawn
    assert zone is not None
    with quick_compiles():
        env = Level1Env(sim, config, 5, explosive_tables=_tables())
        mine = np.flatnonzero(env.batch.team == LEARNER_TEAM)
        assert np.isin(env.batch.area_ids[:, mine], zone.nav_areas).all()
        full = np.asarray(env.batch.state["explosive_count"]).copy()
        assert (full[:, mine].sum(axis=-1) > full[:, env.batch.team == OPPONENT_TEAM].sum(axis=-1)).all()
        explosives = env.batch.hook_state[env.batch.hooks.index(env._explosives)]
        explosives["count"] = jnp.zeros_like(explosives["count"])
        still = ScriptedLevel1Policy(env, zone.nav_areas[0])
        # The zone sees the empty kit in one tick, and the explosives fill it in the next.
        for _ in range(2):
            env.step(still(env.observation()))
        np.testing.assert_array_equal(np.asarray(env.batch.state["explosive_count"])[:, mine], full[:, mine])
        # The bot knows when it can get the next one.
        assert (np.asarray(env.observation().resupply_in) > 10.0).all()


def test_the_share_draws_cache_games_and_leaves_the_others_as_they_were() -> None:
    regions, config = [_region_map()], _cache_config()
    before = [group_inputs(regions, config, group, 3) for group in range(200)]
    after = [group_inputs(regions, config, group, 3, 0.25) for group in range(200)]
    caches = [tasks for _, tasks, _ in after if tasks[0].cache]
    assert 30 <= len(caches) <= 70
    assert all((a.kind, b.kind) == ("take", "hold") and a.area in cache_sites(regions[0]) for a, b in caches)
    assert len({a.area for a, _ in caches}) > 1
    assert all(b == a for b, a in zip(before, after, strict=True) if not a[1][0].cache)
    assert [b[2] for b in before] == [a[2] for a in after]


def test_a_cache_round_needs_the_heads_that_throw() -> None:
    with pytest.raises(Level1EnvError, match="heads"):
        cache_round(_region_map(), _config(0), _tasks())


def test_a_goal_that_is_an_area_changes_nothing() -> None:
    sim, config = _region_map(), _config(0)
    assert cache_round(sim, config, (Task("take", 1), Task("hold", 1))) == (sim, config)
