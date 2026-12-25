"""Level 1 can name the weapon cache of its stage: it reads its place, aims at it and throws at its area."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import numpy as np

from mapgen.sim import level1env
from mapgen.sim.explosive_use import ALL_KINDS, KINDS
from mapgen.sim.jaxexplosives import CACHE_MIDDLE
from mapgen.sim.level1env import LEARNER_TEAM, Level1Env, sample_episode
from mapgen.sim.level1heads import (
    AIM_CACHE,
    LAUNCHER_KIND_INDEX,
    THROW_CACHE,
    THROW_KINDS,
    THROW_TARGETS,
    head_masks,
    orders_from_choices,
)
from mapgen.sim.level1learned import flat_input
from mapgen.sim.level1policy import ScriptedLevel1Policy
from mapgen.sim.map import SimObjective, SimStage
from tests.sim.reached import reached_areas
from tests.sim.test_level1_heads import _choices
from tests.sim.test_level1env import _config, _region_map, _tables

FRAG = KINDS.index("frag")
FRAG_AT_CACHE = 1 + THROW_KINDS.index(FRAG) * THROW_TARGETS + THROW_CACHE


def _env(cache: bool = True, health: float | None = None) -> Level1Env:
    """The heads on a small region. The cache is in an area that every learner's start reaches with a throw."""
    config = replace(_config(0, heads=True, area_rows=6), episode_seconds=8.0)
    if health is not None:
        config = replace(config, settings=replace(config.settings, cache_health=health))
    if not cache:
        return Level1Env(_region_map(), config, 3, explosive_tables=_tables())
    # An episode draws the health of a cache for its server: a test that names it gives the episode its own.
    episode = None
    if health is not None:
        players = config.learners + config.opponents_count
        episode = replace(sample_episode(config, 3, players), settings=config.settings)
    features = replace(config.stage.features, objectives="cache")
    config = replace(config, stage=replace(config.stage, features=features))
    plain = _env(cache=False)
    starts = np.unique(plain.batch.area_ids[:, plain._players])
    row = {a.id: k for k, a in enumerate(plain.sim_map.areas)}
    reached = np.all([reached_areas(plain, row[int(a)])[0] for a in starts], axis=0)
    area = next(a for a, ok in zip(plain.sim_map.areas, reached, strict=True) if ok and a.id not in starts)
    stage = SimStage(0, SimObjective("cache", area.center, (area.id,)), None, None)
    # Only the attackers' explosives damage a cache.
    sim = replace(_region_map(), attacking_team=LEARNER_TEAM, stages=(stage,))
    return Level1Env(sim, config, 3, explosive_tables=_tables(), episode=episode)


def test_the_cache_is_a_target_only_while_it_stands() -> None:
    env = _env()
    obs = env.observation()
    shape = np.asarray(obs.alive).shape
    held = np.zeros((*shape, len(ALL_KINDS)), np.int32)
    held[..., [FRAG, THROW_KINDS[LAUNCHER_KIND_INDEX]]] = 1
    obs = obs._replace(explosives_held=jnp.asarray(held))
    rocket = 1 + LAUNCHER_KIND_INDEX * THROW_TARGETS + THROW_CACHE

    def opened(o: level1env.Observation) -> list[bool]:
        masks = {k: np.asarray(v) for k, v in head_masks(o).items()}
        return [
            bool(m.all())
            for m in (masks["aim"][..., AIM_CACHE], masks["throw"][..., FRAG_AT_CACHE], masks["throw"][..., rocket])
        ]

    assert opened(obs) == [True, True, True]
    # Too far for a hand throw; a launcher round flies there.
    assert opened(obs._replace(cache_reach=jnp.zeros(shape, bool))) == [True, False, True]
    assert opened(obs._replace(cache_stands=jnp.zeros(shape[0], bool))) == [False, False, False]


def test_a_stage_without_a_cache_masks_it_and_keeps_the_width_of_the_input() -> None:
    without, with_cache = _env(cache=False).observation(), _env().observation()
    masks = head_masks(without)
    assert not np.asarray(masks["aim"])[..., AIM_CACHE].any()
    assert not np.asarray(masks["throw"])[..., 1 + THROW_CACHE :: THROW_TARGETS].any()
    assert flat_input(without).shape == flat_input(with_cache).shape


def test_an_order_at_the_cache_names_its_area_and_its_middle() -> None:
    env = _env()
    obs = env.observation()
    cache = env.sim_map.stages[0].objective
    assert cache is not None
    shape = np.asarray(obs.alive).shape
    orders = orders_from_choices(obs, _choices(shape, aim=AIM_CACHE, throw=FRAG_AT_CACHE), jnp.zeros(shape, jnp.int32))
    assert np.asarray(orders.has_aim_point).all()
    middle = np.asarray(cache.position) + np.asarray([0.0, 0.0, CACHE_MIDDLE])
    np.testing.assert_allclose(np.asarray(orders.aim_point), np.broadcast_to(middle, (*shape, 3)), atol=0.01)
    assert (np.asarray(orders.throw_kind) == FRAG).all()
    assert (np.asarray(orders.throw_area) == cache.nav_areas[0]).all()


def test_a_frag_ordered_at_the_cache_destroys_it_and_every_learner_sees_that() -> None:
    env = _env(health=1.0)  # one frag does not take the 200 health of a cache
    scripted = ScriptedLevel1Policy(env)
    assert np.asarray(env.observation().cache_stands).all()

    def throws(obs: level1env.Observation) -> level1env.Action:
        shape = np.asarray(obs.alive).shape
        choices = _choices(shape, aim=AIM_CACHE, throw=FRAG_AT_CACHE)
        return scripted(obs)._replace(orders=orders_from_choices(obs, choices, jnp.zeros(shape, jnp.int32)))

    env.play(throws, seconds=7.0)
    after = env.observation()
    assert not np.asarray(after.cache_stands).any()
    assert not np.asarray(head_masks(after)["aim"])[..., AIM_CACHE].any()
