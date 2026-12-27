"""Level 0 with orders reads the next link of the order's route, so it climbs ladders under level 1's orders."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env, trainer
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch
from mapgen.sim.jumplinks import JumpEdge
from mapgen.sim.level0hook import Level0Hook, _jump_tables
from mapgen.sim.level0io import MOVE_SCALE, NEXT_LINK_FEATURES, next_link_input
from mapgen.sim.map import SimEdge
from mapgen.sim.trainer import TrainConfig
from tests.sim.test_level0_ladders import _config, _reset, _sim_map


def _with_orders(config: level0env.Level0Config) -> level0env.Level0Config:
    return replace(config, orders=True, goal_ranges=True)


def test_the_builder_gives_a_ladders_foot_and_top_as_offsets_from_the_bot() -> None:
    position = jnp.array([10.0, 0.0, 0.0])
    ends = jnp.array([[50.0, 0.0, 0.0], [50.0, 0.0, 200.0]])
    link = np.asarray(next_link_input(position, jnp.zeros(3), jnp.array([100.0, 0.0, 200.0]), ends, True))
    assert link.shape == (NEXT_LINK_FEATURES,)
    np.testing.assert_allclose(
        link, [1.0, 40 / MOVE_SCALE, 0.0, 0.0, 40 / MOVE_SCALE, 0.0, 200 / MOVE_SCALE, 0.0], rtol=1e-6
    )


def test_the_builder_gives_a_walk_between_the_two_area_centres_and_nothing_at_the_end_of_the_route() -> None:
    position = jnp.array([10.0, 0.0, 0.0])
    here, there = jnp.zeros(3), jnp.array([100.0, 0.0, 0.0])
    walk = np.asarray(next_link_input(position, here, there, jnp.full((2, 3), jnp.nan), True))
    np.testing.assert_allclose(walk, [0.0, -10 / MOVE_SCALE, 0.0, 0.0, 90 / MOVE_SCALE, 0.0, 0.0, 0.0], rtol=1e-6)
    ended = np.asarray(next_link_input(position, here, there, jnp.full((2, 3), jnp.nan), False))
    assert (ended == 0.0).all()


def test_a_run_with_orders_and_ladder_training_is_accepted() -> None:
    assert TrainConfig(orders=True, ladder_training=True).ladder_training


def test_the_orders_input_holds_the_next_link_only_with_ladder_training() -> None:
    config = _with_orders(_config(True))
    _, obs = _reset(config)
    assert np.asarray(obs.next_link).shape == (config.batch, NEXT_LINK_FEATURES)
    plain = obs._replace(next_link=None)
    assert trainer.features(obs).shape[-1] == trainer.features(plain).shape[-1] + NEXT_LINK_FEATURES
    ordered = {"orders": True}
    assert trainer.feature_count(ladders=True, **ordered) - trainer.feature_count(**ordered) == NEXT_LINK_FEATURES
    assert (
        trainer.feature_count(ladders=True, **ordered) == trainer.features(obs).shape[-1] - 3 * obs.ray_dist.shape[-1]
    )


def test_the_trainer_and_the_hook_build_the_same_next_link_from_the_same_route() -> None:
    config = _with_orders(_config(True))
    state, obs = _reset(config)
    keys = jax.random.split(jax.random.key(3), 6)
    seen_ladder = False
    for key in keys:
        result = level0env.step(state, level0env.scripted_policy(obs, key))
        state, obs = result.state, result.observation
        position = np.asarray(obs.position)
        # The route's next area: what level 1's order walks to next.
        there = jax.vmap(
            lambda s: level0env._area_of(level0env.episode_centers(s), s.area_count, s.route[s.progress]),
            in_axes=(level0env.EPISODE_AXES,),
        )(state)
        hooked = _hook_links(position, np.asarray(there))
        np.testing.assert_allclose(np.asarray(obs.next_link), hooked, rtol=1e-5, atol=1e-5)
        seen_ladder |= bool((np.asarray(obs.next_link)[:, 0] == 1.0).any())
    assert seen_ladder


def _hook_links(positions: np.ndarray, there: np.ndarray, edges: tuple[SimEdge, ...] | None = None) -> np.ndarray:
    """What the level-1 hook builds for bots at `positions` whose order walks to the areas `there` next, on the
    area-level simulator's copy of the map, or with `edges` in place of its links."""
    sim = _sim_map()
    sim = replace(sim, ray_visibility=sim.visibility, edges=sim.edges if edges is None else edges)
    batch = JaxBatch(sim, [AgentSpec(0, ((0,),))], seed=1, rounds=1, time_limit=10.0, hooks=(), ends_on_arrival=False)
    hook = mock.Mock(spec=Level0Hook, policies=SimpleNamespace(_ids=jnp.arange(2)), _jumps=_jump_tables(batch))
    links = Level0Hook._next_links(hook, batch, jnp.asarray(positions), jnp.asarray(there, jnp.int32))
    return np.asarray(links)


def test_the_hook_has_no_next_link_without_a_next_area() -> None:
    links = _hook_links(np.zeros((2, 3), np.float32), np.array([-1, -1]))
    assert (links == 0.0).all()


def test_the_hook_gives_a_jumps_take_off_and_landing_as_offsets_from_the_bot() -> None:
    """Only the direction that has the jump gets it: the way back is a walk here."""
    foot, top = (40.0, 8.0, 0.0), (90.0, 8.0, 44.0)
    edges = (JumpEdge(0, 1, 300.0, 3.0, "jump", foot=foot, top=top), SimEdge(1, 0, 300.0, 3.0, "walk"))
    centers = np.array([area.center for area in _sim_map().areas], np.float32)
    there_and_back = _hook_links(centers, np.array([1, 0]), edges)
    np.testing.assert_allclose(
        there_and_back[0], [0.0, *(foot - centers[0]) / MOVE_SCALE, *(top - centers[0]) / MOVE_SCALE, 1.0], rtol=1e-5
    )
    np.testing.assert_allclose(
        there_and_back[1], [0.0, 0.0, 0.0, 0.0, *(centers[0] - centers[1]) / MOVE_SCALE, 0.0], rtol=1e-5
    )
