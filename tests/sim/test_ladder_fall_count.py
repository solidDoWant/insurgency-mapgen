from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp

from mapgen.sim import level0env, movementexam
from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.jaxmotor import IntentArrays, idle_intents
from mapgen.sim.level0env import Level0Config
from mapgen.sim.micromaps import micro_map
from tests.sim.test_hullfall import _ledge_yard


def _stand_still(obs: level0env.Observation, key: jax.Array) -> IntentArrays:
    return idle_intents(obs.time.shape[0])


def _config() -> Level0Config:
    return Level0Config(
        stage=LEVEL0_MOVEMENT.stage,
        batch=32,
        episode_seconds=9.0,
        ladder_training=True,
        fixed_maps=(micro_map("ladder", 2, 0),),
        goal_ranges=True,
        with_target=False,
        terrain_shares={"ladder": 1.0},
    )


def test_a_bot_waiting_at_the_foot_while_the_route_climbs_has_not_fallen() -> None:
    episodes = movementexam.play(_stand_still, _config(), 0)
    ladders = [e for e in episodes if e["kind"] == "ladder"]
    waiting = [e for e in ladders if not e["reached"]]
    assert len(waiting) >= 8
    assert not any(e["fell"] for e in waiting)


def test_an_exam_episode_on_a_ladder_route_that_walks_off_the_ledge_has_fallen() -> None:
    config = replace(
        Level0Config(
            stage=LEVEL0_MOVEMENT.stage,
            batch=8,
            episode_seconds=9.0,
            ladder_training=True,
            goal_ranges=True,
            with_target=False,
            terrain_shares={"ladder": 1.0},
        ),
        region_sources={"ledge_coop": _ledge_yard(True)},
        region_count=1,
        held_out=(),
    )
    episodes = movementexam.play(_walk_to_the_floor, config, 0)
    assert any(e["kind"] == "ladder" for e in episodes)
    assert any(e["fell"] for e in episodes if e["kind"] == "ladder")


def _walk_to_the_floor(obs: level0env.Observation, key: jax.Array) -> IntentArrays:
    """Walks off the plateau's edge beside the ladder, not into it: a bot that moves into the ladder while its route
    takes it mounts it."""
    n = obs.time.shape[0]
    point = jnp.broadcast_to(jnp.array([400.0, 300.0, 0.0], jnp.float32), (n, 3))
    return idle_intents(n)._replace(has_move_point=jnp.ones(n, jnp.bool_), move_point=point)
