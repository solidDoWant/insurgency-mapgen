"""The exposed measure of the positional stage: the target's eye against the bot's eye, not area against area."""

from __future__ import annotations

from dataclasses import replace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim import positionalexam
from mapgen.sim.jaxmotor import IntentArrays, idle_intents
from mapgen.sim.level0env import EPISODE_AXES, Level0Config, Level0State, Observation, Rollout, seen_from
from mapgen.sim.regions import SIGHT_GRID, Region

G = SIGHT_GRID
CENTERS = np.array([[0, 0, 0], [300, 0, 0], [0, 300, 0]], np.float32)
BOUNDS = np.array([[-20, -20, 20, 20], [200, -100, 400, 100], [-100, 200, 100, 400]], np.float32)


# The environment's exposure term, which no stage's reward uses; this test checks that it counts what the exam counts.
EXPOSED_WEIGHT = 0.2


def _region(sight: np.ndarray) -> Region:
    return Region(
        "fixture@0",
        0,
        (0, 1, 2),
        CENTERS,
        ((1, 2), (0,), (0,)),
        np.ones((3, 3), np.bool_),
        bounds=BOUNDS,
        sight=sight,
    )


def _config(region: Region) -> Level0Config:
    """The one configuration of these tests, on `region`: its reset takes the map as an argument, so every region here
    plays the same two programs (the exam's reset and step)."""
    weights = {"path_error": 0.0, "hit": 1.0, "exposed": EXPOSED_WEIGHT}
    base = Level0Config(batch=16, episode_seconds=3.0, fixed_maps=(region,))
    return replace(positionalexam.positional_config(base), reward_weights=weights)


def _sight_with_cover() -> np.ndarray:
    """The target (area 0) sees area 1 only along its rows y >= 0 (the open half), and area 2 only along the
    middle column of its grid (a door in the middle)."""
    sight = np.zeros((3, 3, G, G), np.bool_)
    sight[0, 1, :, G // 2 :] = True
    sight[0, 2, G // 2, :] = True
    sight[0, 0] = True
    return sight


def _held(state: Level0State, bot_at: np.ndarray) -> Level0State:
    """`state` with the target standing still in area 0 and the bot at `bot_at`."""
    batch = state.motors.position.shape[0]
    position = state.motors.position.at[:, 0].set(jnp.asarray(bot_at, jnp.float32)).at[:, 1].set(CENTERS[0])
    return state._replace(
        motors=state.motors._replace(position=position),
        target_route=jnp.broadcast_to(jnp.asarray(CENTERS[0]), state.target_route.shape),
        route=jnp.broadcast_to(jnp.asarray(bot_at, jnp.float32), state.route.shape),
        route_arc=jnp.zeros_like(state.route_arc),
        progress=jnp.zeros(batch, jnp.int32),
    )


def _stand(bot_at: np.ndarray) -> tuple[Rollout, Level0Config]:
    config = _config(_region(_sight_with_cover()))
    kinds = jnp.zeros(config.batch, jnp.int32)
    state = _held(positionalexam.reset_kinds(jax.random.key(0), config, kinds)[0], bot_at)
    idle = idle_intents(config.batch)
    infos, rewards = [], []
    for _ in range(config.steps):
        result = positionalexam._play_step(state, idle)
        state = result.state
        infos.append(jax.tree.map(np.asarray, result.info))
        rewards.append(np.asarray(result.reward))
    info = jax.tree.map(lambda *xs: np.stack(xs), *infos)
    observations, actions = mock.Mock(spec=Observation), mock.Mock(spec=IntentArrays)
    return Rollout(observations, actions, np.stack(rewards), info), config


def test_a_bot_that_stays_in_cover_inside_a_seen_area_is_never_exposed() -> None:
    played, _ = _stand(np.array([300, -80, 0]))
    assert not played.info.exposed.any()


def test_a_bot_that_stands_in_the_open_is_exposed_for_the_whole_episode() -> None:
    played, config = _stand(np.array([300, 80, 0]))
    exposed = played.info.exposed
    assert exposed.all()
    assert exposed.shape[0] * config.dt == config.episode_seconds


def test_the_reward_and_the_exam_count_the_same_exposure() -> None:
    played, config = _stand(np.array([300, 80, 0]))
    scores = positionalexam.positional_scores(played, config)
    assert scores["exposed_seconds"] > 0.0
    assert np.isclose(scores["return"], -EXPOSED_WEIGHT * scores["exposed_seconds"], rtol=1e-5)


def test_a_scenario_starts_the_bot_where_the_targets_eye_does_not_reach_it() -> None:
    # Area 1's grid is wholly seen, so a start beside it is exposed; area 2 has cover either side of its door.
    sight = np.zeros((3, 3, G, G), np.bool_)
    sight[0, 1] = True
    sight[0, 2, G // 2, :] = True
    config = _config(_region(sight))
    for kind in positionalexam.KINDS:
        kinds = jnp.full(16, positionalexam.KINDS.index(kind), jnp.int32)
        state, obs = positionalexam.reset_kinds(jax.random.key(3), config, kinds)
        target_area = jnp.zeros(16, jnp.int32)
        seen = jax.vmap(seen_from, in_axes=(EPISODE_AXES, 0, 0))(state, target_area, state.motors.position[:, 0])
        assert not np.asarray(seen).any()
        assert np.allclose(np.asarray(obs.waypoint), CENTERS[2], atol=1e-3)


def test_the_same_seed_gives_the_same_bytes() -> None:
    config = _config(_region(_sight_with_cover()))
    kinds = jnp.arange(config.batch) % len(positionalexam.KINDS)

    def run() -> bytes:
        played = positionalexam.rollout(jax.random.key(4), config, positionalexam.scripted_positional, kinds)
        return dumps(
            {"exposed": np.asarray(played.info.exposed).tolist(), "rewards": np.asarray(played.rewards).tolist()}
        )

    assert run() == run()
