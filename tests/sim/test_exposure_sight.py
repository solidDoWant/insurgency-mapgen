"""The exposed measure of the positional stage: the target's eye against the bot's eye, not area against area."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim import positionalexam
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.level0env import EPISODE_AXES, Level0Config, Level0State, Rollout, reset, seen_from, step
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


def _config(region: Region, batch: int = 8) -> Level0Config:
    return positionalexam.positional_config(Level0Config(batch=batch, episode_seconds=3.0, fixed_maps=(region,)))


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


def _stand(config: Level0Config, bot_at: np.ndarray) -> Any:
    state, _ = reset(jax.random.key(0), config)
    state = _held(state, bot_at)
    idle = idle_intents(config.batch)
    exposed, rewards = [], []
    for _ in range(config.steps):
        result = step(state, idle)
        state = result.state
        exposed.append(np.asarray(result.info.exposed))
        rewards.append(np.asarray(result.reward))
    return np.array(exposed), np.array(rewards), config


def test_a_bot_that_stays_in_cover_inside_a_seen_area_is_never_exposed() -> None:
    exposed, _, config = _stand(_config(_region(_sight_with_cover())), np.array([300, -80, 0]))
    assert exposed.sum() * config.dt == 0.0


def test_a_bot_that_stands_in_the_open_is_exposed_for_the_whole_episode() -> None:
    exposed, _, config = _stand(_config(_region(_sight_with_cover())), np.array([300, 80, 0]))
    assert exposed.all()
    assert exposed.shape[0] * config.dt == config.episode_seconds


def test_the_reward_and_the_exam_count_the_same_exposure() -> None:
    weights = {"path_error": 0.0, "hit": 1.0, "exposed": EXPOSED_WEIGHT}
    config = replace(_config(_region(_sight_with_cover())), reward_weights=weights)
    state, _ = reset(jax.random.key(0), config)
    state = _held(state, np.array([300, 80, 0]))
    idle = idle_intents(config.batch)
    infos, rewards = [], []
    for _ in range(config.steps):
        result = step(state, idle)
        state = result.state
        infos.append(result.info)
        rewards.append(result.reward)
    info = jax.tree.map(lambda *xs: jnp.stack(xs), *infos)
    played = Rollout(None, None, jnp.stack(rewards), info)  # type: ignore[arg-type]
    scores = positionalexam.positional_scores(played, config)
    assert scores["exposed_seconds"] > 0.0
    assert np.isclose(scores["return"], -EXPOSED_WEIGHT * scores["exposed_seconds"], rtol=1e-5)


def test_a_scenario_starts_the_bot_where_the_targets_eye_does_not_reach_it() -> None:
    # Area 1's grid is wholly seen, so a start beside it is exposed; area 2 has cover either side of its door.
    sight = np.zeros((3, 3, G, G), np.bool_)
    sight[0, 1] = True
    sight[0, 2, G // 2, :] = True
    config = _config(_region(sight), batch=16)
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
