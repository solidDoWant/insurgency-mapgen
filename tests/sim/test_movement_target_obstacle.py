"""The target in a movement episode is an enemy that blocks the bot, and the exam counts how often it does."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env, movementexam
from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.hullfield import HULL_HALF_WIDTH
from mapgen.sim.level0env import Level0Config, Level0State
from mapgen.sim.limits import MAX_SPEED
from mapgen.sim.regions import Region
from mapgen.sim.trainer import TrainConfig, Trainer, stage_reward_weights, teacher_rollout

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")

SEED = 3


def _line() -> Region:
    n = 6
    centers = np.array([[100.0 * i, 0.0, 0.0] for i in range(n)], np.float32)
    neighbors = tuple(tuple(j for j in (i - 1, i + 1) if 0 <= j < n) for i in range(n))
    kinds = {(i, i + 1): "walk" for i in range(n - 1)} | {(i + 1, i): "walk" for i in range(n - 1)}
    return Region("flat", 0, tuple(range(n)), centers, neighbors, np.ones((n, n), np.bool_), kinds)


def _config(collision: bool = True) -> Level0Config:
    training = Level0Config(
        episode_seconds=5.0, batch=8, with_target=True, bot_collision=collision, stage=LEVEL0_MOVEMENT.stage
    )
    return movementexam.exam_config(training, (_line(),), 8, holdout=False)


def _target_at(ahead: float, sideways: float = 0.0):  # type: ignore[no-untyped-def]
    """A state change that stands the target still, `ahead` units along the route and `sideways` off it."""

    def arrange(state: Level0State) -> Level0State:
        here = state.motors.position[:, 0]
        way = state.route[:, 1] - state.route[:, 0]
        way = way / jnp.linalg.norm(way, axis=-1, keepdims=True)
        side = jnp.stack([-way[:, 1], way[:, 0], jnp.zeros_like(way[:, 0])], axis=-1)
        there = here + way * ahead + side * sideways
        return state._replace(
            motors=state.motors._replace(position=state.motors.position.at[:, 1].set(there)),
            target_route=jnp.broadcast_to(there[:, None], state.target_route.shape),
            target_next=jnp.zeros_like(state.target_next),
        )

    return arrange


def test_a_target_on_the_route_blocks_the_bot_and_the_hulls_never_overlap() -> None:
    episodes = movementexam.play(level0env.walking_policy, _config(), SEED, _target_at(60.0))
    scores = movementexam.scores(episodes)
    assert scores["blocked_rate"] == 1.0
    assert scores["blocked_time"] > 0.5
    assert min(e["target_gap"] for e in episodes) >= 2 * HULL_HALF_WIDTH - 1e-3


def test_a_target_off_the_route_never_blocks_the_bot() -> None:
    episodes = movementexam.play(level0env.walking_policy, _config(), SEED, _target_at(60.0, 200.0))
    scores = movementexam.scores(episodes)
    assert scores["blocked_rate"] == 0.0
    assert scores["blocked_time"] == 0.0


def test_without_bot_collision_the_exam_reports_no_blocking_numbers() -> None:
    scores = movementexam.scores(movementexam.play(level0env.walking_policy, _config(False), SEED, _target_at(60.0)))
    assert not [k for k in scores if k.startswith("blocked_")]
    assert "schema_version" not in scores


def test_the_exam_numbers_are_byte_identical_for_a_seed() -> None:
    def run() -> bytes:
        episodes = movementexam.play(level0env.walking_policy, _config(), SEED, _target_at(60.0))
        return json.dumps(movementexam.scores(episodes), sort_keys=True).encode()

    assert run() == run()


def test_the_movement_exam_carries_its_schema_version() -> None:
    episodes = [
        {
            "kind": "flat",
            "reached": True,
            "time": 1.0,
            "fell": False,
            "start_distance": 1.0,
            "final_distance": 0.0,
            "closest_distance": 0.0,
            "blocked_steps": 0,
            "steps": 10,
        }
    ]
    assert movementexam.scores(episodes)["schema_version"] == float(movementexam.SCHEMA_VERSION)


def test_the_walking_policy_never_aims_at_or_fires_on_the_target() -> None:
    obs = level0env.reset(jax.random.key(0), _config())[1]
    action = level0env.walking_policy(obs, jax.random.key(1))
    assert bool(jnp.all(action.aim_at == -1))
    assert not bool(jnp.any(action.fire))


def test_the_movement_reward_has_no_term_for_the_target() -> None:
    weights = stage_reward_weights(TrainConfig(stage="movement"), "level0-1-movement")
    assert all(weights.get(term, 0.0) == 0.0 for term in ("hit", "exposed", "shot", "bad_reload"))


def test_the_movement_stage_spawns_the_target_only_with_bot_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for collision in (True, False):
        trainer = _movement_trainer(tmp_path / str(collision), collision)
        assert trainer._bc_env().with_target is collision
        assert trainer._env(8).with_target is collision
        # The cloning episodes of the policy's own states build their configuration inside `_policy_data`.
        spawned: list[bool] = []
        real_reset = level0env.reset

        def reset(key: Any, config: Level0Config, *args: Any, _real: Any = real_reset, _seen: Any = spawned) -> Any:
            _seen.append(config.with_target)
            return _real(key, config, *args)

        monkeypatch.setattr(level0env, "reset", reset)
        trainer._policy_data(trainer._initial().params, 1)
        monkeypatch.undo()
        assert spawned == [collision]


def _blocked(moved: float, gap: float, *, alive: bool = True, rise: float = 0.0) -> bool:
    """`target_blocks` for one bot that walked `moved` units along x and ended `gap` units from a target ahead."""
    before = np.zeros((1, 3))
    after = np.array([[moved, 0.0, 0.0]])
    target = np.array([[moved + gap, 0.0, rise]])
    return bool(movementexam.target_blocks(before, after, target, np.array([alive]), dt=0.1)[0])


FULL = MAX_SPEED * 0.1
REACH = 2 * HULL_HALF_WIDTH + FULL


def test_a_bot_that_moves_freely_near_the_target_is_not_blocked() -> None:
    assert _blocked(0.5 * FULL, 40.0) is False
    assert _blocked(0.49 * FULL, 40.0) is True


def test_a_bot_is_blocked_only_within_one_step_of_touching_the_target() -> None:
    assert _blocked(0.0, REACH) is True
    assert _blocked(0.0, REACH + 0.01) is False


def test_a_dead_target_or_one_on_another_floor_does_not_block() -> None:
    assert _blocked(0.0, 30.0, alive=False) is False
    assert _blocked(0.0, 30.0, rise=movementexam.TOUCH_HEIGHT) is True
    assert _blocked(0.0, 30.0, rise=movementexam.TOUCH_HEIGHT + 1.0) is False


# With `bot_collision` off, the movement stage's cloning labels (the teacher's fire bit among them), the labels of the
# policy's own states, the rewards (per-second weights) and the exam's JSON are these bytes. Re-pin when the movement
# reward units change on purpose.
MOVEMENT_STAGE_WITHOUT_COLLISION = "a9c71b3fbdf3669718d1df6711f1a9f82b2c38fc9d5eb5fa491c9712214f9dba"


def _movement_trainer(tmp_path: Path, collision: bool) -> Trainer:
    return Trainer(
        tmp_path,
        TrainConfig(stage="movement", bc_episodes=8, exam_episodes=8, episode_seconds=4.0, bot_collision=collision),
    )


def test_with_bot_collision_off_the_movement_stage_is_as_it_was(tmp_path: Path) -> None:
    trainer = _movement_trainer(tmp_path, False)
    digest = hashlib.sha256()

    def feed(a: Any) -> None:
        digest.update(np.round(np.asarray(a, np.float64), 4).tobytes())

    _, actions, rewards = teacher_rollout(jax.random.key(5), trainer._bc_env(), trainer._teacher)
    feed(actions)
    feed(rewards)
    _, labels, returns = trainer._policy_data(trainer._initial().params, 1)
    feed(labels)
    feed(returns)
    exam = movementexam.sit(trainer._teacher, trainer._env(8), 7)
    assert "schema_version" not in exam
    assert not [k for k in exam if k.startswith("blocked_")]
    digest.update(json.dumps(exam, sort_keys=True).encode())
    assert digest.hexdigest() == MOVEMENT_STAGE_WITHOUT_COLLISION


def test_the_movement_teacher_keeps_firing_unless_the_target_is_only_an_obstacle(tmp_path: Path) -> None:
    obs = level0env.reset(jax.random.key(0), _config())[1]
    off = _movement_trainer(tmp_path / "off", False)._teacher(obs, jax.random.key(1))
    on = _movement_trainer(tmp_path / "on", True)._teacher(obs, jax.random.key(1))
    assert bool(jnp.all(off.fire))
    assert not bool(jnp.any(on.fire))


def test_the_movement_replay_flags_an_obstacle_target_only_with_bot_collision(tmp_path: Path) -> None:
    for collision in (True, False):
        trainer = _movement_trainer(tmp_path / str(collision), collision)
        trainer.run_dir.mkdir(parents=True, exist_ok=True)
        played = level0env.rollout(jax.random.key(2), trainer._env(8), level0env.walking_policy)
        trainer._write_replay(trainer._initial(), played)
        document = json.loads(next((trainer.run_dir / "replays").glob("step-*.json")).read_text())
        assert ("target_obstacle" in document) is collision


def test_the_replay_records_each_goal_on_the_route_before_its_end(tmp_path: Path) -> None:
    trainer = _movement_trainer(tmp_path, False)
    trainer.run_dir.mkdir(parents=True, exist_ok=True)
    played = level0env.rollout(jax.random.key(2), trainer._env(8), level0env.walking_policy)
    trainer._write_replay(trainer._initial(), played)
    document = json.loads(next((trainer.run_dir / "replays").glob("step-*.json")).read_text())
    assert len(document["goals"]) == len(document["route_points"])
    for goal, route in zip(document["goals"], document["route_points"], strict=True):
        distances = np.hypot(*(np.asarray(route)[:, :2] - np.asarray(goal)[:2]).T)
        nearest = int(np.argmin(distances))
        assert distances[nearest] <= MAX_SPEED * 0.1
        assert nearest < len(route) - 1


def test_the_recorded_goal_is_the_goal_of_the_seeded_episode_in_both_records(tmp_path: Path) -> None:
    trainer = _movement_trainer(tmp_path, False)
    trainer.run_dir.mkdir(parents=True, exist_ok=True)
    env = trainer._split_env(holdout=False)
    state0 = trainer._initial()
    played = trainer._play(lambda obs, _key: trainer._intent(state0.params, obs), False)
    state = level0env.reset(jax.random.split(jax.random.key(trainer.config.exam_seed))[0], env)[0]
    trainer._write_replay(trainer._initial(), played)
    trainer._write_light(trainer._initial(), played)
    folder = trainer.run_dir / "replays"
    document = json.loads(next(folder.glob("step-*[0-9].json")).read_text())
    np.testing.assert_allclose(document["goals"], np.asarray(state.goal), atol=0.01)
    assert document["goal_ticks"] == pytest.approx(np.asarray(state.steps) * level0env.GOAL_FRACTION, abs=1e-3)
    reached = np.asarray(played.info.reached).astype(bool)
    last = np.asarray(state.steps) - 1
    assert document["goal_reached"] == [bool(reached[t, e]) for e, t in enumerate(last)]
    for episode in range(len(document["goals"])):
        light = json.loads(next(folder.glob(f"step-*.episode-{episode}.light.json")).read_text())
        np.testing.assert_allclose(light["goal"], np.asarray(state.goal)[episode], atol=0.01)
