"""The grenade sub-stage: the throw model, the exam against a stronger and a cover-blind thrower, and the smoke run."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import curriculum, grenadeenv, grenadeexam, grenadestage
from mapgen.sim.grenadeenv import AROUND, OPEN, OVER, Action, Episode, cooking, cover_blind, scripted_policy
from mapgen.sim.level0env import Level0Config
from mapgen.sim.trainer import TrainConfig
from tests.sim.test_regions import HELD, NAMES, _sources


def _training() -> Level0Config:
    return replace(Level0Config(batch=8, region_sources=_sources(*NAMES), region_count=6), held_out=tuple(HELD))


def _episode(kind: int, distance: float = 600.0, rise: float = 0.0, **cover: float) -> Episode:
    def one(value: float) -> Any:
        return jnp.array([value], jnp.float32)

    return Episode(
        kind=jnp.array([kind], jnp.int32),
        distance=one(distance),
        rise=one(rise),
        wall_along=one(cover.get("along", grenadeenv.FAR)),
        wall_height=one(cover.get("height", 0.0)),
        wall_half=one(cover.get("half", 0.0)),
        side=one(cover.get("side", grenadeenv.FAR)),
        throw_area=jnp.zeros(1, jnp.int32),
    )


def _action(pitch: float, cook: float = 0.0, yaw: float = 0.0, underhand: bool = False) -> Action:
    return Action(
        jnp.array([yaw], jnp.float32),
        jnp.array([pitch], jnp.float32),
        jnp.array([underhand]),
        jnp.array([cook], jnp.float32),
    )


def test_a_cook_moves_the_blast_to_the_landing() -> None:
    ep = _episode(OPEN)
    pitch = scripted_policy(ep, jax.random.key(0)).pitch
    uncooked = grenadeenv.throw(ep, _action(float(pitch[0])))
    cooked = grenadeenv.throw(ep, cooking(scripted_policy)(ep, jax.random.key(0)))
    assert float(uncooked.dwell[0]) > 2.0
    assert float(cooked.dwell[0]) < 0.3
    assert float(cooked.error[0]) <= grenadeenv.SUCCESS_RADIUS


def test_a_cook_shorter_than_the_release_time_changes_nothing() -> None:
    ep = _episode(OPEN)
    pitch = float(scripted_policy(ep, jax.random.key(0)).pitch[0])
    first = grenadeenv.throw(ep, _action(pitch, cook=0.0))
    second = grenadeenv.throw(ep, _action(pitch, cook=grenadeenv.RELEASE[0]))
    assert float(first.error[0]) == float(second.error[0])
    assert float(first.dwell[0]) == float(second.dwell[0])


def test_a_flat_throw_into_a_wall_falls_short_and_a_high_arc_clears_it() -> None:
    ep = _episode(OVER, along=300.0, height=200.0)
    low = grenadeenv.throw(ep, cover_blind(ep, jax.random.key(0)))
    high = grenadeenv.throw(ep, scripted_policy(ep, jax.random.key(0)))
    assert not bool(low.success[0])
    assert bool(high.success[0])


def test_only_a_bounce_off_the_side_wall_gets_behind_the_tall_wall() -> None:
    ep = _episode(AROUND, along=300.0, half=100.0, side=240.0)
    straight = grenadeenv.throw(ep, cover_blind(ep, jax.random.key(0)))
    banked = grenadeenv.throw(ep, scripted_policy(ep, jax.random.key(0)))
    assert not bool(straight.success[0])
    assert bool(banked.success[0])


def test_a_throw_beyond_the_range_of_the_arm_misses() -> None:
    ep = _episode(OPEN, distance=3000.0)
    out = grenadeenv.throw(ep, scripted_policy(ep, jax.random.key(0)))
    assert not bool(out.success[0])


def _exam(policy: grenadeenv.Policy, benchmark: grenadeenv.Policy, warm: grenadeenv.Policy) -> dict[str, Any]:
    return grenadeexam.run(policy, benchmark=benchmark, warm_start=warm, training=_training(), batch=16)


def test_the_exam_passes_a_stronger_thrower() -> None:
    result = _exam(cooking(scripted_policy), scripted_policy, cover_blind)
    assert result["passed"]


def test_the_exam_fails_the_scripted_thrower_against_itself() -> None:
    result = _exam(scripted_policy, scripted_policy, scripted_policy)
    assert all(result["near_benchmark"].values())
    assert not any(result["beats_warm_start"].values())
    assert not result["passed"]


def test_the_exam_fails_a_thrower_that_ignores_cover() -> None:
    result = _exam(cover_blind, scripted_policy, cover_blind)
    assert not result["near_benchmark"]["over"]
    assert not result["near_benchmark"]["around"]
    assert not result["passed"]


def test_the_exam_is_the_same_bytes_twice(tmp_path: Path) -> None:
    def run(name: str) -> bytes:
        report = _exam(cooking(scripted_policy), scripted_policy, cover_blind)
        return grenadeexam.write(report, tmp_path / name).read_bytes()

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert run("a") == run("b")


def test_the_exam_rules_match_the_declared_pass_rule() -> None:
    names = {m.key for m in curriculum.LEVEL0_GRENADES.metrics}
    assert {f"{n}_{g}" for n in ("success", "error", "dwell") for g in curriculum.THROW_KINDS} <= names
    assert {r.metric for r in curriculum.LEVEL0_GRENADES.rules} >= {f"error_{g}" for g in curriculum.THROW_KINDS}
    assert curriculum.LEVEL0_GRENADES.starts_from == curriculum.LEVEL0_POSITIONAL.name


def _environment() -> grenadestage.GrenadeEnvironment:
    config = TrainConfig(hidden=8, rollout_episodes=8, exam_episodes=8, bc_steps=2, ppo_iterations=2)
    return grenadestage.GrenadeEnvironment(config)


def test_the_smoke_run_gives_the_same_checkpoint_and_exam_for_a_seed() -> None:
    def run() -> tuple[bytes, dict[str, object]]:
        env = _environment()
        state = env.start(None)
        for step in range(2):
            state = env.step(state, step)
        return env.save(state), env.exam(state)

    first, second = run(), run()
    assert first == second
    exam = first[1]
    assert {f"success_{g}" for g in grenadeenv.GEOMETRIES} <= set(exam["holdout"]["policy"])  # type: ignore[index]
    assert "spread" in exam["training"]  # type: ignore[operator]


def test_a_saved_checkpoint_starts_the_next_run() -> None:
    env = _environment()
    state = env.step(env.start(None), 0)
    again = env.start(env.save(state))
    assert jax.tree.all(jax.tree.map(lambda a, b: bool(np.array_equal(a, b)), again.params, state.params))


def test_behaviour_cloning_brings_the_network_to_the_scripted_throw() -> None:
    config = TrainConfig(hidden=16, rollout_episodes=16, exam_episodes=8, bc_steps=300, ppo_iterations=2)
    env = grenadestage.GrenadeEnvironment(config)
    state = env.start(None)
    ep = env._episodes(jax.random.key(5), env.train_config)
    learned = env._greedy(state.params, ep)
    target = scripted_policy(ep, jax.random.key(0))
    assert float(np.mean(np.abs(np.asarray(learned.pitch) - np.asarray(target.pitch)))) < 0.1
