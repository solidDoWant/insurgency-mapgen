"""The positional exam gates on the order carried out and on what came of it, and the stage's reward pays the same."""

from __future__ import annotations

import functools
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import episodetable, level0env, level0orderinput, positionalexam
from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.curriculum import LEVEL0_POSITIONAL, POSITIONAL_KINDS
from mapgen.sim.jaxmotor import NO_PRIMITIVE, PEEK, PIE_CORNER, IntentArrays
from mapgen.sim.level0env import Level0Config, Observation, Policy, Rollout
from mapgen.sim.level0reference import walks_and_shoots
from mapgen.sim.motorconstants import PEEK_OFFSET
from mapgen.sim.movement import CROUCH_WALK_SPEED, RUN_SPEED
from mapgen.sim.positionalstage import PositionalEnvironment
from mapgen.sim.trainer import TrainConfig, read_config, stage_reward_weights
from tests.sim.level0_shared import quick_compiles
from tests.sim.test_positionalexam import _fast_knobs, _training

BATCH = 64
DT = 0.1
WEIGHTS = stage_reward_weights(TrainConfig(orders=True, falling=True, target_fires=True), LEVEL0_POSITIONAL.name)


@pytest.fixture(scope="module", autouse=True)
def _quick() -> Iterator[None]:
    with quick_compiles():
        yield


def _config() -> Level0Config:
    """The stage's switches on small maps: orders, the full gun and a target that fires back."""
    return positionalexam.positional_config(
        replace(
            _training(knob_ranges=_fast_knobs()),
            batch=BATCH,
            episode_seconds=8.0,
            orders=True,
            order_stage="positional",
            guns="full",
            target_health=True,
            falling=True,
            target_fires=True,
            crouch=True,
            reward_weights=WEIGHTS,
        )
    )


def _always_fires(obs: Observation, key: jax.Array) -> IntentArrays:
    return walks_and_shoots(obs, key)._replace(fire=jnp.ones(obs.time.shape[0], jnp.bool_))


def _stays_in_cover(obs: Observation, key: jax.Array) -> IntentArrays:
    base = walks_and_shoots(obs, key)
    return base._replace(primitive=jnp.full_like(base.primitive, NO_PRIMITIVE), move_point=obs.position)


def _walks_out(obs: Observation, key: jax.Array) -> IntentArrays:
    """Walks into the opening and stays there, shooting as the order says."""
    base = walks_and_shoots(obs, key)
    return base._replace(primitive=jnp.full_like(base.primitive, NO_PRIMITIVE), move_point=obs.waypoint)


def _stands_out(obs: Observation, key: jax.Array) -> IntentArrays:
    return _walks_out(obs, key)._replace(fire=jnp.zeros(obs.time.shape[0], jnp.bool_))


def _never_fires(obs: Observation, key: jax.Array) -> IntentArrays:
    return walks_and_shoots(obs, key)._replace(fire=jnp.zeros(obs.time.shape[0], jnp.bool_))


@functools.cache
def _played(policy: Policy, kind: str) -> Rollout:
    kinds = jnp.full(BATCH, positionalexam.KINDS.index(kind), jnp.int32)
    return positionalexam.rollout(jax.random.key(5), _config(), policy, kinds)


def _table(policy: Policy) -> episodetable.Table:
    return episodetable.joined({k: (positionalexam.outcome_table(_played(policy, k)), {}) for k in POSITIONAL_KINDS})


def _judged(policy: Policy) -> dict[str, dict[str, Any]]:
    """Each gating outcome rule's result for `policy` against the stage's reference, on the same episodes."""
    learner = _table(policy)
    split = episodetable.entry(learner, _table(walks_and_shoots), episodetable.scores(learner))
    exam = {"training": split, "holdout": split}
    rules = LEVEL0_POSITIONAL.rule_results(exam, None)
    names = ("carried_out_rate", "health_removed", "health_lost", "fired_against_order_rate")
    return {str(r["metric"]): r for r in rules if str(r["metric"]).startswith(names)}


def _failed(policy: Policy) -> set[str]:
    return {name for name, rule in _judged(policy).items() if rule["status"] == "measured" and not rule["ok"]}


def _carried_out_by_the_living(policy: Policy, kind: str) -> float:
    """The share of the bots that live to the end of their episode which carried their order out. The target shoots
    back, and a bot that dies first cannot finish, however well it follows the order."""
    outcomes = positionalexam.outcome_table(_played(policy, kind))
    living = np.asarray(outcomes["health_lost"]) < FULL_HEALTH - 0.5  # the rounding of a sum of hits
    assert living.sum() >= BATCH / 8, "too few bots live to say anything about their orders"
    return float(np.mean(np.asarray(outcomes["carried_out_rate"])[living]))


def test_the_reference_carries_out_its_orders_and_passes_every_rule() -> None:
    scores = episodetable.scores(_table(walks_and_shoots))
    for kind in POSITIONAL_KINDS:
        assert _carried_out_by_the_living(walks_and_shoots, kind) > 0.95
        assert scores[f"health_removed_{kind}"] > 5.0, scores
        assert scores[f"health_lost_{kind}"] > 0.0, scores
        assert scores[f"fired_against_order_rate_{kind}"] == 0.0, scores
    rules = _judged(walks_and_shoots)
    assert len(rules) == 8
    assert all(rule["status"] == "measured" and rule["ok"] for rule in rules.values()), rules


def test_a_bot_that_always_fires_fails_the_orders_not_to_fire() -> None:
    assert {f"fired_against_order_rate_{kind}" for kind in POSITIONAL_KINDS} <= _failed(_always_fires)


def test_the_damage_of_a_bot_that_always_fires_counts_only_where_the_order_says_fire() -> None:
    for kind in POSITIONAL_KINDS:
        played = _played(_always_fires, kind)
        asked = np.asarray(played.info.order_fire, bool)
        removed = positionalexam.outcome_table(played)["health_removed"]
        assert np.isnan(removed[~asked.any(axis=0)]).all()
        assert not np.isnan(removed[asked.any(axis=0)]).any()


def test_a_bot_that_stays_in_cover_carries_nothing_out_and_removes_nothing() -> None:
    failed = _failed(_stays_in_cover)
    for kind in POSITIONAL_KINDS:
        assert {f"carried_out_rate_{kind}", f"health_removed_{kind}"} <= failed


def test_a_bot_that_stays_in_the_opening_does_not_carry_out_a_peek_and_loses_more_health() -> None:
    assert "carried_out_rate_peek" in _failed(_walks_out)
    # A bot that shoots back can end the fight early, so the health lost is compared without its fire.
    stands, peeks = (episodetable.scores(_table(p))["health_lost_peek"] for p in (_stands_out, walks_and_shoots))
    assert stands > peeks
    rule = _judged(_stands_out)["health_lost_peek"]
    # So few episodes may not tell the difference from noise. Then the rule is not measured, which is no pass either.
    assert rule["status"] != "measured" or not rule["ok"], (rule, stands, peeks)


def test_a_peek_goes_toward_the_opening_on_either_side_of_the_target() -> None:
    played = _played(walks_and_shoots, "peek")
    seen = played.observations
    start, opening = np.asarray(seen.position)[0], np.asarray(seen.waypoint)[0]
    nearest = np.linalg.norm((np.asarray(seen.position) - opening)[..., :2], axis=-1).min(axis=0)
    ahead = np.asarray(seen.target_position)[0][:, 0] > start[:, 0]
    assert ahead.any()
    assert not ahead.all()
    # The step out is `PEEK_OFFSET` units, the width of the way to the opening. Some bots die on it.
    assert np.mean(nearest[ahead] < PEEK_OFFSET / 2) > 0.8
    assert np.mean(nearest[~ahead] < PEEK_OFFSET / 2) > 0.8


def test_a_bot_that_never_fires_fails_on_the_health_removed() -> None:
    failed = _failed(_never_fires)
    assert {f"health_removed_{kind}" for kind in POSITIONAL_KINDS} <= failed
    # It follows its orders as the reference does. Its rate over all bots is lower, because a target that nobody shoots
    # at kills more of them.
    for kind in POSITIONAL_KINDS:
        assert _carried_out_by_the_living(_never_fires, kind) > 0.95


def test_the_error_of_each_rule_comes_from_the_paired_episodes() -> None:
    learner, reference = _table(_never_fires), _table(walks_and_shoots)
    errors = episodetable.entry(learner, reference, {})["se"]
    peek = learner[1]["peek"]
    gap = (learner[0]["health_removed"] - reference[0]["health_removed"])[peek]
    gap = gap[~np.isnan(gap)]
    assert errors["health_removed_peek"] == pytest.approx(gap.std(ddof=1) / np.sqrt(gap.size))


def test_the_reward_pays_the_order_once_and_charges_the_health_lost_and_the_broken_order() -> None:
    for policy in (walks_and_shoots, _always_fires, _walks_out):
        played = _played(policy, "peek")
        info = played.info
        table = positionalexam.outcome_table(played)
        asked = np.asarray(info.order_fire, bool)
        # A hit against an order not to fire pays nothing.
        hit = (np.asarray(info.damage, float) * asked).sum(axis=0) / 100.0
        broken = ((np.asarray(info.fired, float) > 0) & ~asked).any(axis=0)
        expected = (
            WEIGHTS["hit"] * hit
            - WEIGHTS["taken"] * table["health_lost"] / 100.0
            - WEIGHTS["against_order"] * broken
            + WEIGHTS["carried_out"] * table["carried_out_rate"]
        )
        assert table["return"] == pytest.approx(expected, abs=1e-3)


def _follow(primitive: int, hold: float, speed: float, clear: list[bool]) -> list[bool]:
    """Whether the order is carried out in each step of an episode that sees its watch point as `clear` says."""
    order = SimpleNamespace(
        primitive=jnp.int32(primitive), primitive_hold=hold, speed=jnp.float32(speed), crouch=jnp.bool_(False)
    )
    watched, out = jnp.float32(0.0), []
    for seen in clear:
        state: Any = SimpleNamespace(order=order, watched=watched, dt=DT)
        watched, done = level0env._carries_out(state, jnp.bool_(seen))
        out.append(bool(done))
    return out


def _seen(steps: int) -> list[bool]:
    return [False] * 3 + [True] * steps + [False] * 3


@pytest.mark.parametrize(
    ("seconds", "carried_out"),
    [
        (0.9, False),  # back in cover before the hold ends
        (1.0, True),
        (1.0 + 2 * PEEK_OFFSET / RUN_SPEED + 0.1, True),  # in sight on the way out and back too
        (2.0, False),  # stayed too long
    ],
)
def test_a_peek_is_carried_out_when_the_bot_is_back_in_cover_after_its_hold(seconds: float, carried_out: bool) -> None:
    clear = _seen(int(seconds / DT + 1e-6))
    done = _follow(PEEK, 1.0, RUN_SPEED, clear)
    assert any(done) is carried_out
    assert not any(d and seen for d, seen in zip(done, clear, strict=True))


def test_a_slow_peek_has_the_time_of_its_own_gait_for_the_way() -> None:
    clear = _seen(int((1.0 + 2 * PEEK_OFFSET / CROUCH_WALK_SPEED) / DT))
    assert any(_follow(PEEK, 1.0, CROUCH_WALK_SPEED, clear))
    assert not any(_follow(PEEK, 1.0, RUN_SPEED, clear))


def test_a_pie_corner_is_carried_out_at_the_end_of_the_hold_at_the_opening() -> None:
    assert _follow(PIE_CORNER, 1.0, RUN_SPEED, [False] * 2 + [True] * 12).index(True) == 11
    # A look that breaks off starts the hold again.
    assert not any(_follow(PIE_CORNER, 1.0, RUN_SPEED, ([True] * 9 + [False]) * 3))


def test_an_order_without_a_primitive_is_never_carried_out() -> None:
    assert not any(_follow(NO_PRIMITIVE, 0.4, RUN_SPEED, _seen(10)))


def test_an_episode_of_the_gate_run_is_long_enough_for_the_longest_peek_that_is_ordered() -> None:
    gate = read_config(Path(__file__).parents[2] / "trainer" / "config.yaml")
    stage = PositionalEnvironment(gate.model_copy(update={"hidden": 8, "rollout_episodes": 2, "exam_episodes": 2}))
    walk = float(level0env.peek_seconds(jnp.float32(CROUCH_WALK_SPEED), jnp.asarray(True)))
    peek = max(level0orderinput.PRIMITIVE_HOLDS) + 2.0 * (walk + level0env.WATCH_SLACK)
    # The slowest reaction to a target that comes into sight.
    slowest = stage.train_config.knob_ranges["reaction_time"][1]
    assert stage.train_config.episode_seconds >= peek + slowest
