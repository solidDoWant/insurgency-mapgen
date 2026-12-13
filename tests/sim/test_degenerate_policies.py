"""Each level-0 shooting stage's reward pays the scripted policy more than any policy that avoids what the reward
charges for: never firing, holding reload, hiding, standing still and firing without a pause. Every policy plays
the stage's own training environment, at the lowest skill setting (the learner's skill when its training starts)."""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam, level0env, positionalexam
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.jaxmotor import IntentArrays, idle_intents
from mapgen.sim.level0env import Level0Config, Observation, scripted_policy
from mapgen.sim.level0exam import exam_config
from mapgen.sim.positionalstage import PositionalEnvironment
from mapgen.sim.shootstage import MoveAndShootEnvironment
from mapgen.sim.trainer import TrainConfig

Policy = Callable[[Observation, jax.Array], IntentArrays]
BATCH = 16
# The scripted policy must earn at least this much more per episode than any degenerate one (a hit pays 1).
MARGIN = 0.1


def _with(base: Policy, **fields: Any) -> Policy:
    def policy(obs: Observation, key: jax.Array) -> IntentArrays:
        intent = base(obs, key)
        n = obs.time.shape[0]
        return intent._replace(**{name: jnp.full(n, value, jnp.bool_) for name, value in fields.items()})

    return policy


def _still(obs: Observation, key: jax.Array) -> IntentArrays:
    return idle_intents(obs.time.shape[0])


def _degenerate(scripted: Policy) -> dict[str, Policy]:
    return {
        "never fire": _with(scripted, fire=False),
        "hold reload": _with(scripted, reload=True),
        "fire continuously": _with(scripted, fire=True, reload=False),
        "stand still": _still,
        "stand still and fire": _with(_still, fire=True),
    }


def _returns(config: Level0Config, policy: Policy, kinds: Any, play: Any) -> float:
    played = (
        play(jax.random.key(7), config, policy, kinds) if kinds is not None else play(jax.random.key(7), config, policy)
    )
    return float(np.mean(np.asarray(played.rewards).sum(axis=0)))


def _cases() -> dict[str, tuple[Level0Config, Policy, Any]]:
    small = TrainConfig(hidden=8, rollout_episodes=4, exam_rewards=True)
    aim = AimEnvironment(small).train_config
    shoot = MoveAndShootEnvironment(small).train_config
    positional = PositionalEnvironment(small).train_config
    aim_kinds = jnp.arange(BATCH) % len(aimexam.KINDS)
    positional_kinds = jnp.arange(BATCH) % len(positionalexam.kinds_for(positional))
    return {
        "aim": (aim, scripted_policy, (aim_kinds, aimexam.rollout)),
        "move-and-shoot": (shoot, scripted_policy, (None, level0env.rollout)),
        "positional": (positional, positionalexam.scripted_positional, (positional_kinds, positionalexam.rollout)),
    }


CASES = _cases()


# Two pairs where today's reward does not yet pay the scripted policy more. The test stays strict, so the day
# the reward is fixed it fails as "unexpectedly passed" and the mark goes.
KNOWN_TO_FAIL = {
    ("aim", "fire continuously"): "the aim shot cost is so small that spraying out-earns waiting for the aim to settle",
    ("move-and-shoot", "never fire"): "the time cost of an unfinished route dwarfs the round cost and the hits",
}
PAIRS = [
    pytest.param(
        stage,
        name,
        marks=[pytest.mark.xfail(strict=True, reason=KNOWN_TO_FAIL[stage, name])]
        if (stage, name) in KNOWN_TO_FAIL
        else [],
        id=f"{stage}-{name}",
    )
    for stage in sorted(CASES)
    for name in _degenerate(scripted_policy)
    # Without a gun model a reload changes nothing; the positional scripted policy already fires every step.
    if not (name == "hold reload" and CASES[stage][0].guns != "full")
    and not (name == "fire continuously" and stage == "positional")
]


@functools.cache
def _scripted_return(stage: str) -> float:
    training, scripted, (kinds, play) = CASES[stage]
    return _returns(exam_config(training, "low", BATCH), scripted, kinds, play)


@pytest.mark.parametrize(("stage", "name"), PAIRS)
def test_the_scripted_policy_beats_a_degenerate_policy_at_the_starting_skill(stage: str, name: str) -> None:
    training, scripted, (kinds, play) = CASES[stage]
    got = _returns(exam_config(training, "low", BATCH), _degenerate(scripted)[name], kinds, play)
    assert _scripted_return(stage) > got + MARGIN


TIMED = {"path_error": 0.1, "hit": 1.0, "time": 0.5, "fall": 20.0, "exposed": 0.2}


def test_the_return_per_second_does_not_change_with_the_step_length() -> None:
    """Every time-based term is a weight per second: the same behaviour over the same seconds earns the same."""
    full = Level0Config(batch=8, episode_seconds=2.0, map_seeds=2, reward_weights=TIMED)
    half = replace(full, dt=full.dt / 2)
    assert half.steps == 2 * full.steps
    totals = [_returns(c, _still, None, level0env.rollout) for c in (full, half)]
    assert totals[0] < -0.5  # the path error and the time cost both ran
    assert totals[1] == pytest.approx(totals[0], rel=0.05)
