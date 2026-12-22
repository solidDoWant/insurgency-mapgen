"""The commander reads the goal and utility status its bots report, and a utility order goes through level 1."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.kitreport import KIT_REPORT_WIDTH, REPORTED_KINDS
from mapgen.sim.level1env import carry_out_throw
from mapgen.sim.level2env import KNOB_NAMES, SETTING_NAMES, CommanderObs
from mapgen.sim.level2policy import GOAL_STATUSES, TOKEN, UTILITY_STATUSES, features, token_width
from mapgen.sim.ordercontract import (
    GOAL_STATUS_BLOCKED,
    GOAL_STATUS_DONE,
    UTILITY_STATUS_FAILED,
    UTILITY_STATUS_PENDING,
)

ROUNDS, PLAYERS = 2, 3


def _obs(goal: np.ndarray | None = None, utility: np.ndarray | None = None) -> CommanderObs:
    z = jnp.zeros
    return CommanderObs(
        z(ROUNDS),
        z(ROUNDS, jnp.int32),
        z(ROUNDS),
        jnp.ones((ROUNDS, PLAYERS), bool),
        z((ROUNDS, PLAYERS), jnp.int32),
        z((ROUNDS, PLAYERS, 3)),
        z((ROUNDS, PLAYERS), bool),
        z(ROUNDS),
        z(ROUNDS, bool),
        z((ROUNDS, PLAYERS)),
        z(ROUNDS, jnp.int32),
        jnp.ones((ROUNDS, len(KNOB_NAMES))),
        z((ROUNDS, len(SETTING_NAMES))),
        z((ROUNDS,), jnp.uint32),
        takes_cache=z(ROUNDS, bool),
        goal_status=None if goal is None else jnp.asarray(goal, jnp.int32),
        utility_status=None if utility is None else jnp.asarray(utility, jnp.int32),
    )


def test_a_token_without_statuses_has_only_the_base_fields() -> None:
    tokens, *_ = features(_obs(), 100.0)
    assert tokens.shape[-1] == TOKEN


def test_the_reported_statuses_are_in_the_token_of_the_bot_that_reported_them() -> None:
    goal = np.zeros((ROUNDS, PLAYERS), np.int32)
    utility = np.zeros((ROUNDS, PLAYERS), np.int32)
    goal[1, 2] = GOAL_STATUS_BLOCKED
    utility[0, 1] = UTILITY_STATUS_FAILED
    base, *_ = features(_obs(goal * 0, utility * 0), 100.0)
    tokens, *_ = features(_obs(goal, utility), 100.0)
    assert tokens.shape[-1] == token_width(kit_stats=False) - KIT_REPORT_WIDTH - len(REPORTED_KINDS)
    changed = np.asarray(tokens != base).any(axis=-1)
    assert changed.tolist() == [[False, True, False], [False, False, True]]
    goal_hot = np.asarray(tokens[1, 2, TOKEN : TOKEN + GOAL_STATUSES])
    assert goal_hot.tolist() == [0.0, 0.0, 0.0, 1.0]
    utility_hot = np.asarray(tokens[0, 1, TOKEN + GOAL_STATUSES : TOKEN + GOAL_STATUSES + UTILITY_STATUSES])
    assert utility_hot.tolist() == [0.0, 0.0, 0.0, 1.0]


def test_done_and_pending_reach_the_commander_as_different_inputs() -> None:
    goal = np.full((ROUNDS, PLAYERS), GOAL_STATUS_DONE, np.int32)
    a, *_ = features(_obs(goal, np.full((ROUNDS, PLAYERS), UTILITY_STATUS_PENDING)), 100.0)
    b, *_ = features(_obs(goal, np.full((ROUNDS, PLAYERS), UTILITY_STATUS_FAILED)), 100.0)
    assert not np.array_equal(np.asarray(a), np.asarray(b))


def test_a_utility_throw_replaces_only_the_throw_of_the_bots_asked() -> None:
    intents = idle_intents(PLAYERS)._replace(throw_kind=jnp.asarray([-1, 2, -1], jnp.int32))
    kind = jnp.asarray([1, 3, 0], jnp.int32)
    area = jnp.asarray([10, 11, 12], jnp.int32)
    out = carry_out_throw(intents, kind, area, jnp.asarray([True, False, True]))
    assert np.asarray(out.throw_kind).tolist() == [1, 2, 0]
    assert np.asarray(out.throw_area).tolist() == [10, -1, 12]
