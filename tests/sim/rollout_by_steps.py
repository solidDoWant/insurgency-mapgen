"""A training rollout of level 2 second by second through the host: what the rollout in one call must give."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import level2stage
from mapgen.sim.jaxscripted import AttackTables
from mapgen.sim.level2commanders import SECOND_TICKS
from mapgen.sim.level2env import CommanderObs, Level2Env, Orders
from mapgen.sim.level2policy import Masks, Net
from mapgen.sim.level2stage import DISCOUNT_PER_SECOND, _decide_jit
from mapgen.sim.sidebyside import Playing, play_alone


def advantages(
    rewards: np.ndarray[Any, Any],
    values: np.ndarray[Any, Any],
    last: np.ndarray[Any, Any],
    discount: np.ndarray[Any, Any],
    lam: float,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Generalised advantage estimation over decisions. `rewards` and `values` are T x R x P, `last` is the value
    after the final decision (R x P, 0 where the round ended) and `discount` is the per-decision discount T x R."""
    steps = rewards.shape[0]
    adv = np.zeros_like(rewards)
    carry = np.zeros_like(last)
    after = last
    for t in range(steps - 1, -1, -1):
        g = discount[t][:, None]
        delta = rewards[t] + g * after - values[t]
        carry = delta + g * lam * carry
        adv[t] = carry
        after = values[t]
    return adv, adv + values


@dataclass
class _Rollout:
    """The decisions of one environment: T x R x P arrays (R x P for the per-round ones are stacked in time)."""

    tokens: Any
    context: Any
    enemies: Any
    sounds: Any
    alive: Any
    masks: dict[str, Any]  # `Masks` by field
    actions: Any
    logp: Any
    value: Any
    stage: Any
    reward: Any  # T x R x P, the team-spirit blend
    seconds: Any  # T
    final: Any  # R x P: the value after the last decision
    outcomes: dict[str, float]
    # Kit choices: none, a learned lower level takes no chosen kit.
    kits: dict[str, Any] | None = None


class _Recorder:
    """A commander that remembers what it saw and chose, for the update."""

    def __init__(  # noqa: PLR0917
        self,
        net: Net,
        params: Any,
        tables: AttackTables,
        limit: float,
        key: Any,
        explore: bool,
    ) -> None:
        self.args = (net, params, tables, limit)
        self.key, self.explore = key, explore
        self.calls: list[tuple[Any, ...]] = []
        self.stages: list[Any] = []
        self.alive: list[Any] = []

    def __call__(self, obs: CommanderObs) -> Orders:
        key = jax.random.fold_in(self.key, len(self.calls))
        orders: Orders
        orders, actions, logp, value, inputs, masks = _decide_jit(*self.args, obs, key, self.explore)
        self.calls.append((*inputs, *masks, actions, logp, value))
        self.stages.append(obs.stage)
        self.alive.append(obs.alive)
        return orders


def _play(  # noqa: PLR0917
    env: Level2Env,
    recorder: _Recorder,
    opponent: Any,
    spirit: float,
    limit: float,
    lam: float = 0.95,
) -> Playing[_Rollout]:
    """One rollout of the learner's side of `env` against `opponent` (a commander policy of the other side)."""
    side = env.config.learner
    team: list[np.ndarray[Any, Any]] = []
    seconds: list[float] = []
    each_second: list[np.ndarray[Any, Any]] = []
    began = env.time
    while not env.done and env.time < limit - 1e-6:
        calls = len(recorder.calls)
        start = env.time  # when a decision of this second is made
        yield from env.playing(recorder, opponent)
        credit = env.spirit_credit(spirit, side)
        each_second.append(credit)
        if len(recorder.calls) > calls:
            if seconds:
                seconds[-1] = start - began
            team.append(np.zeros((env.config.rounds, len(env._players(side)))))
            seconds.append(0.0)
            began = start
        if team:
            team[-1] += credit
    if seconds:
        seconds[-1] = max(env.time - began, 1.0)
    count = len(recorder.calls)
    players = len(env._players(side))
    final = np.zeros((env.config.rounds, players))
    if not env.done and count:
        # The cut is not the end of the round: the last state is valued by the network.
        final = np.asarray(_decide_jit(*recorder.args, env.observation(side), recorder.key, False)[3])
    done = np.asarray(env.batch.state["stages_done"], np.float64)
    objectives = max(env._objectives, 1)
    won = float(np.mean(done >= objectives)) if env._objectives else 0.0
    if not count:
        # A saved round that was over before the learner's first decision: it has outcomes and no rows.
        outcomes = {"return": 0.0, "objectives": float(done.mean()), "win_rate": won, "decisions": 0.0}
        empty: list[Any] = [np.zeros(0)] * 13
        return _Rollout(*empty, outcomes)
    stack = [np.stack([np.asarray(c[k]) for c in recorder.calls]) for k in range(len(recorder.calls[0]))]
    tokens, context, enemies, sounds, *masks, actions, logp, value = stack
    blend = np.stack(team)
    return _Rollout(
        tokens,
        context,
        enemies,
        sounds,
        np.stack([np.asarray(a) for a in recorder.alive]),
        dict(zip(Masks._fields, masks, strict=True)),
        actions,
        logp,
        value,
        np.stack([np.asarray(s) for s in recorder.stages]),
        blend,
        np.asarray(seconds[:count], np.float64),
        final,
        {
            "return": float(blend.sum(axis=0).mean()),
            "objectives": float(done.mean()),
            "win_rate": won,
            "decisions": float(count),
        },
        None,
    )


class _Steps:
    """A `Whole` that plays second by second."""

    def __init__(self, env: Level2Env, commander: Any, opponent: Any, *, count: int) -> None:
        self.env, self.commanders, self.seconds = env, (commander, opponent), count // SECOND_TICKS

    def alone(self) -> None:
        for _ in range(self.seconds):
            if not self.env.done:
                self.env.step(*self.commanders)

    def read_back(self) -> None:
        """The host has everything."""


def rollout_by_steps(  # noqa: PLR0917 - those of the rollout
    stage: level2stage.Level2Environment,
    state: Any,
    step: int,
    i: int,
    spirit: float,
    first: Callable[[Level2Env], Level2Env] = lambda env: env,
) -> tuple[dict[str, Any] | None, dict[str, float]]:
    """`Level2Environment._rollout` through the host. `first` may change the environment before the learner's play."""

    def rollout(env: Level2Env, learner: Any, opponent: Any, spirit: float, lam: float) -> Playing[Any]:
        net = learner.commanders[1]
        recorder = _Recorder(net.net, net.params, net.tables, net.limit, net.key, True)
        roll = yield from _play(first(env), recorder, opponent, spirit, net.limit, lam)
        if not len(roll.seconds):
            return None, roll.outcomes
        discount = DISCOUNT_PER_SECOND ** np.repeat(roll.seconds[:, None], env.config.rounds, axis=1)
        adv, target = advantages(roll.reward, roll.value, roll.final, discount, lam)
        t, r = roll.alive.shape[:2]
        rows = t * r
        rows_of = {
            "tokens": roll.tokens.reshape(rows, *roll.tokens.shape[2:]),
            "context": roll.context.reshape(rows, -1),
            "enemies": roll.enemies.reshape(rows, *roll.enemies.shape[2:]),
            "sounds": roll.sounds.reshape(rows, *roll.sounds.shape[2:]),
            "alive": roll.alive.reshape(rows, -1),
            **{f"mask_{name}": x.reshape(rows, *x.shape[2:]) for name, x in roll.masks.items()},
            "actions": roll.actions.reshape(rows, roll.actions.shape[2], -1),
            "logp": roll.logp.reshape(rows, -1),
            "value": roll.value.reshape(rows, -1),
            "advantage": adv.reshape(rows, -1),
            "target": target.reshape(rows, -1),
        }
        return {k: np.asarray(v) for k, v in rows_of.items()}, roll.outcomes

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(level2stage, "prepare_whole", _Steps)
        patch.setattr(level2stage, "_play_whole_rollout", rollout)
        found: tuple[dict[str, Any] | None, dict[str, float]] = play_alone(stage._rollout(state, step, i, spirit))
    return found
