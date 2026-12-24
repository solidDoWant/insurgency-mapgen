"""The player rows of an observation, filled up to the team sizes a level-1 network was trained with.

The network reads one row for each teammate and each enemy, so its input is as wide as the teams it trained with.
Some parts of the exam play smaller teams, such as one enemy. There the network gets the missing rows as those of
players who are dead from the start and whom the bot never saw. The world does not change: nobody can see, hear, hit
or count a player that is only a row.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

from mapgen.sim.level1env import Level1Config, Observation
from mapgen.sim.level1exam import PolicyFactory
from mapgen.sim.level1learned import ENEMY_ROWS, MATE_ROWS
from mapgen.sim.level1policy import CompiledPolicy


def _filled(name: str, value: Any, rows: int) -> Any:
    """`value` with `rows` rows. A row nothing is known of holds 0, but for `ally_mask`."""
    value = jnp.asarray(value)
    missing = rows - value.shape[2]
    if missing <= 0:
        return value
    empty = jnp.zeros((*value.shape[:2], missing, *value.shape[3:]), value.dtype)
    if name == "ally_mask":  # a dead teammate is still a teammate
        empty = jnp.ones_like(empty)
    return jnp.concatenate([value, empty], axis=2)


def filled_places(obs: Observation, team: int, enemies: int) -> Observation:
    """`obs` with at least `team` teammate rows (the bot's own among them) and `enemies` enemy rows."""
    sizes = {**dict.fromkeys(MATE_ROWS, team), **dict.fromkeys(ENEMY_ROWS, enemies)}
    return obs._replace(
        **{n: _filled(n, getattr(obs, n), rows) for n, rows in sizes.items() if getattr(obs, n) is not None}
    )


@dataclass(frozen=True)
class _DecideFilled:
    decide: Any
    team: int
    enemies: int

    def __call__(self, inputs: Any, state: Any, obs: Observation, call: Any) -> tuple[Any, Any, Any]:
        return self.decide(inputs, state, filled_places(obs, self.team, self.enemies), call)


class _Filled(CompiledPolicy):
    def __init__(self, policy: Any, players: int, team: int, enemies: int) -> None:
        self.policy, self.players, self.team, self.enemies = policy, players, team, enemies

    def compiled(self, bots: int) -> tuple[Any, Any, Any]:
        decide, inputs, state = self.policy.compiled(bots)
        if bots >= self.team and self.players - bots >= self.enemies:  # nothing to fill up: the same program
            return decide, inputs, state
        return _DecideFilled(decide, self.team, self.enemies), inputs, state


def at_trained_size(policy: PolicyFactory, config: Level1Config) -> PolicyFactory:
    """`policy` for a world with fewer players than `config`: it reads the rows of the teams of `config`.

    With `Level1Config.player_slots` the network's input has a fixed number of rows in every world
    (`level1learned.with_player_slots`), so there is nothing to fill up. A dead teammate added here would take one of
    those rows, which is empty in training."""
    if config.player_slots:
        return policy
    team, enemies = config.team_sizes()

    return lambda env, task: _Filled(policy(env, task), len(env.batch.team), team, enemies)


__all__ = ["at_trained_size", "filled_places"]
