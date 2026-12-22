"""The player rows of an observation, filled up to the team sizes a level-1 network was trained with.

The network reads one row for each teammate and each enemy, so its input is as wide as the teams it trained with.
Some parts of the exam play smaller teams, such as one enemy. There the network gets the missing rows as those of
players who are dead from the start and whom the bot never saw. The world does not change: nobody can see, hear, hit
or count a player that is only a row.
"""

from __future__ import annotations

from typing import Any, Final

import jax.numpy as jnp

from mapgen.sim import weapon_stats
from mapgen.sim.level1env import Level1Config, Observation
from mapgen.sim.level1exam import PolicyFactory, Task
from mapgen.sim.level1policy import Level1Policy

# The fields with a row per teammate and per enemy on axis 2 (R x L x rows ...). A row nothing is known of holds 0, but
# for the two fields of `_filled`.
MATE_ROWS: Final = (
    "ally_position",
    "ally_in_sight",
    "ally_place_known",
    "ally_place_ago",
    "ally_place_error",
    "ally_alive",
    "ally_sees_enemy",
    "ally_mask",
    "ally_saw_grenade",
    "ally_velocity",
    "ally_known",
    "ally_report_age",
    "ally_next_waypoint",
)
ENEMY_ROWS: Final = (
    "enemy_position",
    "enemy_seen_ago",
    "enemy_known",
    "enemy_in_sight",
    "enemy_uncertainty",
    "enemy_event_ago",
    "enemy_event_known",
    "enemy_shot_count",
    "enemy_kit",
    "enemy_armour",
)


def _filled(name: str, value: Any, rows: int) -> Any:
    value = jnp.asarray(value)
    missing = rows - value.shape[2]
    if missing <= 0:
        return value
    empty = jnp.zeros((*value.shape[:2], missing, *value.shape[3:]), value.dtype)
    if name == "ally_mask":  # a dead teammate is still a teammate
        empty = jnp.ones_like(empty)
    elif name == "enemy_kit":
        empty = empty + jnp.asarray(weapon_stats.unknown_kit(), value.dtype)
    return jnp.concatenate([value, empty], axis=2)


def filled_places(obs: Observation, team: int, enemies: int) -> Observation:
    """`obs` with at least `team` teammate rows (the bot's own among them) and `enemies` enemy rows."""
    sizes = {**dict.fromkeys(MATE_ROWS, team), **dict.fromkeys(ENEMY_ROWS, enemies)}
    return obs._replace(
        **{n: _filled(n, getattr(obs, n), rows) for n, rows in sizes.items() if getattr(obs, n) is not None}
    )


def at_trained_size(policy: PolicyFactory, config: Level1Config) -> PolicyFactory:
    """`policy` for a world with fewer players than `config`: it reads the rows of the teams of `config`."""
    team, enemies = config.team_sizes()

    def build(env: Any, task: Task) -> Level1Policy:
        play = policy(env, task)
        return lambda obs: play(filled_places(obs, team, enemies))

    return build


__all__ = ["ENEMY_ROWS", "MATE_ROWS", "at_trained_size", "filled_places"]
