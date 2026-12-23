"""Where each player believes its teammates are: seen, called out, or read off the tactical map.

A bot never reads a teammate's raw position. Three channels bring one, and the newest one counts:

* **In sight** (`JaxBatch.teammate_sight`): the place and the velocity now, with the error of a seen enemy.
* **Callout**: every `CHANNELS.position_period` a living teammate tells where it is. The others hear it
  `CHANNELS.position_delay` later, with the error `TeamSkills.mark_noise`.
* **Tactical map**: a player can look up where the living teammates are now, also out of sight. A look takes
  `TeamSkills.map_look` seconds and gives the places at its end. Every `TeamSkills.map_period` seconds a player looks,
  and only while it sees no enemy: an enemy that comes into sight ends the look with nothing read. The map gives no
  velocity. It shows the whole team, as in the game (`TeamSkills.map_shows`).

Between two readings the last known place stays, with its age. `mapgen.sim.level1memory` plays it.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

from mapgen.sim.skillknobs import TeamSkills

# The players of one squad: the theater gives Security one squad of this many slots (`class_limits.json`).
SQUAD_SIZE: Final = 8
# The random streams of this module, after the environment's seed: the error of a seen teammate, the first map look.
SEEN_STREAM, LOOK_STREAM = 9, 10
NEVER: Final = -1


def map_shows(team: Any, skills: TeamSkills) -> np.ndarray[Any, Any]:
    """P x P: whom each player finds on its tactical map: the teammates of its squad, or all of them."""
    team = np.asarray(team)
    rank = np.asarray([int((team[:i] == team[i]).sum()) for i in range(team.size)])
    same_squad = rank[:, None] // SQUAD_SIZE == rank[None, :] // SQUAD_SIZE
    mates = (team[:, None] == team[None, :]) & ~np.eye(team.size, dtype=bool)
    return np.asarray(mates & (same_squad | (skills.map_shows == "team")))


__all__ = ["SQUAD_SIZE", "map_shows"]
