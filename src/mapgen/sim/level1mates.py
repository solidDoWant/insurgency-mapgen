"""Where each player believes its teammates are: seen, called out, or read off the tactical map.

A bot never reads a teammate's raw position. Three channels bring one, and the newest one counts:

* **In sight** (`JaxBatch.teammate_sight`): the place and the velocity now, with the error of a seen enemy.
* **Callout**: every `CHANNELS.position_period` a living teammate tells where it is. The others hear it
  `CHANNELS.position_delay` later, with the error `TeamSkills.mark_noise`.
* **Tactical map**: a player can look up where the living teammates are now, also out of sight. A look takes
  `TeamSkills.map_look` seconds and gives the places at its end. Every `TeamSkills.map_period` seconds a player looks,
  and only while it sees no enemy: an enemy that comes into sight ends the look with nothing read. The map gives no
  velocity. It shows the whole team, as in the game (`TeamSkills.map_shows`).

Between two readings the last known place stays, with its age. All arrays are numpy, R rounds x P players (both teams).
"""

from __future__ import annotations

from typing import Any, Final, NamedTuple

import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.settings import PositionNoise
from mapgen.sim.skillknobs import TeamSkills

# The players of one squad: the theater gives Security one squad of this many slots (`class_limits.json`).
SQUAD_SIZE: Final = 8
# The random streams of this module, after the environment's seed: the error of a seen teammate, the first map look.
SEEN_STREAM, LOOK_STREAM = 9, 10
NEVER: Final = -1


class Callout(NamedTuple):
    """One round of callouts that reaches the team now: the tick the places are of, who told (R x P), the places
    with their error (R x hearer x teller x 3) and the velocities (R x P x 3)."""

    tick: int
    told: np.ndarray[Any, Any]
    place: np.ndarray[Any, Any]
    velocity: np.ndarray[Any, Any]


def map_shows(team: Any, skills: TeamSkills) -> np.ndarray[Any, Any]:
    """P x P: whom each player finds on its tactical map: the teammates of its squad, or all of them."""
    team = np.asarray(team)
    rank = np.asarray([int((team[:i] == team[i]).sum()) for i in range(team.size)])
    same_squad = rank[:, None] // SQUAD_SIZE == rank[None, :] // SQUAD_SIZE
    mates = (team[:, None] == team[None, :]) & ~np.eye(team.size, dtype=bool)
    return np.asarray(mates & (same_squad | (skills.map_shows == "team")))


class MatePlaces:
    """What every player of a batch believes of where its teammates are (R x reader x teammate)."""

    def __init__(
        self,
        rounds: int,
        team: Any,
        seed: int,
        skills: TeamSkills,
        noise: PositionNoise | None,
        *,
        place_error: Any = 1.0,
        map_period: Any = 1.0,
        map_look: Any = 1.0,
    ) -> None:
        """The last three are the habits of each player (P, `mapgen.sim.habits`): factors on a place's error, on the
        seconds between two looks at the map and on the seconds of a look."""
        team = np.asarray(team)
        count = team.size
        self.seed, self.skills, self.noise = seed, skills, noise
        self.mates = (team[:, None] == team[None, :]) & ~np.eye(count, dtype=bool)
        self.on_map = map_shows(team, skills)
        shape = (rounds, count, count)
        self.place = np.zeros((*shape, 3), np.float32)
        self.velocity = np.zeros((*shape, 3), np.float32)
        self.error = np.zeros(shape, np.float32)  # the standard deviation of the error of each place, units
        self.tick = np.full(shape, NEVER, np.int64)  # when the teammate was there
        self.in_sight = np.zeros(shape, bool)
        # The tick each player's next look at the map begins, and the tick of the look under way (`NEVER` for none).
        phase = np.random.default_rng(np.random.SeedSequence([seed, LOOK_STREAM])).random((rounds, count))
        self.place_error = np.broadcast_to(np.asarray(place_error, np.float64), (count,))
        self._period = np.broadcast_to(skills.map_period * np.asarray(map_period, np.float64), (count,))
        self._look_ticks = np.broadcast_to(np.rint(skills.map_look * np.asarray(map_look) / TICK), (count,)).astype(
            np.int64
        )
        self._next_look = np.rint(phase * self._period / TICK).astype(np.int64)
        self._looking = np.full((rounds, count), NEVER, np.int64)

    def _write(self, who: Any, tick: int, *, place: Any, velocity: Any, error: Any) -> None:
        who = who & (tick >= self.tick)
        self.place = np.where(who[..., None], place, self.place).astype(np.float32)
        self.velocity = np.where(who[..., None], velocity, self.velocity).astype(np.float32)
        self.error = np.where(who, error, self.error).astype(np.float32)
        self.tick = np.where(who, tick, self.tick)

    def update(
        self,
        tick: int,
        *,
        alive: Any,
        positions: Any,
        velocity: Any,
        sees_mate: Any = None,
        sees_enemy: Any,
        callout: Callout | None = None,
    ) -> None:
        """Take in the world of `tick`. `velocity` (R x P x 3) is each player's own motion now, `sees_mate` (R x P x P)
        who sees which teammate, `sees_enemy` (R x P) who sees an enemy, `callout` the callouts that arrive now."""
        alive = np.asarray(alive, bool)
        positions = np.asarray(positions, np.float32)
        pair = self.mates & alive[:, :, None] & alive[:, None, :]
        if callout is not None:
            told = self.mates & callout.told[:, None, :]
            spoken = callout.velocity[:, None, :, :]
            self._write(
                told,
                callout.tick,
                place=callout.place,
                velocity=spoken,
                error=self.skills.mark_noise * self.place_error,
            )
        ready = self._look(tick, alive, np.asarray(sees_enemy, bool))
        if ready.any():
            read = pair & self.on_map & ready[:, :, None]
            self._write(read, tick, place=positions[:, None, :, :], velocity=0.0, error=0.0)
        self.in_sight = np.zeros_like(pair) if sees_mate is None else pair & np.asarray(sees_mate, bool)
        if self.in_sight.any():
            gap = positions[:, None, :, :] - positions[:, :, None, :]
            sd: Any = np.zeros(pair.shape)
            if self.noise is not None:
                sd = self.noise.near + self.noise.per_range * np.linalg.norm(gap, axis=-1)
                sd = sd * self.place_error[None, :, None]
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, SEEN_STREAM, tick]))
            place = positions[:, None, :, :] + sd[..., None] * rng.standard_normal((*pair.shape, 3))
            moving = np.asarray(velocity, np.float32)[:, None, :, :]
            self._write(self.in_sight, tick, place=place, velocity=moving, error=sd)

    def _look(self, tick: int, alive: Any, sees_enemy: Any) -> Any:
        """R x P: whose look at the tactical map ends now. Begins the looks that are due."""
        if self.skills.map_period <= 0.0:
            return np.zeros(alive.shape, bool)
        free = alive & ~sees_enemy
        self._looking = np.where(free, self._looking, NEVER)
        begins = free & (self._looking == NEVER) & (tick >= self._next_look)
        self._looking = np.where(begins, tick, self._looking)
        ready = (self._looking != NEVER) & (tick - self._looking >= self._look_ticks)
        self._looking = np.where(ready, NEVER, self._looking)
        period = np.maximum(np.rint(self._period / TICK).astype(np.int64), 1)
        self._next_look = np.where(ready, tick + period, self._next_look)
        return ready


__all__ = ["SQUAD_SIZE", "Callout", "MatePlaces", "map_shows"]
