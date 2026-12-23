"""The NumPy classes that played level 1's memory on the host, before it moved to the device.

`mapgen.sim.level1memory` and `mapgen.sim.level1device` play these rules now. The classes stay here as the reference
the tests compare with: what a player notices of an enemy (`EnemyEvents`, rules in `mapgen.sim.enemyevents`), what it
reads off one (`EnemyGlances`, `mapgen.sim.level1glances`) and where it believes its teammates are (`MatePlaces`,
`mapgen.sim.level1mates`).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from typing import Any, NamedTuple

import numpy as np

from mapgen.sim import level1draws
from mapgen.sim.constants import TICK
from mapgen.sim.enemyevents import (
    BURST_GAP,
    DEATH,
    HIT,
    KINDS,
    RELOAD,
    SHOT,
    notice_chance,
    roughly,
)
from mapgen.sim.level0loadout import ARMOUR_CLASSES, misread_shift
from mapgen.sim.level1device import tracker_draws
from mapgen.sim.level1glances import WEAPON_STEPS, wrong_guns
from mapgen.sim.level1mates import LOOK_STREAM, NEVER, map_shows
from mapgen.sim.settings import PositionNoise
from mapgen.sim.skillknobs import TeamSkills


def record(seed: int, rounds: int, tick: int, call: int, *, agents: int) -> level1draws.Draws:
    """The draws of the team's memory at `tick`, as the simulator takes them."""
    return level1draws.record_draws(level1draws.round_keys(seed, rounds), tick, call, agents=agents)


class EnemyEvents:
    """The events each of `observers` has noticed of each of `targets` (agent numbers), for every round."""

    def __init__(
        self, rounds: int, observers: Any, targets: Any, seed: int, stream: int = 0, *, notice: Any = 1.0
    ) -> None:
        """`stream` tells this tracker's draws from another tracker's of the same seed. `notice` (one number or one per
        observer) is a factor on its chance to notice an event."""
        self.notice = np.broadcast_to(np.asarray(notice, np.float64), (len(np.asarray(observers)),))[None, :, None]
        self.observers, self.targets = np.asarray(observers), np.asarray(targets)
        self.seed = seed
        self.stream = stream
        shape = (rounds, len(self.observers), len(self.targets))
        # The tick of each event, -1 for none.
        self.at = np.full((*shape, KINDS), -1, np.int64)
        self.rounds_in_burst = np.zeros(shape, np.int64)
        self._was_reloading = np.zeros((rounds, len(self.targets)), bool)

    def update(
        self,
        tick: int,
        *,
        shots: Any,
        reloading: Any,
        hurt: Any,
        died: Any,
        sight: Any,
        positions: Any,
        covered: Any,
        reached: Any = None,
    ) -> None:
        """Take in one tick. `shots` (R x A) are the rounds each agent fired, `reloading` (R x A) who is reloading,
        `hurt` and `died` (R x A) who lost health and who died, `sight` (R x P x E) who sees whom, `positions`
        (R x A x 3) and `covered` (R x P x E, or None) whether cover is between the pair. `reached` (R x A x A, or
        None for any shot of the observer's) is which agent's rounds reached which."""
        own, foes = self.observers, self.targets
        distance = np.linalg.norm(positions[:, own][:, :, None, :] - positions[:, foes][:, None, :, :], axis=-1)
        cover = False if covered is None else covered
        chance = np.minimum(notice_chance(distance, cover) * self.notice, 1.0)
        shot_chance = np.minimum(notice_chance(distance, cover, shot=True) * self.notice, 1.0)
        draws = np.asarray(tracker_draws(self.seed, self.stream, tick, sight.shape))
        fired = (np.asarray(shots)[:, own] > 0)[:, :, None]
        if reached is not None:
            fired = fired & np.asarray(reached)[:, own][:, :, foes]
        landed = fired & sight & np.asarray(hurt)[:, foes][:, None, :] & (draws[..., 0] < chance)
        self.at[..., HIT] = np.where(landed, tick, self.at[..., HIT])
        theirs = np.asarray(shots)[:, foes][:, None, :]
        seen_fire = sight & (theirs > 0) & (draws[..., 2] < shot_chance)
        fresh = (tick - self.at[..., SHOT]) * TICK > BURST_GAP
        self.rounds_in_burst = np.where(
            seen_fire, np.where(fresh, 0, self.rounds_in_burst) + theirs, self.rounds_in_burst
        )
        self.at[..., SHOT] = np.where(seen_fire, tick, self.at[..., SHOT])
        now = np.asarray(reloading)[:, foes]
        started = (now & ~self._was_reloading)[:, None, :]
        self._was_reloading = now
        noticed = started & sight & (draws[..., 1] < chance)
        self.at[..., RELOAD] = np.where(noticed, tick, self.at[..., RELOAD])
        gone = sight & np.asarray(died)[:, foes][:, None, :]
        self.at[..., DEATH] = np.where(gone, tick, self.at[..., DEATH])

    def reading(self, tick: int) -> tuple[Any, Any, Any]:
        """(ago, known, shot_count): the seconds since each event (R x P x E x KINDS, 0 for none), whether it
        happened, and the rounds of the latest seen burst of each enemy (R x P x E, 0 for none)."""
        known = self.at >= 0
        ago = np.where(known, (tick - self.at) * TICK, 0.0).astype(np.float32)
        count = np.where(known[..., SHOT], roughly(self.rounds_in_burst), 0).astype(np.float32)
        return ago, known, count


class EnemyGlances:
    """R x A x A (round, looker, seen): how far off each player's last read of each enemy is."""

    def __init__(
        self, rounds: int, agents: int, weapons: Sequence[str], seed: int, *, armour: Any, weapon: Any
    ) -> None:
        """`armour` and `weapon` are the chances of a wrong read at the far range (`Level1Config.armour_misread` and
        `weapon_misread`, one number or 1 x A x 1); `weapons` is the weapon of each row of the gun catalogue."""
        size = (rounds, agents, agents)
        self.seed, self.weapons = seed, list(weapons)
        self.armour_most, self.weapon_most = armour, weapon
        self.in_sight = np.zeros(size, bool)
        # The catalogue row of the gun last seen in the hand of each enemy.
        self.held = np.zeros(size, np.int32)
        # Places round the ring of classes from the true one; 0 is a right read.
        self.armour_shift = np.zeros(size, np.int32)
        # 0: the true weapon. Else 1 plus a share (in `WEAPON_STEPS`) of the list of weapons of another class (`kits`).
        self.weapon_shift = np.zeros(size, np.int32)

    @cached_property
    def _wrong_guns(self) -> tuple[Any, Any, Any]:
        return wrong_guns(self.weapons)

    def watch(
        self,
        tick: int,
        sees: np.ndarray[Any, Any],
        positions: np.ndarray[Any, Any],
        held: np.ndarray[Any, Any],
    ) -> None:
        """Draw the read of every sighting that begins at `tick`: `sees` is R x A x A, `positions` R x A x 3 and `held`
        R x A, the catalogue row of the gun in each agent's hand."""
        fresh = sees & ~self.in_sight
        other = fresh | (sees & (self.held != held[:, None, :]))
        self.in_sight = sees.copy()
        self.held = np.where(sees, held[:, None, :], self.held)
        if not other.any():
            return
        distance = np.linalg.norm(positions[:, :, None] - positions[:, None, :], axis=-1)
        rounds, agents = fresh.shape[:2]
        draws = np.moveaxis(np.asarray(record(self.seed, rounds, tick, 0, agents=agents).glance), -1, 0)
        wrong, which = draws[:2], draws[2:]
        places = 1 + (which[0] * (len(ARMOUR_CLASSES) - 1)).astype(np.int32)
        armour = np.asarray(misread_shift(wrong[0], places, distance, self.armour_most))
        # A share of the list, so one draw serves agents whose lists have other lengths (`kits`).
        shares = 1 + (which[1] * WEAPON_STEPS).astype(np.int32)
        weapon = np.asarray(misread_shift(wrong[1], shares, distance, self.weapon_most))
        self.armour_shift = np.where(fresh, armour, self.armour_shift)
        self.weapon_shift = np.where(other, weapon, self.weapon_shift)

    def armour(self, worn: Any, players: Any, enemies: Any) -> np.ndarray[Any, Any]:
        """R x L x E: the armour class each of `players` (L) reads off each of `enemies` (R x L x E agents), from the
        class each agent wears (`worn`, R x A)."""
        rounds, looker = np.arange(len(enemies))[:, None, None], np.asarray(players)[None, :, None]
        return np.asarray((worn[rounds, enemies] + self.armour_shift[rounds, looker, enemies]) % len(ARMOUR_CLASSES))

    def guns(self, stats: Any, players: Any, enemies: Any) -> np.ndarray[Any, Any]:
        """R x L x E x `weapon_stats.LAYOUT`: the stats that each of `players` reads off the gun it last saw in the hand
        of each of `enemies`, from the stats of each catalogue row (`stats`). A wrong read is a class-kit weapon of
        another weapon class."""
        others, lists, counts = self._wrong_guns
        rounds, looker = np.arange(len(enemies))[:, None, None], np.asarray(players)[None, :, None]
        shift, held = self.weapon_shift[rounds, looker, enemies], self.held[rounds, looker, enemies]
        pick = np.maximum(shift - 1, 0).astype(np.int64) * counts[held] // WEAPON_STEPS
        return np.where((shift > 0)[..., None], others[lists[held, pick]], stats[held])


class Callout(NamedTuple):
    """One round of callouts that reaches the team now: the tick the places are of, who told (R x P), the places
    with their error (R x hearer x teller x 3) and the velocities (R x P x 3)."""

    tick: int
    told: np.ndarray[Any, Any]
    place: np.ndarray[Any, Any]
    velocity: np.ndarray[Any, Any]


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
            drawn = np.asarray(record(self.seed, pair.shape[0], tick, 0, agents=pair.shape[1]).seen)
            place = positions[:, None, :, :] + sd[..., None] * drawn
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
