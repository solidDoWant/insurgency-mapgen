"""The checkpoint rules: captures, caches, stages, counterattacks, waves and the end of a round.

A tick hook for `mapgen.sim.core.Batch`, to run after the engagement model.
The attackers are the team `SimMap.attacking_team`; every other team defends.
The values are in `mapgen.sim.settings` (a cvar named on each).

Stages. A round starts on stage 0. Only the active stage's objective counts.
When it is taken, the next stage becomes active and the spawn zones of that
stage take over (waves respawn there). The round ends when the last stage's
objective is taken (attackers win), when a counterattack retakes a capture
zone or when no attacker is alive after the wave check (defenders win), or when the round clock runs out
(time limit). Dead defenders with no waves left do not end the round: the game's checkpoint rule only
counts the attackers.

Round clock. As in the game, the clock resets at each capture: each objective
gets a full `round_time`. A capture that starts a counterattack sets the clock
to the counterattack's delay and duration plus `counterattack_clock_extra`, so
the counterattack ends first; then the next objective gets a full clock again.
The batch's own time limit (`round_limit`) only caps the longest round the
clock allows.

Capture zone. Attackers alive in the zone's nav areas capture it. With n of
them the capture takes `capture_time / (1 + speedup_rate * (min(n, speedup_max) - 1))`
seconds. A living defender in the zone blocks the capture (the progress holds).
With no attacker in the zone the progress holds (the server sets `mp_cp_deteriorate_time` to 0).

Cache. An attacker alive in the cache's nav areas destroys it after
`cache_destroy_time` seconds there; the time restarts when none is there.
Defenders do not stop it.

Counterattack. When enabled, a capture of a zone starts a counterattack with
probability 1 if `counterattack_always` is set, else `counterattack_chance`
(drawn from the round's generator). After the delay, the defenders capture the
zone back: living defenders in it, with no attacker there, capture
`counterattack_capture_speedup` times faster. If that finishes before the
duration ends, the defenders win. Otherwise the counterattack ends and the
stage advances. The last stage uses the finale delay and duration. A cache
stage has no counterattack. With counterattacks off, a stage advances at once.

Waves. When the dead share of a team reaches its dead-player ratio and the team
has waves left, every dead agent of the team respawns in the active stage's
spawn zone (the respawn wave time of our servers is zero). The attackers have
`wave_count_attackers` waves, plus `wave_capture_increment` for each capture.
The defenders have `wave_count_defenders` waves in all and
`wave_count_defenders_per_obj` for each stage. The last stage uses the finale
ratios. With `bm2_respawn`, the defenders appear instead at the spawn points
the `bm2_respawn` plugin would pick: any team's spawn point within `bm2_objmax`
of the active objective (the radius grows by `bm2_retry_step` until a point
is found, by `bm2_retry_extra` at most), and, from the second stage on, at
least `bm2_capped` from the previous objective.

Lives. With `respawn_mode` "lives" the defenders respawn as the `bm2_respawn`
plugin of our servers has them, instead of in waves (the attackers keep their
waves). The defenders share a pool of `lives_per_player` lives for each
attacker. A defender that dies while the pool has lives respawns alone
`respawn_delay` seconds later, in the active stage's defender respawn areas,
and the pool loses one life then (never below zero). While the pool is low (at
or below `pool size // reinforce_multiplier + reinforce_multiplier_base`), a
reinforcement countdown runs: `reinforce_time` seconds, then
`reinforce_time_subsequent` for each later one. At its end, if the pool is
below that line, the pool gains a quarter of its size (integer division) and
every dead defender gets one more life and a respawn. A capture and the end of
a counterattack fill the pool again and restart the countdown at
`reinforce_time`. With `counterattack_infinite_pool` the pool is unbounded while the
game's counterattack flag is set, from the capture through the delay and the counterattack (the plugin's
`sm_respawn_counterattack_type 2`): each death then refills the pool to its size plus one, and the respawn
takes one life off as usual. Not modelled: the plugin's random 0 to 1 s added to each
delay, its limit of one bot respawn each second, and its countdown hints.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np

from mapgen.analyze.output import dumps
from mapgen.model.nav import Vec3
from mapgen.sim.agentspec import SimCoreError
from mapgen.sim.areageometry import Bools, Ints
from mapgen.sim.constants import TICK
from mapgen.sim.core import Batch
from mapgen.sim.map import SimMap, SimObjective
from mapgen.sim.settings import ROUND_SERVER, GameSettings

SCHEMA_NAME: Final = "sim_checkpoint"
SCHEMA_VERSION: Final = 1

OUTCOMES: Final = ("time_limit", "attackers_win", "defenders_win")
_CAPTURING, _COUNTER_WAIT, _COUNTER = 0, 1, 2
_DONE: Final = 1 - 1e-6
_NEVER: Final = np.iinfo(np.int64).max // 2


def _ticks(seconds: float) -> int:
    """The ticks `seconds` last, with the half-tick tolerance of the batched rules."""
    return math.ceil(seconds / TICK - 0.5 - 1e-9)


def capture_seconds(attackers: int, settings: GameSettings = ROUND_SERVER, counterattack: bool = False) -> float:
    """Seconds a capture takes with this many capturers (the game's rule from its capture cvars)."""
    if attackers < 1:
        return math.inf
    n = min(attackers, settings.speedup_max)
    seconds = settings.capture_time / (1 + settings.speedup_rate * (n - 1))
    return seconds / settings.counterattack_capture_speedup if counterattack else seconds


def counterattack_clock(settings: GameSettings, finale: bool) -> float:
    """Seconds on the round clock from a capture that starts a counterattack."""
    if finale:
        return (
            settings.counterattack_delay_finale
            + settings.counterattack_duration_finale
            + settings.counterattack_clock_extra
        )
    return settings.counterattack_delay + settings.counterattack_duration + settings.counterattack_clock_extra


def round_limit(settings: GameSettings, stages: int) -> float:
    """The longest a round of `stages` stages can last: a full clock and a counterattack for each objective."""
    counter = 0.0
    if not settings.counterattack_disable:
        counter = max(counterattack_clock(settings, finale=True), counterattack_clock(settings, finale=False))
    return stages * (settings.round_time + counter)


def _in(point: Vec3, objective: Vec3) -> float:
    return math.dist(point, objective)


class CheckpointRules:
    """The tick hook. Create one for each batch: it keeps that batch's state."""

    def __init__(self, sim_map: SimMap, settings: GameSettings = ROUND_SERVER) -> None:
        if sim_map.attacking_team is None:
            raise SimCoreError("the checkpoint rules need a map with an attacking team")
        if not sim_map.stages:
            raise SimCoreError("the checkpoint rules need at least one stage")
        self.sim_map = sim_map
        self.settings = settings
        self.attacking_team = sim_map.attacking_team
        self.stages = sim_map.stages
        self._respawn = [self._respawn_areas(i) for i in range(len(self.stages))]
        self._ready = False

    def respawn_areas(self, index: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """The nav areas attackers and defenders respawn in on stage `index`."""
        return self._respawn[index]

    @property
    def time_limit(self) -> float:
        """The batch time limit that matches the settings: the longest round the round clock allows."""
        return round_limit(self.settings, len(self.stages))

    # -- spawn placement -------------------------------------------------

    def _area_of(self, point: Vec3) -> int:
        best = min(
            self.sim_map.areas,
            key=lambda a: (
                0
                if min(c[0] for c in a.corners) <= point[0] <= max(c[0] for c in a.corners)
                and min(c[1] for c in a.corners) <= point[1] <= max(c[1] for c in a.corners)
                else 1,
                abs(a.center[2] - point[2]),
                math.dist(a.center, point),
                a.id,
            ),
        )
        return best.id

    def _respawn_areas(self, index: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """The areas attackers and defenders respawn in on this stage."""
        stage = self.stages[index]
        attackers = stage.attacker_spawn.nav_areas if stage.attacker_spawn else ()
        defenders = stage.defender_spawn.nav_areas if stage.defender_spawn else ()
        if self.settings.bm2_respawn and stage.objective is not None:
            points = self._bm2_points(index, stage.objective)
            if points:
                defenders = tuple(self._area_of(p) for p in points)
        return tuple(attackers), tuple(defenders)

    def _bm2_points(self, index: int, objective: SimObjective) -> list[Vec3]:
        s = self.settings
        everywhere: list[Vec3] = []
        for stage in self.stages:
            for zone in (stage.attacker_spawn, stage.defender_spawn):
                if zone is not None:
                    everywhere.extend(zone.spawn_points)
        previous = self.stages[index - 1].objective if index > 0 else None
        if previous is not None:
            everywhere = [p for p in everywhere if _in(p, previous.position) >= s.bm2_capped]
        reach = s.bm2_objmax
        while reach <= s.bm2_objmax + s.bm2_retry_extra:
            found = [p for p in everywhere if _in(p, objective.position) <= reach]
            if found:
                return sorted(found, key=lambda p: (_in(p, objective.position), p))
            reach += s.bm2_retry_step
        return []

    # -- state -----------------------------------------------------------

    def _start(self, batch: Batch) -> None:
        rounds = batch.alive.shape[0]
        s = self.settings
        self.team_attacks = batch.team == self.attacking_team
        if not self.team_attacks.any() or self.team_attacks.all():
            raise SimCoreError("the agents need attackers and defenders")
        self.stage = np.zeros(rounds, dtype=np.int64)
        self.phase = np.zeros(rounds, dtype=np.int64)
        self.phase_since = np.zeros(rounds, dtype=np.float64)
        self.progress = np.zeros(rounds, dtype=np.float64)
        self.deadline = np.full(rounds, s.round_time, dtype=np.float64)
        self.outcome = np.zeros(rounds, dtype=np.int64)
        self.stage_done = np.full((rounds, len(self.stages)), np.nan)
        self.attacker_waves = np.full(rounds, s.wave_count_attackers, dtype=np.int64)
        self.defender_waves = np.full(rounds, s.wave_count_defenders, dtype=np.int64)
        self.defender_stage_waves = np.full(rounds, s.wave_count_defenders_per_obj, dtype=np.int64)
        self.waves_called: list[list[tuple[float, str]]] = [[] for _ in range(rounds)]
        self.lives = s.respawn_mode == "lives"
        if self.lives:
            self._pool_size = s.lives_per_player * int(self.team_attacks.sum())
            self._low = self._pool_size // s.reinforce_multiplier + s.reinforce_multiplier_base
            self.pool = np.full(rounds, self._pool_size, dtype=np.int64)
            self.countdown = np.full(rounds, _ticks(s.reinforce_time), dtype=np.int64)
            self.respawn_at = np.full(batch.alive.shape, _NEVER, dtype=np.int64)
            self._was_alive = np.ones(batch.alive.shape, dtype=bool)
        ids = batch.geometry.index
        self._zone = np.zeros((len(self.stages), len(batch.geometry.ids)), dtype=bool)
        for i, stage in enumerate(self.stages):
            for area in stage.objective_areas:
                self._zone[i, ids[area]] = True
        self._ready = True

    def _finale(self, stage: Ints) -> Bools:
        result: Bools = stage == len(self.stages) - 1
        return result

    # -- the tick --------------------------------------------------------

    def __call__(self, batch: Batch, sight: Bools) -> None:
        if not self._ready:
            self._start(batch)
        s = self.settings
        now = batch.time
        live = ~batch.round_over
        in_zone = self._zone[self.stage[:, None], batch.area_index] & batch.alive
        attackers = (in_zone & self.team_attacks[None, :]).sum(axis=1)
        defenders = (in_zone & ~self.team_attacks[None, :]).sum(axis=1)
        is_cache = np.array([st.objective is not None and st.objective.kind == "cache" for st in self.stages])[
            self.stage
        ]
        has_objective = np.array([st.objective is not None for st in self.stages])[self.stage]

        n = np.minimum(attackers, s.speedup_max)
        capture = s.capture_time / (1 + s.speedup_rate * np.maximum(n - 1, 0))
        counter_n = np.minimum(defenders, s.speedup_max)
        counter = s.capture_time / (1 + s.speedup_rate * np.maximum(counter_n - 1, 0)) / s.counterattack_capture_speedup

        taking = live & has_objective & (self.phase == _CAPTURING)
        # Cache: attackers present count up, none present resets. Zone: also held by a defender.
        cache_step = np.where(attackers > 0, TICK / s.cache_destroy_time, -self.progress)
        zone_step = np.where((attackers > 0) & (defenders == 0), TICK / capture, 0.0)
        self.progress = np.where(taking, self.progress + np.where(is_cache, cache_step, zone_step), self.progress)
        if batch.cache_hit is not None:
            # An attacker's launcher hit on an area of the active cache destroys it (`mapgen.sim.explosive_use`).
            hit = batch.cache_hit
            blown = is_cache & (hit >= 0) & self._zone[self.stage, np.maximum(hit, 0)]
            self.progress = np.where(taking & blown, _DONE, self.progress)
        recapturing = live & (self.phase == _COUNTER)
        recapture_step = np.where((defenders > 0) & (attackers == 0), TICK / counter, 0.0)
        self.progress = np.where(recapturing, self.progress + recapture_step, self.progress)

        finale = self._finale(self.stage)
        delay = np.where(finale, s.counterattack_delay_finale, s.counterattack_delay)
        duration = np.where(finale, s.counterattack_duration_finale, s.counterattack_duration)
        events = (
            (taking & (self.progress >= _DONE))
            | (recapturing & ((self.progress >= _DONE) | (now - self.phase_since >= duration - TICK / 2)))
            | (live & (self.phase == _COUNTER_WAIT) & (now - self.phase_since >= delay - TICK / 2))
        )
        for r in np.flatnonzero(events):
            self._transition(batch, int(r), now)
        for r in np.flatnonzero(~batch.round_over & (now >= self.deadline - TICK / 2)):
            self._end(batch, int(r), now, 0)
        self._waves(batch, now)
        if self.lives:
            self._lives(batch, now)
        # The game's checkpoint rules give the round to the defenders when no attacker is left to play.
        wiped = ~batch.round_over & ~(batch.alive & self.team_attacks[None, :]).any(axis=1)
        for r in np.flatnonzero(wiped):
            self._end(batch, int(r), now, 2)

    def _transition(self, batch: Batch, r: int, now: float) -> None:
        s = self.settings
        stage = int(self.stage[r])
        phase = int(self.phase[r])
        if phase == _CAPTURING:
            self.stage_done[r, stage] = now
            self._refill(r)
            objective = self.stages[stage].objective
            can_counter = not s.counterattack_disable and objective is not None and objective.kind != "cache"
            if can_counter and not s.counterattack_always:
                can_counter = bool(batch.generators[r].random() < s.counterattack_chance)
            if can_counter:
                self.phase[r], self.phase_since[r], self.progress[r] = _COUNTER_WAIT, now, 0.0
                self.deadline[r] = now + counterattack_clock(s, finale=stage == len(self.stages) - 1)
            else:
                self._advance(batch, r, now)
        elif phase == _COUNTER_WAIT:
            self.phase[r], self.phase_since[r], self.progress[r] = _COUNTER, now, 0.0
        elif self.progress[r] >= _DONE:
            self._end(batch, r, now, 2)
        else:
            self._refill(r)
            self._advance(batch, r, now)

    def _refill(self, r: int) -> None:
        """A capture or the end of a counterattack fills the defenders' pool and restarts the countdown."""
        if self.lives:
            self.pool[r] = self._pool_size
            self.countdown[r] = _ticks(self.settings.reinforce_time)

    def _advance(self, batch: Batch, r: int, now: float) -> None:
        if self.stage[r] == len(self.stages) - 1:
            self._end(batch, r, now, 1)
            return
        self.stage[r] += 1
        self.phase[r], self.phase_since[r], self.progress[r] = _CAPTURING, now, 0.0
        self.deadline[r] = now + self.settings.round_time
        self.attacker_waves[r] += self.settings.wave_capture_increment
        self.defender_stage_waves[r] = self.settings.wave_count_defenders_per_obj

    def _end(self, batch: Batch, r: int, now: float, outcome: int) -> None:
        self.outcome[r] = outcome
        batch.round_over[r] = True
        batch.ended_at[r] = now

    def _waves(self, batch: Batch, now: float) -> None:
        s = self.settings
        dead = ~batch.alive

        finale = self._finale(self.stage)
        mask = np.zeros(dead.shape, dtype=bool)
        areas = np.zeros(dead.shape, dtype=np.int64)
        for side, attack in (("attackers", True), ("defenders", False)):
            members = self.team_attacks if attack else ~self.team_attacks
            ratio = (dead & members[None]).sum(axis=1) / members.sum()
            if attack:
                threshold = np.where(finale, s.wave_dpr_attackers_finale, s.wave_dpr_attackers)
                budget = self.attacker_waves > 0
            else:
                threshold = np.where(finale, s.wave_dpr_defenders_finale, s.wave_dpr_defenders)
                budget = (self.defender_waves > 0) & (self.defender_stage_waves > 0) & (not self.lives)
            called = ~batch.round_over & budget & (ratio > 0) & (ratio >= threshold - 1e-9)
            for r in np.flatnonzero(called):
                places = self._respawn[int(self.stage[r])][0 if attack else 1]
                if not places:
                    continue
                for k, a in enumerate(np.flatnonzero(dead[r] & members)):
                    mask[r, a] = True
                    areas[r, a] = places[k % len(places)]
                if attack:
                    self.attacker_waves[r] -= 1
                else:
                    self.defender_waves[r] -= 1
                    self.defender_stage_waves[r] -= 1
                self.waves_called[r].append((now, side))
        if mask.any():
            batch.place(mask, areas)

    def _counter_window(self) -> Bools:
        """Rounds where the game's counterattack flag is set: the delay and the counterattack."""
        result: Bools = (self.phase == _COUNTER_WAIT) | (self.phase == _COUNTER)
        return result

    def _lives(self, batch: Batch, now: float) -> None:
        s = self.settings
        tick = round(now / TICK)
        delay = _ticks(s.respawn_delay)
        live = ~batch.round_over
        defends = ~self.team_attacks[None, :]
        dead = ~batch.alive & defends & live[:, None]
        died = dead & self._was_alive
        # With an infinite counterattack pool each death while the game's counterattack flag is set (the delay and
        # the counterattack itself) refills the pool to its size plus one; the respawn then takes one life off.
        infinite = live & self._counter_window() & s.counterattack_infinite_pool
        self.pool = np.where(infinite & died.any(axis=1), self._pool_size + 1, self.pool)
        self.respawn_at = np.where(died & (self.pool > 0)[:, None], tick + delay, self.respawn_at)
        low = live & (self.pool <= self._low)
        self.countdown = np.where(low, self.countdown - 1, self.countdown)
        reinforce = low & (self.countdown <= 0) & ((self.pool <= 0) | (self.pool < self._low))
        self.pool = np.where(reinforce, self.pool + self._pool_size // 4 + dead.sum(axis=1), self.pool)
        self.countdown = np.where(reinforce, _ticks(s.reinforce_time_subsequent), self.countdown)
        self.respawn_at = np.where(
            reinforce[:, None] & dead, np.minimum(self.respawn_at, tick + delay), self.respawn_at
        )
        rank = np.cumsum(defends[0]) - 1
        mask = np.zeros(dead.shape, dtype=bool)
        areas = np.zeros(dead.shape, dtype=np.int64)
        for r in np.flatnonzero(live):
            places = self._respawn[int(self.stage[r])][1]
            if not places:
                continue
            due = dead[r] & (self.respawn_at[r] <= tick)
            for a in np.flatnonzero(due):
                mask[r, a] = True
                areas[r, a] = places[int(rank[a]) % len(places)]
            self.pool[r] = max(0, int(self.pool[r]) - int(due.sum()))
        self.respawn_at = np.where(mask, _NEVER, self.respawn_at)
        if mask.any():
            batch.place(mask, areas)
        self._was_alive = batch.alive.copy()

    def respawn_state(self, batch: Batch) -> dict[str, np.ndarray]:
        """Per round, for each team: agents alive, and for the defenders in lives mode the lives left in the
        pool, the seconds left on the reinforcement countdown and whether it runs (the pool is low)."""
        alive = batch.alive
        state: dict[str, np.ndarray] = {
            "attackers_alive": (alive & self.team_attacks[None, :]).sum(axis=1),
            "defenders_alive": (alive & ~self.team_attacks[None, :]).sum(axis=1),
        }
        if self.lives:
            state["defenders_pool"] = self.pool.copy()
            state["defenders_countdown"] = self.countdown * TICK
            state["defenders_countdown_running"] = self.pool <= self._low
            state["defenders_pool_infinite"] = self._counter_window() & self.settings.counterattack_infinite_pool
        return state

    # -- results ---------------------------------------------------------

    def document(self, batch: Batch) -> dict[str, object]:
        """The rule results of each round as plain JSON values."""

        def optional(value: float) -> float | None:
            return None if np.isnan(value) else float(value)

        rounds = []
        for r in range(len(self.outcome)):
            ended = bool(batch.round_over[r])
            rounds.append(
                {
                    "round": batch.first_round + r,
                    "outcome": OUTCOMES[int(self.outcome[r])] if ended else None,
                    "ended_at": optional(batch.ended_at[r]),
                    "stage": int(self.stage[r]),
                    "stages_done": [optional(t) for t in self.stage_done[r]],
                    "waves": [{"time": t, "team": team} for t, team in self.waves_called[r]],
                }
            )
        return {
            "schema": {"name": SCHEMA_NAME, "version": SCHEMA_VERSION},
            "map": self.sim_map.map_name,
            "rounds": rounds,
        }

    def document_bytes(self, batch: Batch) -> bytes:
        return dumps(self.document(batch))
