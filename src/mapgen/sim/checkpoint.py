"""The checkpoint rules: captures, caches, stages, counterattacks, respawns and the end of a round.

The rules are played by `mapgen.sim.jaxbatch.JaxCheckpointRules`; this module holds the constants and the
functions they share, and `CheckpointRules`, which places the respawns.
The attackers are the team `SimMap.attacking_team`; every other team defends.
The values are in `mapgen.sim.settings` (a cvar named on each).

Stages. A round starts on stage 0. Only the active stage's objective counts.
When it is taken, the next stage becomes active and the spawn zones of that
stage take over. The round ends when the last stage's
objective is taken (attackers win), when a counterattack retakes a capture
zone or when no attacker is alive (defenders win), or when the round clock runs out
(time limit). Dead defenders do not end the round: the game's checkpoint rule only
counts the attackers.

Round clock. As in the game, the clock resets at each capture: each objective
gets a full `round_time`. A capture that starts a counterattack sets the clock
to the counterattack's duration plus `counterattack_clock_extra`, so
the counterattack ends first; then the next objective gets a full clock again.
The batch's own time limit (`round_limit`) only caps the longest round the
clock allows.

Capture zone. The team with more living players in the zone's nav areas moves
the progress, at `capture_speed` times 1 / `capture_time` a second: the attackers
towards a capture, the defenders back towards zero. With equal numbers, or with
nobody in the zone, the progress holds (the server sets `mp_cp_deteriorate_time`
to 0). The capture completes only when no defender is in the zone: with one there,
full progress waits until the last defender leaves or dies.

Cache. An attacker alive in the cache's nav areas destroys it after
`cache_destroy_time` seconds there; the time restarts when none is there.
Defenders do not stop it.

Counterattack. When enabled, a capture of a zone may start a counterattack: always with
`counterattack_always`, else with the chance of `counterattack_odds` (or
`counterattack_chance`, a map's own value). It starts at the capture and lasts
`counterattack_duration` seconds. The defenders can take the zone back from its first
second, by the rule of the capture zone with the teams the other way round; if they do, they win.
A wave of dead defenders respawns `counterattack_delay` seconds after the capture. On the last
stage there are two, `counterattack_delay_finale` and `counterattack_wave_finale` seconds later. A wave
has `wave_share` of the team, and never more than its dead. The counterattack ends early when
no defender is alive, every wave is out and `COUNTERATTACK_EARLY_END` seconds have passed since the last one.
When it ends and the attackers hold the zone, the stage advances (on the last stage the attackers win).
A cache stage has no counterattack. With counterattacks off, a stage advances at once.

Respawns. The mode has no reinforcement waves. When a stage is taken and the
round goes on, every dead agent of both teams respawns in the spawn zones of
the next stage; living agents stay where they are. If the capture starts a
counterattack, this happens when the counterattack ends and the attackers still
hold the zone. Each takes a spawn point of its own, at random (`mapgen.sim.spawnplaces`).
The capture of the last stage ends the round, so nobody respawns; if it
starts a counterattack, the dead attackers respawn at once. An attack
team that has died out loses at once, also in the tick in which a counterattack
would have ended.
With `bm2_respawn`, the defenders appear instead at the spawn points
the `bm2_respawn` plugin would pick: any team's spawn point within `bm2_objmax`
of the active objective (the radius grows by `bm2_retry_step` until a point
is found, by `bm2_retry_extra` at most), and, from the second stage on, at
least `bm2_capped` from the previous objective.

Heal. A capture also gives each living attacker half of the health it misses,
rounded down to a whole point. It does not wait for a counterattack to end.

Training waves. A training stage with nothing to capture may add reinforcement
waves (`mapgen.sim.settings.TrainingWaves`), which are no rule of the game: when
the dead share of a team reaches its ratio and the team has waves left, its
dead respawn in the active stage's spawn zone.

Lives. With `respawn_mode` "lives" the defenders respawn as the `bm2_respawn`
plugin of our servers has them, and a capture brings back the attackers only.
The defenders share a pool of `lives_per_player` lives for each
attacker. A defender that dies while the pool has lives respawns alone
`respawn_delay` seconds later, in the active stage's defender respawn areas,
and the pool loses one life then (never below zero). While the pool is low (at
or below `pool size // reinforce_multiplier + reinforce_multiplier_base`), a
reinforcement countdown runs: `reinforce_time` seconds, then
`reinforce_time_subsequent` for each later one. At its end, if the pool is
below that line, the pool gains a quarter of its size (integer division) and
every dead defender gets one more life and a respawn. A capture and the end of
a counterattack fill the pool again and restart the countdown at
`reinforce_time`. A counterattack has no waves then, and ends early only with an empty pool.
With `counterattack_infinite_pool` the pool is unbounded during a counterattack (the plugin's
`sm_respawn_counterattack_type 2`): each death then refills the pool to its size plus one, and the respawn
takes one life off as usual. Not modelled: the plugin's random 0 to 1 s added to each
delay, its limit of one bot respawn each second, and its countdown hints.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Final

import jax.numpy as jnp

from mapgen.model.nav import Vec3
from mapgen.sim.agentspec import SimCoreError
from mapgen.sim.map import SimMap, SimObjective
from mapgen.sim.settings import ROUND_SERVER, GameSettings
from mapgen.sim.spawnplaces import Place, at_points, counterattack_spawn, zone_places

SCHEMA_NAME: Final = "sim_checkpoint"
SCHEMA_VERSION: Final = 1

OUTCOMES: Final = ("time_limit", "attackers_win", "defenders_win")


# Seconds after the last wave of a counterattack from which it ends when no defender is alive.
COUNTERATTACK_EARLY_END: Final = 10.0
# The chance of a counterattack: a whole number from 1 to this many times the attackers (rounded down) is drawn, and
# the counterattack starts when it is not above the attackers alive. An attacker on their own has an even chance.
COUNTERATTACK_DRAW: Final = 1.25
COUNTERATTACK_ALONE: Final = 0.5
# The share of the defenders in a wave of a counterattack: the first with no attacker alive, plus the second
# times the share of the attackers alive.
WAVE_SHARE: Final = (0.45, 0.55)


def capture_speed(capturing: Any, holding: Any, attackers_capture: bool, cvars: tuple[Any, ...]) -> Any:
    """How fast the progress of a zone moves, as a multiple of one player's capture (negative: back towards zero).

    `cvars` are `speedup_rate` (`rate`), `speedup_max` (`most`) and `counterattack_capture_speedup` (`clear_speedup`).
    `capturing` and `holding` count the living players in the zone of the team that captures it and of the other one.
    The larger team moves it. A capturing team is faster by `rate` for each player it has more than one ahead (`most` at
    most), and each enemy in the zone slows it by `rate` (`most` enemies count). A team that pushes a capture back gets
    the bonus only when it is alone in the zone. The defenders are `clear_speedup` times faster when they push a capture
    back, and when they retake the zone in a counterattack with no attacker in it."""
    rate, most, clear_speedup = cvars
    ahead = jnp.abs(capturing - holding)
    speed = 1 + rate * jnp.clip(ahead - 1, 0, most)
    forward = jnp.maximum(speed - rate * jnp.minimum(holding, most), 0.0)
    back = jnp.where(capturing == 0, speed, 1.0)
    if attackers_capture:
        back = back * clear_speedup
    else:
        forward = forward * jnp.where(holding == 0, clear_speedup, 1.0)
    return jnp.where(capturing > holding, forward, jnp.where(holding > capturing, -back, 0.0))


def counterattack_odds(alive: int, attackers: int, lobby: int) -> float:
    """The chance that a capture with `alive` of `attackers` attackers alive starts a counterattack. The game counts
    the team up to `mp_coop_lobbysize` (`lobby`)."""
    attackers = min(attackers, lobby)
    if attackers == 1:
        return COUNTERATTACK_ALONE
    return 0.0 if alive < 2 else min(1.0, alive / math.floor(COUNTERATTACK_DRAW * attackers))


def counterattack_clock(settings: GameSettings, finale: bool) -> float:
    """Seconds on the round clock from a capture that starts a counterattack."""
    duration = settings.counterattack_duration_finale if finale else settings.counterattack_duration
    return duration + settings.counterattack_clock_extra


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
        self._ready = False

    def respawn_places(self, index: int, attackers: int, defenders: int) -> tuple[Sequence[Place], Sequence[Place]]:
        """The places at which so many attackers and defenders respawn on stage `index`."""
        stage = self.stages[index]
        ours = zone_places(self.sim_map, stage.attacker_spawn, attackers)
        theirs: Sequence[Place] = zone_places(self.sim_map, stage.defender_spawn, defenders)
        if self.settings.bm2_respawn and stage.objective is not None:
            theirs = at_points(self.sim_map, self._bm2_points(index, stage.objective)) or theirs
        return ours, theirs

    def counterattack_places(self, index: int, defenders: int) -> Sequence[Place]:
        """The places at which the defenders come back in the counterattack for the objective of stage `index`."""
        if self.settings.bm2_respawn:
            return self.respawn_places(index, 0, defenders)[1]
        return zone_places(self.sim_map, counterattack_spawn(self.stages, index), defenders)

    def most_places(self, attackers: int, defenders: int) -> int:
        """The most places that a side has on any stage, with `bm2_respawn` on or off. Tables of this width have one
        shape for rounds with either setting."""
        most = 1
        for i, stage in enumerate(self.stages):
            points = [] if stage.objective is None else self._bm2_points(i, stage.objective)
            most = max(most, len(points), *map(len, self.respawn_places(i, attackers, defenders)))
            most = max(most, len(zone_places(self.sim_map, stage.defender_spawn, defenders)))
        return most

    @property
    def time_limit(self) -> float:
        """The batch time limit that matches the settings: the longest round the round clock allows."""
        return round_limit(self.settings, len(self.stages))

    # -- spawn placement -------------------------------------------------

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
