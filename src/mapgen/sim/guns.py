"""Per-weapon fire cycle, magazines and reload times for the engagement model.

`Gun` holds one weapon's numbers. `GUNS` is the table of the game's weapons, one row per weapon of `MEASURED`.
Each row is `table_row`: the values the TUG theater holds (the stat table, ``weapon_stats.json``)
and the engine-measured fields of `MEASURED` (from the measurement puppet's ``measure.json``,
``mapgen.build.measure``), or ``None`` where neither holds it yet. Theater values are fixed inputs and win over
measured ones; the reload, rack and draw times come from the model sequences, and measured values fill
what neither holds. A weapon whose row has a ``None`` in a field the engagement model needs cannot be used yet
(`Gun.missing`); tests build their own `Gun` values in code.

Sources of the filled values:

* ``cycle``: 60 / ``rounds_per_minute`` from the TUG theater; for the pump and bolt weapons, which have no
  ``rounds_per_minute``, the measured time between two shots (``fire[].cycle_seconds``).
* ``magazine``: ``ammo_clip/magsize_override``, else the ``magsize`` of the ammunition when it is magazine-fed (flag
  ``AMMO_USE_MAGAZINES``), else ``ammo_clip/clip_max_rounds`` (`magazine_of`).
* ``carry``: the ``carry`` of the ammunition, the most spares that a vest can fill up to, in magazines or rounds.
  ``spares``: ``ammo_clip/clip_default``, the magazines carried for a magazine weapon and the loose rounds for a
  round-by-round weapon.
* ``chamber``: the theater's ``closed_bolt`` (on when unset, as in the engine). Measured on the m4a1 and the m9: a
  tactical reload keeps the chambered round, which the engine's clip count leaves out.
* ``start_chambered``: the shotguns that load round by round, from a static read of the server library.
* ``tactical``, ``empty``, ``rack`` and ``draw``: derived from the theater's rates and the weapons' model
  sequences (`mapgen.sim.weapon_timings`, the committed ``weapon_timings.json``), except the cells of
  `mapgen.sim.weapon_timings.MEASURED_CELLS`, which the derivation does not settle and which take the measured
  values below. The measured values of every other cell stay here as the check of the derivation: each derived
  value is within one tick of them. Measured, ``tactical`` and ``empty`` are ``reload[].seconds`` by kind.
* ``first_round``, ``per_round``, ``chamber_time`` and ``interrupt``: ``round_by_round[]``.
* ``choice``: ``next_magazine.rule`` (one rule for every weapon in the measurement).
* ``rack``: ``rack[]`` with variant ``wait``, source ``give``: the ready time of the weapon's first draw after
  the game gives it. The five first measured weapons took it from ``tests/fixtures/engine_golden.json``
  (``rack.<weapon>.give.wait.ready``, stock theater). The weapons of `TUG_TIMES` have the reloads and the
  rack of the operator's TUG theater run (``/workspace/ops-logs/3143/``); under TUG the SMGs do not rack, so
  their rack is their redraw. `weapon_m590` and `weapon_m40a1` keep their stock-theater rack. A weapon with no
  measured rack keeps ``None`` and plays with a stand-in's (`mapgen.sim.kits.rack_stand_ins`); a
  weapon with neither refuses the run (`mapgen.sim.kits.missing_racks`).

Spread, pellets and the range cutoff (`Gun.spread`, `Gun.pellets`, `Gun.cutoff`) shape where a round goes.
The spread is the theater ``ballistics/spread`` with a spread factor of 1:
the wall test showed the same cone in every stance, speed and sights state, and a per-axis standard deviation
of about 0.41 times the theater value, which is the engine's draw (`mapgen.sim.level0recoil.spread_disc`). The
theater value is the cone's edge. The pellet count is the ammunition's ``bulletcount``.

`stock_spreads` gives the same table for a calibration against recordings of the stock theater: no spread and one
pellet, or the stock values of the weapons the operator measured (`MEASURED_SPREAD_WEAPONS`). The stock
``weapon_m590`` fires 12 pellets for each round, counted from its wall-test log (12 ``aim_range_fire`` lines
for each ``fire_tick`` in 1,490 of 1,640 rounds; the other rounds lost pellets).
The range cutoff is the weapon's ``ballistics/maxrange`` in the stat table's theater (`max_range`): a bullet past
it does no damage, as the engine check with one shotgun showed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np

from mapgen.sim import items, theater_values, weapon_timings
from mapgen.sim.constants import STEP_DB

Choice = Literal["fullest", "next"]

# The server's ticks a second: the game acts on a time at the first tick at or after it.
TICK_RATE: Final = 64

# The draw time of a weapon with no measured draw time and no stand-in (`Gun.draw`): the m4a1's, the commonest rifle's.
DRAW_SECONDS: Final = 0.7187
# The bots of a co-op round's bot team (`bot_team`) deploy a weapon this many times as fast, draw and ready, and not
# the holster (static read of `CINSWeapon::DefaultDeploy`: `IsCoopBot` multiplies `GetDrawSpeedModifier`), and pull a
# grenade's pin this many times as fast (static read of `CINSGrenadeBase::StartGrenadePrime`, 0x2e7430: the pull plays
# at rate 3 and its timer is its length over 3). `IsCoopBot` is a bot, in co-op, on the bot team.
BOT_DRAW_RATE: Final = 3.0
BOT_PRIME_RATE: Final = 3.0


def tick_count(seconds: Any) -> Any:
    """The server ticks from an event to the first tick at or after `seconds` later (a number or a JAX array). A time
    within float error of a whole tick is that tick."""
    # Floor division rounds a Python number and a traced array alike.
    return 0.0 - (1e-6 - seconds * TICK_RATE) // 1


def whole_ticks(seconds: Any) -> Any:
    """`seconds` rounded up to whole server ticks. A round leaves only on a tick, and the next attack time counts from
    the tick that fired, so no remainder carries over to the next round."""
    return tick_count(seconds) / TICK_RATE


def bot_team(team: Any, attacking_team: int | None) -> Any:
    """Which of the agents with the teams `team` are on the bot team, the one that defends; nobody where the map names
    no attacking team."""
    team = np.asarray(team)
    return np.zeros(team.shape, np.bool_) if attacking_team is None else team != attacking_team


@dataclass(frozen=True)
class Gun:
    """One weapon's fire cycle, ammunition and reloads. Times are seconds; `None` is not measured yet.

    A magazine weapon carries `spares` magazines of `magazine` rounds besides the one in the gun. A
    round-by-round weapon (`round_by_round`) carries `spares` loose rounds and loads them one at a time, in three
    phases: a start (`first_round` - `per_round` seconds, plus `chamber_time` when the gun was empty), the rounds
    (`per_round` each) and an end (`finish`). With `start_loads` (the theater's ``tacticalreload``) the start itself
    loads one round when the tube is empty. A fire press ends the load after the round under way. The gun can fire
    `interrupt` seconds after the last round went in, or after the start when the press came before the first round.

    `rack` is the seconds from the first draw after a spawn or a resupply until the weapon can fire: the
    draw racks it. A gun racks once: a later draw takes `draw` again.
    `rack_in_zone`: a gun of the secondary slot racks only when that first draw is in a spawn zone; elsewhere it takes
    `draw`. `draw` is the seconds from drawing the weapon (back
    from a throw) until it can fire; `None` is not measured, and a weapon with no stand-in plays with
    `DRAW_SECONDS`. `reload_fire_gap` and `empty_fire_gap` are the seconds from the moment the
    magazine is in (the end of `tactical` and of `empty`) until the reload animation ends and the gun can fire; every
    weapon of the game has them (`table_row`), and `None` (a gun made in code) is none. `holster` is the
    seconds a switch spends putting this gun away; `None` is not measured, and a switch then holsters for the gun's
    `draw` (`mapgen.sim.jaxguns.switch_seconds`).

    Each round fires `pellets` pellets, each up to `spread` (radians) to the side and up to `spread_pitch` times that
    up or down. A round reaches no
    target beyond `cutoff` units (`None`: no cutoff).

    `chamber`: the gun fires from a closed bolt, so a round stays in the chamber when it loads: a tactical reload gives
    `magazine` + 1 rounds, and a round-by-round load of a gun that is not empty goes to `magazine` + 1 (`capacity`).
    `start_chambered`: a spawn gives the full magazine and a chambered round (`start_rounds`); any other gun chambers a
    round of its magazine.

    `drop_partial`: a magazine reload throws the old magazine away with its rounds instead of keeping it
    (the theater ``lose_rounds_reload``, which the ``weapon_mod_speed_reload`` upgrade sets).

    `near_empty` and `near_fire_gap` are `tactical` and `reload_fire_gap` of a gun with at most `low_ammo` rounds in its
    magazine (the theater's ``LowAmmoCount``; -1: no such reload). `bipod_times` are the times of `BIPOD_TIMES` with
    the bipod down (empty: the gun has no bipod).

    `clip_load`: a clip or speedloader puts that many loose rounds into a gun that else loads round by round (0: it has
    none), in the times of a magazine reload. With `clip_whole` it does so only when they fit and are there (a stripper
    clip); a load of a dry gun then brings a second clip `clip_next` seconds after the first.

    `burst_rounds`: the rounds one trigger pull fires in burst mode (0: the weapon has no burst mode), and
    `burst_delay` the seconds from its last round until the next burst may start. `burst_only`: burst is the
    weapon's only fire mode. See `mapgen.sim.jaxguns` for how a burst plays. `no_auto`: the weapon has no automatic
    mode although it has a burst mode. `mode_change` is the time a change of the fire mode takes.

    `cycle` and `burst_delay` are the theater's numbers, which a bot reads; a gun plays them in whole server ticks
    (`played_cycle`, `played_burst_delay`). `cycle_measured`: `cycle` is a time measured in the game, so it already
    holds the wait for the tick and plays as it is.

    `trigger_delay`: the seconds from a press of the trigger until the round leaves (the theater's key; 0 for all but
    the cobra of the TUG theater). `cocking`: the seconds that a bolt or pump gun takes to cock after a draw, when it
    was put away before the cycle after its shot had passed (0: it has no such step).

    `no_interrupt`: a round-by-round load always runs to its end; a fire press does not stop it.
    """

    cycle: float | None
    magazine: int | None
    spares: int | None
    chamber: bool | None = None
    start_chambered: bool = False
    tactical: float | None = None
    empty: float | None = None
    round_by_round: bool = False
    first_round: float | None = None
    per_round: float | None = None
    chamber_time: float | None = None
    interrupt: float | None = None
    finish: float | None = None
    start_loads: bool = False
    choice: Choice = "fullest"
    spread: float = 0.0
    spread_pitch: float = 1.0
    pellets: int = 1
    cutoff: float | None = None
    rack: float | None = None
    rack_in_zone: bool = False
    draw: float | None = None
    holster: float | None = None
    reload_fire_gap: float | None = None
    empty_fire_gap: float | None = None
    near_empty: float | None = None
    near_fire_gap: float | None = None
    low_ammo: int = -1
    bipod_times: tuple[float, ...] = ()
    clip_load: int = 0
    clip_whole: bool = False
    clip_next: float = 0.0
    drop_partial: bool = False
    # What others hear of this gun (`item_measurements.json`, ``gun_sounds``; `gun_noises`): the sounds of each of
    # `NOISE_PHASES` as (phase, share of the phase's length, share of a step's gain), the dry click and the melee hit.
    noises: tuple[tuple[int, float, float], ...] = ()
    dry_noise: float = 0.0
    hit_noise: float = 0.0
    burst_rounds: int = 0
    burst_delay: float = 0.0
    ammo: str = ""  # the theater's ammunition type: two guns of one type share their magazines (`takes_magazines_of`)
    burst_only: bool = False
    no_interrupt: bool = False
    carry: int | None = None  # the most spare magazines (or loose rounds) of its ammunition; None: unset
    # A melee weapon (else None): the reach of a swing from the eye in units, the health it takes, and what a swing from
    # behind adds to that.
    melee_range: float | None = None
    melee_damage: float | None = None
    melee_behind: float | None = None
    # The weapon has a semi-automatic mode (one round per press), and semi is its only mode.
    has_semi: bool = False
    semi_only: bool = False
    no_auto: bool = False
    trigger_delay: float = 0.0
    # Seconds into the start of a dry load at which its round shows in the gun (0: at the end of the start).
    dry_fill: float = 0.0
    cocking: float = 0.0
    mode_change: float | None = None  # None: not known, and a change then takes `STAND_IN_MODE_CHANGE`
    cycle_measured: bool = False
    # What this gun's upgrades (a sling) divide the other gun's times by in a switch: the draw of the gun taken
    # after it, and the holster of the gun put away for it.
    next_draw_rate: float = 1.0
    previous_holster_rate: float = 1.0
    silenced: bool = False  # a silencer is on: its shots are heard less far
    shot_db: float | None = None  # the level of its shot sound when that is neither the loud nor the silenced one
    # The rounds that others see as a line: each at which the count of the rounds in the gun, itself included, is a
    # multiple of the first number, and the last ones, as many as the second. (0, 0): its ammunition draws none.
    tracer: tuple[int, int] = (0, 0)
    flashlight: bool = False  # a weapon light is fitted
    laser: bool = False  # a laser sight is fitted
    length: float = 0.0  # what its upgrades add to the reach that a near wall blocks (a silencer: 8 or 12 units)

    @property
    def start_mode(self) -> int:
        """The fire mode a player finds the gun in: the highest of `MODES` that it has (static read of
        ``CINSWeaponBallistic::OnDeploy``). A gun with no choice (a bolt or a pump) counts as automatic: its cycle is
        its own."""
        if self.semi_only:
            return SEMI
        return BURST if self.burst_rounds and (self.burst_only or self.no_auto) else AUTO

    @property
    def played_mode_change(self) -> float:
        """The seconds in which the gun cannot fire while its fire mode changes."""
        return STAND_IN_MODE_CHANGE if self.mode_change is None else self.mode_change

    @property
    def played_cycle(self) -> float | None:
        """The seconds between two rounds of a held trigger."""
        if self.cycle is None or self.cycle_measured:
            return self.cycle
        return float(whole_ticks(self.cycle))

    @property
    def start_lead(self) -> float:
        """How long before the end of the start of a dry round-by-round load its round shows in the gun."""
        if not (self.start_loads and self.dry_fill > 0 and self.first_round and self.per_round):
            return 0.0
        start = self.first_round - self.per_round + (self.chamber_time or 0.0)
        return max(start - self.dry_fill, 0.0)

    @property
    def played_trigger_delay(self) -> float:
        """The seconds from a press of the trigger until the round leaves."""
        return float(whole_ticks(self.trigger_delay))

    @property
    def played_burst_delay(self) -> float:
        """The seconds from the last round of a burst until the next burst may start."""
        return float(whole_ticks(self.burst_delay))

    @property
    def capacity(self) -> int:
        """The most rounds the gun can hold, the chambered one included."""
        return int(self.magazine or 0) + int(bool(self.chamber))

    @property
    def start_rounds(self) -> int:
        """The rounds in the gun after a spawn or a resupply."""
        return self.capacity if self.start_chambered else int(self.magazine or 0)

    def missing(self) -> tuple[str, ...]:
        """The fields the engagement model needs that are not measured yet."""
        needed: tuple[str, ...]
        if self.round_by_round:
            needed = ("cycle", "magazine", "spares", "first_round", "per_round", "chamber_time", "interrupt", "finish")
        else:
            needed = ("cycle", "magazine", "spares", "chamber", "tactical", "empty")
        return tuple(f.name for f in fields(self) if f.name in needed and getattr(self, f.name) is None)


# The times of `Gun.bipod_times`, in order: the fields of a `Gun` that a deployed bipod changes.
BIPOD_TIMES: Final = (
    *("tactical", "reload_fire_gap", "empty", "empty_fire_gap", "near_empty", "near_fire_gap"),
    *("first_round", "per_round", "finish", "interrupt"),
)


def _divided(seconds: float | None, rate: float) -> float | None:
    return None if seconds is None else seconds / rate


def with_rates(
    gun: Gun,
    *,
    reload: float = 1.0,
    draw: float = 1.0,
    holster: float = 1.0,
    bolt: float = 1.0,
    fire_cycle: float = 0.0,
    next_draw: float = 1.0,
    previous_holster: float = 1.0,
) -> Gun:
    """`gun` with its animations sped up by the rates of its fitted upgrades. The engine divides the length of each
    sequence by the rate: `reload` for a magazine reload and for every part of a round-by-round one, `draw` for the draw
    and the rack that follows a spawn, `holster` for putting the gun away, and `bolt` for the cocking step of a bolt or
    pump gun, which starts when `fire_cycle` seconds have passed since the shot."""
    cycle = gun.cycle
    if bolt != 1.0 and cycle is not None:
        fired = min(fire_cycle, cycle)
        cycle = fired + (cycle - fired) / bolt
    away = gun.draw if gun.holster is None else gun.holster
    return replace(
        gun,
        cycle=cycle,
        tactical=_divided(gun.tactical, reload),
        empty=_divided(gun.empty, reload),
        first_round=_divided(gun.first_round, reload),
        per_round=_divided(gun.per_round, reload),
        chamber_time=_divided(gun.chamber_time, reload),
        interrupt=_divided(gun.interrupt, reload),
        finish=_divided(gun.finish, reload),
        reload_fire_gap=_divided(gun.reload_fire_gap, reload),
        empty_fire_gap=_divided(gun.empty_fire_gap, reload),
        near_empty=_divided(gun.near_empty, reload),
        near_fire_gap=_divided(gun.near_fire_gap, reload),
        bipod_times=tuple(seconds / reload for seconds in gun.bipod_times),
        clip_next=gun.clip_next / reload,
        draw=_divided(gun.draw, draw),
        rack=_divided(gun.rack, draw),
        holster=gun.holster if holster == draw == 1.0 else _divided(away, holster),
        next_draw_rate=gun.next_draw_rate * next_draw,
        previous_holster_rate=gun.previous_holster_rate * previous_holster,
    )


_VALUES: Final = theater_values.load()

# The item tables below and in the other modules are read together: refuse tables of two theaters.
if not os.environ.get(items.MAKING):
    items.verify()
# What is measured and in no theater, one row an item (see the file's ``about``).
MEASUREMENTS_FILE: Final = Path(__file__).with_name("item_measurements.json")
_MEASUREMENTS: Final = json.loads(MEASUREMENTS_FILE.read_text(encoding="utf-8"))


# The parts of a gun's handling that others hear, as the third-person gestures of the game name them; 0 is none.
NOISE_PHASES: Final = (
    "",
    "reload",
    "reload_empty",
    "reload_start_empty",
    "reload_start",
    "reload_insert",
    "reload_end",
    "attack_end",
)
# The most sounds of one phase in the data: the width of `mapgen.sim.jaxguns.GunTables.noise`.
NOISE_EVENTS: Final = max(
    (len(v) for row in _MEASUREMENTS["gun_sounds"].values() for k, v in row.items() if k in NOISE_PHASES), default=1
)


def gun_noises(weapon: str, *, cocks: bool = False) -> dict[str, Any]:
    """The fields of `Gun` that say what others hear of `weapon`. Loudness is the share of a step's gain
    (`mapgen.sim.stepperception.step_range`): the sound script's volume at its level. `cocks`: the gun is a bolt or a
    pump, the only ones that work their action after a shot. An empty gun whose act table has no start of its own for it
    starts a round-by-round reload as any other."""
    row = _MEASUREMENTS["gun_sounds"].get(weapon, {})

    def loud(level_db: float, volume: float) -> float:
        return float(volume * 10.0 ** ((level_db - STEP_DB) / 20.0))

    phases = {k: row[k] for k in NOISE_PHASES if k in row}
    if "reload_start" in phases:
        phases.setdefault("reload_start_empty", phases["reload_start"])
    if not cocks:
        phases.pop("attack_end", None)
    return {
        "noises": tuple(
            (NOISE_PHASES.index(name), float(share), loud(db, volume))
            for name, events in phases.items()
            for share, db, volume in events
        ),
        "dry_noise": loud(*row["dry"]) if "dry" in row else 0.0,
        "hit_noise": loud(*row["hit"]) if "hit" in row else 0.0,
    }


def shot_db(sounds: Mapping[str, str], *, silenced: bool = False) -> float | None:
    """The measured level of the shot of a gun with the theater's shot `sounds`, dB; None for a sound with no
    measurement, which is as loud as any gun (`mapgen.sim.fireperception.shot_db`)."""
    name = sounds.get("shot_silent" if silenced else "shot_single", "")
    level = _MEASUREMENTS["shot_sound_db"].get(name)
    return None if level is None else float(level)


def theater_cycle(weapon: str, values: Mapping[str, object] = _VALUES) -> float | None:
    """The stock theater's time between two shots in a values document (`mapgen.sim.theater_values`):
    60 / ``rounds_per_minute``, or `None` when the theater leaves it unset or 0 (the engine then reads
    ``fire_cycle``, which the values file does not hold)."""
    rpm = theater_values.stock_value(values, "weapons", weapon, "rounds_per_minute")
    return 60 / rpm if isinstance(rpm, int | float) and rpm > 0 else None


_THEATER: Final = json.loads(Path(__file__).with_name("theater_reads.json").read_text(encoding="utf-8"))
_READS: Final = _THEATER["weapons"]


def tracer_rounds(ammo: str | None) -> tuple[int, int]:
    """`Gun.tracer` of a gun that is loaded with `ammo` (`theater_reads.json`)."""
    cells = _THEATER["tracers"].get((ammo or "").lower(), {})
    every, last = (int(cells.get(key, {}).get("value", 0)) for key in ("tracer_frequency", "tracer_lowammo"))
    return every, last


def max_range(weapon: str) -> float | None:
    """The distance past which a bullet of `weapon` does no damage, in units: its ``ballistics/maxrange`` in the
    theater of the stat table (`theater_reads.json`). `None` when the theater sets none."""
    cell = _READS.get(weapon, {}).get("maxrange")
    return None if cell is None else float(cell["value"])


def _measured(**fields: Any) -> Gun:
    return Gun(cycle=None, magazine=None, spares=None, **fields)


# The empty reload, the tactical reload and the rack (``give``, ``wait``, ``ready``) of the weapons that the
# operator measured with the TUG theater (8 engine checks;
# files ``/workspace/ops-logs/3143/check-1..8/``), and of the 45 TUG-only weapons that were measured later with the
# TUG weapon content installed (``/workspace/ops-logs/3143/tug/check-tug1..6/``). The weapon names are the theater's
# (the theater defines ``weapon_m107`` in lower case; the engine compares names without case).
# The reloads equal the stock theater's, and the base reload is not scaled by the theater's ``reload_speed``
# (only `with_rates` scales it). The SMGs do not rack under TUG (the rack is the redraw), unlike the stock
# theater, where `weapon_ump45` and `weapon_mp5` racked in 1.1718 s and `weapon_sterling` in 2.6718 s.
# `weapon_c96carbine` does not rack: after a resupply in the spawn zone it is ready after its redraw. The rack of
# `weapon_sten` was measured there too (1.531 s).
TUG_TIMES: Final[Mapping[str, tuple[float, float, float]]] = {
    "weapon_ak74": (2.281, 2.281, 2.1875),
    "weapon_akm": (2.171, 2.171, 2.0468),
    "weapon_fal": (2.281, 2.281, 1.8125),
    "weapon_galil_sar": (2.187, 2.187, 2.6093),
    "weapon_l1a1": (2.281, 2.281, 1.8125),
    "weapon_m4a1": (2.843, 2.843, 2.25),
    "weapon_mk18": (2.843, 2.843, 2.25),
    "weapon_m16a4": (2.843, 2.843, 2.25),
    "weapon_m14": (3.015, 3.015, 1.5),
    "weapon_m1a1": (2.468, 2.468, 1.5),
    "weapon_mini14": (2.171, 2.171, 1.5),
    "weapon_sks": (2.406, 2.406, 1.5),
    "weapon_m249": (9.281, 7.187, 2.6093),
    "weapon_rpk": (3.546, 3.546, 2.1875),
    "weapon_aks74u": (2.281, 2.281, 0.7187),
    "weapon_mp40": (3.234, 2.203, 0.7031),
    "weapon_mp5": (2.343, 2.343, 0.6562),
    "weapon_sterling": (3.218, 2.453, 0.7343),
    "weapon_ump45": (2.546, 2.546, 0.6562),
    "weapon_acr": (2.312, 2.312, 2.1406),
    "weapon_ak12u": (2.046, 2.046, 1.9687),
    "weapon_c96carbine": (2.265, 2.265, 1.0156),
    "weapon_car15": (2.281, 2.281, 1.5468),
    "weapon_cm901": (2.703, 2.703, 2.25),
    "weapon_colt9mm": (2.703, 2.703, 0.7187),
    "weapon_dragunovsvu": (2.343, 2.343, 2.2812),
    "weapon_f2000": (2.906, 2.906, 2.25),
    "weapon_m107": (2.734, 2.734, 1.5),
    "weapon_famas": (2.0, 2.0, 1.8281),
    "weapon_g33": (2.234, 2.234, 1.8125),
    "weapon_g36c": (2.312, 2.312, 2.1406),
    "weapon_hk417": (2.703, 2.703, 2.25),
    "weapon_honeybadger": (2.703, 2.703, 2.25),
    "weapon_krissvector": (2.109, 2.109, 0.625),
    "weapon_l85a2": (2.843, 2.843, 2.25),
    "weapon_m16a1": (2.281, 2.281, 1.5468),
    "weapon_m1918bar": (4.921, 3.546, 2.4062),
    "weapon_m1asocom16": (2.14, 2.14, 1.5),
    "weapon_m1garand": (2.171, 3.593, 1.875),
    "weapon_m240": (9.281, 7.187, 2.6093),
    "weapon_m4a1sopmod": (2.703, 2.703, 2.25),
    "weapon_m60": (9.281, 7.187, 2.6093),
    "weapon_mac10": (4.203, 2.437, 0.75),
    "weapon_mg42": (6.906, 6.156, 3.1406),
    "weapon_mk46": (4.765, 5.906, 2.6093),
    "weapon_mp5a4": (1.296, 1.296, 0.5468),
    "weapon_mp7": (2.015, 2.015, 0.8437),
    "weapon_ots33": (3.218, 2.453, 0.7343),
    "weapon_p90": (2.343, 2.343, 0.6562),
    "weapon_pecheneg": (9.281, 7.187, 2.6093),
    "weapon_ppsh41": (4.171, 3.078, 0.6875),
    "weapon_sandstorm_m110": (2.812, 2.812, 2.25),
    "weapon_sandstorm_sig_mcx": (2.89, 2.89, 2.1875),
    "weapon_scar": (2.703, 2.703, 2.25),
    "weapon_scarl": (3.296, 3.296, 2.25),
    "weapon_sig553": (2.171, 2.171, 2.0468),
    "weapon_spectre": (1.171, 1.171, 0.8437),
    "weapon_sr25": (3.015, 3.015, 1.9062),
    "weapon_sten": (2.437, 2.437, 1.5312),
    "weapon_steyraug": (2.328, 2.328, 1.5),
    "weapon_stg44": (2.234, 2.234, 1.8125),
    "weapon_svd": (2.281, 2.281, 1.6406),
    "weapon_thompson": (3.781, 2.453, 0.7187),
    "weapon_uzi": (4.203, 2.437, 0.75),
}


def _rounds(
    cycle: float,
    *,
    first_round: float,
    per_round: float,
    chamber_time: float,
    interrupt: float,
    finish: float,
    rack: float,
    start_loads: bool = False,
    no_interrupt: bool = False,
) -> Gun:
    """A round-by-round weapon's measured row: the fire cycle, the loading times and the rack time."""
    return Gun(
        cycle=cycle,
        magazine=None,
        spares=None,
        round_by_round=True,
        first_round=first_round,
        per_round=per_round,
        chamber_time=chamber_time,
        interrupt=interrupt,
        finish=finish,
        start_loads=start_loads,
        rack=rack,
        no_interrupt=no_interrupt,
        cycle_measured=True,
    )


# The engine-measured fields of each weapon the puppet measured, and nothing else: the theater holds the fire
# cycle, magazine, spares and kind of reload, which `table_row` takes from the stat table of the
# TUG theater. The cycle is here only for the pump and bolt weapons, which have no ``rounds_per_minute``.
MEASURED: Final[dict[str, Gun]] = {
    # ``finish`` of the m590, m1014, m1897 and m40a1 is measured: the reload's end less its last round (golden
    # ``reload.<weapon>`` rows). Of the others it is the start and insert sequences less ``first_round``, plus the tick
    # or two that the measured ones have over their models. ``start_loads`` is the theater's ``tacticalreload``.
    # ``chamber_time`` of the m590 is measured (its first round of a dry load is in after 2.578 s, not 0.391 s). The
    # toz, m500, spas12 and nova have the longer empty start sequence in their models; the start of the
    # m1014 and the m1897 is measured from an empty chamber: it ends one round's time before the second round is in.
    "weapon_m590": _rounds(
        0.9201,
        first_round=1.125,
        per_round=0.7343,
        chamber_time=2.187,
        interrupt=0.953,
        finish=0.328,
        rack=2.1718,
        start_loads=True,
    ),
    "weapon_m40a1": _rounds(
        1.7677,
        first_round=1.25,
        per_round=0.8125,
        chamber_time=0.0,
        interrupt=1.515,
        finish=0.453,
        rack=2.9687,
    ),
    # Measured under the TUG theater (ops-logs 3141, check-1 and check-2): the bolt rifles and the other pump
    # shotguns. `weapon_enfield` and `weapon_ksg` fire at about the semi-auto rate, not at a bolt or pump
    # animation's pace. A fire press never stops the `weapon_enfield` load, so no interrupt was measured: its
    # ``interrupt`` is the time from its last round to the shot (6.84 s from the press to a ready gun with five rounds).
    "weapon_mosin": _rounds(
        1.7677,
        first_round=1.312,
        per_round=0.8437,
        chamber_time=0.001,
        interrupt=1.343,
        finish=0.375,
        rack=2.9687,
    ),
    "weapon_kar98": _rounds(
        1.6739,
        first_round=1.312,
        per_round=0.8437,
        chamber_time=0.001,
        interrupt=1.343,
        finish=0.375,
        rack=2.9687,
    ),
    "weapon_gol": _rounds(
        1.7677,
        first_round=1.25,
        per_round=0.8125,
        chamber_time=0.0,
        interrupt=1.515,
        finish=0.453,
        rack=2.9687,
    ),
    "weapon_remingtonmsr": _rounds(
        1.7406,
        first_round=1.218,
        per_round=0.8125,
        chamber_time=0.0,
        interrupt=1.546,
        finish=0.453,
        rack=3.0937,
    ),
    "weapon_enfield": _rounds(
        0.2312,
        first_round=1.687,
        per_round=0.9218,
        chamber_time=0.0,
        interrupt=1.484,
        finish=0.375,
        rack=2.9531,
        no_interrupt=True,
    ),
    "weapon_toz": _rounds(
        0.92,
        first_round=1.125,
        per_round=0.7343,
        chamber_time=2.187,
        interrupt=0.953,
        finish=0.328,
        rack=0.7187,
        start_loads=True,
    ),
    "weapon_nova": _rounds(
        0.9772,
        first_round=1.093,
        per_round=0.7343,
        chamber_time=2.281,
        interrupt=0.953,
        finish=0.359,
        rack=0.7187,
        start_loads=True,
    ),
    "weapon_spas12": _rounds(
        0.8732,
        first_round=1.125,
        per_round=0.7343,
        chamber_time=2.187,
        interrupt=0.953,
        finish=0.328,
        rack=0.7187,
        start_loads=True,
    ),
    "weapon_m500": _rounds(
        1.0156,
        first_round=1.125,
        per_round=0.7343,
        chamber_time=2.187,
        interrupt=0.953,
        finish=0.328,
        rack=0.7187,
        start_loads=True,
    ),
    # The ksg's round goes in at the end of its insert sequence, so the measured 1.359 s from the press to the shot
    # holds one more round (0.7343 s). A dry start is as short as the other one: it chambers the first shell after
    # 0.72 s, and with the 14 shells of the tube the gun fires again 11.63 s after the press, 0.62 s after the last.
    "weapon_ksg": _rounds(
        0.1875,
        first_round=1.453,
        per_round=0.7343,
        chamber_time=0.0,
        interrupt=0.625,
        finish=0.0156,
        rack=0.7187,
        start_loads=True,
    ),
    # Measured under the same theater (ops-logs 3700, check-1): the semi-auto `weapon_m1014` and the pump
    # `weapon_doi2ins_m1897`, whose theater `fire_cycle` of 0.06 s is a placeholder.
    "weapon_m1014": _rounds(
        0.2455,
        first_round=1.203,
        per_round=0.875,
        chamber_time=2.672,
        interrupt=1.109,
        finish=0.39,
        rack=0.7187,
        start_loads=True,
    ),
    "weapon_doi2ins_m1897": _rounds(
        0.7794,
        first_round=1.125,
        per_round=0.7343,
        chamber_time=2.187,
        interrupt=0.953,
        finish=0.328,
        rack=0.7187,
        start_loads=True,
    ),
    # The weapons of the TUG theater run: reloads and racks of each, from `TUG_TIMES`.
    **{
        weapon: _measured(empty=empty, tactical=tactical, rack=rack)
        for weapon, (empty, tactical, rack) in TUG_TIMES.items()
    },
}

# The measured draw time of each weapon: the ready time of a switch back from another weapon (``rack[]``, variant
# ``redraw``, source ``give``) of the operator's engine runs in ``/workspace/ops-logs/3143/`` and
# ``/workspace/ops-logs/2182/run1/``. A weapon not here has none measured.
_DRAWS: Final[Mapping[str, float]] = {
    **dict.fromkeys(
        (
            "weapon_akm",
            "weapon_fal",
            "weapon_galil_sar",
            "weapon_l1a1",
            "weapon_m4a1",
            "weapon_mk18",
            "weapon_m16a4",
            "weapon_m14",
            "weapon_mini14",
            "weapon_sks",
            "weapon_aks74u",
            "weapon_m40a1",
            "weapon_m590",
        ),
        0.7187,
    ),
    **dict.fromkeys(("weapon_m1a1", "weapon_sterling"), 0.7343),
    "weapon_mp40": 0.7031,
    **dict.fromkeys(("weapon_mp5", "weapon_ump45", "weapon_remingtonmsr"), 0.6562),
    # The bolt rifles and pump shotguns of the TUG theater run (ops-logs 3141).
    **dict.fromkeys(("weapon_toz", "weapon_gol", "weapon_nova", "weapon_spas12", "weapon_m500", "weapon_ksg"), 0.7187),
    **dict.fromkeys(("weapon_mosin", "weapon_kar98"), 0.7343),
    "weapon_m1014": 0.7655,
    "weapon_doi2ins_m1897": 0.7499,
    "weapon_enfield": 0.8281,
    "weapon_m249": 0.9062,
    "weapon_rpk": 0.9375,
    "weapon_ak74": 0.7187,
    "weapon_acr": 0.6093,
    "weapon_ak12u": 0.7187,
    "weapon_c96carbine": 1.0156,
    "weapon_car15": 0.7343,
    "weapon_cm901": 0.7187,
    "weapon_colt9mm": 0.7187,
    "weapon_dragunovsvu": 0.7343,
    "weapon_f2000": 0.7187,
    "weapon_m107": 0.7187,
    "weapon_famas": 0.7187,
    "weapon_g33": 0.7187,
    "weapon_g36c": 0.6093,
    "weapon_hk417": 0.7187,
    "weapon_honeybadger": 0.7187,
    "weapon_krissvector": 0.625,
    "weapon_l85a2": 0.7187,
    "weapon_m16a1": 0.7343,
    "weapon_m1918bar": 0.8125,
    "weapon_m1asocom16": 0.7343,
    "weapon_m1garand": 1.2031,
    "weapon_m240": 0.9062,
    "weapon_m4a1sopmod": 0.7187,
    "weapon_m60": 0.9062,
    "weapon_mac10": 0.75,
    "weapon_mg42": 0.9062,
    "weapon_mk46": 0.9062,
    "weapon_mp5a4": 0.5468,
    "weapon_mp7": 0.8437,
    "weapon_ots33": 0.7343,
    "weapon_p90": 0.6562,
    "weapon_pecheneg": 0.9062,
    "weapon_ppsh41": 0.6875,
    "weapon_sandstorm_m110": 1.2187,
    "weapon_sandstorm_sig_mcx": 1.2187,
    "weapon_scar": 0.7187,
    "weapon_scarl": 0.7187,
    "weapon_sig553": 0.7187,
    "weapon_spectre": 0.8437,
    "weapon_sr25": 0.7187,
    "weapon_sten": 0.8593,
    "weapon_steyraug": 0.4843,
    "weapon_stg44": 0.7187,
    "weapon_svd": 0.6875,
    "weapon_thompson": 0.7187,
    "weapon_uzi": 0.75,
}
# The measured holster time of each weapon: the seconds a switch spends putting the gun away (the operator's
# engine check of the weapon switch, ``/workspace/ops-logs/3810/``). Each is the length of the model's holster
# sequence, which `mapgen.sim.weapon_timings` gives for every gun.
_HOLSTERS: Final[Mapping[str, float]] = {
    **dict.fromkeys(("weapon_m4a1", "weapon_akm", "weapon_mp5", "weapon_m14", "weapon_m590"), 0.5588),
    "weapon_rpk": 0.6875,
    **dict.fromkeys(("weapon_m9", "weapon_makarov"), 0.4571),
}
# The pistols of the class kits, measured with the engine check (``/workspace/ops-logs/3810/measure-pistols.json``):
# the magazine reloads, the rack on give and the redraw. The draw of the m9 is that of a later run, which counted 30
# server ticks in a switch, as its view model has; the first run gave 32. The measured values win over the derived
# timing table's (`mapgen.sim.weapon_timings.MEASURED_CELLS`).
PISTOLS: Final[Mapping[str, Gun]] = {
    "weapon_m9": _measured(tactical=1.968, empty=1.968, rack=0.4843, draw=0.4687),
    "weapon_makarov": _measured(tactical=2.140, empty=2.140, rack=0.4531, draw=0.4687),
}
# The measured gap from the end of a magazine reload to the first shot (the operator's engine check; the press time does
# not change it), of a tactical reload and of one with a dry chamber (there ``ready`` less ``seconds``).
_RELOAD_FIRE_GAPS: Final[Mapping[str, float]] = {"weapon_m4a1": 1.03, "weapon_ak74": 0.92, "weapon_mp5": 0.86}
_EMPTY_FIRE_GAPS: Final[Mapping[str, float]] = {
    "weapon_uzi": 1.515,
    "weapon_m16a1": 1.797,
    "weapon_rpk": 0.719,
    "weapon_mp5": 1.391,
    "weapon_scar": 1.735,
}
# The fire modes in the order in which the fire mode button goes through them; after the last it starts again.
SEMI: Final = 0
BURST: Final = 1
AUTO: Final = 2
MODES: Final = (SEMI, BURST, AUTO)
# The change of the fire mode of a gun with no view model time: the most common length of the others.
STAND_IN_MODE_CHANGE: Final = 0.8437
MEASURED.update(
    {
        weapon: replace(gun, reload_fire_gap=_RELOAD_FIRE_GAPS.get(weapon), empty_fire_gap=_EMPTY_FIRE_GAPS.get(weapon))
        for weapon, gun in MEASURED.items()
    }
)
MEASURED.update({weapon: replace(gun, draw=_DRAWS[weapon]) for weapon, gun in MEASURED.items() if weapon in _DRAWS})

TABLE_FILE: Final = Path(__file__).with_name("weapon_stats.json")
_TIMINGS: Final = weapon_timings.load()
_ROUND_TIMES: Final = weapon_timings.load_rounds()
_ROUND_TIMES_BIPOD: Final = weapon_timings.load_rounds_bipod()
_SLOTS: Final = json.loads(Path(__file__).with_name("weapon_slots.json").read_text(encoding="utf-8"))["weapons"]


# The theater ``weapon_class`` of the knives.
MELEE_CLASS: Final = "melee"
# The ``weapon_class`` of the shotguns.
SHOTGUN_CLASS: Final = "shotgun"


def spread_angles(value: Any) -> tuple[float, float]:
    """A theater ``ballistics/spread`` (pitch, yaw and an unused roll angle; None: unset) as the yaw angle in degrees
    and the pitch angle as a share of it. The engine (`FireGenericBullets`) spreads nothing when the yaw angle is 0,
    and takes a share of 1 when the pitch angle is 0."""
    if value is None:
        return 0.0, 1.0
    pitch, yaw = float(value[0]), float(value[1])
    return yaw, pitch / yaw if pitch > 0.0 and yaw > 0.0 else 1.0


# The engine's defaults of the weapon keys ``bursts`` and ``burst_delay`` (`weaponDefinition_t::InitFromKV`).
ENGINE_BURSTS: Final = 2
ENGINE_BURST_DELAY: Final = 0.1


# The times of every melee weapon (kabar, gurkha, defib), from the sequences of its view model (26, 19 and 13 frame
# steps at 30 a second). The next swing starts when the swing's sequence ends (`CINSWeaponMeleeBase::StartSwing`): a
# run of the game gave one swing of the kabar each 56 ticks. The theater's `MeleeWeaponIdleTime` only starts the idle
# animation.
MELEE_SWING_SECONDS: Final = 56 / 64
MELEE_DRAW_SECONDS: Final = 19 / 30
MELEE_HOLSTER_SECONDS: Final = 13 / 30


def table_row(
    doc: Mapping[str, Any], weapon: str, timing_table: Mapping[str, Mapping[str, float | None]] | None = None
) -> Gun:
    """The row of `weapon` from the stat table `doc`: the fire cycle, magazine, spares and kind of reload
    (``ballistics/singlereload``) and the chamber from the table's theater, the timing columns from `timing_table`
    (default the committed derived table; `mapgen.sim.weapon_timings.apply`), and the engine-measured fields of
    `MEASURED`. A pump or bolt weapon with no ``rounds_per_minute`` and no measured cycle keeps ``None``, and so do the
    reloads and racks it lacks (`mapgen.sim.weapon_stats.gun` fills them from a stand-in). Raises ValueError when the
    theater and the measured row load the weapon in different ways."""
    timing_table = _TIMINGS if timing_table is None else timing_table
    values = doc["weapons"][weapon]["values"]
    if doc["weapons"][weapon].get("class") == MELEE_CLASS:
        # A knife has no ammunition and no reload: one swing each `MELEE_SWING_SECONDS`.
        return Gun(
            cycle=MELEE_SWING_SECONDS,
            draw=MELEE_DRAW_SECONDS,
            holster=MELEE_HOLSTER_SECONDS,
            magazine=1,
            spares=0,
            chamber=False,
            tactical=0.0,
            empty=0.0,
            melee_range=float(values["melee/meleerange"]),
            melee_damage=float(values["melee/meleedamage"]),
            melee_behind=float(values["melee/meleedamagebehindbonus"]),
            **gun_noises(weapon),
        )
    rpm = float(values.get("rounds_per_minute", 0.0))
    entry = doc["weapons"][weapon]
    # The engine's default of ``closed_bolt`` is on. Only its ballistic weapons have a chamber.
    chamber = entry.get("type") == "ballistic" and bool(values.get("closed_bolt", 1.0))
    own = MEASURED.get(weapon) or PISTOLS.get(weapon) or Gun(cycle=None, magazine=None, spares=None)
    feed = bool(values.get("ballistics/singlereload", 0.0))
    if own.round_by_round != feed and weapon in MEASURED:
        raise ValueError(f"{weapon}: the theater and the measured row load it in different ways")

    def count(key: str) -> int | None:
        got = values.get(key)
        return int(got) if isinstance(got, float | int) else None

    # A round-by-round row's cycle is the engine's own: a semi-auto tube gun fires slower than its theater rate.
    measured = own.cycle is not None and (own.round_by_round or rpm <= 0)
    modes = doc["weapons"][weapon]["fire_modes"]
    bursts = "burst" in modes
    timings = weapon_timings.apply(
        weapon,
        {**{c: getattr(own, c) for c in weapon_timings.COLUMNS}, "holster": _HOLSTERS.get(weapon)},
        timing_table,
        round_by_round=feed,
    )
    gaps = (timings["reload_fire_gap"], timings["empty_fire_gap"])
    if feed and own.chamber_time is None:
        # Only a gun with ``tacticalreload`` has a longer start when it is empty, and each of those is measured.
        own = replace(own, chamber_time=0.0)
    if feed and own.first_round is None and (rounds := _ROUND_TIMES.get(weapon)):
        # Not measured in the game: the times of its view model.
        own = replace(
            own,
            first_round=rounds["first_round"],
            per_round=rounds["per_round"],
            finish=rounds["finish"],
            interrupt=rounds["interrupt"],
        )
    yaw, pitch = spread_angles(values.get("ballistics/spread"))
    ammo_type = str(doc["weapons"][weapon].get("ammo") or "")
    ammo = doc.get("ammo", {}).get(ammo_type, {})
    row = replace(
        own,
        spread=math.radians(yaw),
        spread_pitch=pitch,
        ammo=ammo_type,
        pellets=int(ammo.get("bulletcount", 1)),
        tactical=timings["tactical"],
        empty=timings["empty"],
        reload_fire_gap=gaps[0],
        empty_fire_gap=gaps[1],
        rack=timings["rack"],
        rack_in_zone=_SLOTS.get(weapon, {}).get("slot") == "secondary",
        draw=timings["draw"],
        holster=timings["holster"],
        cutoff=max_range(weapon),
        **gun_noises(weapon, cocks=rpm <= 0),
        cycle=60.0 / rpm if rpm > 0 and not measured else own.cycle,
        cycle_measured=measured,
        magazine=magazine_of(
            ammo, count("ammo_clip/clip_max_rounds"), measured_magazine(weapon, count("ammo_clip/magsize_override"))
        ),
        carry=None if ammo.get("carry") is None else int(ammo["carry"]),
        spares=count("ammo_clip/clip_default"),
        round_by_round=feed,
        chamber=chamber,
        start_chambered=chamber and feed and entry.get("class") == SHOTGUN_CLASS,
        # The first round of a burst and `bursts` more (engine default 2), then `burst_delay` (engine default 0.1 s).
        burst_rounds=1 + int(values.get("bursts", ENGINE_BURSTS)) if bursts else 0,
        burst_delay=float(values.get("burst_delay", ENGINE_BURST_DELAY)) if bursts else 0.0,
        burst_only=modes == ["burst"],
        shot_db=shot_db(doc["weapons"][weapon].get("sounds", {})),
        tracer=tracer_rounds(ammo_type),
        has_semi="semi" in modes,
        semi_only=modes == ["semi"],
        no_auto=bursts and "full" not in modes,
        mode_change=weapon_timings.load_mode_changes().get(weapon),
        drop_partial=bool(values.get("ammo_clip/lose_rounds_reload", 0.0)),
        trigger_delay=float(values.get("trigger_delay", 0.0)),
    )
    return with_reloads(row, weapon, values)


# The abilities of an upgrade that loads a round-by-round gun by the clip (``CINSWeapon::IsSingleReload``).
SPEED_LOADER, STRIPPER_CLIP = "speedreload", "stripperclip"


def with_reloads(
    gun: Gun,
    weapon: str,
    values: Mapping[str, Any],
    *,
    upgrades: Sequence[str] = (),
    suffixes: Sequence[str] = (),
    abilities: Collection[str] = (),
) -> Gun:
    """`gun`, whose magazine reloads and round-by-round load are those of the bare `weapon`, with the reload sequences
    that its `upgrades` play (`suffixes`, `mapgen.sim.weapon_timings.reload_sequence`) and those of a low magazine, of a
    deployed bipod and of a clip (`abilities`). `values` are the weapon's theater values."""
    cocks = weapon_timings.load_cocking().get(weapon, {})
    if cocks:
        gun = replace(gun, cocking=weapon_timings.with_suffixes(cocks, "", suffixes))
    changes = weapon_timings.load_grip_changes().get(weapon)
    if changes and gun.mode_change is not None:
        gun = replace(gun, mode_change=weapon_timings.with_suffixes({"": gun.mode_change, **changes}, "", suffixes))
    sequences = weapon_timings.load_reloads().get(weapon, {})
    bare = {dry: weapon_timings.reload_sequence(sequences, dry=dry) for dry in (False, True)}
    has_bipod = bool(_READS.get(weapon, {}).get("built_in_bipod")) or any(
        weapon in _THEATER["bipod"]["upgrades"].get(name, {}).get("allowed", ()) for name in upgrades
    )

    def seconds(dry: bool, low: bool = False, bipod: bool = False) -> tuple[float | None, float | None]:
        """The time until the rounds are in, and from there until the gun fires."""
        plays = weapon_timings.reload_sequence(sequences, dry=dry, low=low, bipod=bipod, suffixes=suffixes)
        own = (gun.empty, gun.empty_fire_gap) if dry else (gun.tactical, gun.reload_fire_gap)
        if own[0] is None and not gun.round_by_round:
            return own  # a single-shot gun, which is never loaded with a round in it
        # A sequence as long as the bare gun's keeps that one's time, which may be a measured one.
        if plays is None or not plays["in"] or (own[0] is not None and plays == bare[dry]):
            return own
        return plays["in"][0], plays["gap"]

    if gun.round_by_round and gun.start_loads:
        loads = weapon_timings.reload_sequence(sequences, dry=True, suffixes=suffixes)
        gun = replace(gun, dry_fill=loads["in"][0] if loads and loads["in"] else 0.0)
    if gun.round_by_round:
        clip = SPEED_LOADER in abilities or STRIPPER_CLIP in abilities
        folded, down = _ROUND_TIMES.get(weapon), _ROUND_TIMES_BIPOD.get(weapon)
        if has_bipod and folded and down:
            # The measured times of the folded gun, longer or shorter by what the models say.
            rounds = [max(float(getattr(gun, n) or 0.0) + down[n] - folded[n], 0.0) for n in BIPOD_TIMES[6:]]
            gun = replace(gun, bipod_times=(*(0.0 for _ in BIPOD_TIMES[:6]), *rounds))
        if not clip:
            return gun
        whole = SPEED_LOADER not in abilities
        dry = weapon_timings.reload_sequence(sequences, dry=True, suffixes=suffixes)
        entries = [] if dry is None else dry["in"]
        halves = 2 if any(bool(values.get(key)) for key in ("dual_magazines", "ballistics/dual_magazines")) else 1
        gun = replace(
            gun,
            clip_load=int(gun.magazine or 0) // (halves if whole else 1),
            clip_whole=whole,
            clip_next=entries[1] - entries[0] if whole and len(entries) > 1 else 0.0,
        )
    tactical, empty = seconds(False), seconds(True)
    low = int(values.get("ballistics/lowammocount", -1))
    near = seconds(False, low=True)
    out = replace(gun, tactical=tactical[0], reload_fire_gap=tactical[1], empty=empty[0], empty_fire_gap=empty[1])
    if low >= 0 and near != tactical:
        out = replace(out, low_ammo=low, near_empty=near[0], near_fire_gap=near[1])
    if has_bipod and not gun.round_by_round:
        times = [t for state in ((False, False), (True, False), (False, low >= 0)) for t in seconds(*state, bipod=True)]
        out = replace(out, bipod_times=(*(float(t or 0.0) for t in times), 0.0, 0.0, 0.0, 0.0))
    return out


def takes_magazines_of(gun: Gun, other: Gun) -> bool:
    """Whether the spares carried for `other` load into `gun`: both take the same ammunition type in the same form
    (magazines or loose rounds), and a magazine of `other` holds no more than one of `gun`."""
    if not gun.ammo or gun.ammo != other.ammo or gun.round_by_round != other.round_by_round:
        return False
    return gun.round_by_round or (other.magazine or 0) <= (gun.magazine or 0)


def measured_magazine(weapon: str, own: int | None) -> int | None:
    """The magazine size of `weapon` that the game showed where no theater key gives it
    (`MEASUREMENTS_FILE`), else its `own` ``ammo_clip/magsize_override``."""
    size = _MEASUREMENTS["magazine"].get(weapon)
    return own if size is None else int(size)


def magazine_of(ammo: Mapping[str, Any], clip: int | None, own: int | None = None) -> int | None:
    """The rounds of a magazine of a gun with the ammunition `ammo` (an entry of the stat table): the gun's `own`
    ``ammo_clip/magsize_override``; else the ammunition's ``magsize`` when it is magazine-fed; else its clip size
    `clip`. Engine check (an emptied full gun): glock17 17 (own 17, ammunition 15), mp40 32 (own 32, ammunition 30),
    uzi 30 (no own size, clip 32), m16a1 30 (clip 20), M110 with AP ammunition 20 (clip 10),
    mg42 with its speed reload mod 200 (clip 250)."""
    if own is not None:
        return own
    size = ammo.get("magsize") if ammo.get("magazine_fed") else None
    return clip if size is None else int(size)


_TABLE: Final = json.loads(TABLE_FILE.read_text(encoding="utf-8"))
GUNS: Final[dict[str, Gun]] = {weapon: table_row(_TABLE, weapon) for weapon in MEASURED}


def stat_table() -> Mapping[str, Any]:
    """The committed TUG stat table (``weapon_stats.json``)."""
    return _TABLE  # type: ignore[no-any-return]


def weapon_class(weapon: str) -> str:
    """The theater's class of `weapon`."""
    return str(_TABLE["weapons"][weapon]["class"])


def stat_row(weapon: str) -> Gun:
    """The row of any weapon of the stat table that `GUNS` does not hold (for example a pistol): the theater's values,
    with the timing columns the derived table and the measurement lack still `None`."""
    return table_row(_TABLE, weapon)


TABLE_SHA256: Final = hashlib.sha256(TABLE_FILE.read_bytes()).hexdigest()


# The weapons whose spread cone the wall test measured under the stock theater, and the pellets for each round of
# those that fire several (counted from the weapon's wall-test log).
MEASURED_SPREAD_WEAPONS: Final = frozenset(
    {"weapon_m4a1", "weapon_akm", "weapon_m249", "weapon_ump45", "weapon_m40a1", "weapon_m590"}
)
MEASURED_PELLETS: Final[Mapping[str, int]] = {"weapon_m590": 12}


def theater_spread(weapon: str, values: Mapping[str, object] = _VALUES) -> float:
    """The cone edge of a weapon in radians: the stock theater ``ballistics/spread`` (degrees, the larger of its
    two angles), with a spread factor of 1."""
    value = theater_values.stock_value(values, "weapons", weapon, "ballistics/spread")
    if not isinstance(value, list) or len(value) < 2:
        raise ValueError(f"{weapon!r} has no theater ballistics/spread")
    return math.radians(max(float(value[0]), float(value[1])))


def stock_spreads(measured: bool, table: Mapping[str, Gun] | None = None) -> dict[str, Gun]:
    """`table` (default `GUNS`) for a calibration against the stock theater: no spread and one pellet, and with
    `measured` the measured stock spread and pellet count on each weapon of `MEASURED_SPREAD_WEAPONS`."""
    table = GUNS if table is None else table
    return {
        weapon: replace(gun, spread=theater_spread(weapon), spread_pitch=1.0, pellets=MEASURED_PELLETS.get(weapon, 1))
        if measured and weapon in MEASURED_SPREAD_WEAPONS
        else replace(gun, spread=0.0, spread_pitch=1.0, pellets=1)
        for weapon, gun in table.items()
    }


__all__ = [
    "GUNS",
    "MEASURED",
    "MEASURED_PELLETS",
    "MEASURED_SPREAD_WEAPONS",
    "PISTOLS",
    "TABLE_FILE",
    "TABLE_SHA256",
    "TICK_RATE",
    "TUG_TIMES",
    "Choice",
    "Gun",
    "spread_angles",
    "stat_row",
    "stat_table",
    "stock_spreads",
    "table_row",
    "takes_magazines_of",
    "theater_cycle",
    "theater_spread",
    "tick_count",
    "whole_ticks",
]
