"""Weapon timing columns derived from the theater's rates and the model sequences of the weapons' view models.

The theater holds no reload, rack or draw time; the engine plays them as model sequences, each at a playback
rate the theater sets (``docs/design/game-mechanics.md``, "Weapon timing gaps in the server library"). Each
weapon's view model (and the models it ``$includemodel``s, read by `mapgen.sim.mdl_sequences`) gives:

* ``tactical``: the time of the ammo-fill animation event (`FILL_EVENT`) in the ``ACT_VM_RELOAD`` sequence;
  ``empty``: the same event in ``ACT_VM_RELOADEMPTY``, which a gun with no round in the magazine and none in the
  chamber plays. The magazine is in from that event on. Both are divided by the weapon's ``reload_speed``.
* ``reload_fire_gap`` and ``empty_fire_gap``: the rest of the same two sequences, over ``reload_speed``. The gun can
  fire only when the sequence ends (`_gap_time`).
* ``rack``: the length of the ``ACT_VM_READY`` sequence (the first draw after the game gives the weapon), and
  ``draw``: the length of the ``ACT_VM_DRAW`` sequence; both divided by the weapon's ``draw_speed``.
* ``holster``: the length of the ``ACT_VM_HOLSTER`` sequence over ``holster_speed``. It is not rounded to a tick: the
  eight measured holsters are the length itself, and the draw that follows ends on a tick.

A gun that loads round by round (``by_round`` in the table) plays a start sequence, ``ACT_VM_RELOAD_INSERT`` once per
round and an end sequence (`derive_rounds`). The rule gives the measured ``first_round`` and ``per_round`` of 13 of the
14 measured guns. The ksg has no fill event.

The other reload sequences of a gun (`derive_reloads`, ``reloads`` in the table) are kept by the rest of their
activity's name: with the bipod down (``_DEPLOYED``), at a low magazine (``NEAREMPTY``) and with an upgrade that names
an activity suffix of its own (``ActSuffix`` in the theater: a drum's ``_MAG1``). `reload_sequence` picks one as the
game does. The five bolt rifles with a bipod have other lengths of a round-by-round load too (``by_round_bipod``).

A bipod plays ``ACT_VM_DEPLOYED_IN`` as it goes down and ``ACT_VM_DEPLOYED_OUT`` as it comes up (``bipod`` in
the table), and the gun fires no round before the sequence ends (`CINSWeapon::ToggleBipod`).

An underbarrel launcher is drawn and loaded with its host rifle's view model, so its times are per host rifle
(``underbarrel`` in the table, launcher then host): ``empty``, the fill event of ``ACT_VM_RELOADEMPTY_GLSETUP``,
and ``draw``, the length of ``ACT_VM_DRAW_GLSETUP``, both at rate 1. The reload times of the
M4A1, M16A4, AKM and Enfield launchers match the engine; the other launchers and hosts follow the same rule.

A rate the theater leaves unset is 1. Each time is rounded up to the next server tick, the way the engine acts on
it. When an activity is on several sequences, the first in file order wins (the model first, then its includes in
order). A value the models do not hold is `None`; there is no fallback.

``python -m mapgen.sim.weapon_timings <game directory> <view models json> [<out>]`` writes `TABLE_FILE` from the
game's model files: ``<view models json>`` maps each weapon to its view model's game path (the corpus
manifest's ``weapon_models_by_weapon``). A weapon or host that the file does not name keeps its row of the
committed table, and a weapon whose models hold none of the times gets no row. The table holds weapon
names and numbers only, never model content
(principle 1), and the same files give byte-identical output.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any, Final

from mapgen.analyze.output import dumps
from mapgen.sim import mdl_sequences

SCHEMA_VERSION: Final = 7
TICK: Final = 1 / 64
FILL_EVENT: Final = 46
READY_EVENT: Final = "AE_WPN_READY"  # the gun can fire from here on, before its sequence ends
PIN_EVENT: Final = 3900  # the animation event of a pin pull at which the grenade's fuse starts
COLUMNS: Final = ("tactical", "empty", "rack", "draw", "holster", "reload_fire_gap", "empty_fire_gap")
ROUND_COLUMNS: Final = ("first_round", "per_round", "finish", "interrupt")
_RELOAD: Final = "ACT_VM_RELOAD"
# The phases of a round-by-round load, which `derive_rounds` reads.
_ROUND_PHASES: Final = ("_START", "_INSERT", "_END")
TABLE_FILE: Final = Path(__file__).with_name("weapon_timings.json")

# The cells the documented formulas do not settle from the theater and the models: these take the engine-measured
# value (`mapgen.sim.guns.MEASURED`), and every other cell takes the derived one (`apply`).
# * draw and rack of five weapons whose models play about 1.5 times slower than the game, with no theater rate
#   that explains it. The rack of the two of them in the secondary slot (c96carbine, sten) was measured after a
#   resupply in the spawn zone: the sten racks, the c96carbine does not.
# * draw of the m1014 and the Day of Infamy m1897, and the reloads and draw of the two class-kit pistols, which were
#   measured with the engine check.
# * the reload-to-fire gaps that the engine check measured.
# The other measured racks of secondary-slot weapons are redraws too: those weapons rack only in a spawn zone, and
# their derived rack is the time there (the m1014 and the m1897 took 2.2031 s and 2.1718 s after a resupply).
_RACK_AND_DRAW: Final = [
    "weapon_c96carbine",
    "weapon_enfield",
    "weapon_m1918bar",
    "weapon_m1garand",
    "weapon_sten",
]
MEASURED_CELLS: Final[Mapping[str, frozenset[str]]] = {
    **dict.fromkeys(_RACK_AND_DRAW, frozenset({"rack", "draw"})),
    **dict.fromkeys(("weapon_m1014", "weapon_doi2ins_m1897"), frozenset({"draw"})),
    **dict.fromkeys(("weapon_m9", "weapon_makarov"), frozenset({"tactical", "draw"})),
    **dict.fromkeys(("weapon_m4a1", "weapon_ak74"), frozenset({"reload_fire_gap"})),
    **dict.fromkeys(("weapon_uzi", "weapon_m16a1", "weapon_rpk", "weapon_scar"), frozenset({"empty_fire_gap"})),
    "weapon_mp5": frozenset({"reload_fire_gap", "empty_fire_gap"}),
}


def to_tick(seconds: float) -> float:
    """`seconds` rounded up to the next server tick, cut to 4 decimals as the measured tables hold them (a tick
    of 0.71875 s is 0.7187)."""
    ticks = math.ceil(round(seconds / TICK, 6))
    return math.floor(ticks * TICK * 10_000) / 10_000


def _first(models: list[mdl_sequences.Model], activity: str) -> mdl_sequences.Sequence | None:
    for model in models:
        for seq in model.sequences:
            if seq.activity == activity:
                return seq
    return None


def _fill_time(seq: mdl_sequences.Sequence | None, rate: float) -> float | None:
    if seq is None:
        return None
    cycles = [c for c, event in seq.events if event == FILL_EVENT and 0.0 <= c <= 1.0]
    return to_tick(cycles[0] * seq.duration / rate) if cycles else None


def _ready_cycle(seq: mdl_sequences.Sequence) -> float:
    """The part of `seq` after which the gun can fire: up to its ready event, or all of it."""
    return min((c for c, name in seq.named if name == READY_EVENT and 0.0 <= c <= 1.0), default=1.0)


def _gap_time(seq: mdl_sequences.Sequence | None, rate: float) -> float | None:
    """The seconds from the fill event to the first tick at which the gun fires. The server sets the next attack to the
    end of the sequence, or to the time of its ready event, which it acts on at the next tick, and the round leaves one
    tick after the gun is ready: the eight measured gaps are the model's, rounded up, plus that tick (two of them one
    tick more)."""
    if seq is None:
        return None
    cycles = [c for c, event in seq.events if event == FILL_EVENT and 0.0 <= c <= 1.0]
    if not cycles:
        return None
    # The event times are 32-bit numbers: without this, a gap of 1 s plus 1e-7 s takes a tick more.
    left = round((_ready_cycle(seq) - cycles[0]) * seq.duration / rate, 4)
    return to_tick(to_tick(left) + TICK - 1e-4)


def _length(seq: mdl_sequences.Sequence | None, rate: float) -> float | None:
    return None if seq is None else to_tick(seq.duration / rate)


def _exact_length(seq: mdl_sequences.Sequence | None, rate: float) -> float | None:
    """The length cut to 4 decimals, not rounded to a tick."""
    return None if seq is None else math.floor(seq.duration / rate * 10_000 + 1e-6) / 10_000


def _rate(rates: Mapping[str, Any], key: str) -> float:
    value = rates.get(key, 1.0)
    if not isinstance(value, int | float) or not value > 0:
        raise ValueError(f"{key} {value!r} is not a positive rate")
    return float(value)


def derive(models: list[mdl_sequences.Model], rates: Mapping[str, Any] | None = None) -> dict[str, float | None]:
    """The timing columns of one weapon from its view model and includes and its theater values `rates`
    (``reload_speed``, ``draw_speed``, ``holster_speed``; see the module docstring)."""
    rates = rates or {}
    reload, draw = _rate(rates, "reload_speed"), _rate(rates, "draw_speed")
    return {
        "tactical": _fill_time(_first(models, "ACT_VM_RELOAD"), reload),
        "empty": _fill_time(_first(models, "ACT_VM_RELOADEMPTY"), reload),
        "rack": _length(_first(models, "ACT_VM_READY"), draw),
        "draw": _length(_first(models, "ACT_VM_DRAW"), draw),
        "holster": _exact_length(_first(models, "ACT_VM_HOLSTER"), _rate(rates, "holster_speed")),
        "reload_fire_gap": _gap_time(_first(models, "ACT_VM_RELOAD"), reload),
        "empty_fire_gap": _gap_time(_first(models, "ACT_VM_RELOADEMPTY"), reload),
    }


def derive_reloads(
    models: list[mdl_sequences.Model], rates: Mapping[str, Any] | None = None
) -> dict[str, dict[str, Any]]:
    """Every magazine or clip reload sequence of a gun, by what follows ``ACT_VM_RELOAD`` in its activity: ``in``, the
    times at which rounds go in (none for a sequence without the event), and ``gap``, the time from the first of them
    until the gun can fire."""
    rate = _rate(rates or {}, "reload_speed")
    out: dict[str, dict[str, Any]] = {}
    for model in models:
        for seq in model.sequences:
            tail = seq.activity.removeprefix(_RELOAD)
            if tail == seq.activity or tail in out or tail.startswith(_ROUND_PHASES):
                continue
            cycles = [c for c, event in seq.events if event == FILL_EVENT and 0.0 <= c <= 1.0]
            out[tail] = {"in": [to_tick(c * seq.duration / rate) for c in cycles], "gap": _gap_time(seq, rate)}
    return dict(sorted(out.items()))


def reload_sequence(
    reloads: Mapping[str, Mapping[str, Any]],
    *,
    dry: bool = False,
    low: bool = False,
    bipod: bool = False,
    suffixes: Sequence[str] = (),
) -> Mapping[str, Any] | None:
    """The sequence of `reloads` (`derive_reloads`) that a gun plays: `dry` with no round in it, `low` with no more than
    the theater's ``LowAmmoCount`` in its magazine, `bipod` with the bipod down. `suffixes` are the activity suffixes
    of its underbarrel and then of its magazine upgrade. Static read of ``CINSWeapon::GetReloadActivity``,
    ``TranslateActivity`` and ``Reload``: a sequence that the model lacks is passed over, and so is its suffix. A bipod
    gun without a sequence for the bipod plays the other one here."""
    down = "_DEPLOYED" if bipod else ""
    wanted = [f"EMPTY{down}"] if dry else []
    wanted += [f"NEAR{down or 'EMPTY'}"] if low else []
    tail = next((name for name in (*wanted, down, "") if name in reloads), None)
    if tail is None:
        return None
    return with_suffixes(reloads, tail, suffixes)


def with_suffixes(sequences: Mapping[str, Any], tail: str, suffixes: Sequence[str]) -> Any:
    """What `sequences` (by the rest of an activity's name) holds for `tail` with the activity suffixes of a gun's
    upgrades; a suffix that the model has no sequence for is passed over."""
    for suffix in suffixes:
        tail = tail + suffix if tail + suffix in sequences else tail
    return sequences[tail]


def derive_cocking(models: list[mdl_sequences.Model]) -> dict[str, float]:
    """How long a bolt or pump gun takes to cock, by what follows ``ACT_VM_PRIMARYATTACK_END`` in the activity: the
    whole sequence (`CINSWeaponBallistic::BeginCocking`; the m40a1 and the m590 took 1.53 and 0.69 s more in the
    game)."""
    out: dict[str, float] = {}
    for model in models:
        for seq in model.sequences:
            tail = seq.activity.removeprefix("ACT_VM_PRIMARYATTACK_END")
            if tail != seq.activity and tail not in out:
                out[tail] = to_tick(seq.duration)
    # Without the sequence of the bare gun, no upgrade has one either.
    return dict(sorted(out.items())) if "" in out else {}


def derive_rounds(models: list[mdl_sequences.Model], *, bipod: bool = False) -> dict[str, float] | None:
    """The loading times of a gun that loads round by round, or `None` when its models do not hold them all. With
    `bipod`, those with the bipod down, or `None` without sequences for it.

    ``first_round`` is the start plus the fill event of the insert, ``per_round`` the insert, ``finish`` the rest of the
    last insert. ``interrupt`` is that rest, the end sequence up to where the gun is ready and the tick after it at
    which the round leaves. The last two are within a tick of the measured guns. A gun with its own start
    sequence has it in ``ACT_VM_RELOAD_START``.
    """
    down = "_DEPLOYED" if bipod else ""
    start = _first(models, "ACT_VM_RELOAD_START") or _first(models, f"ACT_VM_RELOAD{down}")
    insert, end = _first(models, f"ACT_VM_RELOAD_INSERT{down}"), _first(models, f"ACT_VM_RELOAD_END{down}")
    if start is None or insert is None or end is None:
        return None
    fills = [c * insert.duration for c, event in insert.events if event == FILL_EVENT and 0.0 <= c <= 1.0]
    if not fills:
        return None
    per_round = to_tick(insert.duration)
    rest = round(per_round - fills[0], 4)
    return {
        "first_round": to_tick(round(to_tick(start.duration) + fills[0], 4)),
        "per_round": per_round,
        "finish": to_tick(rest),
        "interrupt": to_tick(round(rest + to_tick(_ready_cycle(end) * end.duration), 4) + TICK - 1e-4),
    }


def derive_all(
    view_models: Mapping[str, str],
    read: Callable[[str], bytes | None],
    rates: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, float | None]]:
    """`derive` for each weapon (name to view model game path), in weapon-name order. `rates` maps a weapon to
    its theater values (the stat table's ``values``); a weapon not in it plays every sequence at rate 1."""
    rates = rates or {}
    return {w: derive(mdl_sequences.load(read, view_models[w]), rates.get(w)) for w in sorted(view_models)}


def underbarrel_hosts(upgrades: Mapping[str, Mapping[str, Any]]) -> dict[str, list[str]]:
    """Each underbarrel launcher of the stat table's `upgrades` with the rifles that can carry it, in name order."""
    hosts: dict[str, set[str]] = {}
    for upgrade in upgrades.values():
        if upgrade.get("attach_weapon"):
            hosts.setdefault(upgrade["attach_weapon"], set()).update(upgrade["allowed_weapons"])
    return {launcher: sorted(hosts[launcher]) for launcher in sorted(hosts)}


def derive_underbarrel(models: list[mdl_sequences.Model]) -> dict[str, float | None]:
    """The reload and draw of the launcher under the rifle whose view model and includes are `models`."""
    return {
        "empty": _fill_time(_first(models, "ACT_VM_RELOADEMPTY_GLSETUP"), 1.0),
        "draw": _length(_first(models, "ACT_VM_DRAW_GLSETUP"), 1.0),
    }


def derive_underbarrel_all(
    view_models: Mapping[str, str], read: Callable[[str], bytes | None], hosts: Mapping[str, list[str]]
) -> dict[str, dict[str, dict[str, float | None]]]:
    """`derive_underbarrel` for each launcher of `hosts` under each of its rifles that `view_models` names."""
    out: dict[str, dict[str, dict[str, float | None]]] = {}
    for launcher in sorted(hosts):
        rows = {
            host: derive_underbarrel(mdl_sequences.load(read, view_models[host]))
            for host in sorted(hosts[launcher])
            if host in view_models
        }
        rows = {host: row for host, row in rows.items() if any(v is not None for v in row.values())}
        if rows:
            out[launcher] = rows
    return out


def derive_bipod(models: list[mdl_sequences.Model]) -> dict[str, float] | None:
    """How long the bipod of the weapon whose view model and includes are `models` takes to go down (``down``) and to
    come up (``up``); `None` when they do not hold both sequences."""
    down = _length(_first(models, "ACT_VM_DEPLOYED_IN"), 1.0)
    up = _length(_first(models, "ACT_VM_DEPLOYED_OUT"), 1.0)
    return None if down is None or up is None else {"down": down, "up": up}


def derive_mode_change(models: list[mdl_sequences.Model]) -> float | None:
    """The time a change of the fire mode takes: the length of ``ACT_VM_FIREMODE``, after which the gun can fire. The
    server also has a sequence for a gun held at the eye, which is up to 4 ticks shorter or longer."""
    return _length(_first(models, "ACT_VM_FIREMODE"), 1.0)


def derive_grip_changes(models: list[mdl_sequences.Model]) -> dict[str, float]:
    """The fire mode changes of a gun with a grip that take another time than the bare gun's, by the activity suffix."""
    bare = derive_mode_change(models)
    out: dict[str, float] = {}
    for model in models:
        for seq in model.sequences:
            tail = seq.activity.removeprefix("ACT_VM_FIREMODE")
            if tail != seq.activity and tail.endswith("GRIP") and tail not in out:
                time = to_tick(seq.duration)
                if bare is not None and time != bare:
                    out[tail] = time
    return dict(sorted(out.items()))


def derive_throw(models: list[mdl_sequences.Model]) -> dict[str, float | None] | None:
    """The lengths of a grenade's three pin pulls (``high``, ``bake`` of a cookable one, ``low`` underhand), in exact
    seconds, and the time of the event in the ``bake`` pull that starts the fuse (``pin``); None for a model without
    all three pulls."""
    pulls = {
        name: _first(models, f"ACT_VM_PULLBACK_{activity}")
        for name, activity in (("high", "HIGH"), ("bake", "HIGH_BAKE"), ("low", "LOW"))
    }
    bake = pulls["bake"]
    if pulls["high"] is None or bake is None or pulls["low"] is None:
        return None
    pin = next((cycle for cycle, event in bake.events if event == PIN_EVENT), None)
    out = {name: _exact_length(seq, 1.0) for name, seq in pulls.items()}
    return out | {"pin": None if pin is None else round(pin * bake.duration, 4)}


def load_throws() -> dict[str, dict[str, float | None]]:
    """The pin pulls of the thrown items with a view model (`derive_throw`)."""
    throws: dict[str, dict[str, float | None]] = _document()["throw"]
    return throws


def _document() -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(TABLE_FILE.read_text(encoding="utf-8"))
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{TABLE_FILE.name}: schema version {doc.get('schema_version')!r}, not {SCHEMA_VERSION}")
    return doc


def load() -> dict[str, dict[str, float | None]]:
    """The committed table's weapons (`TABLE_FILE`)."""
    weapons: dict[str, dict[str, float | None]] = _document()["weapons"]
    return weapons


def load_rounds() -> dict[str, dict[str, float]]:
    """The committed table's loading times of the guns that load round by round."""
    by_round: dict[str, dict[str, float]] = _document()["by_round"]
    return by_round


def load_rounds_bipod() -> dict[str, dict[str, float]]:
    """`load_rounds` with the bipod down, for the guns with sequences of their own for it."""
    by_round: dict[str, dict[str, float]] = _document()["by_round_bipod"]
    return by_round


@cache
def load_reloads() -> Mapping[str, Mapping[str, Mapping[str, Any]]]:
    """The committed table's reload sequences by weapon (`derive_reloads`), read once."""
    reloads: Mapping[str, Mapping[str, Mapping[str, Any]]] = _document()["reloads"]
    return reloads


def load_bipod() -> dict[str, dict[str, float]]:
    """The committed table's bipod times: weapon, then ``down`` and ``up``."""
    bipod: dict[str, dict[str, float]] = _document()["bipod"]
    return bipod


@cache
def _mode_changes() -> Mapping[str, float]:
    changes: Mapping[str, float] = _document().get("mode_change", {})
    return changes


@cache
def load_cocking() -> Mapping[str, Mapping[str, float]]:
    """The committed cocking times of the bolt and pump guns (`derive_cocking`), read once."""
    cocking: Mapping[str, Mapping[str, float]] = _document().get("cocking", {})
    return cocking


def load_mode_changes() -> dict[str, float]:
    """The committed fire mode change times by weapon (`derive_mode_change`), read from the file once: every row of a
    gun asks for them."""
    return dict(_mode_changes())


@cache
def load_grip_changes() -> Mapping[str, Mapping[str, float]]:
    """The committed mode change times with a grip, where they differ (`derive_grip_changes`), read once."""
    changes: Mapping[str, Mapping[str, float]] = _document().get("grip_mode_change", {})
    return changes


def load_underbarrel() -> dict[str, dict[str, dict[str, float | None]]]:
    """The committed table's underbarrel times: launcher, then host rifle."""
    underbarrel: dict[str, dict[str, dict[str, float | None]]] = _document()["underbarrel"]
    return underbarrel


def apply(
    weapon: str,
    measured: Mapping[str, float | None],
    table: Mapping[str, Mapping[str, float | None]],
    *,
    round_by_round: bool,
    measured_cells: Mapping[str, frozenset[str]] = MEASURED_CELLS,
) -> dict[str, float | None]:
    """The timing columns of `weapon`: the derived value of `table` for each column, except a cell of
    `measured_cells` or one the table has no value for, which takes the `measured` value (`None` when not
    measured). A round-by-round weapon has no magazine reload, so its ``tactical``, ``empty`` and gaps are `None`."""
    derived = table.get(weapon, {})
    keep = measured_cells.get(weapon, frozenset())
    out: dict[str, float | None] = {}
    for column in COLUMNS:
        value = derived.get(column)
        if round_by_round and column not in ("rack", "draw", "holster"):
            out[column] = None
        elif column in keep or value is None:
            out[column] = measured.get(column)
        else:
            out[column] = value
    return out


def table_json(
    timings: Mapping[str, Mapping[str, float | None]],
    underbarrel: Mapping[str, Mapping[str, Mapping[str, float | None]]] | None = None,
    by_round: Mapping[str, Mapping[str, float]] | None = None,
    bipod: Mapping[str, Mapping[str, float]] | None = None,
    mode_change: Mapping[str, float] | None = None,
    *,
    throw: Mapping[str, Mapping[str, float | None]] | None = None,
    reloads: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    by_round_bipod: Mapping[str, Mapping[str, float]] | None = None,
    cocking: Mapping[str, Mapping[str, float]] | None = None,
    grip_mode_change: Mapping[str, Mapping[str, float]] | None = None,
) -> bytes:
    """The committed table: numbers and weapon names only (no model content)."""
    doc = {
        "schema_version": SCHEMA_VERSION,
        "tick": TICK,
        "bipod": bipod or {},
        "cocking": cocking or {},
        "grip_mode_change": grip_mode_change or {},
        "mode_change": mode_change or {},
        "by_round": by_round or {},
        "by_round_bipod": by_round_bipod or {},
        "reloads": reloads or {},
        "underbarrel": underbarrel or {},
        "throw": throw or {},
        "weapons": timings,
    }
    return dumps(doc)


def directory_reader(root: Path) -> Callable[[str], bytes | None]:
    """A `mapgen.sim.mdl_sequences.load` reader of the game files under `root`, confined to it."""
    base = root.resolve()

    def read(name: str) -> bytes | None:
        path = (base / name).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            return None
        return path.read_bytes()

    return read


def _derive_by_suffix(
    view_models: Mapping[str, str], read: Callable[[str], bytes | None], weapons: Mapping[str, Mapping[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The committed cocking and grip mode change times with those of `view_models` derived again: `derive_cocking` for
    the bolt and pump guns of `weapons` (the stat table's), `derive_grip_changes` for those with several fire modes."""
    cocking, grips = dict(load_cocking()), dict(load_grip_changes())
    for weapon in sorted(view_models):
        modes = weapons.get(weapon, {}).get("fire_modes", [])
        if {"bolt", "pump"} & set(modes) and (cycles := derive_cocking(mdl_sequences.load(read, view_models[weapon]))):
            cocking[weapon] = cycles
        if len(modes) > 1 and (changes := derive_grip_changes(mdl_sequences.load(read, view_models[weapon]))):
            grips[weapon] = changes
    return cocking, grips


def main(argv: list[str] | None = None) -> int:
    from mapgen.sim import weapon_stats  # noqa: PLC0415 (the stat table imports the gun table, which reads this one)

    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (2, 3):
        print("usage: python -m mapgen.sim.weapon_timings <game directory> <view models json> [<out>]", file=sys.stderr)
        return 2
    views = json.loads(Path(args[1]).read_text(encoding="utf-8"))
    view_models = {w: v["view_model"] if isinstance(v, Mapping) else v for w, v in views.items()}
    stats = weapon_stats.load()
    rates = {w: d["values"] for w, d in stats["weapons"].items()}
    read = directory_reader(Path(args[0]))
    derived = derive_all(view_models, read, rates)
    timings = {**load(), **{w: row for w, row in derived.items() if any(v is not None for v in row.values())}}
    underbarrel = load_underbarrel()
    for launcher, rows in derive_underbarrel_all(view_models, read, underbarrel_hosts(stats["upgrades"])).items():
        underbarrel[launcher] = {**underbarrel.get(launcher, {}), **rows}
    by_round, bipod, mode_change = load_rounds(), load_bipod(), load_mode_changes()
    throw, by_round_bipod, reloads = load_throws(), load_rounds_bipod(), dict(load_reloads())
    cocking, grips = _derive_by_suffix(view_models, read, stats["weapons"])
    for weapon in sorted(view_models):
        sequences = derive_reloads(mdl_sequences.load(read, view_models[weapon]), rates.get(weapon))
        if weapon in stats["weapons"] and sequences:
            reloads[weapon] = sequences
        pulls = derive_throw(mdl_sequences.load(read, view_models[weapon]))
        if pulls is not None:
            throw[weapon] = pulls
        press = derive_mode_change(mdl_sequences.load(read, view_models[weapon]))
        if press is not None and len(stats["weapons"].get(weapon, {}).get("fire_modes", [])) > 1:
            mode_change[weapon] = press
        change = derive_bipod(mdl_sequences.load(read, view_models[weapon]))
        if change is not None:
            bipod[weapon] = change
        if weapon in stats["weapons"] and weapon_stats.single_reload(stats, weapon):
            rounds = derive_rounds(mdl_sequences.load(read, view_models[weapon]))
            if rounds is not None:
                by_round[weapon] = rounds
            rounds = derive_rounds(mdl_sequences.load(read, view_models[weapon]), bipod=True)
            if rounds is not None:
                by_round_bipod[weapon] = rounds
    out = Path(args[2]) if len(args) == 3 else TABLE_FILE
    table = table_json(
        timings,
        underbarrel,
        by_round,
        bipod,
        mode_change,
        throw=throw,
        reloads=reloads,
        by_round_bipod=by_round_bipod,
        cocking=cocking,
        grip_mode_change=grips,
    )
    out.write_bytes(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
