"""The launcher table: per-weapon numbers for every rocket and grenade launcher of the server's theater.

`document` reads the merged server theater (`mapgen.build.theater`: TUG 3.9 under the server's own file, the
theater the game loads where the bots play) and writes one row for each launcher *as configured*: a standalone
launcher (RPG-7, AT4, M79) is one row, and each upgrade that puts a launcher on a rifle or changes its round
(``attach_weapon``, ``explosive_override``, ``ammo_type_override``, ``maxcarry_override``,
``magsize_override``) is one row named ``<weapon>+<upgrade>``. Upgrades are matched by those keys only, never by
display name. A row holds:

- ``carry``: ``separate`` or ``underbarrel``, the upgrade, and the rifles the upgrade allows;
- ``rounds``: ``clip_rounds`` (rounds in one clip), ``clips_at_spawn`` (``clip_default``: clips given at spawn,
  not rounds), ``clips_max`` (``clip_max``) and ``clips_carried`` (the ammo definition's ``carry``); all counts
  of clips, except ``clip_rounds``, and ``used_up`` for a single-use weapon;
- ``projectile``: start speed, top speed and acceleration (units per second, per second squared), wobble,
  gravity and the hit and arming facts of the round;
- ``blast``: damage, radius and penetration radius (units), the area-damage keys of a burning round and the
  impact damage curve (damage by impact speed). An imported curve is replaced, not mixed, by a round's own;
- ``arming``: the theater's delay (seconds) and the distance flown in it (units): delay times start speed.

Every number read from the theater names its theater file and key path. A value the theater lacks is either a
fact from the operator's static read of the server library (gravity, no arming of rockets), with its source,
or a named gap with the operator issue that asks for it (`OPS_ISSUE`). An ``interim`` fact is a static read that
a live run on that issue must still confirm. The table holds no sway or free aim numbers: no mechanic uses
them. The document holds numbers, names and key paths, never theater text
(principle 1), and the same theater gives the same bytes.

``timing``: the operator's measured ``switch_time`` (seconds to bring the launcher out, the "in" time),
``switch_out_time`` (seconds to put it away: the measured "out" time; the AT4, RPG-7 and M79 have the holster alone,
marked ``excludes_draw``, and the AT4's holster after a shot is ``switch_out_time_after_fire``) and
``reload_time`` (seconds from a shot to the next possible shot) of the rows in
`MEASURED_TIMING`, each with its source (`TIMING_SOURCE`). A single-use launcher has ``reload_time`` with
``single_use`` and no value. A measured value is no gap and no interim.

``interim``: stand-in ``switch_time``, ``reload_time`` and ``spread_angle`` (`INTERIM_TIMING`, each with its
source and the operator issue) for what is not measured yet, which level 0 plays a launcher with until the live
run measures them. The gap rows of those stay.

``python -m mapgen.sim.launchers <entry theater> [<base dir> ...]`` rewrites `TABLE_FILE`; the entry's own
directory and each base directory are searched for the ``#base`` files.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from mapgen.analyze.output import dumps
from mapgen.build.theater import Node, Reader, Theater, load, resolve_imports

SCHEMA_VERSION: Final = 1
TABLE_FILE: Final = Path(__file__).with_name("launcher_table.json")
OPS_ISSUE: Final = 3114
ROW_SECTIONS: Final = ("carry", "rounds", "projectile", "blast", "arming", "timing", "gaps", "interim")
PROJECTILE_KEYS: Final = (
    "rocketstartspeed",
    "rockettopspeed",
    "rocketacceleration",
    "rocketwobble",
    "rocketwobblefrequency",
    "fusetime",
    "impactdetonation",
)
BLAST_KEYS: Final = (
    "detonatedamage",
    "detonatedamageradius",
    "detonatepenetrationradius",
    "areadamagetime",
    "areadamagefrequency",
    "areadamageminradius",
    "areadamagemaxradius",
    "areadamagegrowspeed",
    "areadamageamount",
)
# Round and ammo keys: the theater name, and the name in the row.
ROUND_KEYS: Final = {"clip_max_rounds": "clip_rounds", "clip_default": "clips_at_spawn", "clip_max": "clips_max"}
OVERRIDE_KEYS: Final = ("ammo_type_override", "explosive_override", "maxcarry_override", "magsize_override")
# A curve a round sets replaces the imported one whole.
WHOLE_BLOCKS: Final = frozenset({"impactdamage"})
LIBRARY_SHA256: Final = "5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483"
SOURCE: Final = f"operator static read of the server library (sha256 {LIBRARY_SHA256})"
SV_GRAVITY: Final = 800
GAPS: Final = {
    "switch_time": "not measured yet: seconds to switch to or from the launcher",
    "reload_time": "not measured yet: seconds from a shot to the next possible shot",
    "spread_angle": "not measured yet: the spread cone of the aim by stance and speed",
    "inside_arming_distance": "not confirmed yet: what a round that hits before it is armed does",
    "arming_from_launch": "not confirmed yet: whether the arming delay counts from the launch",
    "grenade_drag": "not measured yet: drag on a grenade round in flight",
}


MEASURED_SOURCE: Final = (
    "operator measurement in the game: launcher_fire puppet runs, builder sha-bd17a5666151, TUG 3.9 checkpoint theater"
)
FILMED_SOURCE: Final = (
    "operator measurement: a rocket filmed in the client from about 500 units; the 40 mm round and the rifle "
    "grenade use the same effect names in the theater but were not filmed"
)
PARTICLE_SOURCE: Final = (
    "not filmed: from the particle definitions only (thick smoke 8 s, thin smoke 4 s, ground smoke fades out over "
    "up to 20 s)"
)
GAME_TICKS_PER_SECOND: Final = 64
# Round entity -> (gravity u/s^2, horizontal drag u/s^2, seconds from the trigger until the round appears,
# seconds from the launch until it is armed with the measured range as a note, how long its impact is clearly
# seen and faintly seen, seconds, and whether that was filmed).
# Only the clear time is used by the sim; the faint time is kept as data and no fade is modelled.
_HE = (675, 92, 0.0, (0.165, "0.16-0.17 s, 490-535 units; the exact time between ticks is not measured"))
_SMOKE = (675, 92, 0.0, (0.10, "0.09-0.11 s, 275-340 units"))
_FORTY = (8.0, 16.0, False)
_ROCKET = (6.0, 16.0, True)
MEASURED_ROUNDS: Final[dict[str, tuple[Any, ...]]] = {
    "grenade_m203_he": (*_HE, *_FORTY),
    "grenade_m203_incid": (*_HE, *_FORTY),
    "grenade_m79": (*_HE, *_FORTY),
    "grenade_m203_smoke": (*_SMOKE, *_FORTY),
    "grenade_m79_smoke": (*_SMOKE, *_FORTY),
    "grenade_m79_napalm": (680, 0, 0.0, (0.0, "arms at once"), *_FORTY),
    "grenade_rifle_enfield": (800, 0, 0.0, (0.0, "arms at once"), *_FORTY),
    "rocket_rpg7": (0, 0, 0.31, None, *_ROCKET),
    "rocket_at4": (0, 0, 0.34, None, *_ROCKET),
}
# A dud (a round that stops before it is armed) in 105 tries: no detonation, no damage, removed 2.0-2.16 s after
# the shot.
DUD_SEEN_SECONDS: Final = 2.0
ROCKET_ACCELERATION_NOTE: Final = (
    "RocketAcceleration is added once a game tick, not once a second: per second it is the theater value times "
    "64 game ticks a second (computed, about 25,600 as the operator measured)"
)


def _measured(value: float | int | bool | None, source: str, note: str | None = None) -> dict[str, object]:
    cell: dict[str, object] = {"value": value, "source": source}
    if note:
        cell["note"] = note
    return dict(sorted(cell.items()))


def _apply_measured(entity: str, projectile: dict[str, Any], arming: dict[str, Any], gaps: dict[str, Any]) -> None:
    """Put the measured flight, arming, dud and sight values of round `entity` in its sections; a round that is
    not measured keeps the static read."""
    if entity not in MEASURED_ROUNDS:
        return
    gravity, drag, appear, arm, clear, faint, filmed = MEASURED_ROUNDS[entity]
    projectile["gravity"] = _measured(gravity, MEASURED_SOURCE, "units per second squared")
    projectile["drag"] = _measured(drag, MEASURED_SOURCE, "units per second squared along the flight")
    projectile["appear_delay"] = _measured(appear, MEASURED_SOURCE, "seconds from the trigger until the round exists")
    accel = projectile.get("rocketacceleration")
    if entity.startswith("rocket_") and isinstance(accel, dict):
        projectile["rocketacceleration_per_second"] = {
            "value": accel["value"] * GAME_TICKS_PER_SECOND,
            "source": MEASURED_SOURCE,
            "note": ROCKET_ACCELERATION_NOTE,
        }
    projectile["impact_seen"] = {
        "clear_seconds": clear,
        "faint_seconds": faint,
        "filmed": filmed,
        "source": FILMED_SOURCE if filmed else PARTICLE_SOURCE,
    }
    if arm is not None:
        arming["arm_after_launch"] = _measured(arm[0], MEASURED_SOURCE, arm[1])
        arming["dud_damage"] = _measured(
            0,
            MEASURED_SOURCE,
            "0 damage in 105 dud tries, 79 of them on a teammate; an enemy takes `impact_damage_by_speed`",
        )
        arming["dud_seen_seconds"] = _measured(
            DUD_SEEN_SECONDS, MEASURED_SOURCE, "the round lies there and the game removes it 2.0-2.16 s after the shot"
        )
        arming["dud_explodes"] = _measured(False, MEASURED_SOURCE, "no detonation event, no blast sound")
    for name in ("arming_from_launch", "grenade_drag", "inside_arming_distance"):
        gaps.pop(name, None)


TIMING_SOURCE: Final = (
    "operator measurement of the view-model animation lengths (checked against the engine to within 0.04 s "
    "where the engine can time the weapon), build sha-b876e473e6e1, TUG 3.9 checkpoint theater"
)
_M203: Final = (0.794, 0.889, 3.867)
_GP25: Final = (0.636, 0.788, 2.806)
_M79: Final = (1.000, 1.000, 4.600)
# The holster of the launchers with no put-away animation of their own, as the operator measured it: the time from the
# switch command to the next attack is this holster plus the played weapon's own draw, so level 0 adds that draw.
HOLSTER_SOURCE: Final = (
    "operator puppet measurement, builder sha-ee6e06bbf03c, TUG 3.9 checkpoint theater (holster only: the played "
    "weapon's draw comes on top)"
)
HOLSTER_ONLY: Final = frozenset(
    {"weapon_at4", "weapon_m79", "weapon_m79+magazine_m79_napalm", "weapon_m79+magazine_m79_smoke", "weapon_rpg7"}
)
# The AT4's holster right after it fired.
AFTER_FIRE_HOLSTER: Final = {"weapon_at4": 1.290}
# Row name -> (switch in, switch out, reload) in seconds. A row of `HOLSTER_ONLY` has its holster as out; the others
# have the measured out time with the next weapon's draw in it. `None` for reload: the launcher is single use.
MEASURED_TIMING: Final[dict[str, tuple[float, float, float | None]]] = {
    "weapon_at4": (0.967, 1.000, None),
    "weapon_m203_he+underbarrel_gp25_he": _GP25,
    "weapon_m203_he+underbarrel_m203_he": _M203,
    "weapon_m203_he+underbarrel_ugl_he": _M203,
    "weapon_m203_incid+underbarrel_m203_incid": _M203,
    "weapon_m203_smoke+underbarrel_gp25_smoke": _GP25,
    "weapon_m203_smoke+underbarrel_m203_smoke": _M203,
    "weapon_m203_smoke+underbarrel_ugl_smoke": _M203,
    "weapon_m79": _M79,
    "weapon_m79+magazine_m79_napalm": _M79,
    "weapon_m79+magazine_m79_smoke": _M79,
    "weapon_rifle_grenade+underbarrel_rifle_grenade": (4.507, 4.328, 6.060),
    "weapon_rpg7": (1.143, 0.909, 4.800),
}


def _measured_timing(name: str) -> dict[str, Any]:
    """The `timing` section of row `name`: empty for a row that is not measured."""
    if name not in MEASURED_TIMING:
        return {}
    switch_in, switch_out, reload = MEASURED_TIMING[name]
    if name in HOLSTER_ONLY:
        out_note = f"out (launcher back to the rifle): the holster, {switch_out} s, and then the played weapon's draw"
        out_cell: dict[str, Any] = {
            "value": switch_out,
            "unit": "seconds",
            "source": HOLSTER_SOURCE,
            "note": "the holster alone: the played weapon's own draw is added on top",
            "excludes_draw": True,
        }
    else:
        out_note = f"out (launcher back to the rifle): {switch_out} s"
        out_cell = {"value": switch_out, "unit": "seconds", "source": TIMING_SOURCE}
    if name.startswith("weapon_rifle_grenade"):
        out_note += " (2.361 s when the launcher is empty)"
    timing: dict[str, Any] = {
        "switch_out_time": out_cell,
        "switch_time": {
            "value": switch_in,
            "unit": "seconds",
            "source": TIMING_SOURCE,
            "note": f"in (rifle to the launcher); {out_note}",
        },
    }
    if name in AFTER_FIRE_HOLSTER:
        timing["switch_out_time_after_fire"] = {
            "value": AFTER_FIRE_HOLSTER[name],
            "unit": "seconds",
            "source": HOLSTER_SOURCE,
            "note": "the holster right after the launcher fired",
            "excludes_draw": True,
        }
    if reload is None:
        timing["reload_time"] = {
            "single_use": True,
            "source": TIMING_SOURCE,
            "note": "single use: the launcher is not reloaded",
        }
    else:
        timing["reload_time"] = {"value": reload, "unit": "seconds", "source": TIMING_SOURCE}
    return timing


# Stand-in values for the three gaps that level 0 needs to play a launcher, each with where it comes from. They
# replace nothing: the gap rows stay until a live run (`OPS_ISSUE`) measures the number, and the follow-up swaps
# these for it. The theater holds none of them.
INTERIM_TIMING: Final = {
    "switch_time": (
        2.25,
        "seconds",
        "no theater key; the measured first-draw time of weapon_m4a1, the closest measured weapon switch",
    ),
    "reload_time": (
        1.25,
        "seconds",
        "no theater key; the measured first-round load of weapon_m40a1, the closest measured single-round load",
    ),
    "spread_angle": (
        0.0,
        "degrees",
        "no source: no theater key and no measured launcher cone, so the only error is the shooter's own aim",
    ),
}


def _interim_timing(measured: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: {"value": value, "unit": unit, "source": source, "interim": True, "ops_issue": OPS_ISSUE}
        for name, (value, unit, source) in sorted(INTERIM_TIMING.items())
        if name not in measured
    }


class LauncherTableError(ValueError):
    """A theater or a table document that this module cannot read."""


def _number(text: str | None) -> float | int | None:
    if text is None:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return int(value) if value.is_integer() else value


def _cell(node: Node, value: float | int | str) -> dict[str, object]:
    return {"file": node.file, "key": "/".join(node.path), "value": value}


def _static_read(value: float | int | bool, note: str) -> dict[str, object]:
    return {"value": value, "source": SOURCE, "note": note}


def _interim(value: float | int | bool, note: str) -> dict[str, object]:
    return {**_static_read(value, note), "interim": True}


def _numbers(block: Node | None, only: tuple[str, ...] | None = None) -> dict[str, object]:
    """The numeric leaves of `block` (all, or those named in `only`, lower case) and the numeric blocks in it."""
    found: dict[str, object] = {}
    if block is None:
        return found
    for child in block.children:
        name = child.name.lower()
        if child.value is not None:
            number = _number(child.value)
            if number is not None and (only is None or name in only):
                found[name] = _cell(child, number)
        elif only is None:
            nested = _numbers(child)
            if nested:
                found[name] = dict(sorted(nested.items()))
    return dict(sorted(found.items()))


def _definitions(theater: Theater, section: str, whole: frozenset[str] = frozenset()) -> dict[str, Node]:
    node = theater.root.child(section)
    if node is None:
        return {}
    return {d.name.lower(): d for d in resolve_imports(node, whole=whole, include_base=True)}


def _is_launcher(weapon: Node) -> bool:
    explosives = weapon.child("explosives")
    if explosives is None or not explosives.leaf("entity"):
        return False
    return weapon.leaf("weapon_class") == "launcher" or weapon.leaf("weapon_type") == "projectile"


def _allowed(upgrade: Node) -> list[str]:
    allowed = upgrade.child("allowed_weapons")
    names = {e.value.strip().lower() for e in (allowed.children if allowed is not None else []) if e.value}
    return sorted(names)


def _lower(text: str | None) -> str:
    return (text or "").strip().lower()


def _arming(entity: Node | None, projectile: dict[str, object], gaps: dict[str, Any]) -> dict[str, Any]:
    """The arming facts of a round, and its gravity (set in `projectile`); a fact the rocket settles leaves `gaps`."""
    arming: dict[str, Any] = {}
    if entity is None:
        return arming
    delay = entity.child("armdelay")
    delay_value = _number(delay.value) if delay is not None else None
    if entity.leaf("entity_class") == "rocket":
        projectile["gravity"] = _static_read(0, "a rocket flies with no gravity unless the theater sets RocketGravity")
        arming["on_touch"] = _static_read(True, "a rocket explodes on any touch and has no arming delay")
        for name in ("arming_from_launch", "grenade_drag", "inside_arming_distance"):
            del gaps[name]
        return arming
    projectile["gravity"] = _static_read(
        SV_GRAVITY, "a grenade round falls under sv_gravity (units per second squared)"
    )
    if delay is not None and delay_value is not None:
        arming["delay"] = _cell(delay, delay_value)
        speed = projectile.get("rocketstartspeed")
        if isinstance(speed, dict):
            arming["distance"] = {
                "value": delay_value * speed["value"],
                "from": ["arming/delay", "projectile/rocketstartspeed"],
            }
    else:
        arming["delay"] = _interim(0, "the round sets no ArmDelay, so it arms at once")
        arming["distance"] = {"value": 0, "from": ["arming/delay"]}
    return arming


def _row(
    row_name: str,
    weapon: Node,
    upgrade: Node | None,
    explosives: Mapping[str, Node],
    ammo: Mapping[str, Node],
) -> dict[str, Any]:
    """One launcher as configured: `weapon` with `upgrade`'s overrides applied (none for a base weapon)."""
    entity_name = _lower((weapon.child("explosives") or weapon).leaf("entity"))
    clip = weapon.child("ammo_clip")
    ammo_type = _lower(clip.leaf("ammo_type") if clip is not None else None)
    rounds: dict[str, Any] = {}
    for key, name in ROUND_KEYS.items():
        node = clip.child(key) if clip is not None else None
        if node is not None and (n := _number(node.value)) is not None:
            rounds[name] = _cell(node, n)
    over = {k: upgrade.child(k) if upgrade is not None else None for k in OVERRIDE_KEYS}
    if (node := over["explosive_override"]) is not None:
        entity_name = _lower(node.value)
    if (node := over["ammo_type_override"]) is not None:
        ammo_type = _lower(node.value)
    carried = ammo.get(ammo_type)
    carry_node = carried.child("carry") if carried is not None else None
    if carry_node is not None and (n := _number(carry_node.value)) is not None:
        rounds["clips_carried"] = _cell(carry_node, n)
    if (node := over["maxcarry_override"]) is not None and (n := _number(node.value)) is not None:
        rounds["clips_carried"] = _cell(node, n)
    if (node := over["magsize_override"]) is not None and (n := _number(node.value)) is not None:
        rounds["clip_rounds"] = _cell(node, n)
    single = weapon.child("single_use")
    rounds["used_up"] = bool(single is not None and single.value not in (None, "", "0"))
    entity = explosives.get(entity_name)
    attached = upgrade is not None and _lower(upgrade.leaf("attach_weapon")) == _lower(weapon.name)
    carry: dict[str, Any] = {
        "kind": "underbarrel" if attached else "separate",
        "slot": weapon.leaf("weapon_slot"),
        "upgrade": _lower(upgrade.name) if upgrade is not None else None,
        "hosts": _allowed(upgrade) if attached else [],
        "allowed_on": _allowed(upgrade) if upgrade is not None and not attached else [],
    }
    projectile = _numbers(entity, PROJECTILE_KEYS)
    gaps = {name: {"reason": reason, "ops_issue": OPS_ISSUE} for name, reason in GAPS.items()}
    arming = _arming(entity, projectile, gaps)
    _apply_measured(entity_name, projectile, arming, gaps)
    timing = _measured_timing(row_name)
    for measured in timing.keys() & gaps.keys():
        del gaps[measured]
    blast = _numbers(entity, BLAST_KEYS)
    impact = entity.child("impactdamage") if entity is not None else None
    if impact is not None:
        blast["impact_damage_by_speed"] = _numbers(impact)
    return {
        "weapon": _lower(weapon.name),
        "carry": carry,
        "rounds": dict(sorted(rounds.items())),
        "entity": entity_name,
        "entity_class": entity.leaf("entity_class") if entity is not None else None,
        "projectile": dict(sorted(projectile.items())),
        "blast": dict(sorted(blast.items())),
        "arming": dict(sorted(arming.items())),
        "timing": timing,
        "gaps": dict(sorted(gaps.items())),
        "interim": _interim_timing(timing),
    }


def document(theater: Theater) -> dict[str, Any]:
    """The launcher table of a merged theater."""
    weapons_node = theater.root.child("weapons")
    weapons = {d.name.lower(): d for d in resolve_imports(weapons_node)} if weapons_node is not None else {}
    launchers = {name: w for name, w in weapons.items() if _is_launcher(w)}
    explosives = _definitions(theater, "explosives", WHOLE_BLOCKS)
    ammo = _definitions(theater, "ammo")
    upgrades = _definitions(theater, "weapon_upgrades")
    rows: dict[str, Any] = {}
    attached: set[str] = set()
    for uname, upgrade in sorted(upgrades.items()):
        target = _lower(upgrade.leaf("attach_weapon"))
        if target in launchers:
            attached.add(target)
            rows[f"{target}+{uname}"] = _row(f"{target}+{uname}", launchers[target], upgrade, explosives, ammo)
        elif any(upgrade.child(k) is not None for k in OVERRIDE_KEYS):
            for name in _allowed(upgrade):
                if name in launchers:
                    rows[f"{name}+{uname}"] = _row(f"{name}+{uname}", launchers[name], upgrade, explosives, ammo)
    for name, weapon in launchers.items():
        if name not in attached:
            rows[name] = _row(name, weapon, None, explosives, ammo)
    if not rows:
        raise LauncherTableError("the theater defines no launcher")
    return {
        "schema_version": SCHEMA_VERSION,
        "theater": {"entry": theater.entry, "merged_sha256": theater.merged_sha256()},
        "method": (
            "A row is a launcher as configured: the weapon with one upgrade's overrides. Every number is read "
            "from the merged server theater at the file and key beside it. The arming distance is ArmDelay "
            "times RocketStartSpeed. A fact with a source is the operator's static read of the server library. "
            "An interim fact is a static read that a live run on the operator issue must still confirm. "
            "A gap is not known yet and names its operator issue."
        ),
        "launchers": dict(sorted(rows.items())),
    }


def load_table(path: Path = TABLE_FILE) -> dict[str, Any]:
    """The launchers of a table file by weapon name; raises `LauncherTableError` for a file that does not fit."""
    loaded = json.loads(path.read_text(encoding="ascii"))
    if not isinstance(loaded, dict) or loaded.get("schema_version") != SCHEMA_VERSION:
        raise LauncherTableError(f"{path} is not a launcher table of schema {SCHEMA_VERSION}")
    rows = loaded.get("launchers")
    if not isinstance(rows, dict) or not rows:
        raise LauncherTableError(f"{path} holds no launchers")
    for name, row in rows.items():
        if not isinstance(row, dict) or set(row) - {"weapon", "entity", "entity_class", *ROW_SECTIONS}:
            raise LauncherTableError(f"{name}: not a launcher row")
        if not all(section in row for section in ROW_SECTIONS):
            raise LauncherTableError(f"{name}: a row needs {', '.join(ROW_SECTIONS)}")
        for gap, entry in row["gaps"].items():
            if not isinstance(entry, dict) or not isinstance(entry.get("ops_issue"), int):
                raise LauncherTableError(f"{name}: gap {gap} names no operator issue")
    return rows


def theater_reader(directories: list[Path]) -> Reader:
    def read(name: str) -> bytes | None:
        for directory in directories:
            path = (directory / name).resolve()
            if path.is_relative_to(directory.resolve()) and path.is_file():
                return path.read_bytes()
        return None

    return read


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("usage: python -m mapgen.sim.launchers <entry theater> [<base dir> ...]", file=sys.stderr)
        return 2
    entry = Path(args[0])
    theater = load(theater_reader([entry.parent, *(Path(a) for a in args[1:])]), entry.name)
    TABLE_FILE.write_bytes(dumps(document(theater)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
