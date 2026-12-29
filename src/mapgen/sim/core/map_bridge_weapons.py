"""Weapon and loadout table loaders and ``BallisticsTables`` conversion for ``map_bridge``.

Loads the committed ``weapon_stats.json`` and ``weapon_timings.json`` tables and converts
theater firearm entries into ``float32``/``int`` :class:`~mapgen.sim.core.ballistics.BallisticsTables`.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any, Final, cast

import jax.numpy as jnp
import numpy as np

from mapgen.sim import weapon_slots
from mapgen.sim.core.ballistics import (
    DEFAULT_FRIENDLY_FIRE_SCALE,
    DEFAULT_SPAWN_FRIENDLY_FIRE_SCALE,
    BallisticsTables,
    default_ballistics_tables,
)
from mapgen.sim.core.movement import DEFAULT_LOADOUT_WEIGHT

# Default fallback weapon scalars matching ballistics defaults.
_DEFAULT_TACTICAL_RELOAD: Final = 2.2
_DEFAULT_DRY_RELOAD: Final = 2.8
_DEFAULT_DRAW_TIME: Final = 0.55
_DEFAULT_SIGHTS_TIME: Final = 0.25
_DEFAULT_FALLOFF_START: Final = 500.0
_DEFAULT_FALLOFF_END: Final = 2500.0
_DEFAULT_SPREAD_HIP: Final = 0.035
_DEFAULT_SPREAD_ADS: Final = 0.004
_DEFAULT_SPREAD_PER_SHOT: Final = 0.0
_DEFAULT_SPREAD_RECOVER: Final = 0.08
_DEFAULT_SUPPRESSION: Final = 35.0
_DEFAULT_RECOIL_PITCH: Final = 1.2
_DEFAULT_RECOIL_YAW: Final = 0.5
_DEFAULT_RECOIL_RECOVER: Final = 6.0
# Multiplier converting base ADS cone spread (tan half-angle) to hip spread when only one cone is given.
_HIP_SPREAD_SCALE: Final = 1.0
# Fallback cocking durations (seconds) when a bolt-action or pump-action firearm lacks
# both ``rounds_per_minute`` and a ``weapon_timings.json`` cocking entry.
_DEFAULT_BOLT_COCKING_TIME: Final = 1.55
_DEFAULT_PUMP_COCKING_TIME: Final = 0.75

DEFAULT_WEAPON_STATS_PATH: Final = Path(__file__).resolve().parents[1] / "weapon_stats.json"
DEFAULT_WEAPON_TIMINGS_PATH: Final = Path(__file__).resolve().parents[1] / "weapon_timings.json"
USE_DEFAULT_WEAPON_STATS: Final = object()


@cache
def _load_default_weapon_stats_cached(path_str: str) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(Path(path_str).read_text(encoding="utf-8")))


def default_game_weapon_stats_doc(path: Path = DEFAULT_WEAPON_STATS_PATH) -> dict[str, Any]:
    """Load the committed game ``weapon_stats.json`` mapping without legacy simulator imports."""
    return _load_default_weapon_stats_cached(str(path))


@cache
def _load_default_weapon_timings_cached(path_str: str) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(Path(path_str).read_text(encoding="utf-8")))


def default_game_weapon_timings_doc(path: Path = DEFAULT_WEAPON_TIMINGS_PATH) -> dict[str, Any]:
    """Load the committed game ``weapon_timings.json`` mapping without legacy simulator imports."""
    return _load_default_weapon_timings_cached(str(path))


def resolve_weapon_stats_doc(weapon_stats_doc: Mapping[str, Any] | object | None) -> Mapping[str, Any] | None:
    """Resolve an optional ``weapon_stats_doc`` argument, loading the built-in table by default."""
    if weapon_stats_doc is USE_DEFAULT_WEAPON_STATS:
        if DEFAULT_WEAPON_STATS_PATH.is_file():
            return default_game_weapon_stats_doc()
        return None
    return cast(Mapping[str, Any] | None, weapon_stats_doc)


def _safe_float(value: Any, default: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _extract_range_mean(value: Any, default: float) -> float:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        nums = [_safe_float(item, float("nan")) for item in value]
        finite = [n for n in nums if math.isfinite(n)]
        if finite:
            return sum(finite) / len(finite)
        return default
    return _safe_float(value, default)


def _extract_range_max_abs(value: Any, default: float) -> float:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        nums = [abs(_safe_float(item, float("nan"))) for item in value]
        finite = [n for n in nums if math.isfinite(n)]
        if finite:
            return max(finite)
        return default
    return abs(_safe_float(value, default))


def _extract_spread_deg(value: Any) -> float | None:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        nums = [abs(_safe_float(item, float("nan"))) for item in value[:2]]
        finite = [n for n in nums if math.isfinite(n)]
        return max(finite) if finite else None
    out = _safe_float(value, float("nan"))
    return abs(out) if math.isfinite(out) else None


def _sorted_distance_values(mapping: Mapping[str, Any], prefix: str) -> list[tuple[float, float]]:
    pairs: list[tuple[float, float]] = []
    for key, raw_val in mapping.items():
        if not key.startswith(prefix):
            continue
        dist = _safe_float(key[len(prefix) :], float("nan"))
        val = _safe_float(raw_val, float("nan"))
        if math.isfinite(dist) and math.isfinite(val):
            pairs.append((dist, val))
    pairs.sort(key=lambda item: item[0])
    return pairs


def _interp_curve(mapping: Mapping[str, Any], prefix: str, x: float, default: float) -> float:
    """Evaluate a theater curve ``<prefix><weight>`` at ``x`` with endpoint clamping."""
    pairs = _sorted_distance_values(mapping, prefix)
    if not pairs:
        return default
    return float(np.interp(x, [p[0] for p in pairs], [p[1] for p in pairs]))


def _cocking_seconds_for(
    weapon_name: str | None,
    w_entry: Mapping[str, Any],
    cocking_map: Mapping[str, Any] | None,
) -> float | None:
    """Return the cocking cycle duration (seconds) for a bolt-action or pump-action firearm."""
    if weapon_name is not None and isinstance(cocking_map, Mapping):
        entry = cocking_map.get(weapon_name)
        if isinstance(entry, Mapping):
            base = _safe_float(entry.get(""), 0.0)
            if base > 0.0:
                return base
    raw_modes = w_entry.get("fire_modes")
    if isinstance(raw_modes, Sequence) and not isinstance(raw_modes, (str, bytes)):
        mode_set = {str(m).lower() for m in raw_modes}
        if "bolt" in mode_set:
            return _DEFAULT_BOLT_COCKING_TIME
        if "pump" in mode_set:
            return _DEFAULT_PUMP_COCKING_TIME
    return None


def _resolve_fire_interval(
    weapon_name: str | None,
    w_entry: Mapping[str, Any],
    vals: Mapping[str, Any],
    cocking_map: Mapping[str, Any] | None,
) -> float | None:
    """Resolve shot-to-shot interval (seconds) from RPM, or ``fire_cycle`` plus cocking time."""
    rpm = _safe_float(vals.get("rounds_per_minute"), 0.0)
    if rpm > 0.0:
        return max(1.0 / 64.0, 60.0 / rpm)
    w_type = w_entry.get("type")
    if w_type is not None and w_type != "ballistic":
        return None
    fire_cycle = _safe_float(vals.get("fire_cycle"), 0.0)
    cocking = _cocking_seconds_for(weapon_name, w_entry, cocking_map)
    if fire_cycle > 0.0 and cocking is not None:
        return max(1.0 / 64.0, fire_cycle + cocking)
    if cocking is not None:
        return max(1.0 / 64.0, cocking)
    if fire_cycle > 0.0:
        return max(1.0 / 64.0, fire_cycle)
    return None


def extract_weapon_row(
    w_entry: Mapping[str, Any],
    ammo_map: Mapping[str, Any],
    *,
    weapon_name: str | None = None,
    cocking_map: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Parse one firearm entry from a ``weapon_stats`` document, or return ``None`` if unusable.

    Supports both automatic/semi-automatic firearms defined via ``rounds_per_minute`` and
    bolt-action rifles / pump shotguns defined via ``fire_cycle`` (combined with the matching
    cocking duration from ``cocking_map`` when available, or a class-appropriate fallback).
    """
    vals = w_entry.get("values")
    ammo_name = w_entry.get("ammo")
    if not isinstance(vals, Mapping) or not isinstance(ammo_name, str):
        return None
    ammo = ammo_map.get(ammo_name)
    if not isinstance(ammo, Mapping):
        return None
    interval = _resolve_fire_interval(weapon_name, w_entry, vals, cocking_map)
    if interval is None:
        return None
    raw_clip = _safe_float(vals.get("ammo_clip/clip_max_rounds"), _safe_float(ammo.get("magsize"), 30.0))
    dmg_pairs = [(d, v) for d, v in _sorted_distance_values(ammo, "damage/") if v >= 0.0]
    if dmg_pairs:
        falloff_start = max(0.0, dmg_pairs[0][0])
        dmg_near = max(1.0, dmg_pairs[0][1])
        falloff_end = max(falloff_start + 1.0, dmg_pairs[-1][0])
        dmg_far = max(1.0, min(dmg_near, dmg_pairs[-1][1]))
    else:
        falloff_start = _DEFAULT_FALLOFF_START
        dmg_near = 45.0
        falloff_end = _DEFAULT_FALLOFF_END
        dmg_far = 20.0
    pen_pairs = [(d, v) for d, v in _sorted_distance_values(ammo, "penetrationpower/") if v >= 0.0]
    pen = pen_pairs[0][1] if pen_pairs else 100.0
    spread_deg = _extract_spread_deg(vals.get("ballistics/spread"))
    if spread_deg is not None:
        spread_ads = max(0.0, math.tan(math.radians(min(spread_deg, 89.0))))
        spread_hip = max(spread_ads, spread_ads * _HIP_SPREAD_SCALE)
    else:
        spread_hip = _DEFAULT_SPREAD_HIP
        spread_ads = _DEFAULT_SPREAD_ADS
    recoil_pitch = max(0.0, _extract_range_mean(vals.get("recoil/recoil_vertical_range"), _DEFAULT_RECOIL_PITCH))
    recoil_yaw = max(0.0, _extract_range_max_abs(vals.get("recoil/recoil_lateral_range"), _DEFAULT_RECOIL_YAW))
    recoil_recover = max(0.1, _safe_float(vals.get("recoil/recoil_rest_rate"), _DEFAULT_RECOIL_RECOVER))
    recoil_aim_punch = max(0.0, min(1.0, _extract_range_mean(vals.get("recoil/recoil_aim_punch"), 0.0)))
    recoil_base = max(0.0, _interp_curve(vals, "recoil/recoilbasefracbyweight/", DEFAULT_LOADOUT_WEIGHT, 1.0))
    recoil_move = max(0.0, _interp_curve(vals, "recoil/recoilmovefracbyweight/", DEFAULT_LOADOUT_WEIGHT, 1.0))
    recoil_stand = max(0.0, _interp_curve(vals, "recoil/recoilstandfracbyweight/", DEFAULT_LOADOUT_WEIGHT, 1.0))
    recoil_crouch = max(0.0, _interp_curve(vals, "recoil/recoilcrouchfracbyweight/", DEFAULT_LOADOUT_WEIGHT, 0.75))
    recoil_prone = max(0.0, _interp_curve(vals, "recoil/recoilpronefracbyweight/", DEFAULT_LOADOUT_WEIGHT, 0.40))
    recoil_max = max(0.0, _interp_curve(vals, "recoil/recoilmaxfracbyweight/", DEFAULT_LOADOUT_WEIGHT, 2.0))
    recoil_bipod = max(0.0, _interp_curve(vals, "recoil/recoilbipodfracbyweight/", DEFAULT_LOADOUT_WEIGHT, 0.35))
    reload_speed = _safe_float(vals.get("reload_speed"), 1.0)
    if reload_speed <= 0.0:
        reload_speed = 1.0
    return {
        "clip": min(int(max(1, round(raw_clip))), 32767),
        "interval": interval,
        "reload_tactical": max(0.1, _DEFAULT_TACTICAL_RELOAD / reload_speed),
        "reload_dry": max(0.1, _DEFAULT_DRY_RELOAD / reload_speed),
        "base_dmg": dmg_near,
        "min_dmg": dmg_far,
        "falloff_start": falloff_start,
        "falloff_end": falloff_end,
        "hitgroup": (
            _safe_float(ammo.get("damagehitgroups/hitgroup_chest"), 1.0),
            _safe_float(ammo.get("damagehitgroups/hitgroup_head"), 4.0),
            _safe_float(ammo.get("damagehitgroups/hitgroup_leftarm"), 0.7),
        ),
        "pen": pen,
        "recoil_pitch": recoil_pitch,
        "recoil_yaw": recoil_yaw,
        "recoil_recover": recoil_recover,
        "recoil_aim_punch": recoil_aim_punch,
        "recoil_base": recoil_base,
        "recoil_move": recoil_move,
        "recoil_stand": recoil_stand,
        "recoil_crouch": recoil_crouch,
        "recoil_prone": recoil_prone,
        "recoil_max": recoil_max,
        "recoil_bipod": recoil_bipod,
        "spread_hip": spread_hip,
        "spread_ads": spread_ads,
        "supp": max(0.0, _safe_float(ammo.get("suppressionincrement"), _DEFAULT_SUPPRESSION)),
        "closed_bolt": _safe_float(vals.get("closed_bolt"), 1.0) != 0.0,
        "single_round": _safe_float(vals.get("ballistics/singlereload"), 0.0) > 0.0,
        "is_shotgun": (w_entry.get("class") == "shotgun") or (_safe_float(ammo.get("bulletcount"), 1.0) > 1.0),
        "can_reload_crawl": _weapon_flag_enabled(vals, w_entry, "can_reload_crawl"),
        "can_reload_sprint": _weapon_flag_enabled(vals, w_entry, "can_reload_sprint", default=True),
        "can_reload_jump": _weapon_flag_enabled(vals, w_entry, "can_reload_jump"),
    }


def _weapon_flag_enabled(
    vals: Mapping[str, Any],
    entry: Mapping[str, Any],
    key: str,
    *,
    default: bool = False,
) -> bool:
    """Read an optional boolean/numeric per-weapon capability flag."""
    raw = vals.get(key)
    if raw is None:
        raw = entry.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    return _safe_float(raw, 1.0 if default else 0.0) > 0.0


_extract_weapon_row = extract_weapon_row


def _build_ballistics_from_weapon_stats(
    weapon_stats_doc: Mapping[str, Any] | None,
    *,
    weapon_timings_doc: Mapping[str, Any] | None = None,
) -> BallisticsTables:
    """Convert a ``weapon_stats`` JSON mapping into float32/int ``BallisticsTables``."""
    if not weapon_stats_doc:
        return default_ballistics_tables()
    weapons = weapon_stats_doc.get("weapons")
    ammo_map = weapon_stats_doc.get("ammo")
    if not isinstance(weapons, Mapping) or not isinstance(ammo_map, Mapping):
        return default_ballistics_tables()

    resolved_timings = weapon_timings_doc
    if resolved_timings is None and DEFAULT_WEAPON_TIMINGS_PATH.is_file():
        resolved_timings = default_game_weapon_timings_doc()
    raw_cocking = resolved_timings.get("cocking") if isinstance(resolved_timings, Mapping) else None
    cocking_map = raw_cocking if isinstance(raw_cocking, Mapping) else None

    weapon_slot_map = weapon_slots.load().get("weapons", {})
    named_rows = [
        (name, row)
        for name in sorted(weapons)
        if isinstance((entry := weapons[name]), Mapping)
        and (row := extract_weapon_row(entry, ammo_map, weapon_name=name, cocking_map=cocking_map)) is not None
    ]
    if not named_rows:
        return default_ballistics_tables()

    rows = [row for _, row in named_rows]
    sec_indices = [
        i
        for i, (name, _) in enumerate(named_rows)
        if isinstance(weapon_slot_map, Mapping)
        and isinstance(slot_entry := weapon_slot_map.get(name), Mapping)
        and slot_entry.get("slot") == "secondary"
    ]
    secondary_weapon_ids = jnp.asarray(sec_indices, dtype=jnp.int32) if sec_indices else None

    n = len(rows)
    return BallisticsTables(
        clip_size=jnp.asarray([r["clip"] for r in rows], dtype=jnp.int16),
        fire_interval=jnp.asarray([r["interval"] for r in rows], dtype=jnp.float32),
        reload_time_tactical=jnp.asarray([r["reload_tactical"] for r in rows], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([r["reload_dry"] for r in rows], dtype=jnp.float32),
        draw_time=jnp.full((n,), _DEFAULT_DRAW_TIME, dtype=jnp.float32),
        sights_time=jnp.full((n,), _DEFAULT_SIGHTS_TIME, dtype=jnp.float32),
        base_damage=jnp.asarray([r["base_dmg"] for r in rows], dtype=jnp.float32),
        min_damage=jnp.asarray([r["min_dmg"] for r in rows], dtype=jnp.float32),
        falloff_start=jnp.asarray([r["falloff_start"] for r in rows], dtype=jnp.float32),
        falloff_end=jnp.asarray([r["falloff_end"] for r in rows], dtype=jnp.float32),
        hitgroup_mult=jnp.asarray([r["hitgroup"] for r in rows], dtype=jnp.float32),
        penetration_power=jnp.asarray([r["pen"] for r in rows], dtype=jnp.float32),
        recoil_pitch_per_shot=jnp.asarray([r["recoil_pitch"] for r in rows], dtype=jnp.float32),
        recoil_yaw_per_shot=jnp.asarray([r["recoil_yaw"] for r in rows], dtype=jnp.float32),
        recoil_recover_rate=jnp.asarray([r["recoil_recover"] for r in rows], dtype=jnp.float32),
        spread_hip=jnp.asarray([r["spread_hip"] for r in rows], dtype=jnp.float32),
        spread_ads=jnp.asarray([r["spread_ads"] for r in rows], dtype=jnp.float32),
        spread_per_shot=jnp.full((n,), _DEFAULT_SPREAD_PER_SHOT, dtype=jnp.float32),
        spread_recover_rate=jnp.full((n,), _DEFAULT_SPREAD_RECOVER, dtype=jnp.float32),
        suppression_increment=jnp.asarray([r["supp"] for r in rows], dtype=jnp.float32),
        armour_loss=jnp.asarray(0.0, dtype=jnp.float32),
        armour_hitgroup_mult=jnp.asarray([1.0, 1.0, 1.0], dtype=jnp.float32),
        armour_pen_damage_scale=jnp.asarray(1.0, dtype=jnp.float32),
        friendly_fire_scale=jnp.asarray(DEFAULT_FRIENDLY_FIRE_SCALE, dtype=jnp.float32),
        closed_bolt=jnp.asarray([r["closed_bolt"] for r in rows], dtype=jnp.bool_),
        single_round=jnp.asarray([r["single_round"] for r in rows], dtype=jnp.bool_),
        friendly_fire_spawn_scale=jnp.asarray(DEFAULT_SPAWN_FRIENDLY_FIRE_SCALE, dtype=jnp.float32),
        is_shotgun=jnp.asarray([r["is_shotgun"] for r in rows], dtype=jnp.bool_),
        can_reload_crawl=jnp.asarray([r["can_reload_crawl"] for r in rows], dtype=jnp.bool_),
        can_reload_sprint=jnp.asarray([r["can_reload_sprint"] for r in rows], dtype=jnp.bool_),
        can_reload_jump=jnp.asarray([r["can_reload_jump"] for r in rows], dtype=jnp.bool_),
        recoil_aim_punch=jnp.asarray([r["recoil_aim_punch"] for r in rows], dtype=jnp.float32),
        recoil_base_scale=jnp.asarray([r["recoil_base"] for r in rows], dtype=jnp.float32),
        recoil_move_scale=jnp.asarray([r["recoil_move"] for r in rows], dtype=jnp.float32),
        recoil_stand_scale=jnp.asarray([r["recoil_stand"] for r in rows], dtype=jnp.float32),
        recoil_crouch_scale=jnp.asarray([r["recoil_crouch"] for r in rows], dtype=jnp.float32),
        recoil_prone_scale=jnp.asarray([r["recoil_prone"] for r in rows], dtype=jnp.float32),
        recoil_max_scale=jnp.asarray([r["recoil_max"] for r in rows], dtype=jnp.float32),
        recoil_bipod_scale=jnp.asarray([r["recoil_bipod"] for r in rows], dtype=jnp.float32),
        secondary_weapon_ids=secondary_weapon_ids,
    )
