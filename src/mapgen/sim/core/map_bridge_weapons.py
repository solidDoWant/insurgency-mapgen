"""Weapon and loadout table loaders and ``BallisticsTables`` conversion for ``map_bridge``.

Loads the committed ``weapon_stats.json`` and ``weapon_timings.json`` tables and converts
theater firearm entries into ``float32``/``int`` :class:`~mapgen.sim.core.ballistics.BallisticsTables`.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any, Final, cast

import jax.numpy as jnp
import numpy as np

from mapgen.sim import weapon_slots, weapon_switch, weapon_timings
from mapgen.sim.core._movement_constants import DEFAULT_LOADOUT_WEIGHT
from mapgen.sim.core.ballistics import (
    DEFAULT_FRIENDLY_FIRE_SCALE,
    DEFAULT_SPAWN_FRIENDLY_FIRE_SCALE,
    LAUNCHER_CARRY_SEPARATE,
    LAUNCHER_CARRY_UNDERBARREL,
    LAUNCHER_CLASS_GL_40MM_HE,
    LAUNCHER_CLASS_GL_40MM_INCID,
    LAUNCHER_CLASS_GL_40MM_SMOKE,
    LAUNCHER_CLASS_ROCKET,
    BallisticsTables,
    LauncherTables,
    default_ballistics_tables,
    resolve_theater_melee_stats,
)
from mapgen.sim.core.state import (
    UNDERBARREL_GP25_HE,
    UNDERBARREL_GP25_SMOKE,
    UNDERBARREL_M203_HE,
    UNDERBARREL_M203_INCID,
    UNDERBARREL_M203_SMOKE,
    UNDERBARREL_NONE,
    UNDERBARREL_RIFLE_GRENADE,
)
from mapgen.sim.guns import BOT_DRAW_RATE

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
DEFAULT_WEAPON_SWITCH_PATH: Final = weapon_switch.TABLE_FILE
DEFAULT_LAUNCHER_TABLE_PATH: Final = Path(__file__).resolve().parents[1] / "launcher_table.json"
USE_DEFAULT_WEAPON_STATS: Final = object()

_UNDERBARREL_UPGRADE_TO_KIND: Final[dict[str, int]] = {
    "underbarrel_m203_he": UNDERBARREL_M203_HE,
    "underbarrel_ugl_he": UNDERBARREL_M203_HE,
    "underbarrel_m203_smoke": UNDERBARREL_M203_SMOKE,
    "underbarrel_ugl_smoke": UNDERBARREL_M203_SMOKE,
    "underbarrel_m203_incid": UNDERBARREL_M203_INCID,
    "underbarrel_gp25_he": UNDERBARREL_GP25_HE,
    "underbarrel_gp25_smoke": UNDERBARREL_GP25_SMOKE,
    "underbarrel_rifle_grenade": UNDERBARREL_RIFLE_GRENADE,
}


@cache
def _load_default_launcher_table_cached(path_str: str) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(Path(path_str).read_text(encoding="utf-8")))


def default_game_launcher_table_doc(path: Path = DEFAULT_LAUNCHER_TABLE_PATH) -> dict[str, Any]:
    """Load the committed game ``launcher_table.json`` mapping without legacy simulator imports."""
    return _load_default_launcher_table_cached(str(path))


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


@cache
def _load_default_weapon_switch_cached(path_str: str) -> dict[str, Any]:
    return weapon_switch.load(Path(path_str))


def default_game_weapon_switch_doc(path: Path = DEFAULT_WEAPON_SWITCH_PATH) -> dict[str, Any]:
    """Load the committed game ``weapon_switch.json`` mapping via ``mapgen.sim.weapon_switch.load``."""
    return _load_default_weapon_switch_cached(str(path))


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


def _collect_str_tokens(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        return (raw,) if raw else ()
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return tuple(str(item) for item in raw if isinstance(item, str) and item)
    return ()


def _cocking_seconds_for(
    weapon_name: str | None,
    w_entry: Mapping[str, Any],
    cocking_map: Mapping[str, Any] | None,
    *,
    suffixes: Sequence[str] = (),
) -> float | None:
    """Return the cocking cycle duration (seconds) for a bolt-action or pump-action firearm."""
    if weapon_name is not None and isinstance(cocking_map, Mapping):
        entry = cocking_map.get(weapon_name)
        if isinstance(entry, Mapping):
            raw = weapon_timings.with_suffixes(entry, "", suffixes) if "" in entry else entry.get("")
            base = _safe_float(raw, 0.0)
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


def _seq_in_and_gap(seq: Mapping[str, Any] | None) -> tuple[float | None, float, list[float]]:
    if not isinstance(seq, Mapping):
        return None, 0.0, []
    raw_in = seq.get("in")
    entries: list[float] = []
    if isinstance(raw_in, Sequence) and not isinstance(raw_in, (str, bytes)):
        entries = [val for item in raw_in if (val := _safe_float(item, -1.0)) > 0.0]
    if not entries:
        return None, 0.0, []
    return entries[0], max(0.0, _safe_float(seq.get("gap"), 0.0)), entries


def _resolve_by_round_and_clip(
    weapon_name: str | None,
    vals: Mapping[str, Any],
    *,
    clip_size: int,
    single_round: bool,
    by_round_map: Mapping[str, Any] | None,
    ability_set: set[str],
    dry_entries: Sequence[float],
) -> dict[str, Any]:
    """Resolve round-by-round timing columns and speedloader/stripper-clip batching fields."""
    first_round = per_round = finish_t = interrupt_t = 0.0
    if single_round and weapon_name is not None and isinstance(by_round_map, Mapping):
        br = by_round_map.get(weapon_name)
        if isinstance(br, Mapping):
            first_round = max(0.0, _safe_float(br.get("first_round"), 0.0))
            per_round = max(0.0, _safe_float(br.get("per_round"), 0.0))
            finish_t = max(0.0, _safe_float(br.get("finish"), 0.0))
            interrupt_t = max(0.0, _safe_float(br.get("interrupt"), 0.0))

    clip_load = 0
    clip_whole = False
    clip_next = 0.0
    if single_round and ("speedreload" in ability_set or "stripperclip" in ability_set):
        clip_whole = "speedreload" not in ability_set
        dual_mag = (
            _safe_float(vals.get("dual_magazines"), 0.0) > 0.0
            or _safe_float(vals.get("ballistics/dual_magazines"), 0.0) > 0.0
        )
        clip_load = max(1, clip_size // (2 if (clip_whole and dual_mag) else 1))
        if clip_whole and len(dry_entries) > 1:
            clip_next = max(0.0, dry_entries[1] - dry_entries[0])

    return {
        "reload_first_round": first_round,
        "reload_per_round": per_round,
        "reload_finish": finish_t,
        "reload_interrupt": interrupt_t,
        "reload_clip_load": clip_load,
        "reload_clip_whole": clip_whole,
        "reload_clip_next": clip_next,
    }


def _resolve_reload_timings(
    weapon_name: str | None,
    vals: Mapping[str, Any],
    *,
    clip_size: int,
    single_round: bool,
    reload_speed: float,
    reloads_map: Mapping[str, Any] | None,
    by_round_map: Mapping[str, Any] | None,
    suffixes: Sequence[str],
    abilities: Collection[str],
) -> dict[str, Any]:
    """Resolve per-weapon magazine, low-ammo, round-by-round, and clip-batch reload timings."""
    fallback_tactical = max(0.1, _DEFAULT_TACTICAL_RELOAD / reload_speed)
    fallback_dry = max(0.1, _DEFAULT_DRY_RELOAD / reload_speed)

    raw_reloads = (
        reloads_map.get(weapon_name) if (weapon_name is not None and isinstance(reloads_map, Mapping)) else None
    )
    sequences = raw_reloads if isinstance(raw_reloads, Mapping) else {}
    ability_set = {str(a).lower() for a in abilities}
    eff_suffixes = list(suffixes)
    if single_round and "speedreload" in ability_set and "_SPEED" not in eff_suffixes and "_SPEED" in sequences:
        eff_suffixes.append("_SPEED")

    tac_seq = weapon_timings.reload_sequence(sequences, dry=False, suffixes=eff_suffixes) if sequences else None
    dry_seq = weapon_timings.reload_sequence(sequences, dry=True, suffixes=eff_suffixes) if sequences else None
    near_seq = (
        weapon_timings.reload_sequence(sequences, dry=False, low=True, suffixes=eff_suffixes) if sequences else None
    )

    tac_in, tac_gap, _ = _seq_in_and_gap(tac_seq)
    dry_in, dry_gap, dry_entries = _seq_in_and_gap(dry_seq)
    near_in, near_gap, _ = _seq_in_and_gap(near_seq)

    reload_tactical = tac_in if tac_in is not None else fallback_tactical
    reload_gap_tactical = tac_gap if tac_in is not None else 0.0
    if dry_in is not None:
        reload_dry, reload_gap_dry = dry_in, dry_gap
    elif tac_in is not None:
        reload_dry, reload_gap_dry = tac_in, tac_gap
    else:
        reload_dry, reload_gap_dry = fallback_dry, 0.0

    raw_low_cnt = _safe_float(vals.get("ballistics/lowammocount"), -1.0)
    if (
        not single_round
        and raw_low_cnt >= 0.0
        and near_in is not None
        and (near_in != reload_tactical or near_gap != reload_gap_tactical)
    ):
        low_ammo_count = min(round(raw_low_cnt), 32767)
        reload_low_ammo = near_in
        reload_gap_low_ammo = near_gap
    else:
        low_ammo_count = -1
        reload_low_ammo = reload_tactical
        reload_gap_low_ammo = reload_gap_tactical
    return {
        "reload_tactical": reload_tactical,
        "reload_gap_tactical": reload_gap_tactical,
        "reload_dry": reload_dry,
        "reload_gap_dry": reload_gap_dry,
        "reload_low_ammo_count": low_ammo_count,
        "reload_low_ammo": reload_low_ammo,
        "reload_gap_low_ammo": reload_gap_low_ammo,
        **_resolve_by_round_and_clip(
            weapon_name,
            vals,
            clip_size=clip_size,
            single_round=single_round,
            by_round_map=by_round_map,
            ability_set=ability_set,
            dry_entries=dry_entries,
        ),
    }


def _resolve_fire_interval(
    weapon_name: str | None,
    w_entry: Mapping[str, Any],
    vals: Mapping[str, Any],
    cocking_map: Mapping[str, Any] | None,
    *,
    suffixes: Sequence[str] = (),
) -> float | None:
    """Resolve shot-to-shot interval (seconds) from RPM, or ``fire_cycle`` plus cocking time."""
    rpm = _safe_float(vals.get("rounds_per_minute"), 0.0)
    if rpm > 0.0:
        return max(1.0 / 64.0, 60.0 / rpm)
    w_type = w_entry.get("type")
    if w_type is not None and w_type != "ballistic":
        return None
    fire_cycle = _safe_float(vals.get("fire_cycle"), 0.0)
    cocking = _cocking_seconds_for(weapon_name, w_entry, cocking_map, suffixes=suffixes)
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
    reloads_map: Mapping[str, Any] | None = None,
    by_round_map: Mapping[str, Any] | None = None,
    suffixes: Sequence[str] = (),
    abilities: Collection[str] = (),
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
    eff_suffixes = (
        *suffixes,
        *_collect_str_tokens(w_entry.get("act_suffix")),
        *_collect_str_tokens(w_entry.get("suffixes")),
    )
    eff_abilities = (
        *abilities,
        *_collect_str_tokens(w_entry.get("abilities")),
    )
    interval = _resolve_fire_interval(weapon_name, w_entry, vals, cocking_map, suffixes=eff_suffixes)
    if interval is None:
        return None
    cocking_sec = _cocking_seconds_for(weapon_name, w_entry, cocking_map, suffixes=eff_suffixes)
    raw_clip = _safe_float(vals.get("ammo_clip/clip_max_rounds"), _safe_float(ammo.get("magsize"), 30.0))
    clip_size = min(int(max(1, round(raw_clip))), 32767)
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
    single_round = _safe_float(vals.get("ballistics/singlereload"), 0.0) > 0.0
    reload_info = _resolve_reload_timings(
        weapon_name,
        vals,
        clip_size=clip_size,
        single_round=single_round,
        reload_speed=reload_speed,
        reloads_map=reloads_map,
        by_round_map=by_round_map,
        suffixes=eff_suffixes,
        abilities=eff_abilities,
    )
    return {
        "clip": clip_size,
        "interval": interval,
        **reload_info,
        "cocking_time": cocking_sec if cocking_sec is not None else 0.0,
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
        "single_round": single_round,
        "pellets": max(1.0, _safe_float(ammo.get("bulletcount"), 1.0)),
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


def _launcher_cell_float(section: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    raw = section.get(key)
    if isinstance(raw, Mapping):
        return _safe_float(raw.get("value"), default)
    return _safe_float(raw, default)


def _launcher_cell_bool(section: Mapping[str, Any], key: str, default: bool = False) -> bool:
    raw = section.get(key)
    if isinstance(raw, Mapping):
        raw = raw.get("value")
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return default
    return _safe_float(raw, 1.0 if default else 0.0) > 0.0


def _resolve_launcher_underbarrel_kind(row_name: str, carry: Mapping[str, Any]) -> int:
    if carry.get("kind") != "underbarrel":
        return UNDERBARREL_NONE
    upgrade = carry.get("upgrade")
    if isinstance(upgrade, str) and upgrade in _UNDERBARREL_UPGRADE_TO_KIND:
        return _UNDERBARREL_UPGRADE_TO_KIND[upgrade]
    lower = row_name.lower()
    if "gp25" in lower:
        return UNDERBARREL_GP25_SMOKE if "smoke" in lower else UNDERBARREL_GP25_HE
    if "m203" in lower or "ugl" in lower:
        return (
            UNDERBARREL_M203_SMOKE
            if "smoke" in lower
            else (UNDERBARREL_M203_INCID if "incid" in lower else UNDERBARREL_M203_HE)
        )
    return UNDERBARREL_RIFLE_GRENADE if "rifle_grenade" in lower else UNDERBARREL_NONE


def _resolve_launcher_ordnance_class(row_name: str, projectile: Mapping[str, Any], blast: Mapping[str, Any]) -> int:
    gravity = _launcher_cell_float(projectile, "gravity", 0.0)
    if gravity <= 0.0:
        return LAUNCHER_CLASS_ROCKET
    lower = row_name.lower()
    if "smoke" in lower:
        return LAUNCHER_CLASS_GL_40MM_SMOKE
    if "incid" in lower or "napalm" in lower or "areadamageamount" in blast:
        return LAUNCHER_CLASS_GL_40MM_INCID
    return LAUNCHER_CLASS_GL_40MM_HE


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _extract_launcher_row(
    row_name: str,
    entry: Mapping[str, Any],
    firearm_index: dict[str, int] | None,
    num_firearms: int,
) -> dict[str, Any]:
    """Parse one launcher row from ``launcher_table.json`` into scalar fields and optional host mask."""
    carry = _as_mapping(entry.get("carry"))
    rounds = _as_mapping(entry.get("rounds"))
    projectile = _as_mapping(entry.get("projectile"))
    blast = _as_mapping(entry.get("blast"))
    arming = _as_mapping(entry.get("arming"))
    timing = _as_mapping(entry.get("timing"))
    interim = _as_mapping(entry.get("interim"))

    raw_reload = timing.get("reload_time")
    is_single_use = (isinstance(raw_reload, Mapping) and bool(raw_reload.get("single_use"))) or (
        raw_reload is None and _launcher_cell_bool(rounds, "used_up", False)
    )
    start_spd = max(0.0, _launcher_cell_float(projectile, "rocketstartspeed", 0.0))
    sw_in = _launcher_cell_float(timing, "switch_time", _launcher_cell_float(interim, "switch_time", 1.0))
    rel_t = (
        0.0
        if is_single_use
        else _launcher_cell_float(timing, "reload_time", _launcher_cell_float(interim, "reload_time", 3.5))
    )

    mask_row: list[bool] | None = None
    if firearm_index is not None:
        mask_row = [False] * num_firearms
        raw_hosts = carry.get("hosts")
        if isinstance(raw_hosts, Sequence) and not isinstance(raw_hosts, (str, bytes)):
            for host_name in raw_hosts:
                idx = firearm_index.get(str(host_name))
                if idx is not None:
                    mask_row[idx] = True

    return {
        "carry_kind": LAUNCHER_CARRY_UNDERBARREL if carry.get("kind") == "underbarrel" else LAUNCHER_CARRY_SEPARATE,
        "underbarrel_kind": _resolve_launcher_underbarrel_kind(row_name, carry),
        "ordnance_class": _resolve_launcher_ordnance_class(row_name, projectile, blast),
        "single_use": is_single_use,
        "clip_rounds": min(int(max(1, round(_launcher_cell_float(rounds, "clip_rounds", 1.0)))), 32767),
        "clips_carried": min(int(max(0, round(_launcher_cell_float(rounds, "clips_carried", 0.0)))), 32767),
        "start_speed": start_spd,
        "top_speed": max(start_spd, _launcher_cell_float(projectile, "rockettopspeed", start_spd)),
        "gravity": max(0.0, _launcher_cell_float(projectile, "gravity", 0.0)),
        "arming_distance": max(0.0, _launcher_cell_float(arming, "distance", 0.0)),
        "arming_delay": max(0.0, _launcher_cell_float(arming, "delay", 0.0)),
        "blast_damage": max(0.0, _launcher_cell_float(blast, "detonatedamage", 0.0)),
        "blast_radius": max(0.0, _launcher_cell_float(blast, "detonatedamageradius", 0.0)),
        "switch_time": max(0.0, sw_in),
        "switch_out_time": max(0.0, _launcher_cell_float(timing, "switch_out_time", sw_in)),
        "reload_time": max(0.0, rel_t),
        "host_mask": mask_row,
    }


def build_launcher_tables(
    launcher_table_doc: Mapping[str, Any] | None,
    *,
    firearm_names: Sequence[str] | None = None,
) -> LauncherTables | None:
    """Convert a ``launcher_table`` JSON mapping into float32/int ``LauncherTables``."""
    if not launcher_table_doc:
        return None
    launchers = launcher_table_doc.get("launchers")
    if not isinstance(launchers, Mapping) or not launchers:
        return None

    firearm_index = {name: i for i, name in enumerate(firearm_names)} if firearm_names is not None else None
    num_firearms = len(firearm_names) if firearm_names is not None else 0
    rows = [
        _extract_launcher_row(row_name, entry, firearm_index, num_firearms)
        for row_name in sorted(launchers)
        if isinstance((entry := launchers[row_name]), Mapping)
    ]
    if not rows:
        return None

    host_weapon_mask = (
        jnp.asarray([r["host_mask"] for r in rows], dtype=jnp.bool_) if firearm_index is not None else None
    )
    return LauncherTables(
        carry_kind=jnp.asarray([r["carry_kind"] for r in rows], dtype=jnp.int8),
        underbarrel_kind=jnp.asarray([r["underbarrel_kind"] for r in rows], dtype=jnp.int8),
        ordnance_class=jnp.asarray([r["ordnance_class"] for r in rows], dtype=jnp.int8),
        single_use=jnp.asarray([r["single_use"] for r in rows], dtype=jnp.bool_),
        clip_rounds=jnp.asarray([r["clip_rounds"] for r in rows], dtype=jnp.int16),
        clips_carried=jnp.asarray([r["clips_carried"] for r in rows], dtype=jnp.int16),
        start_speed=jnp.asarray([r["start_speed"] for r in rows], dtype=jnp.float32),
        top_speed=jnp.asarray([r["top_speed"] for r in rows], dtype=jnp.float32),
        gravity=jnp.asarray([r["gravity"] for r in rows], dtype=jnp.float32),
        arming_distance=jnp.asarray([r["arming_distance"] for r in rows], dtype=jnp.float32),
        arming_delay=jnp.asarray([r["arming_delay"] for r in rows], dtype=jnp.float32),
        blast_damage=jnp.asarray([r["blast_damage"] for r in rows], dtype=jnp.float32),
        blast_radius=jnp.asarray([r["blast_radius"] for r in rows], dtype=jnp.float32),
        switch_time=jnp.asarray([r["switch_time"] for r in rows], dtype=jnp.float32),
        switch_out_time=jnp.asarray([r["switch_out_time"] for r in rows], dtype=jnp.float32),
        reload_time=jnp.asarray([r["reload_time"] for r in rows], dtype=jnp.float32),
        host_weapon_mask=host_weapon_mask,
    )


def _extract_switch_times(
    name: str,
    switch_weapons: Mapping[str, Any] | None,
) -> tuple[float, float, float, float, float]:
    """Return ``(put_away, draw, first_draw, put_away_empty, draw_empty)`` with ``weapon_switch.py`` fallbacks."""
    entry = switch_weapons.get(name.lower()) if isinstance(switch_weapons, Mapping) else None
    if not isinstance(entry, Mapping):
        return (0.0, _DEFAULT_DRAW_TIME, _DEFAULT_DRAW_TIME, 0.0, _DEFAULT_DRAW_TIME)
    draw = max(0.0, _safe_float(entry.get("draw"), _DEFAULT_DRAW_TIME))
    put_away = max(0.0, _safe_float(entry.get("put_away"), 0.0))
    first_draw = max(0.0, _safe_float(entry.get("first_draw"), draw))
    put_away_empty = max(0.0, _safe_float(entry.get("put_away_empty"), put_away))
    draw_empty = max(0.0, _safe_float(entry.get("draw_empty"), draw))
    return (put_away, draw, first_draw, put_away_empty, draw_empty)


def _resolve_melee_switch_times(
    weapon_stats_doc: Mapping[str, Any],
    switch_weapons: Mapping[str, Any] | None,
    weapon_slot_map: Mapping[str, Any] | None,
) -> tuple[float | None, float | None]:
    """Return ``(melee_put_away, melee_draw)`` for the theater's combat melee weapon if in ``switch_weapons``."""
    if not isinstance(switch_weapons, Mapping):
        return (None, None)
    weapons = weapon_stats_doc.get("weapons")
    if not isinstance(weapons, Mapping):
        return (None, None)
    candidates: list[tuple[int, float, float, str]] = []
    for name in sorted(weapons):
        entry = weapons[name]
        if not isinstance(entry, Mapping):
            continue
        is_melee = entry.get("type") == "melee" or entry.get("class") == "melee"
        if not is_melee and isinstance(weapon_slot_map, Mapping):
            slot_entry = weapon_slot_map.get(name)
            is_melee = isinstance(slot_entry, Mapping) and slot_entry.get("slot") == "melee"
        if not is_melee:
            continue
        vals = entry.get("values")
        if not isinstance(vals, Mapping) or "melee/meleedamage" not in vals or "melee/meleerange" not in vals:
            continue
        sounds = entry.get("sounds")
        is_knife_sound = int(isinstance(sounds, Mapping) and sounds.get("shot_single") == "weapon_knife.single")
        dmg = _safe_float(vals.get("melee/meleedamage"), 0.0)
        bonus = _safe_float(vals.get("melee/meleedamagebehindbonus"), 0.0)
        candidates.append((is_knife_sound, dmg, bonus, name))
    if not candidates:
        return (None, None)
    _, _, _, best_name = max(candidates, key=lambda c: (c[0], c[1], c[2]))
    sw_entry = switch_weapons.get(best_name.lower())
    if not isinstance(sw_entry, Mapping):
        return (None, None)
    put_away = max(0.0, _safe_float(sw_entry.get("put_away"), 0.0))
    draw = max(0.0, _safe_float(sw_entry.get("draw"), _DEFAULT_DRAW_TIME))
    return (put_away, draw)


def _build_ballistics_from_weapon_stats(
    weapon_stats_doc: Mapping[str, Any] | None,
    *,
    weapon_timings_doc: Mapping[str, Any] | None = None,
    launcher_table_doc: Mapping[str, Any] | None = None,
    weapon_switch_doc: Mapping[str, Any] | None = None,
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
    raw_reloads = resolved_timings.get("reloads") if isinstance(resolved_timings, Mapping) else None
    reloads_map = raw_reloads if isinstance(raw_reloads, Mapping) else None
    raw_by_round = resolved_timings.get("by_round") if isinstance(resolved_timings, Mapping) else None
    by_round_map = raw_by_round if isinstance(raw_by_round, Mapping) else None

    resolved_switch = weapon_switch_doc
    if resolved_switch is None and DEFAULT_WEAPON_SWITCH_PATH.is_file():
        resolved_switch = default_game_weapon_switch_doc()
    raw_switch_weapons = resolved_switch.get("weapons") if isinstance(resolved_switch, Mapping) else None
    switch_weapons = raw_switch_weapons if isinstance(raw_switch_weapons, Mapping) else None
    coop_bot_draw_rate = max(
        1e-6,
        _safe_float(
            resolved_switch.get("coop_bot_draw_rate") if isinstance(resolved_switch, Mapping) else None,
            BOT_DRAW_RATE,
        ),
    )

    weapon_slot_map = weapon_slots.load().get("weapons", {})
    named_rows = [
        (name, row)
        for name in sorted(weapons)
        if isinstance((entry := weapons[name]), Mapping)
        and (
            row := extract_weapon_row(
                entry,
                ammo_map,
                weapon_name=name,
                cocking_map=cocking_map,
                reloads_map=reloads_map,
                by_round_map=by_round_map,
            )
        )
        is not None
    ]
    if not named_rows:
        return default_ballistics_tables()

    rows = [row for _, row in named_rows]
    switch_tuples = [_extract_switch_times(name, switch_weapons) for name, _ in named_rows]
    melee_put_away, melee_draw = _resolve_melee_switch_times(weapon_stats_doc, switch_weapons, weapon_slot_map)
    sec_indices = [
        i
        for i, (name, _) in enumerate(named_rows)
        if isinstance(weapon_slot_map, Mapping)
        and isinstance(slot_entry := weapon_slot_map.get(name), Mapping)
        and slot_entry.get("slot") == "secondary"
    ]
    secondary_weapon_ids = jnp.asarray(sec_indices, dtype=jnp.int32) if sec_indices else None

    resolved_launchers = launcher_table_doc
    if resolved_launchers is None and DEFAULT_LAUNCHER_TABLE_PATH.is_file():
        resolved_launchers = default_game_launcher_table_doc()
    launcher_tables = build_launcher_tables(
        resolved_launchers,
        firearm_names=[name for name, _ in named_rows],
    )

    melee_dmg, melee_behind, melee_rng, has_melee = resolve_theater_melee_stats(weapon_stats_doc)
    n = len(rows)
    return BallisticsTables(
        clip_size=jnp.asarray([r["clip"] for r in rows], dtype=jnp.int16),
        fire_interval=jnp.asarray([r["interval"] for r in rows], dtype=jnp.float32),
        reload_time_tactical=jnp.asarray([r["reload_tactical"] for r in rows], dtype=jnp.float32),
        reload_time_dry=jnp.asarray([r["reload_dry"] for r in rows], dtype=jnp.float32),
        draw_time=jnp.asarray([t[1] for t in switch_tuples], dtype=jnp.float32),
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
        launcher_tables=launcher_tables,
        pellets=jnp.asarray([r["pellets"] for r in rows], dtype=jnp.float32),
        melee_damage=jnp.asarray(melee_dmg, dtype=jnp.float32),
        melee_behind_bonus=jnp.asarray(melee_behind, dtype=jnp.float32),
        melee_range=jnp.asarray(melee_rng, dtype=jnp.float32),
        has_melee=jnp.asarray(has_melee, dtype=jnp.bool_),
        put_away_time=jnp.asarray([t[0] for t in switch_tuples], dtype=jnp.float32),
        first_draw_time=jnp.asarray([t[2] for t in switch_tuples], dtype=jnp.float32),
        put_away_empty_time=jnp.asarray([t[3] for t in switch_tuples], dtype=jnp.float32),
        draw_empty_time=jnp.asarray([t[4] for t in switch_tuples], dtype=jnp.float32),
        coop_bot_draw_rate=jnp.asarray(coop_bot_draw_rate, dtype=jnp.float32),
        melee_put_away_time=(None if melee_put_away is None else jnp.asarray(melee_put_away, dtype=jnp.float32)),
        melee_draw_time=(None if melee_draw is None else jnp.asarray(melee_draw, dtype=jnp.float32)),
        reload_fire_gap_tactical=jnp.asarray([r["reload_gap_tactical"] for r in rows], dtype=jnp.float32),
        reload_fire_gap_dry=jnp.asarray([r["reload_gap_dry"] for r in rows], dtype=jnp.float32),
        reload_low_ammo_count=jnp.asarray([r["reload_low_ammo_count"] for r in rows], dtype=jnp.int16),
        reload_time_low_ammo=jnp.asarray([r["reload_low_ammo"] for r in rows], dtype=jnp.float32),
        reload_fire_gap_low_ammo=jnp.asarray([r["reload_gap_low_ammo"] for r in rows], dtype=jnp.float32),
        reload_first_round=jnp.asarray([r["reload_first_round"] for r in rows], dtype=jnp.float32),
        reload_per_round=jnp.asarray([r["reload_per_round"] for r in rows], dtype=jnp.float32),
        reload_finish=jnp.asarray([r["reload_finish"] for r in rows], dtype=jnp.float32),
        reload_interrupt=jnp.asarray([r["reload_interrupt"] for r in rows], dtype=jnp.float32),
        reload_clip_load=jnp.asarray([r["reload_clip_load"] for r in rows], dtype=jnp.int16),
        reload_clip_whole=jnp.asarray([r["reload_clip_whole"] for r in rows], dtype=jnp.bool_),
        reload_clip_next=jnp.asarray([r["reload_clip_next"] for r in rows], dtype=jnp.float32),
        cocking_time=jnp.asarray([r["cocking_time"] for r in rows], dtype=jnp.float32),
    )
