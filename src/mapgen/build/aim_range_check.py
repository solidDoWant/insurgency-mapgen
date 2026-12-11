"""Judging the aim-distance test: does the engine spread the shots as the brain's aim rule says?

The engine check draws the aim offsets of each wall distance with the brain's rule and the plugin fires
one shot through each (``mapgen.build.engine_check``). ``aim_range.json`` gives, for each weapon and
distance and on each axis, the shot count, the standard deviation of the measured angle
(``measured_std``) and of the measured angle less the drawn offset (``residual_std``), and the rule's
standard deviation ``aim_std``. A shot's angle is the drawn offset plus the weapon's own spread, so:

- (a) at each distance, ``residual_std`` is the weapon's spread, the same angle at every distance. The
  weapon's spread on an axis is the pooled residual deviation of all its distances, taken apart for each
  stance, speed band and sights (a mode), as each mode spreads by its own angle.
- (b) at each distance, ``measured_std`` is ``sqrt(aim_std**2 + weapon**2)``.

Each comparison holds when the deviation lies inside a chi-square bound for its shot count: with ``n``
shots of a normal error of deviation ``s``, ``n * std**2 / s**2`` (``std`` the population deviation the
reader gives) follows a chi-square law with ``n - 1`` degrees of freedom. The bounds are a 95% interval
for the whole document, split evenly over its comparisons (Bonferroni), so a correct engine fails the
gate at most 5% of the time however many walls and axes it has. The quantiles use the Wilson-Hilferty
approximation, within about 1% of the exact ones from 30 degrees of freedom up.

A planned distance with fewer than ``MIN_SHOTS`` shots on its wall has no data and fails. The module
uses only the standard library, as the engine gate does.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from statistics import NormalDist

CONFIDENCE = 0.95
MIN_SHOTS = 30
AXES = ("yaw", "pitch")
DECIMALS = 4


def chi_square_quantile(p: float, freedom: int) -> float:
    """The ``p`` quantile of a chi-square law with ``freedom`` degrees of freedom (Wilson-Hilferty)."""
    z = NormalDist().inv_cdf(p)
    k = float(freedom)
    return k * (1.0 - 2.0 / (9.0 * k) + z * math.sqrt(2.0 / (9.0 * k))) ** 3


def std_bounds(expected: float, shots: int, alpha: float) -> tuple[float, float]:
    """The interval the population deviation of ``shots`` normal draws of deviation ``expected`` falls
    in with probability ``1 - alpha``."""
    low = chi_square_quantile(alpha / 2.0, shots - 1)
    high = chi_square_quantile(1.0 - alpha / 2.0, shots - 1)
    return expected * math.sqrt(max(low, 0.0) / shots), expected * math.sqrt(high / shots)


def _number(row: Mapping[str, object], key: str) -> float:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"aim_range: {key} is not a number")
    return float(value)


def _axis(row: Mapping[str, object], axis: str, key: str) -> float:
    values = row.get(axis)
    if not isinstance(values, Mapping):
        raise ValueError(f"aim_range: {axis} is not an object")
    return _number(values, key)


_Mode = tuple[str, str | None, float | None, bool | None, float | None]


def _mode(group: Mapping[str, object]) -> _Mode:
    """The weapon, stance, lower end of the speed band, sights and held suppression level of a group.

    A reader older than the ``aim_range_mode`` line writes groups without these keys: the build service
    runs the deployed reader, so a branch's check can get such a document. All the shots of a weapon then
    make one mode, with None for the stance, speed band and sights. A group held at no suppression level
    has None for the level.
    """
    weapon = str(group.get("weapon"))
    if not any(key in group for key in ("stance", "speed_band", "sights")):
        return weapon, None, None, None, None
    band = group.get("speed_band")
    if not isinstance(band, Mapping):
        raise ValueError("aim_range: speed_band is not an object")
    sights = group.get("sights")
    if not isinstance(sights, bool):
        raise ValueError("aim_range: sights is not true or false")
    level = _number(group, "suppression_level") if "suppression_level" in group else None
    return weapon, str(group.get("stance")), _number(band, "min"), sights, level


def _mode_order(mode: _Mode) -> tuple[str, str, float, bool, float]:
    weapon, stance, band, sights, level = mode
    return weapon, stance or "", -1.0 if band is None else band, bool(sights), -1.0 if level is None else level


def check(document: Mapping[str, object]) -> dict[str, object]:
    """The verdict on an ``aim_range.json``: one row per weapon, mode, distance and axis, and ``pass``.

    ``data`` is False when a planned distance has no group of at least ``MIN_SHOTS`` shots.
    """
    groups = document.get("groups")
    planned = document.get("planned_distances")
    if not isinstance(groups, list) or not all(isinstance(g, Mapping) for g in groups):
        raise ValueError("aim_range: groups is not a list of objects")
    if not isinstance(planned, list):
        raise ValueError("aim_range: planned_distances is not a list")
    usable = [g for g in groups if _number(g, "shots") >= MIN_SHOTS]
    covered = {_number(g, "distance") for g in usable}
    missing = sorted(float(d) for d in planned if float(d) not in covered)
    data = bool(usable) and not missing
    modes = sorted({_mode(g) for g in usable}, key=_mode_order)
    comparisons = 2 * len(AXES) * len(usable)
    alpha = (1.0 - CONFIDENCE) / max(comparisons, 1)
    rows: list[dict[str, object]] = []
    for mode in modes:
        weapon, stance, band, sights, level = mode
        own = sorted((g for g in usable if _mode(g) == mode), key=lambda g: _number(g, "distance"))
        total = sum(_number(g, "shots") for g in own)
        for axis in AXES:
            spread = math.sqrt(sum(_number(g, "shots") * _axis(g, axis, "residual_std") ** 2 for g in own) / total)
            for group in own:
                shots = int(_number(group, "shots"))
                combined = math.hypot(_number(group, "aim_std"), spread)
                for name, actual, expected in (
                    ("residual", _axis(group, axis, "residual_std"), spread),
                    ("measured", _axis(group, axis, "measured_std"), combined),
                ):
                    low, high = std_bounds(expected, shots, alpha)
                    row: dict[str, object] = {
                        "weapon": weapon,
                        "stance": stance,
                        "speed_band": band,
                        "sights": sights,
                        "distance": _number(group, "distance"),
                        "axis": axis,
                        "check": name,
                        "shots": shots,
                        "actual": actual,
                        "expected": round(expected, DECIMALS) + 0.0,
                        "low": round(low, DECIMALS) + 0.0,
                        "high": round(high, DECIMALS) + 0.0,
                        "ok": low <= actual <= high,
                    }
                    if level is not None:
                        row["suppression_level"] = level
                    rows.append(row)
    return {
        "data": data,
        "missing": missing,
        "alpha": alpha,
        "pass": data and all(row["ok"] for row in rows),
        "rows": rows,
    }
