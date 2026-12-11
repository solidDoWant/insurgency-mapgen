"""The strength of a flashbang on a player: the measured curve of the flash model.

The strength at the blast and the duration come from the ``flash.<sight>.<distance>.<angle>.<alpha|duration>``
rows of ``tests/fixtures/engine_golden.json`` and are interpolated bilinearly in distance and angle. Distances
outside the measured range keep the nearest row's value up to ``FLASH_RADIUS``; beyond it, and without line of
sight, the flash is 0.

The fade after the blast is an assumption: a straight line from the blast strength to 0 over the duration. The
static reading of the game found no fade shape.
"""

from __future__ import annotations

import bisect
import json
from functools import cache
from pathlib import Path
from typing import Any, Final

# An installed package carries the file next to this module; a source checkout reads the fixture itself.
_PACKAGED_GOLDEN: Final = Path(__file__).resolve().with_name("engine_golden.json")
GOLDEN_FILE: Final = (
    _PACKAGED_GOLDEN
    if _PACKAGED_GOLDEN.is_file()
    else Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "engine_golden.json"
)

# Units from the blast beyond which a flashbang does nothing.
FLASH_RADIUS: Final = 1500.0

# The game's largest flash alpha.
MAX_ALPHA: Final = 255.0

_Grid = tuple[tuple[float, ...], tuple[float, ...], dict[tuple[float, float], float]]


@cache
def _grids() -> tuple[_Grid, _Grid]:
    """The clear-sight alpha grid and duration grid, read from the golden rows."""
    values = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))["values"]
    cells: dict[str, dict[tuple[float, float], float]] = {"alpha": {}, "duration": {}}
    for row in values:
        parts = str(row["name"]).split(".")
        # flash.<sight>.<distance>.<distance decimals>.<angle>.<angle decimals>.<field>
        if len(parts) != 7 or parts[0] != "flash" or parts[1] != "clear":
            continue
        distance = float(f"{parts[2]}.{parts[3]}")
        angle = float(f"{parts[4]}.{parts[5]}")
        cells[parts[6]][(distance, angle)] = float(row["expected"])
    grids = []
    for field in ("alpha", "duration"):
        cell = cells[field]
        if not cell:
            raise ValueError(f"no flash.clear rows for {field} in {GOLDEN_FILE}")
        grids.append(
            (
                tuple(sorted({d for d, _ in cell})),
                tuple(sorted({a for _, a in cell})),
                cell,
            )
        )
    return grids[0], grids[1]


def _bracket(axis: tuple[float, ...], x: float) -> tuple[float, float, float]:
    """The two axis points around ``x`` and the weight of the upper one; ``x`` is clamped to the axis."""
    if x <= axis[0]:
        return axis[0], axis[0], 0.0
    if x >= axis[-1]:
        return axis[-1], axis[-1], 0.0
    i = bisect.bisect_right(axis, x)
    low, high = axis[i - 1], axis[i]
    return low, high, (x - low) / (high - low)


def _bilinear(grid: _Grid, distance: float, angle: float) -> float:
    distances, angles, cell = grid
    d0, d1, wd = _bracket(distances, distance)
    a0, a1, wa = _bracket(angles, angle)
    near = cell[(d0, a0)] * (1 - wa) + cell[(d0, a1)] * wa
    far = cell[(d1, a0)] * (1 - wa) + cell[(d1, a1)] * wa
    return near * (1 - wd) + far * wd


def flash_duration(distance: float, angle: float, sight: bool) -> float:
    """Seconds a flash lasts on a player ``distance`` units from the blast, ``angle`` degrees off its view."""
    if not sight or distance > FLASH_RADIUS:
        return 0.0
    return _bilinear(_grids()[1], distance, abs(angle))


def flash_strength(distance: float, angle: float, sight: bool, t: float) -> float:
    """The flash strength, 0 to 1, ``t`` seconds after the blast.

    ``angle`` is degrees off the player's view (0 faces the blast, 180 faces away); ``sight`` is whether the blast
    sees the player's eye.
    """
    duration = flash_duration(distance, angle, sight)
    if duration <= 0.0 or t < 0.0 or t >= duration:
        return 0.0
    alpha = _bilinear(_grids()[0], distance, abs(angle))
    return alpha / MAX_ALPHA * (1.0 - t / duration)


def flash_grids() -> tuple[
    tuple[float, ...], tuple[float, ...], tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]
]:
    """The measured distances, the angles, and the alpha / `MAX_ALPHA` and duration grids (distance x angle)."""
    alpha, duration = _grids()
    distances, angles = alpha[0], alpha[1]
    strength = tuple(tuple(alpha[2][(d, a)] / MAX_ALPHA for a in angles) for d in distances)
    seconds = tuple(tuple(duration[2][(d, a)] for a in angles) for d in distances)
    return distances, angles, strength, seconds


def _axis_weights(xp: Any, axis: Any, x: Any) -> tuple[Any, Any, Any]:
    """For each value of ``x``: the indices of the axis points around it and the weight of the upper one."""
    upper = xp.clip(xp.searchsorted(axis, x, side="right"), 1, axis.shape[0] - 1)
    lower = upper - 1
    span = xp.maximum(axis[upper] - axis[lower], 1e-9)
    weight = xp.clip((x - axis[lower]) / span, 0.0, 1.0)
    return lower, upper, weight


def flash_peaks(xp: Any, distance: Any, angle: Any, sight: Any) -> tuple[Any, Any]:
    """The strength at the blast and the duration in seconds, as `flash_strength` and `flash_duration` give them,
    for arrays of distances, angles (degrees) and sight. `xp` is `numpy` or `jax.numpy`."""
    distances, angles, strength, seconds = flash_grids()
    d_axis = xp.asarray(distances, xp.float32)
    a_axis = xp.asarray(angles, xp.float32)
    d0, d1, wd = _axis_weights(xp, d_axis, distance)
    a0, a1, wa = _axis_weights(xp, a_axis, xp.abs(angle))
    on = sight & (distance <= FLASH_RADIUS)

    def bilinear(grid: Any) -> Any:
        near = grid[d0, a0] * (1 - wa) + grid[d0, a1] * wa
        far = grid[d1, a0] * (1 - wa) + grid[d1, a1] * wa
        return xp.where(on, near * (1 - wd) + far * wd, 0.0)

    return bilinear(xp.asarray(strength, xp.float32)), bilinear(xp.asarray(seconds, xp.float32))
