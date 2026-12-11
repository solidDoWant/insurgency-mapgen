"""The aim-range check: each mode's spread as an angle plus an offset that falls with the distance."""

from __future__ import annotations

import math
from typing import Any

import pytest

from mapgen.build.aim_range_check import check

DISTANCES = (250.0, 500.0, 1000.0, 2000.0, 3000.0)
AIM_STD = 0.5


def _spread(angle: float, offset: float, distance: float) -> float:
    """The residual deviation of a mode with ``angle`` degrees of spread and ``offset`` units off."""
    return math.hypot(angle, math.degrees(offset / distance))


def _groups(band: float, yaw: tuple[float, float], pitch: tuple[float, float]) -> list[dict[str, object]]:
    groups: list[dict[str, object]] = []
    for distance in DISTANCES:
        axes: dict[str, object] = {}
        for name, (angle, offset) in (("yaw", yaw), ("pitch", pitch)):
            residual = _spread(angle, offset, distance)
            axes[name] = {"residual_std": residual, "measured_std": math.hypot(AIM_STD, residual)}
        groups.append(
            {
                "weapon": "weapon_m4a1",
                "distance": distance,
                "stance": "stand",
                "speed_band": {"min": band, "max": band + 25.0},
                "sights": False,
                "shots": 60,
                "aim_std": AIM_STD,
                **axes,
            }
        )
    return groups


def _document(*groups: list[dict[str, object]]) -> dict[str, object]:
    return {"groups": [g for gs in groups for g in gs], "planned_distances": list(DISTANCES)}


def _spreads(verdict: dict[str, Any]) -> dict[tuple[float, str], dict[str, Any]]:
    return {(s["speed_band"], s["axis"]): s for s in verdict["spreads"]}


def test_a_moving_mode_s_spread_is_the_angle_without_the_offset_that_falls_with_distance() -> None:
    still = _groups(0.0, yaw=(0.08, 0.0), pitch=(0.09, 0.0))
    running = _groups(100.0, yaw=(0.1, 2.0), pitch=(0.09, 0.5))
    verdict = check(_document(still, running))
    spreads = _spreads(verdict)
    assert spreads[(100.0, "yaw")]["angle"] == pytest.approx(0.1, abs=1e-4)
    assert spreads[(100.0, "yaw")]["offset"] == pytest.approx(2.0, abs=1e-3)
    assert spreads[(100.0, "pitch")]["angle"] == pytest.approx(0.09, abs=1e-4)
    assert spreads[(100.0, "pitch")]["offset"] == pytest.approx(0.5, abs=1e-3)
    assert spreads[(0.0, "yaw")]["angle"] == pytest.approx(0.08, abs=1e-4)
    assert spreads[(0.0, "yaw")]["offset"] == 0.0


def test_a_spread_with_an_offset_passes_at_every_distance() -> None:
    # Two units off is 0.46 degrees at 250 and 0.04 at 3000: no single angle fits every distance.
    verdict: dict[str, Any] = check(_document(_groups(100.0, yaw=(0.1, 2.0), pitch=(0.09, 0.0))))
    assert verdict["pass"] is True
    residual = [r for r in verdict["rows"] if r["check"] == "residual" and r["axis"] == "yaw"]
    assert [r["expected"] for r in residual] == [round(_spread(0.1, 2.0, d), 4) for d in DISTANCES]


def test_the_moving_fraction_is_read_from_the_angle_only() -> None:
    still = _groups(0.0, yaw=(0.08, 0.0), pitch=(0.09, 0.0))
    running = _groups(100.0, yaw=(0.1, 2.0), pitch=(0.09, 0.0))
    spreads = _spreads(check(_document(still, running)))
    assert spreads[(100.0, "yaw")]["still_fraction"] == pytest.approx(1.25, abs=1e-3)
    assert spreads[(100.0, "pitch")]["still_fraction"] == pytest.approx(1.0, abs=1e-3)
    assert spreads[(0.0, "yaw")]["still_fraction"] is None


def test_a_spread_that_grows_with_distance_still_fails() -> None:
    groups = _groups(0.0, yaw=(0.1, 0.0), pitch=(0.1, 0.0))
    far = groups[-1]["yaw"]
    assert isinstance(far, dict)
    far["residual_std"] = 0.3
    verdict = check(_document(groups))
    assert verdict["pass"] is False


def test_each_suppression_level_gets_its_own_angle_and_still_fraction() -> None:
    still = _groups(0.0, yaw=(0.08, 0.0), pitch=(0.09, 0.0))
    still_held = _groups(0.0, yaw=(0.16, 0.0), pitch=(0.09, 0.0))
    running_held = _groups(100.0, yaw=(0.2, 2.0), pitch=(0.09, 0.0))
    for group in still_held + running_held:
        group["suppression_level"] = 50.0
    verdict: dict[str, Any] = check(_document(still, still_held, running_held))
    held = {s["speed_band"]: s for s in verdict["spreads"] if s.get("suppression_level") == 50.0 and s["axis"] == "yaw"}
    assert held[0.0]["angle"] == pytest.approx(0.16, abs=1e-4)
    assert held[100.0]["angle"] == pytest.approx(0.2, abs=1e-4)
    assert held[100.0]["still_fraction"] == pytest.approx(1.25, abs=1e-3)
