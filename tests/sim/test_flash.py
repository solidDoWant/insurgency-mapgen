"""The flash rule against the measured flashes."""

from __future__ import annotations

import json

import pytest

from mapgen.sim import flash
from mapgen.sim.flash import FLASH_RADIUS, flash_duration, flash_strength


def test_facing_flash_is_longer_and_stronger_than_side_or_back() -> None:
    face = flash_strength(200.0, 0.0, True, 0.0)
    side = flash_strength(200.0, 90.0, True, 0.0)
    back = flash_strength(200.0, 180.0, True, 0.0)
    assert face > side > back
    assert flash_duration(200.0, 0.0, True) > flash_duration(200.0, 90.0, True) > flash_duration(200.0, 180.0, True)


def test_facing_away_is_weaker_but_not_zero() -> None:
    back = flash_strength(200.0, 180.0, True, 0.0)
    assert back == pytest.approx(180 / 255)
    assert flash_strength(200.0, 180.0, True, 1.0) > 0.0


def test_no_line_of_sight_is_zero() -> None:
    assert flash_strength(200.0, 0.0, False, 0.0) == 0.0


def test_beyond_radius_is_zero() -> None:
    assert flash_strength(FLASH_RADIUS, 0.0, True, 0.0) > 0.0
    assert flash_strength(FLASH_RADIUS + 1.0, 0.0, True, 0.0) == 0.0


def test_fade_reaches_zero_at_the_measured_duration() -> None:
    duration = flash_duration(200.0, 0.0, True)
    assert duration == pytest.approx(8.0)
    assert flash_strength(200.0, 0.0, True, duration) == 0.0
    assert flash_strength(200.0, 0.0, True, duration / 2) == pytest.approx(0.5)
    assert flash_strength(200.0, 0.0, True, duration - 0.01) > 0.0


def _golden() -> dict[tuple[float, float, str], float]:
    """The measured flashes in clear sight, by distance, angle and field."""
    rows = {}
    for row in json.loads(flash.GOLDEN_FILE.read_text(encoding="utf-8"))["values"]:
        parts = str(row["name"]).split(".")
        if parts[:2] == ["flash", "clear"]:
            rows[float(parts[2]), float(parts[4]), parts[6]] = float(row["expected"])
    return rows


def test_every_measured_flash_fits_the_rule() -> None:
    golden = _golden()
    assert len(golden) == 24
    for (distance, angle, field), expected in golden.items():
        if field == "duration":
            assert flash_duration(distance, angle, True) == pytest.approx(expected, abs=0.05)
        else:
            assert 255.0 * flash_strength(distance, angle, True, 0.0) == pytest.approx(expected, abs=1.0)


@pytest.mark.parametrize("left_out", [200.0, 600.0, 1200.0])
def test_a_line_through_two_measured_distances_gives_the_third_and_the_rule(left_out: float) -> None:
    golden = _golden()
    near, far = sorted({200.0, 600.0, 1200.0} - {left_out})
    slope = (golden[far, 0.0, "duration"] - golden[near, 0.0, "duration"]) / (far - near)
    for distance in (left_out, 0.0, 1500.0):
        fitted = golden[near, 0.0, "duration"] + slope * (distance - near)
        assert flash_duration(distance, 0.0, True) == pytest.approx(fitted, abs=0.01)
    assert golden[left_out, 0.0, "duration"] == pytest.approx(flash_duration(left_out, 0.0, True), abs=0.01)


def test_the_side_of_the_view_counts_in_three_steps() -> None:
    front = flash_duration(200.0, 0.0, True)
    shares = [flash_duration(200.0, angle, True) / front for angle in (59.0, -59.0, 61.0, 119.0, 121.0, 180.0)]
    assert shares == pytest.approx([1.0, 1.0, 0.75, 0.75, 0.6, 0.6])
