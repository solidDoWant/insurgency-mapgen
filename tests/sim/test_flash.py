"""The measured flash strength curve."""

from __future__ import annotations

import json
from pathlib import Path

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
    assert duration == pytest.approx(7.9998)
    assert flash_strength(200.0, 0.0, True, duration) == 0.0
    assert flash_strength(200.0, 0.0, True, duration / 2) == pytest.approx(0.5)
    assert flash_strength(200.0, 0.0, True, duration - 0.01) > 0.0


def test_values_are_interpolated_between_measured_rows() -> None:
    # Halfway between the 200 and 600 unit rows at 0 degrees.
    assert flash_duration(400.0, 0.0, True) == pytest.approx((7.9998 + 6.8571) / 2)
    # Halfway between the 90 and 180 degree rows at 200 units.
    assert flash_strength(200.0, 135.0, True, 0.0) == pytest.approx((240 + 180) / 2 / 255)


def test_values_come_from_the_golden_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    golden = json.loads(flash.GOLDEN_FILE.read_text(encoding="utf-8"))
    for row in golden["values"]:
        if row["name"].startswith("flash.clear.") and row["name"].endswith(".alpha"):
            row["expected"] = 51.0
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(golden), encoding="utf-8")
    monkeypatch.setattr(flash, "GOLDEN_FILE", path)
    flash._grids.cache_clear()
    try:
        assert flash_strength(200.0, 0.0, True, 0.0) == pytest.approx(0.2)
    finally:
        monkeypatch.undo()
        flash._grids.cache_clear()
