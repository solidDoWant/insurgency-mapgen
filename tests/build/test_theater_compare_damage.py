"""Comparing measured health lost per bullet with the theater's damage curve and hit group factors."""

from __future__ import annotations

import pytest

from mapgen.build.theater_compare import compare, engine_damage, failure_lines


def _values(items: dict[str, float]) -> dict[str, object]:
    return {k: {"file": "f", "key": "k", "value": v} for k, v in items.items()}


def _theater(armour_chest: float | None = 0.4, ammo_chest: float | None = 1.0) -> dict[str, object]:
    ammo = {"damage/10": 40, "damage/1010": 20, "damagehitgroups/hitgroup_head": 1.0}
    if ammo_chest is not None:
        ammo["damagehitgroups/hitgroup_chest"] = ammo_chest
    gear = {"damagehitgroups/hitgroup_head": 1.0}
    if armour_chest is not None:
        gear["damagehitgroups/hitgroup_chest"] = armour_chest
    return {
        "records": {
            "weapons": [],
            "ammo": [{"name": "ball", "values": _values(ammo)}],
            "player_gear": [{"name": "vest", "values": _values(gear)}],
        },
        "player": {
            "values": _values(
                {"damage/damagehitgroups/hitgroup_chest": 2.0, "damage/damagehitgroups/hitgroup_head": 3.0}
            )
        },
    }


def _row(lost: float | None, group: str = "chest", distance: float = 510, armour: str = "none") -> dict[str, object]:
    return {
        "weapon": "weapon_x",
        "ammo": "ball",
        "armour": armour,
        "hitgroup": group,
        "distance": distance,
        "tries": 3,
        "mismatches": 0,
        "lost": lost,
    }


def _result(theater: dict[str, object], row: dict[str, object]) -> dict[str, object]:
    report = compare(theater, {"damage": [row]})
    rows = report["rows"]
    assert isinstance(rows, list)
    assert len(rows) == 1
    return dict(rows[0])


def test_a_loss_equal_to_curve_times_both_factors_passes() -> None:
    # Curve at 510 is 30 (halfway), chest: ammo 1.0 x player 2.0 = 60.
    out = _result(_theater(), _row(60.0))
    assert (out["result"], out["theater"]) == ("ok", 60.0)
    assert compare(_theater(), {"damage": [_row(60.0)]})["pass"] is True


@pytest.mark.parametrize(("lost", "result"), [(61.0, "ok"), (59.0, "ok"), (61.5, "mismatch"), (58.5, "mismatch")])
def test_a_loss_is_checked_within_one_health_point(lost: float, result: str) -> None:
    assert _result(_theater(), _row(lost))["result"] == result


@pytest.mark.parametrize(("lost", "result"), [(60.0, "ok"), (58.0, "ok"), (61.0, "mismatch"), (57.9, "mismatch")])
def test_a_loss_is_checked_against_the_whole_number_the_engine_reports(lost: float, result: str) -> None:
    # Curve at 535.5 is 29.49, chest 2.0: 58.98, which the engine reports as 59.
    out = _result(_theater(), _row(lost, distance=535.5))
    assert out["theater"] == pytest.approx(58.98)
    assert out["result"] == result


@pytest.mark.parametrize(("damage", "whole"), [(68.98, 69), (68.5, 69), (68.49, 68), (0.4, 0), (100.0, 100)])
def test_the_engine_rounds_damage_half_up(damage: float, whole: int) -> None:
    assert engine_damage(damage) == whole


def test_a_changed_loss_fails_and_names_both_values() -> None:
    report = compare(_theater(), {"damage": [_row(45.0)]})
    assert report["pass"] is False
    (line,) = failure_lines(report)
    assert all(part in line for part in ("weapon_x", "theater 60.0", "measured 45.0"))


def test_a_loss_above_the_target_health_is_capped() -> None:
    # Head at distance 10: 40 x 1.0 x 3.0 = 120, capped at 100.
    assert _result(_theater(), _row(100.0, "head", 10))["result"] == "ok"
    assert _result(_theater(), _row(120.0, "head", 10))["result"] == "mismatch"


def test_armour_scales_the_loss_where_the_theater_gives_its_factor() -> None:
    assert _result(_theater(), _row(24.0, armour="vest"))["result"] == "ok"
    assert _result(_theater(), _row(60.0, armour="vest"))["result"] == "mismatch"


@pytest.mark.parametrize(
    "theater", [_theater(armour_chest=None), _theater(ammo_chest=None)], ids=["no-armour-factor", "no-ammo-factor"]
)
def test_a_row_the_theater_does_not_settle_is_reported_and_never_fails(theater: dict[str, object]) -> None:
    out = _result(theater, _row(5.0, armour="vest"))
    assert (out["result"], out["theater"], out["measured"]) == ("reported", None, 5.0)
    assert compare(theater, {"damage": [_row(5.0, armour="vest")]})["pass"] is True


def test_a_row_without_a_counted_try_is_reported() -> None:
    assert _result(_theater(), _row(None))["result"] == "reported"


def _plated(loss: float | None, power: dict[str, float] | None = None) -> dict[str, object]:
    """A theater whose vest leaves the chest factor at 1 and protects through its penetration loss."""
    theater = _theater(armour_chest=1.0)
    records = theater["records"]
    assert isinstance(records, dict)
    ammo = {
        "damage/10": 40,
        "damage/1010": 20,
        "damagehitgroups/hitgroup_chest": 1.0,
        "penetrationdamage/0": 1.0,
        "penetrationdamage/100": 0.5,
        "penetrationdamage/200": 0.1,
        **(power or {}),
    }
    gear: dict[str, float] = {"damagehitgroups/hitgroup_chest": 1.0}
    if loss is not None:
        gear["penetration_power_loss"] = loss
    records["ammo"] = [{"name": "ball", "values": _values(ammo)}]
    records["player_gear"] = [{"name": "vest", "values": _values(gear)}]
    return theater


@pytest.mark.parametrize(
    ("loss", "want"),
    [
        # Curve at 510 is 30, chest 1.0 x 2.0 = 60, times the penetration damage curve at the loss.
        (120.0, 25.2),
        (185.0, 9.6),
        (0.0, 60.0),
        (None, 60.0),
    ],
)
def test_armour_scales_the_loss_by_the_penetration_damage_at_its_penetration_loss(
    loss: float | None, want: float
) -> None:
    out = _result(_plated(loss), _row(want, armour="vest"))
    assert (out["result"], out["theater"]) == ("ok", want)


def test_armour_protection_applies_before_the_cap_at_the_target_health() -> None:
    # 200 x chest 1.0 x 2.0 = 400, times 0.16 at a loss of 185 is 64: capping 400 at 100 first would give 16.
    theater = _plated(185.0, {"damage/10": 200, "damage/1010": 200})
    out = _result(theater, _row(64.0, armour="vest"))
    assert (out["result"], out["theater"]) == ("ok", 64.0)


@pytest.mark.parametrize(("power", "result"), [(185.0, "reported"), (186.0, "ok")])
def test_a_bullet_the_plate_stops_is_reported(power: float, result: str) -> None:
    # The bullet's penetration power at the distance must exceed the plate's loss, or the plate stops it.
    theater = _plated(185.0, {"penetrationpower/10": power})
    assert _result(theater, _row(9.6, armour="vest"))["result"] == result
