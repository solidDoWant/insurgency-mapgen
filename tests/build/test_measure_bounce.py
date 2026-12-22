"""The bounce lines of an engine run become per-surface numbers, and the golden file checks them."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.build import golden
from mapgen.build.measure import MeasureError, read_measurements

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "engine_golden.json"


def _line(case: tuple[str, str, int], tick: int, at: tuple[float, float], settled: int = 0) -> str:
    item, surface, attempt = case
    x, z = at
    return (
        f"L 12/21/2026 - 07:36:18: mapgen_puppet bounce map=fixture_measure uid=2 item={item} surface={surface} "
        f"try={attempt} tick={tick} x={x:.2f} y=-1500.00 z={z:.2f} settled={settled}"
    )


def _floor_try(item: str, surface: str, attempt: int, after: float, rise: float = 3.0) -> list[str]:
    """Free flight at 16 units per tick, a touch on tick 10 that slows it to ``after`` and kicks it up."""
    lines = []
    x, z = 0.0, 100.0
    speed, fall = 16.0, 0.0
    for tick in range(30):
        lines.append(_line((item, surface, attempt), tick, (x, z), int(tick == 29)))
        if tick == 9:
            speed, fall = after, rise
        x += speed
        z += fall
        fall -= 0.2 if tick > 9 else 0.1
    return lines


def _row(lines: list[str], item: str, surface: str) -> dict[str, object]:
    rows = read_measurements(lines, {})["grenade_bounce"]
    assert isinstance(rows, list)
    (row,) = [r for r in rows if r["item"] == item and r["surface"] == surface]
    return dict(row)


def test_a_floor_try_gives_first_contact_travel_and_rebound() -> None:
    lines = _floor_try("weapon_m67", "dirt", 0, after=12.0) + _floor_try("weapon_m67", "dirt", 1, after=12.0)
    row = _row(lines, "weapon_m67", "dirt")
    assert row["first_contact"] == 9
    assert row["tries"] == 2
    assert row["settled"] == "yes"
    assert row["x_travel"] == pytest.approx(9 * 16.0 + 20 * 12.0)
    assert row["spread"] == 0.0
    rebound = row["rebound"]
    assert isinstance(rebound, float)
    assert rebound > 0


def test_the_wall_reports_the_share_of_sideways_speed_kept() -> None:
    lines = []
    x = 0.0
    for tick in range(20):
        lines.append(_line(("weapon_m18", "wall", 0), tick, (x, 50.0), int(tick == 19)))
        x += 16.0 if tick < 8 else -4.0
    row = _row(lines, "weapon_m18", "wall")
    assert row["first_contact"] == 8
    assert row["wall_speed_kept"] == -0.25
    assert row["rebound"] is None


def test_surfaces_with_different_roll_give_different_travel() -> None:
    lines = _floor_try("weapon_m67", "concrete", 0, after=12.0) + _floor_try("weapon_m67", "metal", 0, after=11.0)
    assert _row(lines, "weapon_m67", "concrete")["x_travel"] != _row(lines, "weapon_m67", "metal")["x_travel"]


def test_the_same_lines_give_the_same_bytes() -> None:
    lines = _floor_try("weapon_m67", "wood", 0, after=12.0)
    first = json.dumps(read_measurements(lines, {}), sort_keys=True)
    assert first == json.dumps(read_measurements(lines, {}), sort_keys=True)


@pytest.mark.parametrize(
    "bad",
    [
        _line(("weapon_m67", "ice", 0), 0, (0.0, 0.0)),
        _line(("weapon_m67", "dirt", 0), 0, (0.0, 0.0)).replace("tick=0", "tick=-1"),
        _line(("weapon_m67", "dirt", 0), 0, (0.0, 0.0)).replace("settled=0", "settled=2"),
        _line(("weapon_m67", "dirt", 0), 0, (0.0, 0.0)).replace("z=0.00", "z=nan"),
        _line(("weapon_m67", "dirt", 0), 0, (0.0, 0.0)).replace(" uid=2", ""),
    ],
)
def test_a_malformed_bounce_line_stops_the_read(bad: str) -> None:
    with pytest.raises(MeasureError):
        read_measurements([bad], {})


def test_a_tick_twice_stops_the_read() -> None:
    line = _line(("weapon_m67", "dirt", 0), 0, (0.0, 0.0))
    with pytest.raises(MeasureError):
        read_measurements([line, line], {})


def test_the_golden_values_of_the_bounce_check_the_measured_rows() -> None:
    lines = _floor_try("weapon_m67", "dirt", 0, after=12.0)
    values = golden.flatten(read_measurements(lines, {}))
    assert values["grenade_bounce.weapon_m67.dirt.first_contact"] == 9
    assert values["grenade_bounce.weapon_m67.dirt.settled"] == "yes"


def test_golden_pads_differ_by_surface_as_the_rerun_measured() -> None:
    entries = {v["name"]: v for v in json.loads(GOLDEN.read_text())["values"]}
    travel = {
        s: entries[f"grenade_bounce.weapon_m67.{s}.x_travel"]["expected"] for s in ("concrete", "dirt", "wood", "metal")
    }
    assert travel == {"concrete": 1294.82, "dirt": 1454.79, "wood": 1364.16, "metal": 1225.86}
    contacts = {entries[f"grenade_bounce.weapon_m67.{s}.first_contact"]["expected"] for s in travel}
    assert contacts == {27}


def test_a_throw_on_the_move_gives_the_travel_across_the_throw_up_to_the_first_touch() -> None:
    lines = []
    for text in _floor_try("weapon_m67", "moving", 0, after=12.0):
        tick = int(text.split(" tick=")[1].split()[0])
        lines.append(text.replace("y=-1500.00", f"y={-1500.0 + 2.5 * tick:.2f}"))
    row = _row(lines, "weapon_m67", "moving")
    assert row["first_contact"] == 9
    assert row["side_travel"] == 22.5
    assert golden.flatten(read_measurements(lines, {}))["grenade_bounce.weapon_m67.moving.side_travel"] == 22.5
    assert _row(_floor_try("weapon_m67", "dirt", 0, after=12.0), "weapon_m67", "dirt")["side_travel"] == 0.0
