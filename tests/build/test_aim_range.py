"""The aim-range reader: spread of the measured angle by weapon and distance."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import pytest

from mapgen.build.aim_range import AimRangeError, main, read_aim_range, to_json


def _line(
    weapon: str,
    distance: float,
    drawn: tuple[float, float],
    view: tuple[float, float],
    eye_z: float = 64.0,
) -> str:
    # The bullet struck along the view turned by the drawn offset (yaw, pitch).
    yaw, pitch = math.radians(view[1] + drawn[0]), math.radians(view[0] + drawn[1])
    pos = (
        distance * math.cos(pitch) * math.cos(yaw),
        distance * math.cos(pitch) * math.sin(yaw),
        eye_z - distance * math.sin(pitch),
    )
    return (
        f"L 12/03/2026 - 10:00:00: mapgen_puppet aim_range uid=2 weapon={weapon} distance={distance:.1f}"
        f" drawn={drawn[0]:.4f},{drawn[1]:.4f} pos={pos[0]:.4f},{pos[1]:.4f},{pos[2]:.4f}"
        f" eye=0.00,0.00,{eye_z:.2f} view={view[0]:.2f},{view[1]:.2f} t=1.25"
    )


DRAWS = [(1.0, -1.0), (-1.0, 1.0), (3.0, 2.0), (-3.0, -2.0)]


def _lines() -> list[str]:
    out = [_line("weapon_m4a1", 500.0, d, (0.0, 0.0)) for d in DRAWS]
    out += [_line("weapon_m4a1", 1000.0, (0.5, 0.5), (0.0, 0.0))]
    out += [_line("weapon_ak47", 500.0, d, (0.0, 0.0)) for d in DRAWS[:2]]
    return out


def test_reader_gives_per_distance_per_axis_deviations_and_counts() -> None:
    document = read_aim_range(_lines())
    groups = {(g["weapon"], g["distance"]): g for g in document["groups"]}  # type: ignore[attr-defined]
    group = groups[("weapon_m4a1", 500.0)]
    assert group["shots"] == 4
    yaws = [d[0] for d in DRAWS]
    pitches = [d[1] for d in DRAWS]
    assert group["yaw"]["measured_std"] == pytest.approx(statistics.pstdev(yaws), abs=1e-3)
    assert group["pitch"]["measured_std"] == pytest.approx(statistics.pstdev(pitches), abs=1e-3)
    # The view is fixed, so measured minus drawn is zero for every shot.
    assert group["yaw"]["residual_std"] == pytest.approx(0.0, abs=1e-3)
    assert group["pitch"]["residual_std"] == pytest.approx(0.0, abs=1e-3)
    assert groups[("weapon_m4a1", 1000.0)]["shots"] == 1
    assert groups[("weapon_ak47", 500.0)]["shots"] == 2


def test_residual_follows_the_aim_the_engine_added_beyond_the_drawn_offset() -> None:
    lines = [
        _line("w", 500.0, (d, 0.0), (0.0, 0.0)).replace("drawn=" + f"{d:.4f},0.0000", "drawn=0.0000,0.0000")
        for d in (1.0, -1.0)
    ]
    group = read_aim_range(lines)["groups"][0]  # type: ignore[index]
    assert group["yaw"]["residual_std"] == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.replace("drawn=", "drawm="),
        lambda s: s.replace("distance=500.0", "distance=far"),
        lambda s: s.replace("view=0.00,0.00", "view=0.00"),
        lambda s: s.replace("weapon=w", "weapon=a/b"),
        lambda s: s.replace("eye=0.00,0.00,64.00", "eye=nan,0.00,64.00"),
        lambda s: s.replace("distance=500.0", "distance=-5"),
    ],
)
def test_a_malformed_line_stops_the_read_and_names_the_line(mutate) -> None:  # type: ignore[no-untyped-def]
    good = _line("w", 500.0, (1.0, 1.0), (0.0, 0.0))
    with pytest.raises(AimRangeError, match="line 2"):
        read_aim_range([good, mutate(good)])


def test_two_runs_give_the_same_bytes(tmp_path: Path) -> None:
    log = tmp_path / "log.txt"
    log.write_text("\n".join(_lines()) + "\n", encoding="utf-8")
    outs = []
    for name in ("a.json", "b.json"):
        assert main([str(log), "--out", str(tmp_path / name)]) == 0
        outs.append((tmp_path / name).read_bytes())
    assert outs[0] == outs[1]
    assert json.loads(outs[0])["schema_version"] == 2
    assert to_json(read_aim_range(_lines())).encode() == outs[0]


def test_main_reports_a_bad_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "log.txt"
    log.write_text("mapgen_puppet aim_range uid=2\n", encoding="utf-8")
    assert main([str(log), "--out", str(tmp_path / "o.json")]) == 1
    assert "line 1" in capsys.readouterr().err


def _tick(distance: float, delay: int, fire: int = 1000) -> str:
    return (
        "L 12/03/2026 - 10:00:00: mapgen_puppet aim_range_tick weapon=w"
        f" distance={int(distance)} fire_tick={fire} tick={fire + delay}"
    )


def test_delay_ticks_give_the_range_between_trigger_press_and_strike_for_each_distance() -> None:
    lines = [
        _line("w", 250.0, (0.0, 0.0), (0.0, 0.0)),
        _line("w", 3000.0, (0.0, 0.0), (0.0, 0.0)),
        _tick(250, 1),
        _tick(250, 2),
        _tick(3000, 1),
        _tick(3000, 5),
    ]
    groups = {g["distance"]: g for g in read_aim_range(lines)["groups"]}  # type: ignore[attr-defined]
    assert groups[250.0]["delay_ticks"] == {"min": 1, "max": 2}
    assert groups[3000.0]["delay_ticks"] == {"min": 1, "max": 5}
    assert "delay_ticks" not in read_aim_range([_line("w", 250.0, (0.0, 0.0), (0.0, 0.0))])["groups"][0]  # type: ignore[index]


@pytest.mark.parametrize(
    "bad",
    [
        _tick(250, 1).replace("tick=1001", "tick=soon"),
        _tick(250, 1).replace("tick=1001", "tick=-3"),
        _tick(250, 1).replace(" fire_tick=1000", ""),
        _tick(250, 1).replace("tick=1001", "tick=999"),
    ],
)
def test_a_malformed_tick_line_stops_the_read_and_names_the_line(bad: str) -> None:
    with pytest.raises(AimRangeError, match="line 2"):
        read_aim_range([_line("w", 250.0, (0.0, 0.0), (0.0, 0.0)), bad])
