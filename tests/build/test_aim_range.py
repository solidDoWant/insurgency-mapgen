"""The aim-range reader: spread of the measured angle by weapon, distance, stance, speed and sights."""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mapgen.build.aim_range import AimRangeError, main, read_aim_range, to_json


def _line(
    weapon: str,
    distance: float,
    drawn: tuple[float, float],
    view: tuple[float, float],
    *,
    eye_z: float = 64.0,
    stance: str = "stand",
    speed: float = 0.0,
    sights: int = 0,
) -> str:
    # The bullet struck along the view turned by the drawn offset (yaw, pitch).
    yaw, pitch = math.radians(view[1] + drawn[0]), math.radians(view[0] + drawn[1])
    pos = (
        distance * math.cos(pitch) * math.cos(yaw),
        distance * math.cos(pitch) * math.sin(yaw),
        eye_z - distance * math.sin(pitch),
    )
    # The mode line comes right before the shot's line, as the plugin logs them.
    return (
        f"L 12/03/2026 - 10:00:00: mapgen_puppet aim_range_mode stance={stance} speed={speed:.1f} sights={sights}\n"
        f"L 12/03/2026 - 10:00:00: mapgen_puppet aim_range uid=2 weapon={weapon} distance={distance:.1f}"
        f" drawn={drawn[0]:.4f},{drawn[1]:.4f} pos={pos[0]:.4f},{pos[1]:.4f},{pos[2]:.4f}"
        f" eye=0.00,0.00,{eye_z:.2f} view={view[0]:.2f},{view[1]:.2f} t=1.25"
    )


def _read(shots: list[str]) -> dict[str, object]:
    """The document of the log lines of ``shots``, each of which may hold several lines."""
    return read_aim_range([line for shot in shots for line in shot.split("\n")])


DRAWS = [(1.0, -1.0), (-1.0, 1.0), (3.0, 2.0), (-3.0, -2.0)]


def _lines() -> list[str]:
    out = [_line("weapon_m4a1", 500.0, d, (0.0, 0.0)) for d in DRAWS]
    out += [_line("weapon_m4a1", 1000.0, (0.5, 0.5), (0.0, 0.0))]
    out += [_line("weapon_ak47", 500.0, d, (0.0, 0.0)) for d in DRAWS[:2]]
    return out


def test_reader_gives_per_distance_per_axis_deviations_and_counts() -> None:
    document = _read(_lines())
    groups = {(g["weapon"], g["distance"]): g for g in document["groups"]}  # ty: ignore[not-iterable]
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
    group = _read(lines)["groups"][0]  # ty: ignore[not-subscriptable]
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
        lambda s: s.replace(" t=1.25", " t=1.25 stance=stand"),
    ],
)
def test_a_malformed_line_stops_the_read_and_names_the_line(mutate: Callable[[str], str]) -> None:
    good = _line("w", 500.0, (1.0, 1.0), (0.0, 0.0))
    with pytest.raises(AimRangeError, match="line 4"):
        _read([good, mutate(good)])


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.replace(" stance=stand", ""),
        lambda s: s.replace("stance=stand", "stance=lying"),
        lambda s: s.replace(" speed=0.0", ""),
        lambda s: s.replace("speed=0.0", "speed=-1.0"),
        lambda s: s.replace("speed=0.0", "speed=2000.5"),
        lambda s: s.replace("speed=0.0", "speed=inf"),
        lambda s: s.replace(" sights=0", ""),
        lambda s: s.replace("sights=0", "sights=2"),
    ],
)
def test_a_malformed_mode_line_stops_the_read_and_names_the_line(mutate: Callable[[str], str]) -> None:
    good = _line("w", 500.0, (1.0, 1.0), (0.0, 0.0))
    with pytest.raises(AimRangeError, match="line 3"):
        _read([good, mutate(good)])


def test_a_shot_without_a_mode_line_right_before_it_stops_the_read() -> None:
    mode, shot = _line("w", 500.0, (1.0, 1.0), (0.0, 0.0)).split("\n")
    with pytest.raises(AimRangeError, match="line 3: aim_range line without an aim_range_mode line"):
        read_aim_range([mode, shot, shot])
    with pytest.raises(AimRangeError, match="line 3: aim_range line without an aim_range_mode line"):
        read_aim_range([mode, "L 12/03/2026 - 10:00:00: other", shot])


def test_two_runs_give_the_same_bytes(tmp_path: Path) -> None:
    log = tmp_path / "log.txt"
    log.write_text("\n".join(_lines()) + "\n", encoding="utf-8")
    outs = []
    for name in ("a.json", "b.json"):
        assert main([str(log), "--out", str(tmp_path / name)]) == 0
        outs.append((tmp_path / name).read_bytes())
    assert outs[0] == outs[1]
    assert json.loads(outs[0])["schema_version"] == 3
    assert to_json(_read(_lines())).encode() == outs[0]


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
    groups = {g["distance"]: g for g in _read(lines)["groups"]}  # ty: ignore[not-iterable]
    assert groups[250.0]["delay_ticks"] == {"min": 1, "max": 2}
    assert groups[3000.0]["delay_ticks"] == {"min": 1, "max": 5}
    assert "delay_ticks" not in _read([_line("w", 250.0, (0.0, 0.0), (0.0, 0.0))])["groups"][0]  # ty: ignore[not-subscriptable]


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
    with pytest.raises(AimRangeError, match="line 3"):
        _read([_line("w", 250.0, (0.0, 0.0), (0.0, 0.0)), bad])


def _modes(document: dict[str, object]) -> dict[tuple[object, ...], dict[str, object]]:
    groups = document["groups"]
    assert isinstance(groups, list)
    return {(g["weapon"], g["distance"], g["stance"], g["speed_band"]["min"], g["sights"]): g for g in groups}


def test_groups_split_by_stance_speed_band_and_sights() -> None:
    lines = [
        _line("w", 500.0, (1.0, 0.0), (0.0, 0.0)),
        _line("w", 500.0, (-1.0, 0.0), (0.0, 0.0), speed=3.0),
        _line("w", 500.0, (2.0, 0.0), (0.0, 0.0), stance="crouch"),
        _line("w", 500.0, (2.0, 0.0), (0.0, 0.0), stance="prone", speed=180.0),
        _line("w", 500.0, (2.0, 0.0), (0.0, 0.0), stance="prone", speed=182.0, sights=1),
        _line("w", 500.0, (-2.0, 0.0), (0.0, 0.0), stance="prone", speed=199.0, sights=1),
    ]
    groups = _modes(_read(lines))
    assert sorted((k[2], k[3], k[4], g["shots"]) for k, g in groups.items()) == [
        ("crouch", 0.0, False, 1),
        ("prone", 175.0, False, 1),
        ("prone", 175.0, True, 2),
        ("stand", 0.0, False, 2),
    ]
    still = groups[("w", 500.0, "stand", 0.0, False)]
    assert still["speed_band"] == {"min": 0.0, "max": 25.0}
    assert still["yaw"]["measured_std"] == pytest.approx(1.0, abs=1e-3)  # ty: ignore[not-subscriptable]
    assert groups[("w", 500.0, "prone", 175.0, True)]["yaw"]["measured_std"] == pytest.approx(2.0, abs=1e-3)  # ty: ignore[not-subscriptable]


def _level(level: str) -> str:
    return f"L 12/03/2026 - 10:00:00: mapgen_puppet aim_range_level level={level}"


def test_groups_split_by_held_suppression_level_and_a_shot_held_at_none_has_no_level() -> None:
    lines = [
        _line("w", 500.0, (1.0, 0.0), (0.0, 0.0)),
        _level("0.0") + "\n" + _line("w", 500.0, (1.0, 0.0), (0.0, 0.0)),
        _level("50.0") + "\n" + _line("w", 500.0, (2.0, 0.0), (0.0, 0.0)),
        _level("100.0") + "\n" + _line("w", 500.0, (3.0, 0.0), (0.0, 0.0)),
        _level("100.0") + "\n" + _line("w", 500.0, (-3.0, 0.0), (0.0, 0.0)),
    ]
    groups = _read(lines)["groups"]
    assert isinstance(groups, list)
    assert [(g.get("suppression_level"), g["shots"]) for g in groups] == [(None, 1), (0.0, 1), (50.0, 1), (100.0, 2)]
    assert groups[3]["yaw"]["measured_std"] == pytest.approx(3.0, abs=1e-3)
    # The level holds for the one shot after it: the next shot without a level line is held at none.
    after = _read([lines[3], lines[0]])["groups"]
    assert isinstance(after, list)
    assert [g.get("suppression_level") for g in after] == [None, 100.0]


@pytest.mark.parametrize("bad", ["level=100.5", "level=-1", "level=x", "level=50 extra=1"])
def test_a_malformed_level_line_stops_the_read_and_names_the_line(bad: str) -> None:
    line = f"L 12/03/2026 - 10:00:00: mapgen_puppet aim_range_level {bad}"
    with pytest.raises(AimRangeError, match="line 1"):
        _read([line + "\n" + _line("w", 500.0, (1.0, 0.0), (0.0, 0.0))])


def test_a_speed_band_holds_its_lower_end_and_not_its_upper_end() -> None:
    lines = [
        _line("w", 500.0, (0.0, 0.0), (0.0, 0.0), speed=24.9),
        _line("w", 500.0, (0.0, 0.0), (0.0, 0.0), speed=25.0),
        _line("w", 500.0, (0.0, 0.0), (0.0, 0.0), speed=49.9),
        _line("w", 500.0, (0.0, 0.0), (0.0, 0.0), speed=50.0),
    ]
    groups = _modes(_read(lines))
    assert {k[3]: g["shots"] for k, g in groups.items()} == {0.0: 1, 25.0: 2, 50.0: 1}


def test_every_group_of_a_weapon_and_distance_carries_its_delay() -> None:
    lines = [
        _line("w", 250.0, (0.0, 0.0), (0.0, 0.0)),
        _line("w", 250.0, (0.0, 0.0), (0.0, 0.0), stance="crouch", sights=1),
        _tick(250, 1),
        _tick(250, 3),
    ]
    groups = _read(lines)["groups"]
    assert [g["delay_ticks"] for g in groups] == [{"min": 1, "max": 3}] * 2  # ty: ignore[not-iterable]


def _moving_line(
    distance: float, drawn: tuple[float, float], fire_y: float, strike_y: float, from_y: float | None = None
) -> str:
    """A shot of a strafing puppet: the eye is at ``fire_y`` at the press and at ``strike_y`` at the
    strike; the bullet leaves from ``from_y`` (the fire eye by default) along the view turned by ``drawn``."""
    yaw, pitch = math.radians(drawn[0]), math.radians(drawn[1])
    start = fire_y if from_y is None else from_y
    pos = (
        distance * math.cos(pitch) * math.cos(yaw),
        start + distance * math.cos(pitch) * math.sin(yaw),
        64.0 - distance * math.sin(pitch),
    )
    return (
        "L 12/03/2026 - 10:00:00: mapgen_puppet aim_range_mode stance=stand speed=60.0 sights=0\n"
        f"L 12/03/2026 - 10:00:00: mapgen_puppet aim_range uid=2 weapon=weapon_m4a1 distance={distance:.1f}"
        f" drawn={drawn[0]:.4f},{drawn[1]:.4f} pos={pos[0]:.4f},{pos[1]:.4f},{pos[2]:.4f}"
        f" eye=0.00,{strike_y:.2f},64.00 view=0.00,0.00 t=1.25\n"
        f"L 12/03/2026 - 10:00:00: mapgen_puppet aim_range_fire eye=0.00,{fire_y:.2f},64.00\n"
        "L 12/03/2026 - 10:00:00: mapgen_puppet aim_range_tick weapon=weapon_m4a1 distance=250 fire_tick=9 tick=9"
    )


def test_the_measured_angle_runs_from_one_step_past_the_strike_eye() -> None:
    # The puppet strafes one unit a command to alternate sides: the eye is one unit out at the press and
    # two at the strike, and the bullet leaves as from three.
    shots = [
        _moving_line(250.0, d, fire_y=side, strike_y=2.0 * side, from_y=3.0 * side)
        for d, side in zip(DRAWS, (1.0, -1.0, 1.0, -1.0), strict=True)
    ]
    groups: list[dict[str, Any]] = _read(shots)["groups"]  # ty: ignore[invalid-assignment]
    (group,) = groups
    assert group["yaw"]["residual_std"] == 0.0
    assert group["pitch"]["residual_std"] == 0.0
    assert group["yaw"]["measured_std"] == round(statistics.pstdev([d[0] for d in DRAWS]), 3)


def test_a_line_without_the_fire_eye_takes_the_angle_from_the_strike_eye() -> None:
    shots = [
        "\n".join(
            line
            for line in _moving_line(250.0, d, fire_y=side, strike_y=2.0 * side).split("\n")
            if "aim_range_fire" not in line
        )
        for d, side in zip(DRAWS, (1.0, -1.0, 1.0, -1.0), strict=True)
    ]
    groups: list[dict[str, Any]] = _read(shots)["groups"]  # ty: ignore[invalid-assignment]
    (group,) = groups
    # One unit off at 250 units is about 0.23 degrees, alternating in sign.
    assert group["yaw"]["residual_std"] == pytest.approx(math.degrees(1.0 / 250.0), abs=0.002)


@pytest.mark.parametrize("bad", ["eye=1,2", "eye=1,2,x", "eye=1,2,inf", "eye=1,2,3 t=1"])
def test_a_malformed_fire_line_stops_the_read_and_names_the_line(bad: str) -> None:
    shot = _moving_line(250.0, (1.0, 1.0), fire_y=1.0, strike_y=2.0).replace("fire eye=0.00,1.00,64.00", f"fire {bad}")
    with pytest.raises(AimRangeError, match="line 3: "):
        _read([shot])


def test_a_fire_line_without_a_shot_right_before_it_stops_the_read() -> None:
    mode, shot, fire, tick = _moving_line(250.0, (1.0, 1.0), fire_y=1.0, strike_y=2.0).split("\n")
    with pytest.raises(AimRangeError, match="line 4: aim_range_fire line without an aim_range line"):
        _read([mode, shot, tick, fire])
