"""The aim-test reader: bullet direction against the view, from the points where bullets struck the aim wall."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from mapgen.build.aim import AimError, main, read_aim, to_json

VIEWS = [(pitch, yaw) for pitch in (0.0, -20.0) for yaw in (0.0, 90.0, 180.0, 270.0)]


def _direction(pitch: float, yaw: float) -> tuple[float, float, float]:
    # Source angles: positive pitch looks down, yaw turns from +x towards +y.
    p, y = math.radians(pitch), math.radians(yaw)
    return (math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p))


# The eye of the wall-test station, away from the world origin so a direction read from the struck point
# alone would be wrong.
EYE = (-368.0, 300.0, 72.0)
DISTANCE = 128.0


def _line(
    weapon: str, view: tuple[float, float], direction: tuple[float, float, float], shown_yaw: float | None = None
) -> str:
    pos = ",".join(f"{e + DISTANCE * d:.6f}" for e, d in zip(EYE, direction, strict=True))
    eye = ",".join(f"{e:.2f}" for e in EYE)
    yaw = view[1] if shown_yaw is None else shown_yaw
    return (
        f"L 12/03/2026 - 10:00:00: mapgen_puppet wall_hit uid=2 weapon={weapon} pos={pos} eye={eye}"
        f" view={view[0]:.2f},{yaw:.2f} t=1.25"
    )


def _rounds(weapon: str, view: tuple[float, float], bullet: tuple[float, float], count: int = 5) -> list[str]:
    return [_line(weapon, view, _direction(*bullet)) for _ in range(count)]


def test_bullets_that_follow_the_view_pass_at_every_view() -> None:
    lines = [line for view in VIEWS for line in _rounds("weapon_m4a1", view, view)]
    document = read_aim(lines)
    assert document["pass"] is True
    views = document["views"]
    assert isinstance(views, list)
    assert len(views) == len(VIEWS)
    for entry in views:
        assert entry["impacts"] == 5
        assert abs(entry["yaw_error"]) < 0.05
        assert abs(entry["pitch_error"]) < 0.05
        assert entry["pass"] is True


def test_bullets_along_world_x_fail_the_views_that_do_not_face_x() -> None:
    lines = [line for view in VIEWS for line in _rounds("weapon_m4a1", view, (0.0, 0.0))]
    document = read_aim(lines)
    assert document["pass"] is False
    views = document["views"]
    assert isinstance(views, list)
    failed = sorted((e["view_pitch"], e["view_yaw"]) for e in views if not e["pass"])
    assert failed == [
        (-20.0, 0.0),
        (-20.0, 90.0),
        (-20.0, 180.0),
        (-20.0, 270.0),
        (0.0, 90.0),
        (0.0, 180.0),
        (0.0, 270.0),
    ]
    by_view = {(e["view_pitch"], e["view_yaw"]): e for e in views}
    assert by_view[(0.0, 90.0)]["yaw_error"] == pytest.approx(-90.0, abs=0.05)
    assert by_view[(-20.0, 0.0)]["pitch_error"] == pytest.approx(20.0, abs=0.05)


@pytest.mark.parametrize(("offset", "passes"), [(1.99, True), (2.0, True), (2.02, False), (-2.02, False)])
def test_the_pass_rule_is_two_degrees_either_way(offset: float, passes: bool) -> None:
    yaw_lines = _rounds("weapon_m590", (0.0, 90.0), (0.0, 90.0 + offset))
    pitch_lines = _rounds("weapon_m40a1", (0.0, 90.0), (offset, 90.0))
    for lines in (yaw_lines, pitch_lines):
        document = read_aim(lines)
        assert document["pass"] is passes


def test_the_median_ignores_one_stray_pellet() -> None:
    lines = _rounds("weapon_m590", (0.0, 180.0), (0.0, 180.0), count=4)
    lines.append(_line("weapon_m590", (0.0, 180.0), _direction(0.0, 160.0)))
    document = read_aim(lines)
    assert document["pass"] is True


def test_a_view_logged_as_a_negative_yaw_is_the_same_view() -> None:
    lines = [_line("weapon_m4a1", (0.0, 270.0), _direction(0.0, 270.0), shown_yaw=-90.0) for _ in range(3)]
    lines += _rounds("weapon_m4a1", (0.0, 270.0), (0.0, 270.0), count=2)
    views = read_aim(lines)["views"]
    assert isinstance(views, list)
    assert len(views) == 1
    assert views[0]["view_yaw"] == 270.0
    assert views[0]["impacts"] == 5


def test_no_wall_hit_lines_do_not_pass() -> None:
    document = read_aim(
        ["L 12/03/2026 - 10:00:00: mapgen_puppet wall_done uid=2 weapon=weapon_m4a1 stance=stand shots=5"]
    )
    assert document["views"] == []
    assert document["pass"] is False


@pytest.mark.parametrize(
    "line",
    [
        "mapgen_puppet wall_hit uid=2 weapon=weapon_m4a1 pos=128,0,0 eye=0,0,0 t=1.0",
        "mapgen_puppet wall_hit uid=2 weapon=weapon_m4a1 pos=128,0 eye=0,0,0 view=0,0 t=1",
        "mapgen_puppet wall_hit uid=2 weapon=weapon_m4a1 pos=nan,0,0 eye=0,0,0 view=0,0 t=1",
        "mapgen_puppet wall_hit uid=2 weapon=weapon_m4a1 pos=0.5,0,0 eye=0,0,0 view=0,0 t=1",
        "mapgen_puppet wall_hit uid=2 weapon=weapon_m4a1 pos=128,0,0 eye=0,0,0 view=95,0 t=1",
        "mapgen_puppet wall_hit uid=2 weapon=bad/name pos=128,0,0 eye=0,0,0 view=0,0 t=1",
        "mapgen_puppet wall_hit uid=2 weapon=weapon_m4a1 pos=128,0,0 eye=0,0,0 view=0,0 t=1 dir=1,0,0",
    ],
)
def test_a_malformed_wall_hit_line_stops_the_read(line: str) -> None:
    with pytest.raises(AimError):
        read_aim([line])


def test_the_same_lines_give_the_same_bytes(tmp_path: Path) -> None:
    lines = [line for view in reversed(VIEWS) for line in _rounds("weapon_m590", view, (view[0] + 0.5, view[1] - 0.7))]
    lines += [line for view in VIEWS for line in _rounds("weapon_m4a1", view, view)]
    log = tmp_path / "game.log"
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    assert main([str(log), "--out", str(first)]) == 0
    assert main([str(log), "--out", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()
    assert first.read_text(encoding="utf-8") == to_json(read_aim(lines))
    assert '"schema_version": 2' in first.read_text(encoding="utf-8")


def test_the_bullet_direction_runs_from_the_eye_to_the_struck_point() -> None:
    # The eye is 300 units north of the origin; the point struck is straight ahead of it, along +x.
    straight = "mapgen_puppet wall_hit uid=2 weapon=weapon_m4a1 pos=-240,300,72 eye=-368,300,72 view=0,0 t=1"
    assert read_aim([straight] * 3)["pass"] is True
    # The same point seen from an eye 64 units to its south is 26.6 degrees to the left of a view along +x.
    aside = "mapgen_puppet wall_hit uid=2 weapon=weapon_m4a1 pos=-240,300,72 eye=-368,236,72 view=0,0 t=1"
    document = read_aim([aside] * 3)
    views = document["views"]
    assert isinstance(views, list)
    assert views[0]["yaw_error"] == pytest.approx(math.degrees(math.atan2(64, 128)), abs=0.01)
    assert document["pass"] is False
