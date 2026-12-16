"""The launcher tries of the measurement puppet: the lines the plugin logs read as ``launcher`` and
``launcher_spread`` rows, and the plugin plans the tries, distances and shots that the reader names."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from mapgen.build.measure import STEP_NAMES, MeasureError, read_measurements, to_json
from mapgen.build.measure_launcher import EVENTS, OUTCOMES, TRIES

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
CLASSES = {"weapon_rifle_a": "rifle"}
PREFIX = "L 12/14/2026 - 10:00:00: "
WEAPON = "weapon_m79"
EYE = (0.0, 1400.0, 72.0)


def _source() -> str:
    return (SOURCEMOD / "mapgen_pickup.inc").read_text()


def _format(kind: str) -> str:
    formats = re.findall(rf'LogToGame\("(mapgen_puppet measure {kind} [^"]*)"', _source())
    assert len(formats) == 1
    return str(formats[0])


def _head(kind: str, distance: int, shot: int) -> tuple[object, ...]:
    return ("fixture_measure", 7, WEAPON, kind, distance, shot)


def _tick(kind: str, distance: int, shot: int, t: float, at: tuple[float, float, float]) -> str:
    return PREFIX + _format("launcher_tick") % (*_head(kind, distance, shot), t, *at, 0.0, 3000.0, 0.0)


def _event(
    kind: str,
    distance: int,
    shot: int,
    event: str,
    *,
    t: float = 0.0,
    at: tuple[float, float, float] = EYE,
    velocity: tuple[float, float, float] = (0.0, 3000.0, 0.0),
    victim: str = "none",
    damage: int = 0,
) -> str:
    return PREFIX + _format("launcher_event") % (*_head(kind, distance, shot), event, t, *at, *velocity, victim, damage)


def _shot(
    kind: str,
    distance: int,
    shot: int,
    outcome: str,
    *,
    bounced: int = 0,
    damage: int = 0,
    self_damage: int = 0,
    speed: float = 0.0,
    view: tuple[float, float] = (0.0, 90.0),
    round_name: str = "grenade_m79",
) -> str:
    return PREFIX + _format("launcher_shot") % (
        *_head(kind, distance, shot),
        0,
        speed,
        *EYE,
        *view,
        round_name,
        outcome,
        bounced,
        damage,
        self_damage,
    )


def _read(lines: list[str]) -> dict[str, object]:
    return read_measurements(lines, CLASSES)


def _rows(lines: list[str], section: str = "launcher") -> list[dict[str, object]]:
    rows = _read(lines)[section]
    assert isinstance(rows, list)
    return rows


def _flight(drop_per_unit2: float, distance: int) -> list[str]:
    """The lines of one level flight shot along +y whose round falls `drop_per_unit2` * across**2."""
    lines = [_event("flight", distance, 0, "spawn")]
    for i in range(1, 80):
        across = 50.0 * i
        lines.append(
            _tick("flight", distance, 0, i / 60.0, (0.0, EYE[1] + across, EYE[2] - drop_per_unit2 * across**2))
        )
    lines.append(_event("flight", distance, 0, "detonate", t=1.4, at=(0.0, EYE[1] + 3950.0, 0.0)))
    lines.append(_event("flight", distance, 0, "hurt", t=1.4, at=(0.0, 4400.0, 8.0), victim="target", damage=170))
    lines.append(_event("flight", distance, 0, "removed", t=1.45, at=(0.0, EYE[1] + 3950.0, 0.0)))
    lines.append(_shot("flight", distance, 0, "detonated", damage=170))
    return lines


def test_a_flight_shot_gives_the_drop_of_the_round_at_the_try_distance() -> None:
    # A round that falls 1e-5 * across^2 has fallen 10 units at 1000 and 40 at 2000.
    rows = _rows(_flight(1e-5, 1000) + _flight(1e-5, 2000))
    assert [(r["try"], r["distance"]) for r in rows] == [("flight", 1000), ("flight", 2000)]
    assert rows[0]["drop"] == pytest.approx(10.0, abs=1e-6)
    assert rows[1]["drop"] == pytest.approx(40.0, abs=1e-6)
    assert rows[0]["damage"] == 170
    assert rows[0]["detonated"] == 1
    assert rows[0]["launch_speed"] == pytest.approx(3000.0)
    assert rows[0]["detonate_distance"] == pytest.approx(3950.0)
    assert rows[0]["flight_seconds"] == pytest.approx(1.4)
    assert rows[0]["rounds"] == ["grenade_m79"]


def test_a_drop_between_two_ticks_is_interpolated_and_a_round_that_fell_short_has_none() -> None:
    lines = [
        _event("flight", 1000, 0, "spawn"),
        _tick("flight", 1000, 0, 0.1, (0.0, EYE[1] + 900.0, EYE[2] - 9.0)),
        _tick("flight", 1000, 0, 0.2, (0.0, EYE[1] + 1100.0, EYE[2] - 11.0)),
        _shot("flight", 1000, 0, "removed"),
        _event("flight", 3000, 0, "spawn"),
        _tick("flight", 3000, 0, 0.1, (0.0, EYE[1] + 900.0, EYE[2] - 9.0)),
        _shot("flight", 3000, 0, "removed"),
    ]
    rows = _rows(lines)
    assert rows[0]["drop"] == pytest.approx(10.0)
    assert rows[1]["drop"] is None


def test_a_round_inside_the_arming_distance_reads_as_a_bounce_without_a_detonation() -> None:
    lines = [
        _event("wall", 100, 0, "spawn"),
        _tick("wall", 100, 0, 0.02, (0.0, EYE[1] + 60.0, EYE[2])),
        _event("wall", 100, 0, "bounce", t=0.04, velocity=(0.0, -900.0, 0.0)),
        _event("wall", 100, 0, "live", t=8.0),
        _shot("wall", 100, 0, "live", bounced=1),
        _event("wall", 200, 0, "spawn"),
        _event("wall", 200, 0, "detonate", t=0.07, at=(0.0, EYE[1] + 200.0, EYE[2])),
        _event("wall", 200, 0, "hurt", t=0.07, at=EYE, victim="shooter", damage=40),
        _shot("wall", 200, 0, "detonated", self_damage=40),
        _event("puppet", 100, 0, "spawn"),
        _event("puppet", 100, 0, "hurt", t=0.04, at=(0.0, 1500.0, 8.0), victim="target", damage=140),
        _event("puppet", 100, 0, "removed", t=0.05),
        _shot("puppet", 100, 0, "removed", bounced=1, damage=140),
    ]
    rows = {(r["try"], r["distance"]): r for r in _rows(lines)}
    near = rows[("wall", 100)]
    assert (near["live"], near["detonated"], near["bounced"], near["detonate_distance"]) == (1, 0, 1, None)
    far = rows[("wall", 200)]
    assert (far["detonated"], far["bounced"], far["self_damage"]) == (1, 0, 40)
    assert far["detonate_distance"] == pytest.approx(200.0)
    hit = rows[("puppet", 100)]
    assert (hit["removed"], hit["bounced"], hit["damage"]) == (1, 1, 140)


def test_spread_shots_give_the_angle_between_the_view_and_the_launch() -> None:
    lines = []
    # Thirty shots along the view (yaw 30 degrees off +x, 2 degrees down), each launched 0.1 * k degrees
    # to the left of it.
    for k in range(30):
        yaw = math.radians(30.0 + 0.1 * k)
        down = math.radians(2.0)
        velocity = (
            3000.0 * math.cos(down) * math.cos(yaw),
            3000.0 * math.cos(down) * math.sin(yaw),
            -3000.0 * math.sin(down),
        )
        impact = (EYE[0] + 2000.0 * math.cos(yaw), EYE[1] + 2000.0 * math.sin(yaw), 40.0)
        lines.append(_event("spread_move", 2000, k, "spawn", velocity=velocity))
        lines.append(_event("spread_move", 2000, k, "detonate", t=0.7, at=impact))
        lines.append(_shot("spread_move", 2000, k, "detonated", speed=198.0, view=(2.0, 30.0)))
    rows = _rows(lines, "launcher_spread")
    assert len(rows) == 1
    row = rows[0]
    assert (row["try"], row["distance"], row["shots"], row["rounds"]) == ("spread_move", 2000, 30, 30)
    # The plugin logs positions and velocities to 0.1 units.
    assert row["largest_launch_angle"] == pytest.approx(2.9, abs=1e-2)
    assert row["launch_angle"] == pytest.approx(1.45, abs=1e-2)
    assert row["largest_impact_yaw"] == pytest.approx(2.9, abs=1e-2)
    assert row["speed"] == pytest.approx(198.0)
    assert _rows(lines) == []


def test_a_shot_with_no_round_counts_as_none_and_has_no_angle() -> None:
    rows = _rows([_shot("spread_still", 2000, 0, "none", round_name="none")], "launcher_spread")
    assert (rows[0]["shots"], rows[0]["rounds"], rows[0]["launch_angle"]) == (1, 0, None)


def test_the_launcher_rows_are_the_same_bytes_on_a_second_read() -> None:
    lines = [*_flight(1e-5, 1000), _event("spread_still", 2000, 0, "spawn"), _shot("spread_still", 2000, 0, "live")]
    assert to_json(_read(lines)) == to_json(_read(list(lines)))


@pytest.mark.parametrize(
    "line",
    [
        _shot("sideways", 1000, 0, "detonated"),
        _shot("flight", 1000, 0, "exploded"),
        _shot("flight", 0, 0, "detonated"),
        _shot("flight", 1000, 0, "none"),
        _shot("flight", 1000, 0, "detonated", bounced=2),
        _event("flight", 1000, 0, "touch"),
        _event("flight", 1000, 0, "spawn", victim="target", damage=10),
        _event("flight", 1000, 0, "hurt"),
        _tick("flight", 1000, 0, -1.0, EYE),
        _tick("flight", 1000, 0, 0.1, (0.0, 1e9, 0.0)),
    ],
)
def test_a_malformed_launcher_line_stops_the_read(line: str) -> None:
    with pytest.raises(MeasureError):
        _read([line])


def test_the_plugin_plans_the_launcher_tries_distances_and_shots_the_reader_names() -> None:
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    names = re.search(r"char MEASURE_STEP_NAMES\[\]\[\] = \{([^}]*)\};", measure)
    assert names is not None
    assert "launcher_fire" in re.findall(r'"(\w+)"', names.group(1))
    assert "launcher_fire" in STEP_NAMES
    source = _source()
    tries = re.search(r"char LAUNCHER_TRIES\[\]\[\] = \{([^}]*)\};", source)
    assert tries is not None
    assert tuple(re.findall(r'"(\w+)"', tries.group(1))) == TRIES
    assert "int LAUNCHER_FLIGHT_DISTANCES[] = {1000, 2000, 3000};" in source
    assert "int LAUNCHER_NEAR_DISTANCES[] = {100, 200};" in source
    assert "#define LAUNCHER_SPREAD_DISTANCE 2000\n" in source
    assert "#define LAUNCHER_SPREAD_SHOTS 30\n" in source
    assert "#define LAUNCHER_MOVE_SPEED 200.0\n" in source
    for event in EVENTS:
        assert f'"{event}"' in source, event
    for outcome in OUTCOMES:
        assert f'"{outcome}"' in source, outcome
    # The cvar names the weapons, and the plugin includes the file that holds the tries.
    assert '"mapgen_puppet_measure_launchers"' in source
    assert '#include "mapgen_pickup.inc"' in (SOURCEMOD / "mapgen_puppet.sp").read_text()


def test_the_launcher_step_names_a_weapon_the_class_table_need_not_list() -> None:
    step = (
        PREFIX + "mapgen_puppet measure step map=fixture_measure uid=7 name=launcher_fire weapon=weapon_rpg7"
        " status=ok reason=none tries=67 failed=0"
    )
    steps = _read([step])["steps"]
    assert isinstance(steps, list)
    assert steps[0]["name"] == "launcher_fire"


def _fall(distance: int, ticks: int, *, bounce: bool = False) -> list[str]:
    """A level shot of a round that falls 3e-5 * across**2 (an arc of 40 at 1155) and hits the floor at 1300."""
    lines = [_event("flight", distance, 0, "spawn")]
    for i in range(1, ticks + 1):
        across = 100.0 * i
        lines.append(_tick("flight", distance, 0, i / 10.0, (0.0, EYE[1] + across, EYE[2] - 3e-5 * across**2)))
    if bounce:
        # Back toward the shooter: the tick lines still repeat the launch velocity, as for a physics round.
        lines.append(_tick("flight", distance, 0, (ticks + 1) / 10.0, (0.0, EYE[1] + 100.0 * ticks - 150.0, 5.0)))
    lines.append(_shot("flight", distance, 0, "removed"))
    return lines


def test_a_round_that_hits_the_floor_before_the_try_distance_gets_an_extrapolated_drop() -> None:
    (row,) = _rows(_fall(2000, 12))
    assert row["drop"] == pytest.approx(3e-5 * 2000.0**2, rel=1e-6)
    assert row["drop_extrapolated"] == 1


def test_a_drop_read_from_the_ticks_is_not_marked_extrapolated() -> None:
    (row,) = _rows(_flight(1e-5, 1000))
    assert row["drop_extrapolated"] == 0


def test_a_round_that_fell_short_of_the_fit_range_has_no_drop() -> None:
    (row,) = _rows(_fall(3000, 11))
    assert row["drop"] is None
    assert row["drop_extrapolated"] == 0


def test_a_bounce_shows_in_the_tick_positions_when_the_logged_velocity_is_stale() -> None:
    bounced, straight = _rows(_fall(2000, 10, bounce=True) + _fall(1000, 10), "launcher")[::-1]
    assert (bounced["distance"], bounced["bounced"]) == (2000, 1)
    assert (straight["distance"], straight["bounced"]) == (1000, 0)


def _spread(kind: str, shots: int, offset_degrees: float) -> list[str]:
    lines = []
    for k in range(shots):
        angle = math.radians(90.0 + offset_degrees)
        lines.append(_event(kind, 2000, k, "spawn", velocity=(3000.0 * math.cos(angle), 3000.0 * math.sin(angle), 0.0)))
        lines.append(_shot(kind, 2000, k, "removed", speed=0.0, view=(0.0, 90.0)))
    return lines


def test_aimed_spread_tries_give_their_own_rows_apart_from_the_hip_fire_ones() -> None:
    lines = (
        _spread("spread_still", 4, 1.0) + _spread("spread_aimed_still", 3, 0.25) + _spread("spread_aimed_move", 2, 0.5)
    )
    rows = _rows(lines, "launcher_spread")
    assert [(r["try"], r["shots"]) for r in rows] == [
        ("spread_aimed_move", 2),
        ("spread_aimed_still", 3),
        ("spread_still", 4),
    ]
    assert [r["largest_launch_angle"] for r in rows] == [
        pytest.approx(0.5, abs=1e-2),
        pytest.approx(0.25, abs=1e-2),
        pytest.approx(1.0, abs=1e-2),
    ]
    assert _rows(lines) == []


def test_a_direct_hit_on_an_enemy_target_gives_the_damage_in_its_own_row() -> None:
    lines = [
        _event("puppet_enemy", 1000, 0, "spawn"),
        _event("puppet_enemy", 1000, 0, "hurt", t=0.3, at=(0.0, 2400.0, 8.0), victim="target", damage=231),
        _event("puppet_enemy", 1000, 0, "detonate", t=0.31, at=(0.0, 2400.0, 50.0)),
        _shot("puppet_enemy", 1000, 0, "detonated", damage=231),
        _event("puppet", 1000, 0, "spawn"),
        _shot("puppet", 1000, 0, "removed"),
    ]
    rows = {(r["try"], r["distance"]): r for r in _rows(lines)}
    assert set(rows) == {("puppet", 1000), ("puppet_enemy", 1000)}
    assert (rows[("puppet_enemy", 1000)]["damage"], rows[("puppet_enemy", 1000)]["detonated"]) == (231, 1)
    assert rows[("puppet", 1000)]["damage"] == 0


def test_the_plugin_plans_the_enemy_and_aimed_tries() -> None:
    source = _source()
    assert "int LAUNCHER_ENEMY_DISTANCES[] = {300, 1000};" in source
    assert "#define LAUNCHER_AIMED_SHOTS 15\n" in source
    assert '"no_enemy"' in source
