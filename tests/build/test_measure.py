"""The engine measurement lines turn into one deterministic JSON document."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from srctools import Vec
from srctools.keyvalues import Keyvalues
from srctools.vmf import VMF

from mapgen.build.measure import MeasureError, main, read_measurements, to_json

LOG = Path(__file__).parent.parent / "fixtures" / "puppet" / "measure_log.txt"
CLASSES = {"weapon_rifle_a": "rifle", "weapon_shotgun_a": "shotgun", "weapon_lmg_a": "lmg"}
PREFIX = "L 12/03/2026 - 10:00:00: mapgen_puppet measure"
# The times a reload line gives besides its reload time, for the tests that do not look at them.
TIMES = " first=0.5 last=0.5 end=3 ended=1"


def read() -> dict[str, object]:
    return read_measurements(LOG.read_text(encoding="utf-8").splitlines(), CLASSES)


def test_jump_apex_is_the_highest_rise_of_the_tries() -> None:
    assert read()["jump_apex"] == {"value": 50.5, "tries": 2}


def test_mantle_reports_the_highest_cleared_height_of_each_variant() -> None:
    assert read()["mantle"] == [
        {"variant": "double", "highest_cleared": 40.0, "tries": 3},
        {"variant": "hold", "highest_cleared": 36.0, "tries": 3},
    ]


def test_reload_is_the_median_of_each_weapon_and_kind_with_the_clip_after_it() -> None:
    assert read()["reload"] == [
        {"weapon": "weapon_lmg_a", "class": "lmg", "kind": "tactical", "seconds": 5.25, "clip_after": 100, "tries": 1},
        {"weapon": "weapon_rifle_a", "class": "rifle", "kind": "empty", "seconds": 3.0, "clip_after": 30, "tries": 2},
        {
            "weapon": "weapon_rifle_a",
            "class": "rifle",
            "kind": "tactical",
            "seconds": 2.375,
            "clip_after": 31,
            "tries": 2,
        },
        {
            "weapon": "weapon_shotgun_a",
            "class": "shotgun",
            "kind": "empty",
            "seconds": 3.5,
            "clip_after": 8,
            "tries": 1,
        },
    ]


def test_tries_of_one_weapon_and_kind_that_disagree_on_the_clip_after_the_reload_are_rejected() -> None:
    lines = [
        f"{PREFIX} reload map=m uid=2 weapon=weapon_rifle_a kind=tactical seconds=2.5 clip_after=31 full=1" + TIMES,
        f"{PREFIX} reload map=m uid=2 weapon=weapon_rifle_a kind=tactical seconds=2.5 clip_after=30 full=1" + TIMES,
    ]
    with pytest.raises(MeasureError):
        read_measurements(lines, CLASSES)
    # The two kinds of one weapon may end with different clips: the chambered round.
    lines[1] = f"{PREFIX} reload map=m uid=2 weapon=weapon_rifle_a kind=empty seconds=2.5 clip_after=30 full=1" + TIMES
    assert [row["clip_after"] for row in read_measurements(lines, CLASSES)["reload"]] == [30, 31]  # ty: ignore[not-iterable]


def test_document_names_the_map_and_schema_version() -> None:
    doc = read()
    assert doc["schema_version"] == 40
    assert doc["map"] == "fixture_measure"


def test_a_variant_with_no_cleared_try_has_no_height() -> None:
    line = (
        f"{PREFIX} mantle map=m uid=1 variant=hold height=32 start_x=-192 start_y=0 start_z=0 end_x=-150 end_y=0"
        " end_z=0 on_ground=1"
    )
    assert read_measurements([line], {})["mantle"] == [{"variant": "hold", "highest_cleared": None, "tries": 1}]


def test_lines_without_measurements_give_an_empty_document() -> None:
    doc = read_measurements(["L 12/03/2026 - 10:00:00: something else"], {})
    assert doc["jump_apex"] is None
    assert doc["mantle"] == []
    assert doc["reload"] == []
    assert doc["fire"] == []
    assert doc["reload_round"] == []
    assert doc["round_by_round"] == []


@pytest.mark.parametrize(
    "line",
    [
        f"{PREFIX} jump_apex map=m uid=1 apex=nan",
        f"{PREFIX} jump_apex map=m uid=1 apex=-1",
        f"{PREFIX} jump_apex map=m uid=1 apex=1001",
        f"{PREFIX} jump_apex map=m uid=1",
        f"{PREFIX} jump_apex map=m uid=1 apex=5 extra=1",
        f"{PREFIX} jump_apex map=m uid=1 apex=5 apex=6",
        f"{PREFIX} jump_apex map=m uid=1 apex",
        f"{PREFIX} mantle map=m uid=1 variant=hold height=32 cleared=1",
        f"{PREFIX} mantle map=m uid=1 variant=hold height=32 start_x=0 start_y=0 start_z=0 end_x=99999 end_y=0"
        " end_z=32 on_ground=1",
        f"{PREFIX} mantle map=m uid=1 variant=hold height=32 start_x=0 start_y=0 start_z=0 end_x=64 end_y=0"
        " end_z=32 on_ground=2",
        f"{PREFIX} reload map=m uid=1 weapon=weapon_unknown kind=empty seconds=2 clip_after=30 full=1" + TIMES,
        f"{PREFIX} reload map=m uid=1 weapon=weapon_rifle_a kind=empty seconds=601 clip_after=30 full=1" + TIMES,
        f"{PREFIX} reload map=m uid=1 weapon=weapon_rifle_a seconds=2",
        f"{PREFIX} reload map=m uid=1 weapon=weapon_rifle_a kind=empty seconds=2",
        f"{PREFIX} reload map=m uid=1 weapon=weapon_rifle_a kind=dry seconds=2 clip_after=30 full=1" + TIMES,
        f"{PREFIX} fly map=m uid=1 apex=5",
        f"{PREFIX} jump_apex map=m uid=1 apex=5" + " " * 600,
    ],
)
def test_a_malformed_measurement_line_is_rejected(line: str) -> None:
    with pytest.raises(MeasureError):
        read_measurements([line], CLASSES)


def test_the_limits_are_accepted_and_one_beyond_is_not() -> None:
    assert read_measurements([f"{PREFIX} jump_apex map=m uid=1 apex=1000"], {})["jump_apex"] == {
        "value": 1000.0,
        "tries": 1,
    }
    with pytest.raises(MeasureError):
        read_measurements([f"{PREFIX} jump_apex map=m uid=1 apex=1000.5"], {})


def test_lines_from_two_maps_are_rejected() -> None:
    lines = [f"{PREFIX} jump_apex map=a uid=1 apex=5", f"{PREFIX} jump_apex map=b uid=1 apex=5"]
    with pytest.raises(MeasureError):
        read_measurements(lines, {})


def test_a_class_outside_the_five_weapon_classes_is_rejected() -> None:
    with pytest.raises(MeasureError):
        read_measurements([], {"weapon_x": "pistol"})


def test_the_command_writes_the_same_bytes_twice(tmp_path: Path) -> None:
    table = tmp_path / "classes.json"
    table.write_text(json.dumps(CLASSES), encoding="utf-8")
    outs = [tmp_path / "a.json", tmp_path / "b.json"]
    for out in outs:
        assert main([str(LOG), str(table), "--out", str(out)]) == 0
    assert outs[0].read_bytes() == outs[1].read_bytes()
    assert outs[0].read_text(encoding="utf-8") == to_json(read())


def test_the_command_fails_on_a_bad_log(tmp_path: Path) -> None:
    bad = tmp_path / "bad.log"
    bad.write_text(f"{PREFIX} jump_apex map=m uid=1 apex=nan\n", encoding="utf-8")
    table = tmp_path / "classes.json"
    table.write_text("{}", encoding="utf-8")
    assert main([str(bad), str(table), "--out", str(tmp_path / "o.json")]) == 1


def test_the_plugin_diagnostic_lines_are_ignored() -> None:
    lines = [
        "L 12/03/2026 - 10:00:00: mapgen_puppet measure_tick uid=2 try=0 t=0.015 buttons=2 rise=0.00 vz=0.0"
        " on_ground=1 ducking=0 stamina=-1.0",
        "L 12/03/2026 - 10:00:00: mapgen_puppet measure_equip uid=2 weapon=weapon_m4a1 active=weapon_m4a1",
        "L 12/03/2026 - 10:00:00: mapgen_puppet measure_failed uid=2 kind=2 weapon=weapon_m4a1 active=none"
        " reason=equip",
        "L 12/03/2026 - 10:00:00: mapgen_puppet measure_wait uid=2 reason=round_not_running action=none alive=1"
        " weapon=weapon_m4a1 flags=65 frozen=1 movetype=0 game_state=3",
        "L 12/03/2026 - 10:00:00: mapgen_puppet measure_start uid=2 tries=60 alive=1 weapon=weapon_m4a1 flags=1"
        " frozen=0 on_ground=1 movetype=2 game_state=4",
        f"{PREFIX} jump_apex map=m uid=2 apex=40.25",
    ]
    assert read_measurements(lines, {})["jump_apex"] == {"value": 40.25, "tries": 1}


VMF_PATH = Path(__file__).parent.parent / "fixtures" / "src" / "fixture_measure.vmf"


def _ledge(height: int) -> tuple[float, float, float, float, float]:
    """The station (x, y), the floor, the face x and the top of the fixture's ledge `height` units high."""
    with VMF_PATH.open(encoding="utf-8") as handle:
        vmf = VMF.parse(Keyvalues.parse(handle))
    station = next(ent for ent in vmf.by_class["info_target"] if ent["targetname"] == f"measure_mantle_{height}")
    origin = Vec.from_str(station["origin"])
    for solid in vmf.brushes:
        lo, hi = solid.get_bbox()
        if lo.y <= origin.y <= hi.y and lo.x > origin.x and hi.z == height and lo.z == 0:
            return origin.x, origin.y, lo.z, lo.x, hi.z
    raise AssertionError(f"no ledge {height} units high in the fixture")


def _mantle_line(height: int, end_x: float, end_z: float, on_ground: int = 1, variant: str = "hold") -> str:
    x, y, floor, _, _ = _ledge(height)
    return (
        f"{PREFIX} mantle map=fixture_measure uid=2 variant={variant} height={height} start_x={x} start_y={y}"
        f" start_z={floor} end_x={end_x} end_y={y} end_z={end_z} on_ground={on_ground}"
    )


def test_a_mantle_try_ending_on_the_ledge_top_clears_that_ledge() -> None:
    _, _, _, face, top = _ledge(44)
    doc = read_measurements([_mantle_line(44, face + 32, top)], {})
    assert doc["mantle"] == [{"variant": "hold", "highest_cleared": 44.0, "tries": 1}]


@pytest.mark.parametrize(
    ("dx", "dz", "on_ground", "cleared"),
    [
        (-32.0, None, 1, False),  # at the foot of the face, on the floor
        (32.0, -2.0, 1, True),  # 2 units below the top is still on it
        (32.0, -2.5, 1, False),
        (-16.0, 0.0, 1, True),  # half the hull past the face rests on the top
        (-16.5, 0.0, 1, False),
        (32.0, 0.0, 0, False),  # above the top but in the air
    ],
)
def test_a_mantle_try_clears_its_ledge_only_when_it_ends_standing_on_the_top(
    dx: float, dz: float | None, on_ground: int, cleared: bool
) -> None:
    _, _, floor, face, top = _ledge(44)
    end_z = floor if dz is None else top + dz
    doc = read_measurements([_mantle_line(44, face + dx, end_z, on_ground)], {})
    assert doc["mantle"] == [{"variant": "hold", "highest_cleared": 44.0 if cleared else None, "tries": 1}]


def test_a_crouch_jump_try_is_decided_by_the_same_rule_from_its_positions() -> None:
    _, _, floor, face, top = _ledge(52)
    lines = [
        # On the top of the 52-unit ledge: cleared.
        _mantle_line(52, face + 8, top, variant="crouch"),
        # Back on the floor at the foot of the 56-unit ledge: not cleared.
        _mantle_line(56, _ledge(56)[3] - 20, floor, variant="crouch"),
        # Past the face of the 60-unit ledge but 3 units below its top: not cleared.
        _mantle_line(60, _ledge(60)[3] + 8, _ledge(60)[4] - 3, variant="crouch"),
    ]
    doc = read_measurements(lines, {})
    assert doc["mantle"] == [{"variant": "crouch", "highest_cleared": 52.0, "tries": 3}]


def test_fire_reports_each_weapon_s_median_cycle_and_its_magazine() -> None:
    lines = [
        f"{PREFIX} fire map=m uid=2 weapon=weapon_shotgun_a magazine=8 cycle=0.9 mode=semi shots=1",
        f"{PREFIX} fire map=m uid=2 weapon=weapon_shotgun_a magazine=8 cycle=1.0 mode=semi shots=1",
        f"{PREFIX} fire map=m uid=2 weapon=weapon_shotgun_a magazine=8 cycle=1.2 mode=semi shots=1",
        f"{PREFIX} fire map=m uid=2 weapon=weapon_rifle_a magazine=30 cycle=0.08 mode=auto shots=11",
    ]
    assert read_measurements(lines, CLASSES)["fire"] == [
        {
            "weapon": "weapon_rifle_a",
            "class": "rifle",
            "cycle_seconds": 0.08,
            "magazine": 30,
            "mode": "auto",
            "tries": 1,
        },
        {
            "weapon": "weapon_shotgun_a",
            "class": "shotgun",
            "cycle_seconds": 1.0,
            "magazine": 8,
            "mode": "semi",
            "tries": 3,
        },
    ]


def test_a_weapon_whose_tries_disagree_on_the_magazine_is_rejected() -> None:
    lines = [
        f"{PREFIX} fire map=m uid=2 weapon=weapon_rifle_a magazine=30 cycle=0.08 mode=semi shots=1",
        f"{PREFIX} fire map=m uid=2 weapon=weapon_rifle_a magazine=29 cycle=0.08 mode=semi shots=1",
    ]
    with pytest.raises(MeasureError):
        read_measurements(lines, CLASSES)


def test_a_weapon_whose_tries_disagree_on_the_fire_mode_is_rejected() -> None:
    lines = [
        f"{PREFIX} fire map=m uid=2 weapon=weapon_rifle_a magazine=30 cycle=0.08 mode=auto shots=11",
        f"{PREFIX} fire map=m uid=2 weapon=weapon_rifle_a magazine=30 cycle=0.11 mode=semi shots=1",
    ]
    with pytest.raises(MeasureError):
        read_measurements(lines, CLASSES)


def test_reload_round_reports_the_median_time_per_round_of_round_by_round_weapons() -> None:
    lines = [
        f"{PREFIX} reload_round map=m uid=2 weapon=weapon_shotgun_a seconds=0.5",
        f"{PREFIX} reload_round map=m uid=2 weapon=weapon_shotgun_a seconds=0.75",
        f"{PREFIX} reload_round map=m uid=2 weapon=weapon_shotgun_a seconds=0.5",
        f"{PREFIX} reload map=m uid=2 weapon=weapon_rifle_a kind=tactical seconds=2.5 clip_after=31 full=1" + TIMES,
    ]
    assert read_measurements(lines, CLASSES)["reload_round"] == [
        {"weapon": "weapon_shotgun_a", "class": "shotgun", "seconds": 0.5, "tries": 3},
    ]


@pytest.mark.parametrize(
    ("line", "ok"),
    [
        (f"{PREFIX} fire map=m uid=2 weapon=weapon_rifle_a magazine=1000 cycle=60 mode=semi shots=1", True),
        (f"{PREFIX} fire map=m uid=2 weapon=weapon_rifle_a magazine=1001 cycle=1 mode=semi shots=1", False),
        (f"{PREFIX} fire map=m uid=2 weapon=weapon_rifle_a magazine=30 cycle=60.5 mode=semi shots=1", False),
        (f"{PREFIX} fire map=m uid=2 weapon=weapon_rifle_a magazine=0 cycle=1 mode=semi shots=1", False),
        (f"{PREFIX} fire map=m uid=2 weapon=weapon_rifle_a magazine=30 cycle=0 mode=semi shots=1", False),
        (f"{PREFIX} fire map=m uid=2 weapon=weapon_rifle_a magazine=2.5 cycle=1 mode=semi shots=1", False),
        (f"{PREFIX} fire map=m uid=2 weapon=weapon_unknown magazine=30 cycle=1 mode=semi shots=1", False),
        (f"{PREFIX} fire map=m uid=2 weapon=weapon_rifle_a magazine=30", False),
        (f"{PREFIX} fire map=m uid=2 weapon=weapon_rifle_a magazine=30 cycle=1 mode=auto shots=1000", True),
        (f"{PREFIX} fire map=m uid=2 weapon=weapon_rifle_a magazine=30 cycle=1 mode=auto shots=1001", False),
        (f"{PREFIX} fire map=m uid=2 weapon=weapon_rifle_a magazine=30 cycle=1 mode=semi shots=0", False),
        (f"{PREFIX} fire map=m uid=2 weapon=weapon_rifle_a magazine=30 cycle=1 mode=burst shots=3", False),
        (f"{PREFIX} fire map=m uid=2 weapon=weapon_rifle_a magazine=30 cycle=1 shots=3", False),
        (f"{PREFIX} reload_round map=m uid=2 weapon=weapon_rifle_a seconds=60", True),
        (f"{PREFIX} reload_round map=m uid=2 weapon=weapon_rifle_a seconds=60.5", False),
        (f"{PREFIX} reload_round map=m uid=2 weapon=weapon_unknown seconds=1", False),
        (
            f"{PREFIX} reload map=m uid=2 weapon=weapon_rifle_a kind=empty seconds=2 clip_after=0 full=1" + TIMES,
            True,
        ),
        (
            f"{PREFIX} reload map=m uid=2 weapon=weapon_rifle_a kind=tactical seconds=2 clip_after=1000 full=1" + TIMES,
            True,
        ),
        (
            f"{PREFIX} reload map=m uid=2 weapon=weapon_rifle_a kind=tactical seconds=2 clip_after=1001 full=1" + TIMES,
            False,
        ),
        (
            f"{PREFIX} reload map=m uid=2 weapon=weapon_rifle_a kind=tactical seconds=2 clip_after=-1 full=1" + TIMES,
            False,
        ),
        (
            f"{PREFIX} reload map=m uid=2 weapon=weapon_rifle_a kind=tactical seconds=2 clip_after=30.5 full=1" + TIMES,
            False,
        ),
    ],
)
def test_fire_and_round_lines_are_bounded(line: str, ok: bool) -> None:
    if ok:
        read_measurements([line], CLASSES)
    else:
        with pytest.raises(MeasureError):
            read_measurements([line], CLASSES)


def _round_by_round(lines: list[str]) -> dict[str, Any]:
    """The only round-by-round entry of the document of ``lines``."""
    entries = read_measurements(lines, CLASSES)["round_by_round"]
    assert isinstance(entries, list)
    [entry] = entries
    assert isinstance(entry, dict)
    return entry


def _shotgun_reload(kind: str, first: float, last: float, end: float, ended: int = 1) -> str:
    return (
        f"{PREFIX} reload map=m uid=2 weapon=weapon_shotgun_a kind={kind} seconds={first} clip_after=8 full=1"
        f" first={first} last={last} end={end} ended={ended}"
    )


def test_round_by_round_gives_the_first_round_and_the_time_per_round_of_each_such_weapon() -> None:
    lines = [
        _shotgun_reload("tactical", 0.6, 0.6, 0.9),
        _shotgun_reload("tactical", 0.8, 0.8, 1.1),
        _shotgun_reload("empty", 1.5, 4.5, 5.0),
        f"{PREFIX} reload_round map=m uid=2 weapon=weapon_shotgun_a seconds=0.5",
        f"{PREFIX} reload_round map=m uid=2 weapon=weapon_shotgun_a seconds=0.75",
        f"{PREFIX} reload_round map=m uid=2 weapon=weapon_shotgun_a seconds=0.5",
        # A magazine weapon has no round-by-round entry.
        f"{PREFIX} reload map=m uid=2 weapon=weapon_rifle_a kind=tactical seconds=2.5 clip_after=31 full=1"
        " first=2.5 last=2.5 end=2.5 ended=1",
    ]
    entry = _round_by_round(lines)
    assert entry["weapon"] == "weapon_shotgun_a"
    assert entry["class"] == "shotgun"
    # The first round of a reload with rounds left, not of one from empty.
    assert entry["first_round_seconds"] == 0.7
    assert entry["round_seconds"] == 0.5


def test_the_chamber_time_is_the_extra_time_an_empty_reload_spends_beyond_its_rounds() -> None:
    lines = [
        # Tactical: 0.5 to the first round, 0.25 from the last round to the end: 0.75 beyond the rounds.
        _shotgun_reload("tactical", 0.5, 1.0, 1.25),
        # Empty: 1.0 to the first round, 0.75 after the last: 1.75 beyond the rounds.
        _shotgun_reload("empty", 1.0, 4.0, 4.75),
        # A reload that ran out of time has no known end and does not count.
        _shotgun_reload("empty", 1.0, 4.0, 15.0, ended=0),
        f"{PREFIX} reload_round map=m uid=2 weapon=weapon_shotgun_a seconds=0.5",
    ]
    entry = _round_by_round(lines)
    assert entry["chamber_seconds"] == 1.0
    # Without an ended reload of both kinds there is nothing to compare.
    entry = _round_by_round(lines[1:])
    assert entry["chamber_seconds"] is None


def test_the_interrupt_gives_its_tries_how_many_stopped_the_reload_and_the_seconds_to_the_shot() -> None:
    lines = [
        f"{PREFIX} reload_round map=m uid=2 weapon=weapon_shotgun_a seconds=0.5",
        f"{PREFIX} interrupt map=m uid=2 weapon=weapon_shotgun_a loaded=3 stopped=1 seconds=0.6",
        f"{PREFIX} interrupt map=m uid=2 weapon=weapon_shotgun_a loaded=3 stopped=1 seconds=0.8",
        f"{PREFIX} interrupt map=m uid=2 weapon=weapon_shotgun_a loaded=8 stopped=0 seconds=3.5",
    ]
    entry = _round_by_round(lines)
    assert entry["interrupt"] == {"tries": 3, "stopped": 2, "seconds": 0.8}
    entry = _round_by_round(lines[:1])
    assert entry["interrupt"] is None


@pytest.mark.parametrize(
    ("line", "ok"),
    [
        (_shotgun_reload("empty", 600, 600, 600), True),
        (_shotgun_reload("empty", 1, 1, 600.5), False),
        (_shotgun_reload("empty", 2, 1, 3), False),
        (_shotgun_reload("empty", 1, 3, 2), False),
        (_shotgun_reload("empty", 1, 2, 3, ended=2), False),
        (f"{PREFIX} reload map=m uid=2 weapon=weapon_shotgun_a kind=empty seconds=1 clip_after=8 full=1", False),
        (f"{PREFIX} interrupt map=m uid=2 weapon=weapon_shotgun_a loaded=1000 stopped=0 seconds=600", True),
        (f"{PREFIX} interrupt map=m uid=2 weapon=weapon_shotgun_a loaded=1001 stopped=0 seconds=1", False),
        (f"{PREFIX} interrupt map=m uid=2 weapon=weapon_shotgun_a loaded=3 stopped=0 seconds=600.5", False),
        (f"{PREFIX} interrupt map=m uid=2 weapon=weapon_shotgun_a loaded=3 stopped=0 seconds=0", False),
        (f"{PREFIX} interrupt map=m uid=2 weapon=weapon_shotgun_a loaded=3 stopped=2 seconds=1", False),
        (f"{PREFIX} interrupt map=m uid=2 weapon=weapon_unknown loaded=3 stopped=1 seconds=1", False),
    ],
)
def test_reload_times_and_interrupt_lines_are_bounded(line: str, ok: bool) -> None:
    if ok:
        read_measurements([line], CLASSES)
    else:
        with pytest.raises(MeasureError):
            read_measurements([line], CLASSES)


def _fire_control(blocked: int, hits: int, clear: int, in_line: int = 192) -> str:
    return (
        f"{PREFIX} fire_control map=m uid=2 teammate=3 commands=192"
        f" shots_in_line={blocked} teammate_hits={hits} clear_shots={clear} in_line={in_line}"
    )


def test_a_run_without_the_fire_control_test_reports_none() -> None:
    assert read()["fire_control"] is None


@pytest.mark.parametrize(
    ("tries", "expected"),
    [
        (
            [(0, 0, 12, 192), (0, 0, 9, 190)],
            {"tries": 2, "shots_in_line": 0, "teammate_hits": 0, "fired_when_clear": "yes", "in_line_commands": 382},
        ),
        (
            [(3, 1, 12, 0), (0, 0, 9, 0)],
            {"tries": 2, "shots_in_line": 3, "teammate_hits": 1, "fired_when_clear": "yes", "in_line_commands": 0},
        ),
        (
            [(0, 0, 12, 5), (0, 0, 0, 0)],
            {"tries": 2, "shots_in_line": 0, "teammate_hits": 0, "fired_when_clear": "no", "in_line_commands": 5},
        ),
    ],
)
def test_fire_control_sums_the_shots_in_line_hits_and_in_line_commands_and_needs_every_clear_phase_to_fire(
    tries: list[tuple[int, int, int, int]], expected: dict[str, object]
) -> None:
    lines = [_fire_control(*t) for t in tries]
    assert read_measurements(lines, CLASSES)["fire_control"] == expected


def test_a_fire_control_line_with_a_missing_or_bad_count_is_rejected() -> None:
    with pytest.raises(MeasureError):
        read_measurements([_fire_control(0, 0, 1).replace(" clear_shots=1", "")], CLASSES)
    with pytest.raises(MeasureError):
        read_measurements([_fire_control(0, 0, 1).replace("shots_in_line=0", "shots_in_line=-1")], CLASSES)
    with pytest.raises(MeasureError):
        read_measurements([_fire_control(0, 0, 1).replace(" in_line=192", "")], CLASSES)


def _step(name: str, weapon: str, status: str, reason: str, *, tries: int, failed: int) -> str:
    return (
        f"{PREFIX} step map=m uid=2 name={name} weapon={weapon} status={status} reason={reason}"
        f" tries={tries} failed={failed}"
    )


def test_every_step_is_reported_and_a_failed_one_with_its_reason() -> None:
    lines = [
        _step("reload_tactical", "weapon_rifle_a", "failed", "partial_magazine", tries=3, failed=1),
        _step("jump", "none", "ok", "none", tries=5, failed=0),
        _step("reload_interrupt", "weapon_rifle_a", "skipped", "not_round_by_round", tries=1, failed=0),
        _step("reload_empty", "weapon_rifle_a", "ok", "none", tries=3, failed=0),
        _step("mantle", "none", "failed", "timeout", tries=9, failed=2),
    ]
    steps = read_measurements(lines, CLASSES)["steps"]
    assert steps == [
        {"name": "jump", "weapon": None, "status": "ok", "reason": None, "tries": 5, "failed": 0},
        {"name": "mantle", "weapon": None, "status": "failed", "reason": "timeout", "tries": 9, "failed": 2},
        {"name": "reload_empty", "weapon": "weapon_rifle_a", "status": "ok", "reason": None, "tries": 3, "failed": 0},
        {
            "name": "reload_interrupt",
            "weapon": "weapon_rifle_a",
            "status": "skipped",
            "reason": "not_round_by_round",
            "tries": 1,
            "failed": 0,
        },
        {
            "name": "reload_tactical",
            "weapon": "weapon_rifle_a",
            "status": "failed",
            "reason": "partial_magazine",
            "tries": 3,
            "failed": 1,
        },
    ]
    # The same steps in another order give the same document.
    assert read_measurements(list(reversed(lines)), CLASSES)["steps"] == steps


def test_a_failed_fire_control_step_is_reported_with_its_reason_and_no_weapon() -> None:
    line = _step("fire_control", "none", "failed", "fire_control_wait", tries=1, failed=1)
    assert read_measurements([line], CLASSES)["steps"] == [
        {
            "name": "fire_control",
            "weapon": None,
            "status": "failed",
            "reason": "fire_control_wait",
            "tries": 1,
            "failed": 1,
        }
    ]


def test_a_fire_control_line_that_names_a_target_player_is_rejected() -> None:
    line = _fire_control(0, 0, 1).replace(" commands=", " target=4 commands=")
    with pytest.raises(MeasureError):
        read_measurements([line], CLASSES)


def test_a_run_without_step_lines_reports_no_steps() -> None:
    assert read_measurements([], CLASSES)["steps"] == []


@pytest.mark.parametrize(
    ("line", "ok"),
    [
        (_step("mantle", "none", "ok", "none", tries=9, failed=0), True),
        (_step("wall", "weapon_lmg_a", "failed", "stance", tries=2, failed=2), True),
        (_step("wall", "weapon_lmg_a", "failed", "stance", tries=2, failed=3), False),
        (_step("crawl", "none", "ok", "none", tries=1, failed=0), False),
        (_step("jump", "none", "done", "none", tries=1, failed=0), False),
        (_step("reload_empty", "weapon_unknown", "ok", "none", tries=3, failed=0), False),
        (_step("jump", "none", "ok", "none", tries=-1, failed=0), False),
        (_step("jump", "none", "ok", "none", tries=1, failed=0).replace(" failed=0", ""), False),
    ],
)
def test_a_step_line_needs_a_known_step_status_and_weapon_and_failed_tries_within_its_tries(
    line: str, ok: bool
) -> None:
    if ok:
        read_measurements([line], CLASSES)
    else:
        with pytest.raises(MeasureError):
            read_measurements([line], CLASSES)


def test_a_part_used_magazine_reload_keeps_its_time_but_gives_no_clip_after() -> None:
    lines = [
        # The tactical try failed (no line); the empty try loaded the part-used magazine it put back.
        f"{PREFIX} reload map=m uid=2 weapon=weapon_rifle_a kind=empty seconds=2.75 clip_after=17 full=0" + TIMES,
        f"{PREFIX} reload map=m uid=2 weapon=weapon_rifle_a kind=empty seconds=2.85 clip_after=5 full=0" + TIMES,
    ]
    entries: Any = read_measurements(lines, CLASSES)["reload"]
    assert entries == [
        {
            "weapon": "weapon_rifle_a",
            "class": "rifle",
            "kind": "empty",
            "seconds": 2.8,
            "clip_after": None,
            "tries": 2,
        }
    ]
    # A full reload gives the clip, and part-used ones do not disagree with it.
    lines.append(
        f"{PREFIX} reload map=m uid=2 weapon=weapon_rifle_a kind=empty seconds=2.8 clip_after=30 full=1" + TIMES
    )
    entries = read_measurements(lines, CLASSES)["reload"]
    assert [(e["clip_after"], e["tries"]) for e in entries] == [(30, 3)]  # ty: ignore[not-iterable]


@pytest.mark.parametrize("full", ["2", "-1", "yes"])
def test_a_reload_line_s_full_flag_must_be_0_or_1(full: str) -> None:
    line = f"{PREFIX} reload map=m uid=2 weapon=weapon_rifle_a kind=empty seconds=2 clip_after=30 full={full}"
    line += TIMES
    with pytest.raises(MeasureError):
        read_measurements([line], CLASSES)


def test_a_negative_chamber_time_is_never_written_and_gives_its_reason() -> None:
    lines = [
        # Tactical: 1.125 to the first round and 0.328 after the last, 1.453 beyond the rounds.
        _shotgun_reload("tactical", 1.125, 1.859, 2.187),
        # Empty: its first round comes sooner, 1.046 beyond the rounds, less than the tactical.
        _shotgun_reload("empty", 0.718, 5.531, 5.859),
        f"{PREFIX} reload_round map=m uid=2 weapon=weapon_shotgun_a seconds=0.734",
    ]
    entry = _round_by_round(lines)
    assert entry["chamber_seconds"] is None
    assert entry["chamber_reason"] == "negative"
    # Equal times are a chamber time of 0, not a failure.
    lines[1] = _shotgun_reload("empty", 1.125, 4.859, 5.187)
    entry = _round_by_round(lines)
    assert entry["chamber_seconds"] == 0.0
    assert entry["chamber_reason"] is None
    entry = _round_by_round(lines[1:])
    assert entry["chamber_seconds"] is None
    assert entry["chamber_reason"] == "missing"


def test_a_reload_line_without_full_reads_as_a_full_reload() -> None:
    # The plugin that writes no full field only logs reloads that loaded a full magazine.
    old = f"{PREFIX} reload map=m uid=2 weapon=weapon_rifle_a kind=empty seconds=2.75 clip_after=30" + TIMES
    new = f"{PREFIX} reload map=m uid=2 weapon=weapon_rifle_a kind=empty seconds=2.75 clip_after=30 full=1" + TIMES
    doc = read_measurements([old], CLASSES)
    assert doc["reload"] == [
        {"weapon": "weapon_rifle_a", "class": "rifle", "kind": "empty", "seconds": 2.75, "clip_after": 30, "tries": 1}
    ]
    assert doc == read_measurements([new], CLASSES)


def test_the_fixture_log_reads_the_same_with_and_without_full_fields() -> None:
    old_lines = LOG.read_text(encoding="utf-8").splitlines()
    new_lines = [
        line.replace(" first=", " full=1 first=", 1) if " measure reload " in line else line for line in old_lines
    ]
    assert new_lines != old_lines
    assert read_measurements(old_lines, CLASSES) == read_measurements(new_lines, CLASSES)


def magazines_line(
    weapon: str, clip_before: int, clip_after: int, before: str, after: str, *, start: str = "0.1"
) -> str:
    return (
        f"{PREFIX} magazines map=m uid=2 weapon={weapon} clip_before={clip_before} clip_after={clip_after}"
        f" start={start} end=2.5 before={before} after={after}"
    )


def test_a_log_without_magazine_lines_has_no_magazines_and_no_rule() -> None:
    doc = read()
    assert doc["magazines"] == []
    assert doc["next_magazine"] == {"rule": None, "reason": "missing", "tries": 0}


@pytest.mark.parametrize(
    ("before", "after", "clip_after", "rule"),
    [
        # The fullest magazine sits in the middle, so each rule loads a different one.
        ("29_30_28", "17_29_28", 30, "fullest"),
        ("29_30_28", "30_28_17", 29, "first"),
        ("29_30_28", "29_30_17", 28, "last"),
    ],
)
def test_the_next_magazine_rule_is_the_one_that_explains_every_tactical_reload(
    before: str, after: str, clip_after: int, rule: str
) -> None:
    lines = [magazines_line("weapon_rifle_a", 17, clip_after, before, after)] * 2
    assert read_measurements(lines, CLASSES)["next_magazine"] == {"rule": rule, "reason": None, "tries": 2}


def test_reloads_that_two_rules_explain_leave_the_rule_open() -> None:
    # Full magazines: any of them could be the one loaded.
    lines = [magazines_line("weapon_rifle_a", 17, 30, "30_30_30", "30_30_17")]
    assert read_measurements(lines, CLASSES)["next_magazine"] == {"rule": None, "reason": "ambiguous", "tries": 1}


def test_reloads_that_no_single_rule_explains_give_no_rule() -> None:
    lines = [
        magazines_line("weapon_rifle_a", 17, 30, "29_30_28", "29_28_17"),
        magazines_line("weapon_lmg_a", 50, 99, "99_100_98", "100_98_50"),
    ]
    assert read_measurements(lines, CLASSES)["next_magazine"] == {"rule": None, "reason": "mixed", "tries": 2}


def test_a_reload_whose_lists_do_not_fit_one_swap_gives_no_rule() -> None:
    lines = [magazines_line("weapon_rifle_a", 17, 30, "29_30_28", "29_28_30")]
    doc = read_measurements(lines, CLASSES)
    assert doc["next_magazine"] == {"rule": None, "reason": "mixed", "tries": 1}
    assert doc["magazines"][0]["loaded"] == [None]  # ty: ignore[not-subscriptable]


def test_magazines_give_each_weapon_its_lists_the_clip_at_the_press_and_the_chambered_round() -> None:
    lines = [
        magazines_line("weapon_rifle_a", 17, 31, "29_30_28", "17_29_28", start="0.2"),
        magazines_line("weapon_rifle_a", 12, 31, "29_30_28", "12_29_28", start="0.4"),
        magazines_line("weapon_lmg_a", 50, 100, "99_100_98", "50_99_98"),
    ]
    assert read_measurements(lines, CLASSES)["magazines"] == [
        {
            "weapon": "weapon_lmg_a",
            "class": "lmg",
            "tries": 1,
            "lowest_clip_before": 50,
            "start_seconds": 0.1,
            "end_seconds": 2.5,
            "before": [[99, 100, 98]],
            "after": [[50, 99, 98]],
            "loaded": [100],
            "chambered_round": "no",
        },
        {
            "weapon": "weapon_rifle_a",
            "class": "rifle",
            "tries": 2,
            "lowest_clip_before": 12,
            "start_seconds": 0.3,
            "end_seconds": 2.5,
            "before": [[29, 30, 28], [29, 30, 28]],
            "after": [[17, 29, 28], [12, 29, 28]],
            "loaded": [30, 30],
            "chambered_round": "yes",
        },
    ]


@pytest.mark.parametrize(
    ("clip_afters", "chambered"),
    [((30, 30), "no"), ((31, 31), "yes"), ((30, 31), "mixed")],
)
def test_a_tactical_reload_keeps_a_chambered_round_when_the_clip_ends_above_the_loaded_magazine(
    clip_afters: tuple[int, int], chambered: str
) -> None:
    lines = [magazines_line("weapon_rifle_a", 17, clip, "29_30_28", "17_29_28") for clip in clip_afters]
    assert read_measurements(lines, CLASSES)["magazines"][0]["chambered_round"] == chambered  # ty: ignore[not-subscriptable]


def test_a_reload_with_no_known_loaded_magazine_has_no_chambered_round() -> None:
    lines = [magazines_line("weapon_rifle_a", 17, 30, "29_30_28", "1_2_3")]
    assert read_measurements(lines, CLASSES)["magazines"][0]["chambered_round"] is None  # ty: ignore[not-subscriptable]


def test_a_reload_that_never_entered_a_reload_has_no_start() -> None:
    lines = [magazines_line("weapon_rifle_a", 17, 30, "29_30_28", "17_29_28", start="-1")]
    assert read_measurements(lines, CLASSES)["magazines"][0]["start_seconds"] is None  # ty: ignore[not-subscriptable]


def test_an_empty_inventory_reads_as_an_empty_list() -> None:
    lines = [magazines_line("weapon_rifle_a", 17, 17, "none", "none")]
    row = read_measurements(lines, CLASSES)["magazines"][0]  # ty: ignore[not-subscriptable]
    assert (row["before"], row["after"], row["loaded"]) == ([[]], [[]], [None])


@pytest.mark.parametrize(
    "bad",
    [
        "before=29__28",
        "before=29_x_28",
        "before=1_2_3_4_5_6_7_8_9",
        "before=1001",
        "clip_before=-1",
        "start=-2",
        "start=3",
    ],
)
def test_a_malformed_magazines_line_is_rejected(bad: str) -> None:
    key = bad.split("=", maxsplit=1)[0]
    line = magazines_line("weapon_rifle_a", 17, 30, "29_30_28", "17_29_28")
    tokens = [bad if token.startswith(f"{key}=") else token for token in line.split(" ")]
    with pytest.raises(MeasureError):
        read_measurements([" ".join(tokens)], CLASSES)


def test_magazine_lines_read_to_the_same_bytes_twice() -> None:
    lines = [
        magazines_line("weapon_rifle_a", 17, 30, "29_30_28", "17_29_28"),
        magazines_line("weapon_lmg_a", 50, 100, "99_100_98", "50_99_98"),
    ]
    assert to_json(read_measurements(lines, CLASSES)) == to_json(read_measurements(lines, CLASSES))
