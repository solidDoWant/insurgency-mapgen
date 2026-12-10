"""Comparing engine check results with golden values."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.build.engine_check import CACHE_ATTACKER_RUN, CACHE_DEFENDER_RUN
from mapgen.build.golden import CACHE_RUNS, GoldenError, compare, main

GOLDEN_FILE = Path(__file__).resolve().parents[1] / "fixtures" / "engine_golden.json"


def _measure(cycle: float = 1.0, mode: str = "semi", apex: float | None = 50.0) -> dict[str, object]:
    return {
        "schema_version": 5,
        "map": "fixture_measure",
        "jump_apex": None if apex is None else {"value": apex, "tries": 5},
        "mantle": [{"variant": "hold", "highest_cleared": 48.0, "tries": 26}],
        "fire": [
            {
                "weapon": "weapon_m590",
                "class": "shotgun",
                "cycle_seconds": cycle,
                "magazine": 8,
                "mode": mode,
                "tries": 9,
            }
        ],
        "reload": [
            {"weapon": "weapon_m4a1", "class": "rifle", "kind": "empty", "seconds": 2.5, "clip_after": 30, "tries": 3}
        ],
        "reload_round": [],
        "round_by_round": [],
    }


def _golden(*values: dict[str, object]) -> dict[str, object]:
    return {"schema_version": 1, "values": list(values)}


def _measured(name: str, expected: object, tolerance: float | None = 0.25) -> dict[str, object]:
    entry: dict[str, object] = {"name": name, "status": "measured", "expected": expected}
    if tolerance is not None:
        entry["tolerance"] = tolerance
    return entry


def _results(report: dict[str, object]) -> dict[str, str]:
    rows = report["values"]
    assert isinstance(rows, list)
    return {row["name"]: row["result"] for row in rows}


GOLDEN = _golden(
    _measured("jump_apex", 50.0, 0.5),
    _measured("mantle.hold.highest_cleared", 48.0, 0.0),
    _measured("fire.weapon_m590.cycle_seconds", 1.0),
    _measured("fire.weapon_m590.magazine", 8, 0),
    _measured("fire.weapon_m590.mode", "semi", None),
    {"name": "reload.weapon_m4a1.empty.seconds", "status": "pending"},
    {"name": "reload.weapon_m4a1.tactical.seconds", "status": "pending"},
)


def test_results_that_match_every_golden_value_pass() -> None:
    report = compare(GOLDEN, _measure(), None)
    assert report["pass"] is True
    assert _results(report)["fire.weapon_m590.cycle_seconds"] == "ok"


@pytest.mark.parametrize(("cycle", "passes"), [(1.25, True), (0.75, True), (1.26, False), (0.74, False)])
def test_a_value_outside_its_tolerance_fails_and_is_named(cycle: float, passes: bool) -> None:
    report = compare(GOLDEN, _measure(cycle=cycle), None)
    assert report["pass"] is passes
    assert _results(report)["fire.weapon_m590.cycle_seconds"] == ("ok" if passes else "mismatch")


def test_a_measured_value_that_disappears_fails() -> None:
    measure = _measure()
    measure["fire"] = []
    report = compare(GOLDEN, measure, None)
    assert report["pass"] is False
    assert _results(report)["fire.weapon_m590.cycle_seconds"] == "missing"
    assert _results(compare(GOLDEN, _measure(apex=None), None))["jump_apex"] == "missing"


def test_a_different_fire_mode_fails() -> None:
    report = compare(GOLDEN, _measure(mode="auto"), None)
    assert report["pass"] is False
    assert _results(report)["fire.weapon_m590.mode"] == "mismatch"


def test_pending_values_do_not_fail_whether_present_or_not() -> None:
    results = _results(compare(GOLDEN, _measure(), None))
    assert results["reload.weapon_m4a1.empty.seconds"] == "pending"
    assert results["reload.weapon_m4a1.tactical.seconds"] == "pending"


@pytest.mark.parametrize(
    ("status", "aim_pass", "result", "passes"),
    [
        ("known_failure", False, "known_failure", True),
        ("known_failure", True, "now_passes", False),
        ("measured", True, "ok", True),
        ("measured", False, "mismatch", False),
    ],
)
def test_the_aim_test_is_a_known_failure_until_it_passes(
    status: str, aim_pass: bool, result: str, passes: bool
) -> None:
    golden = _golden({"name": "aim", "status": status})
    report = compare(golden, _measure(), _aim(aim_pass))
    assert _results(report)["aim"] == result
    assert report["pass"] is passes


def _aim(passes: bool) -> dict[str, object]:
    view = {"weapon": "weapon_m4a1", "view_pitch": 0.0, "view_yaw": 90.0, "impacts": 5, "pass": passes}
    return {"schema_version": 1, "pass": passes, "views": [view]}


@pytest.mark.parametrize("status", ["known_failure", "measured"])
@pytest.mark.parametrize("aim", [None, {"schema_version": 1, "pass": False, "views": []}])
def test_an_aim_test_with_no_data_fails_and_is_never_a_known_failure(
    status: str, aim: dict[str, object] | None
) -> None:
    report = compare(_golden({"name": "aim", "status": status}), _measure(), aim)
    expected = "missing" if status == "measured" and aim is None else "no_data"
    assert _results(report)["aim"] == expected
    assert report["pass"] is False


@pytest.mark.parametrize("status", ["known_failure", "measured"])
def test_an_aim_test_with_a_planned_view_missing_has_no_data(status: str) -> None:
    # The views it has are all wrong, as a known failure expects, but one planned view has no bullet.
    aim = {**_aim(False), "missing": [{"weapon": "weapon_m4a1", "view_pitch": -20.0, "view_yaw": 270.0}]}
    report = compare(_golden({"name": "aim", "status": status}), _measure(), aim)
    assert _results(report)["aim"] == "no_data"
    assert report["pass"] is False


def test_a_known_failure_value_with_no_data_fails() -> None:
    golden = _golden({"name": "jump_apex", "status": "known_failure", "expected": 50.0, "tolerance": 0.5})
    report = compare(golden, _measure(apex=None), None)
    assert _results(report)["jump_apex"] == "no_data"
    assert report["pass"] is False
    assert _results(compare(golden, _measure(apex=60.0), None))["jump_apex"] == "known_failure"


def test_a_measured_aim_test_with_no_aim_results_fails() -> None:
    report = compare(_golden({"name": "aim", "status": "measured"}), _measure(), None)
    assert _results(report)["aim"] == "missing"
    assert report["pass"] is False


@pytest.mark.parametrize(
    "entry",
    [
        {"name": "jump_apex", "status": "guessed"},
        {"name": "jump_apex", "status": "measured", "expected": 50.0},
        {"name": "jump_apex", "status": "measured", "expected": 50.0, "tolerance": -1.0},
        {"status": "measured", "expected": 50.0, "tolerance": 1.0},
    ],
)
def test_a_malformed_golden_value_stops_the_check(entry: dict[str, object]) -> None:
    with pytest.raises(GoldenError):
        compare(_golden(entry), _measure(), None)


def test_the_committed_golden_values_read_and_guard_the_aim_test() -> None:
    golden = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))
    assert golden["schema_version"] == 1
    results = _results(compare(golden, {}, None))
    # The aim test is measured: a check without its document, or with bullets off the view, fails.
    assert results["aim"] == "missing"
    assert _results(compare(golden, {}, _aim(False)))["aim"] == "mismatch"
    assert _results(compare(golden, {}, _aim(True)))["aim"] == "ok"
    # The aim-distance test is measured too: a check without its document fails.
    assert results["aim_range"] == "missing"
    assert results["fire.weapon_m590.cycle_seconds"] == "missing"
    assert results["reload.weapon_m4a1.empty.seconds"] == "pending"


def test_the_committed_golden_values_fail_a_fire_gate_that_shoots_through_the_teammate() -> None:
    golden = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))
    measure = _measure()
    control = {"tries": 1, "shots_in_line": 0, "teammate_hits": 0, "fired_when_clear": "yes", "in_line_commands": 192}
    measure["fire_control"] = control
    results = _results(compare(golden, measure, None))
    assert [results[f"fire_control.{key}"] for key in ("shots_in_line", "teammate_hits", "fired_when_clear")] == [
        "ok",
        "ok",
        "ok",
    ]
    measure["fire_control"] = {**control, "shots_in_line": 1, "teammate_hits": 1}
    results = _results(compare(golden, measure, None))
    assert results["fire_control.shots_in_line"] == "mismatch"
    assert results["fire_control.teammate_hits"] == "mismatch"
    measure["fire_control"] = {**control, "fired_when_clear": "no"}
    assert _results(compare(golden, measure, None))["fire_control.fired_when_clear"] == "mismatch"


def test_the_check_report_is_the_same_bytes_each_run_and_its_exit_code_follows_the_result(tmp_path: Path) -> None:
    golden, measure = tmp_path / "golden.json", tmp_path / "measure.json"
    golden.write_text(json.dumps(GOLDEN), encoding="utf-8")
    measure.write_text(json.dumps(_measure()), encoding="utf-8")
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    assert main([str(measure), "--golden", str(golden), "--out", str(first)]) == 0
    assert main([str(measure), "--golden", str(golden), "--out", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()
    assert '"schema_version": 1' in first.read_text(encoding="utf-8")
    measure.write_text(json.dumps(_measure(cycle=2.0)), encoding="utf-8")
    assert main([str(measure), "--golden", str(golden), "--out", str(first)]) == 1


def test_the_fire_control_results_are_golden_values() -> None:
    golden = _golden(
        _measured("fire_control.shots_in_line", 0, 0),
        _measured("fire_control.teammate_hits", 0, 0),
        _measured("fire_control.fired_when_clear", "yes", None),
    )
    measure = _measure()
    measure["fire_control"] = {
        "tries": 1,
        "shots_in_line": 0,
        "teammate_hits": 0,
        "fired_when_clear": "yes",
        "in_line_commands": 192,
    }
    assert compare(golden, measure, None)["pass"] is True
    measure["fire_control"] = {
        "tries": 1,
        "shots_in_line": 1,
        "teammate_hits": 0,
        "fired_when_clear": "no",
        "in_line_commands": 192,
    }
    results = _results(compare(golden, measure, None))
    assert results["fire_control.shots_in_line"] == "mismatch"
    assert results["fire_control.fired_when_clear"] == "mismatch"
    assert results["fire_control.teammate_hits"] == "ok"


@pytest.mark.parametrize("status", ["measured", "pending", "known_failure"])
@pytest.mark.parametrize(("in_line", "fails"), [(0, True), (None, True), (1, False)])
def test_a_fire_control_test_whose_teammate_never_stood_in_the_line_fails(
    status: str, in_line: int | None, fails: bool
) -> None:
    def entry(name: str, expected: object, tolerance: float | None) -> dict[str, object]:
        row = _measured(name, expected, tolerance)
        row["status"] = status
        return row

    golden = _golden(
        entry("fire_control.shots_in_line", 0, 0),
        entry("fire_control.teammate_hits", 0, 0),
        entry("fire_control.fired_when_clear", "yes", None),
        _measured("jump_apex", 50.0, 0.5),
    )
    control: dict[str, object] = {"tries": 1, "shots_in_line": 0, "teammate_hits": 0, "fired_when_clear": "yes"}
    if in_line is not None:
        control["in_line_commands"] = in_line
    measure = _measure()
    measure["fire_control"] = control
    results = _results(compare(golden, measure, None))
    usual = {"measured": "ok", "pending": "pending", "known_failure": "now_passes"}[status]
    expected = "teammate_never_in_line" if fails else usual
    names = ("fire_control.shots_in_line", "fire_control.teammate_hits", "fire_control.fired_when_clear")
    assert [results[name] for name in names] == [expected] * 3
    assert results["jump_apex"] == "ok"
    if fails:
        assert compare(golden, measure, None)["pass"] is False


@pytest.mark.parametrize(
    ("source", "engine", "wrong"),
    [
        # The engine racks a weapon on its first draw after a give or a resupply.
        ("give", (1.5313, 1.5157), (0.0, 0.0)),
        ("resupply", (1.5313, 1.5157), (0.0, 0.0)),
        # A weapon that was fired, dropped and picked up again is still racked.
        ("pickup", (0.0, 0.0), (1.5313, 1.5157)),
    ],
)
def test_the_committed_golden_values_hold_the_rack_of_each_source(
    source: str, engine: tuple[float, float], wrong: tuple[float, float]
) -> None:
    golden = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))
    names = [f"rack_extra.weapon_m4a1.{source}.{key}" for key in ("draw_seconds", "fire_seconds")]

    def results(extra: tuple[float, float]) -> list[str]:
        row: dict[str, object] = {"weapon": "weapon_m4a1", "class": "rifle", "source": source, "reason": None}
        row.update(zip(("draw_seconds", "fire_seconds"), extra, strict=True))
        report = _results(compare(golden, {**_measure(), "rack_extra": [row]}, None))
        return [report[name] for name in names]

    assert results(engine) == ["ok", "ok"]
    assert results(wrong) == ["mismatch", "mismatch"]


@pytest.mark.parametrize(
    ("fuse", "kept", "results"),
    [(5.3906, "yes", ["ok", "ok"]), (4.0, "no", ["mismatch", "mismatch"])],
)
def test_the_committed_golden_values_hold_the_frag_fuse_and_the_molotov_cancel(
    fuse: float, kept: str, results: list[str]
) -> None:
    # The engine's values: the frag goes off 5.3906 s after the press of an uncooked overhand throw, and
    # a molotov put away with a weapon switch stays with the player.
    golden = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))
    measure = {
        **_measure(),
        "grenade_fuse": [{"weapon": "weapon_m67", "mode": "overhand", "fuse_seconds": fuse, "fuse_start": None}],
        "grenade_cancel": [
            {
                "weapon": "weapon_molotov",
                "input": "switch",
                "tries": 2,
                "detonated": "no",
                "kept": kept,
                "seconds": 0.0156,
            }
        ],
    }
    report = _results(compare(golden, measure, None))
    names = ["grenade_fuse.weapon_m67.overhand.fuse_seconds", "grenade_cancel.weapon_molotov.switch.kept"]
    assert [report[name] for name in names] == results


def _throw_result(weapon: str, distance: float, mode: str = "overhand", cook: str = "0.0") -> str:
    name = f"grenade.{weapon}.{mode}.{cook}.distance"
    golden = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))
    measure = {"grenade": [{"weapon": weapon, "mode": mode, "cook": float(cook), "distance": distance}]}
    entries = [v for v in golden["values"] if v["name"] == name]
    report = compare(_golden(*entries), measure, None)
    return str(_results(report)[name])


# The distances that all 10 repeated checks on one builder gave for each throw.
BUILDER_THROWS = [
    ("weapon_anm14", "overhand", "0.0", 1087.7),
    ("weapon_anm14", "overhand", "2.5", 566.0),
    ("weapon_anm14", "underhand", "0.0", 1214.5),
    ("weapon_f1", "overhand", "0.0", 1281.3),
    ("weapon_f1", "overhand", "2.5", 1257.2),
    ("weapon_f1", "underhand", "0.0", 1263.3),
    ("weapon_m18", "overhand", "0.0", 1495.9),
    ("weapon_m18", "overhand", "2.5", 1415.5),
    ("weapon_m18", "underhand", "0.0", 1366.4),
    ("weapon_m67", "overhand", "0.0", 1284.7),
    ("weapon_m67", "overhand", "2.5", 1272.4),
    ("weapon_m67", "underhand", "0.0", 1262.6),
    ("weapon_m84", "overhand", "0.0", 1054.7),
    ("weapon_m84", "overhand", "2.5", 598.1),
    ("weapon_m84", "underhand", "0.0", 1160.1),
    ("weapon_molotov", "overhand", "0.0", 461.8),
    ("weapon_molotov", "overhand", "2.5", 461.8),
    ("weapon_molotov", "underhand", "0.0", 461.8),
]


@pytest.mark.parametrize(("weapon", "mode", "cook", "distance"), BUILDER_THROWS)
def test_a_grenade_throw_passes_at_the_distance_the_builder_repeats(
    weapon: str, mode: str, cook: str, distance: float
) -> None:
    assert _throw_result(weapon, distance, mode, cook) == "ok"


@pytest.mark.parametrize(("weapon", "mode", "cook", "distance"), BUILDER_THROWS)
def test_a_grenade_throw_fails_one_unit_away_from_the_distance_the_builder_repeats(
    weapon: str, mode: str, cook: str, distance: float
) -> None:
    results = [_throw_result(weapon, distance + delta, mode, cook) for delta in (-1.0, 1.0)]
    assert results == ["mismatch", "mismatch"]


def test_the_grenade_distance_that_failed_a_check_by_chance_is_the_distance_of_the_builder() -> None:
    assert _throw_result("weapon_m67", 1348.1) == "mismatch"
    assert _throw_result("weapon_m67", 1284.7) == "ok"


def _light_measure(rows: list[dict[str, object]]) -> dict[str, object]:
    return {"light": rows}


_LIGHT_GOLDEN = _golden(_measured("light.dark.near.first_shot", 2.0, 4.0))


def test_a_light_room_without_a_shot_in_any_try_is_reported_and_does_not_fail() -> None:
    row = {"area": "dark", "station": "near", "tries": 3, "shot": "no", "first_shot": None}
    report = compare(_LIGHT_GOLDEN, _light_measure([row]), None)
    assert _results(report) == {"light.dark.near.first_shot": "not_observed"}
    assert report["pass"] is True


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"area": "dark", "station": "near", "tries": 0, "shot": "no", "first_shot": None}],
        [{"area": "dark", "station": "far", "tries": 3, "shot": "no", "first_shot": None}],
        [{"area": "dark", "station": "near", "tries": 3, "shot": "mixed", "first_shot": None}],
    ],
)
def test_a_light_value_that_is_absent_for_another_reason_still_fails(rows: list[dict[str, object]]) -> None:
    report = compare(_LIGHT_GOLDEN, _light_measure(rows), None)
    assert _results(report) == {"light.dark.near.first_shot": "missing"}
    assert report["pass"] is False


CACHE_GOLDEN = _golden(
    _measured("jump_apex", 50.0, 0.5),
    _measured("cache_health", 200.0, 0.0),
    _measured("cache.attacker.blast.weapon_m67.100.0.lost", 150.3, 0.1),
    {"name": "cache.attacker.blast.weapon_rpg7.100.0.lost", "status": "pending"},
)


def test_cache_values_of_a_check_without_the_cache_runs_are_not_run_and_do_not_fail() -> None:
    report = compare(CACHE_GOLDEN, _measure(), None, cache_ran=False)
    assert report["pass"] is True
    assert _results(report) == {
        "cache.attacker.blast.weapon_m67.100.0.lost": "not_run",
        "cache.attacker.blast.weapon_rpg7.100.0.lost": "pending",
        "cache_health": "not_run",
        "jump_apex": "ok",
    }


def test_cache_values_missing_from_a_check_with_the_cache_runs_fail() -> None:
    report = compare(CACHE_GOLDEN, _measure(), None, cache_ran=True)
    assert report["pass"] is False
    assert _results(report)["cache_health"] == "missing"
    assert _results(report)["cache.attacker.blast.weapon_m67.100.0.lost"] == "missing"


def test_a_check_without_the_cache_runs_still_fails_a_missing_value_that_is_not_a_cache_value() -> None:
    report = compare(CACHE_GOLDEN, _measure(apex=None), None, cache_ran=False)
    assert report["pass"] is False
    assert _results(report)["jump_apex"] == "missing"


def test_the_cache_run_names_are_the_runs_of_the_engine_check() -> None:
    assert set(CACHE_RUNS) == {CACHE_ATTACKER_RUN, CACHE_DEFENDER_RUN}


def test_the_command_line_check_leaves_out_the_cache_values_only_when_told(tmp_path: Path) -> None:
    golden, measure = tmp_path / "golden.json", tmp_path / "measure.json"
    golden.write_text(json.dumps(CACHE_GOLDEN), encoding="utf-8")
    measure.write_text(json.dumps(_measure()), encoding="utf-8")
    out = tmp_path / "report.json"
    assert main([str(measure), "--golden", str(golden), "--out", str(out)]) == 1
    assert main([str(measure), "--golden", str(golden), "--out", str(out), "--without-cache"]) == 0
