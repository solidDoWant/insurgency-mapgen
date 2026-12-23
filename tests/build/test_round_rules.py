"""The engine check's ``round_rules`` option: the plugin's lines, their reader and the run."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest
from temporalio.testing import ActivityEnvironment

from mapgen.build import engine_check as ec
from mapgen.build.counterattack import CACHE_CASES, CounterattackError, read_counterattacks
from mapgen.build.counterattack import CASES as COUNTER_CASES
from mapgen.build.gateway import UploadError, read_engine_check_upload
from mapgen.build.models import EngineCheckInput, EngineCheckResult
from mapgen.build.round_rules import CASES, RoundRulesError, missing_cases, read_round_rules
from tests.build.test_engine_check_activity import BUILD, DONE, MAP, RUNS, STAMP, WEAPONS, _setup
from tests.build.test_gateway import AUTH, ENGINE_REQUESTS, engine_check_files, finished, gateway, make_tar

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
SOURCE = (SOURCEMOD / "mapgen_round_rules.inc").read_text()


def _line(kind: str, **values: object) -> str:
    """A line in the plugin's own format, with 0 for each field not given."""
    match = re.search(rf'"mapgen_puppet (round_{kind} [^"]+)"', SOURCE)
    assert match is not None
    fields = [part.split("=")[0] for part in match[1].split()[1:]]
    assert set(values) <= set(fields)
    return f"{STAMP} round_{kind} " + " ".join(f"{name}={values.get(name, 0)}" for name in fields)


def _state(case: str, t: float, since: float, lazy: float, *, counter: int = 0, health: int = 100) -> str:
    return _line("state", case=case, round=1, t=t, since=since, lazy=lazy, counter=counter, health=health)


def _event(case: str, t: float, since: float, name: str) -> str:
    return _line("event", case=case, round=1, t=t, since=since, name=name)


def _row(lines: list[str]) -> dict[str, list[object]]:
    rows: list[dict[str, list[object]]] = read_round_rules(lines)["cases"]
    (row,) = rows
    return row


def test_a_capture_with_a_counterattack_gives_its_times() -> None:
    row = _row([
        _event("counter_killed", 0, -1, "begin"),
        _state("counter_killed", 0, -1, 0.0, health=40),
        _event("counter_killed", 1, -1, "spawn"),
        _state("counter_killed", 14, -1, 0.97, health=40),
        _event("counter_killed", 15, 0, "captured"),
        _event("counter_killed", 15, 0, "spawn"),
        _state("counter_killed", 15, 0, 0.0, health=70),
        _state("counter_killed", 16, 1, 0.0, counter=1),
        _event("counter_killed", 27, 12, "spawn"),
        _event("counter_killed", 37, 22, "spawn"),
        _state("counter_killed", 36, 21, 0.0, counter=1),
        _state("counter_killed", 37.5, 22.5, 0.0),
    ])  # fmt: skip
    assert row["captured"] == [15.0]
    assert (row["spawns_before"], row["spawns_at"], row["wave"]) == ([1], [1], [12.0])
    assert (row["health_before"], row["health_after"]) == ([40.0], [70.0])
    assert row["counterattack"] == [22.5]
    assert row["full"] == [None]


def test_progress_that_falls_gives_the_seconds_to_empty_and_no_capture() -> None:
    lazy = [(0, 0.0), (10, 0.3), (15, 0.5), (16, 0.5), (20, 0.2), (23, 0.0), (24, 0.0)]
    row = _row([_state("fall_defender", t, -1, value) for t, value in lazy])
    assert (row["progress"], row["emptied"], row["captured"]) == ([0.5], [7.0], [None])
    assert row["counterattack"] == [None]


def test_a_contested_capture_is_full_before_it_is_captured() -> None:
    row = _row([
        *(_state("contested", t, -1, min(t / 30, 1.0)) for t in range(0, 41, 5)),
        _event("contested", 40, 0, "captured"),
    ])  # fmt: skip
    assert (row["full"], row["captured"]) == ([30.0], [40.0])


@pytest.mark.parametrize(
    "line",
    [
        f"{STAMP} round_state case=solo round=1 t=1.0",
        _state("solo", 1, -1, 0.0).replace("lazy=0.0", "lazy=x"),
        _state("nothing", 1, -1, 0.0),
    ],
)
def test_a_line_that_does_not_read_is_an_error(line: str) -> None:
    with pytest.raises(RoundRulesError):
        read_round_rules([line])


def test_the_reader_knows_the_cases_of_the_plugin_and_the_image_gets_the_include() -> None:
    names = re.search(r"RR_NAMES\[[^=]*= \{([^}]*)\}", SOURCE)
    assert names is not None
    assert tuple(re.findall(r'"(\w+)"', names[1])) == CASES
    assert re.search(rf"#define RR_ATTACKERS {ec.ROUND_RULES_PUPPETS}\n", SOURCE)
    assert re.search(rf"#define RR_DEFENDERS {ec.ROUND_RULES_INSURGENTS}\n", SOURCE)
    path = "images/builder/sourcemod/mapgen_round_rules.inc"
    assert path in (ROOT / "images/builder/Dockerfile").read_text()
    assert f"!{path}" in (ROOT / ".dockerignore").read_text()


def test_the_run_is_the_only_one_and_lasts_no_longer_than_a_run_may() -> None:
    longest = re.search(r"RR_LONGEST\[RR_CASES\] = \{([^}]*)\}", SOURCE)
    assert longest is not None
    seconds = 2 * sum(map(float, longest[1].split(","))) / ec.TIMESCALE
    assert seconds <= ec.ROUND_RULES_SECONDS < 600
    run = ec.round_rules_run()
    assert dict(run.convars) == {"mapgen_puppet_measure": "1", "mapgen_puppet_measure_round_rules": "1"}
    assert ec.RunProgress().read(_event("solo", 0, -1, "begin"), 1.0)


def _check(
    tmp_path: Path, cases: tuple[str, ...], counter_cases: tuple[str, ...] = COUNTER_CASES
) -> tuple[EngineCheckResult, Path]:
    played = [*(_state(case, 0, -1, 0.0) for case in cases), DONE]
    counted = [_counter(case) for case in counter_cases]
    acts, folder = _setup(tmp_path, {**RUNS, "round-rules": played, "counterattack": [*counted, DONE]})
    asked = EngineCheckInput(build_id=BUILD, map_name=MAP, weapons=WEAPONS, round_rules=True)
    return asyncio.run(ActivityEnvironment().run(acts.engine_check, asked)), folder


def test_the_check_plays_only_these_runs_and_writes_their_files(tmp_path: Path) -> None:
    result, folder = _check(tmp_path, CASES)
    assert result.status == "ok", result.errors
    assert sorted(run.name for run in result.runs) == ["counterattack", "round-rules"]
    assert "counterattack.json" in result.files
    assert "round_rules.json" in result.files
    document = json.loads((folder / "round_rules.json").read_text())
    assert [row["case"] for row in document["cases"]] == list(CASES)


def test_a_case_that_the_plugin_left_out_fails_the_check(tmp_path: Path) -> None:
    result, _ = _check(tmp_path, CASES[1:])
    assert result.status == "runs_failed"
    assert "cases without a line: solo" in result.errors[-1]
    assert missing_cases(read_round_rules([])) == list(CASES)


def test_the_gateway_takes_the_option_alone(tmp_path: Path) -> None:
    with pytest.raises(UploadError, match="leave out movement"):
        read_engine_check_upload(make_tar(engine_check_files(round_rules=True, movement=True)))

    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            resp = await http.post("/engine-checks", data=make_tar(engine_check_files(round_rules=True)), headers=AUTH)
            assert resp.status == 202, await resp.text()
            build_id = (await resp.json())["build_id"]
            await finished(http, client, build_id)
            assert ENGINE_REQUESTS[build_id].round_rules is True

    asyncio.run(go())


def _counter(case: str, counter: int = 0, status: str = "ok", before: int = 0, alive: int = 6) -> str:
    return (
        f"L 12/23/2026 - 14:50:10: mapgen_puppet counter case={case} try=1 status={status} team=6 alive={alive} "
        f"defenders=2 point=0 type=-1 before={before} counter={counter}"
    )


def test_the_counterattack_lines_are_counted_by_case_and_state() -> None:
    lines = [_counter("alive6", 1), _counter("alive6"), _counter("alive2", 1, alive=2)]
    lines += [_counter("alive6", 1, status="no_capture"), _counter("alive6", 1, before=1), "other line"]
    document = read_counterattacks(lines)
    assert document["failed"] == 2
    counts = [(row["case"], row["alive"], row["captures"], row["counterattacks"]) for row in document["cases"]]
    assert counts == [("alive6", 6, 2, 1), ("alive2", 2, 1, 1)]
    with pytest.raises(CounterattackError):
        read_counterattacks([_counter("nothing")])


def test_a_counterattack_case_without_a_capture_fails_the_check(tmp_path: Path) -> None:
    result, _ = _check(tmp_path, CASES, COUNTER_CASES[1:])
    assert result.status == "runs_failed"
    assert "cases without a capture: alive1" in result.errors[-1]


def test_the_counterattack_run_has_the_round_rules_puppets_and_the_plugin_has_its_cases() -> None:
    source = (SOURCEMOD / "mapgen_counterattack.inc").read_text()
    names = re.search(r"CA_NAMES\[CA_CASES\]\[\] = \{([^}]*)\}", source)
    assert names is not None
    assert set(re.findall(r'"(\w+)"', names[1])) == {*COUNTER_CASES, *CACHE_CASES}
    run, rules = ec.counterattack_run(), ec.round_rules_run()
    assert (run.puppets, run.insurgents) == (rules.puppets, rules.insurgents)
    assert dict(run.convars) == {**dict(rules.convars), "mapgen_puppet_measure_counterattack": "1"}
    assert ec.COUNTERATTACK_SECONDS < 600
    path = "images/builder/sourcemod/mapgen_counterattack.inc"
    assert path in (ROOT / "images/builder/Dockerfile").read_text()
    assert f"!{path}" in (ROOT / ".dockerignore").read_text()
