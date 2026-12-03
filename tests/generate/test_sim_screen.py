"""The generate loop with the simulator screen: the build service is stubbed at its runner, the simulator is real."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mapgen.generate.gate import run_gate
from mapgen.generate.loop import GenerateError, RecordedBuilds, generate
from mapgen.sim.screen import METRICS, SimScreen, thresholds_document
from tests.generate.test_gate import Router
from tests.generate.test_loop import BUILDER, DIRECTOR, PASS, ScriptedLLM, brief, clock

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
VECTOR = [1.0, 1.0, 0.3, 0.5, 0.5, 0.3, 1.0, 1000.0, 30.0, 0.3]


def screen(*, passes: bool) -> SimScreen:
    """Thresholds that every map is inside of, or that no map can reach (a share of rounds is at most 1)."""
    low = dict.fromkeys(METRICS, -1e9)
    high = dict.fromkeys(METRICS, 1e9)
    if not passes:
        low["first_objective_share"] = high["first_objective_share"] = 2.0
    document = thresholds_document({"a": low, "b": high}, VECTOR, rounds=2, seed=1)
    return SimScreen(document, processes=1)


def run(tmp_path: Path, mode: Any, passes: bool) -> tuple[Any, RecordedBuilds, dict[str, Any]]:
    runner = RecordedBuilds([PASS], [BSP])
    result = generate(
        brief(),
        ScriptedLLM([DIRECTOR, BUILDER]),
        runner,
        tmp_path,
        max_revisions=1,
        clock=clock,
        sim_mode=mode,
        screen=screen(passes=passes),
    )
    return result, runner, json.loads((tmp_path / "first" / "run.json").read_text())


def test_a_revision_that_fails_the_simulator_is_not_sent_to_the_engine(tmp_path: Path) -> None:
    result, runner, document = run(tmp_path, "screen", passes=False)
    assert result.outcome == "failed"
    assert runner.position == 0
    (record,) = document["sim"]["revisions"]
    assert record["engine"] == "skipped"
    assert record["simulator"]["passed"] is False
    assert [v["metric"] for v in record["simulator"]["violations"]] == ["first_objective_share"]
    findings = json.loads((tmp_path / "first" / "r01.findings.json").read_text())
    assert "simulator_thresholds" in json.dumps(findings)
    assert (tmp_path / "first" / "r01.sim.json").is_file()


def test_a_revision_that_passes_the_simulator_is_sent_and_both_verdicts_are_recorded(tmp_path: Path) -> None:
    result, runner, document = run(tmp_path, "screen", passes=True)
    assert result.outcome == "passed"
    assert runner.position == 1
    (record,) = document["sim"]["revisions"]
    assert record["simulator"]["passed"] is True
    assert record["engine"] == "passed"
    assert document["sim"]["mode"] == "screen"
    assert document["sim"]["thresholds_sha256"] == record["simulator"]["thresholds_sha256"]


def test_in_shadow_mode_a_failing_revision_still_goes_to_the_engine_and_both_verdicts_are_recorded(
    tmp_path: Path,
) -> None:
    result, runner, document = run(tmp_path, "shadow", passes=False)
    assert runner.position == 1
    assert result.outcome == "passed"
    (record,) = document["sim"]["revisions"]
    assert record["simulator"]["passed"] is False
    assert record["engine"] == "passed"


def test_with_the_simulator_off_nothing_is_compiled_or_recorded(tmp_path: Path) -> None:
    runner = RecordedBuilds([PASS])
    result = generate(brief(), ScriptedLLM([DIRECTOR, BUILDER]), runner, tmp_path, clock=clock)
    assert result.run["sim"] == {"mode": "off", "simulator_version": None, "thresholds_sha256": None, "revisions": []}
    assert runner.compiles == 0


def test_a_mode_without_a_screen_is_refused(tmp_path: Path) -> None:
    with pytest.raises(GenerateError, match="screen"):
        generate(brief(), ScriptedLLM([]), RecordedBuilds([]), tmp_path, sim_mode="shadow")


def test_the_gate_records_the_verdicts_the_simulator_version_and_the_thresholds_hash(tmp_path: Path) -> None:
    sim = screen(passes=False)
    run_gate(
        Router(),
        RecordedBuilds([PASS], [BSP]),
        tmp_path,
        target=1,
        max_maps=1,
        max_revisions=1,
        commit="abc",
        clock=lambda: 100.0,
        brief_for=lambda seed: brief().model_copy(update={"seed": seed}),
        sim_mode="shadow",
        screen=sim,
    )
    document = json.loads((tmp_path / "streak.json").read_text())
    environment = document["environment"]
    assert (environment["sim_mode"], environment["sim_thresholds_sha256"]) == ("shadow", sim.thresholds_sha256)
    assert environment["sim_version"] == "1"
    (item,) = document["maps"]
    assert [(r["simulator"]["passed"], r["engine"]) for r in item["sim"]] == [(False, "passed")]
