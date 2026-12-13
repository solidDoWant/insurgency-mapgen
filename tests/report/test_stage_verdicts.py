"""The stage page shows the trainer's own verdict for each rule, and says why a passed stage still trains."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from mapgen.report import site
from mapgen.sim.curriculum import CURRICULUM, TERRAIN_KINDS, curriculum_json, movement_stage
from tests.report.test_site import _plain

NAME = "level0-1-movement"
STAGE = next(s for s in CURRICULUM if s.name == NAME)


def _tie_exam() -> dict[str, Any]:
    """Every rule met except `reach_rate_drop`: 50 of 51 against a perfect scripted bot, inside the exam's spread."""
    kinds = [k for k in TERRAIN_KINDS if k != "ladder"]

    def scores(reach: float) -> dict[str, float]:
        out: dict[str, float] = {"return": 1.0}
        for k in kinds:
            out |= {f"reach_rate_{k}": reach, f"time_{k}": 10.0, f"fall_rate_{k}": 0.0, f"episodes_{k}": 51.0}
        return out

    policy, scripted = scores(1.0), scores(1.0)
    policy["reach_rate_drop"] = 50 / 51
    spread = dict.fromkeys(policy, 0.0) | {"reach_rate_drop": 0.025}
    return {
        "stage": NAME,
        "step": 5500,
        "phase": "ppo",
        "training": {"policy": policy, "scripted": scripted},
        "holdout": {"policy": policy, "scripted": scripted, "spread": spread},
    }


def _page(root: Path, entry: dict[str, Any], exam: dict[str, Any]) -> str:
    run = root / "run"
    run.mkdir()
    (run / "curriculum.json").write_text(json.dumps(curriculum_json(CURRICULUM)), encoding="utf-8")
    (run / "exams.json").write_text(json.dumps({"exams": [exam]}), encoding="utf-8")
    (run / "stages.json").write_text(json.dumps({"stages": {NAME: entry}}), encoding="utf-8")
    site.write_site(run, root / "site")
    return _plain((root / "site" / f"stage-{NAME}.html").read_text(encoding="utf-8"))


def _recorded(exam: dict[str, Any]) -> list[dict[str, Any]]:
    return STAGE.rule_results(exam, exam)


def test_a_shortfall_inside_the_noise_band_reads_as_a_tie_that_passes(tmp_path: Path) -> None:
    exam = _tie_exam()
    results = _recorded(exam)
    drop = next(r for r in results if r["metric"] == "reach_rate_drop")
    assert drop["tie"]
    assert drop["ok"]
    text = _page(tmp_path, {"state": "training", "passed": True, "rule_results": results}, exam)
    assert "✓ tie within noise (\u22120.020, band ±0.025)" in text
    assert "✘ fails" not in text


def test_every_row_verdict_equals_the_trainers(tmp_path: Path) -> None:
    exam = _tie_exam()
    exam["holdout"]["policy"]["time_drop"] = 30.0  # a real failure on another rule
    exam["training"]["policy"]["time_drop"] = 30.0
    results = _recorded(exam)
    text = _page(tmp_path, {"state": "training", "passed": False, "rule_results": results}, exam)
    gating = [r for r in results if r["status"] == "measured" and r["gate"]]
    assert sum(1 for r in gating if not r["ok"]) >= 1
    assert text.count("✘ fails") == sum(1 for r in gating if not r["ok"])
    assert text.count("✓ tie within noise") == sum(1 for r in gating if r["tie"])
    assert text.count("✔ holds") == sum(1 for r in gating if r["ok"] and not r["tie"])


def test_a_run_without_recorded_verdicts_still_renders_its_rules(tmp_path: Path) -> None:
    text = _page(tmp_path, {"state": "training"}, _tie_exam())
    assert re.search(r"\d+ of \d+", text)


def test_a_passed_stage_that_has_not_plateaued_says_how_flat_it_is(tmp_path: Path) -> None:
    entry = {"state": "training", "passed": True, "plateaued": False, "plateau_flat": 2, "plateau_window": 4}
    assert "passed: training until it plateaus (2 of 4 checkpoints flat)" in _page(tmp_path, entry, _tie_exam())


def test_an_old_record_without_the_flat_count_says_no_count(tmp_path: Path) -> None:
    entry = {"state": "training", "passed": True, "plateaued": False}
    text = _page(tmp_path, entry, _tie_exam())
    assert "passed: training until it plateaus" in text
    assert "checkpoints flat" not in text


def test_a_flawed_rule_inside_the_noise_band_shows_the_flaw_not_a_tie(tmp_path: Path) -> None:
    exam = _tie_exam()
    results = _recorded(exam)
    drop = next(r for r in results if r["metric"] == "reach_rate_drop")
    assert drop["tie"]
    drop["flaw"] = "benchmark below the floor"
    drop["ok"] = False
    del drop["reference"]  # an older run did not record it, and its flawed rule failed outright
    text = _page(tmp_path, {"state": "training", "passed": False, "rule_results": results}, exam)
    assert "✘ fails: flawed benchmark (benchmark below the floor)" in text
    assert "tie within noise" not in text


def _flawed_page(root: Path, ok: bool) -> str:
    exam = _tie_exam()
    results = _recorded(exam)
    drop = next(r for r in results if r["metric"] == "reach_rate_drop")
    drop["flaw"] = "benchmark flawed"
    drop["ok"] = ok
    drop["reference"] = 0.05
    root.mkdir()
    entry = {"state": "training", "passed": False, "rule_results": results}
    return _page(root, entry, exam)


def test_a_flawed_rule_judged_against_the_floor_says_so_when_it_holds_and_when_it_fails(tmp_path: Path) -> None:
    held = _flawed_page(tmp_path / "a", True)
    assert "✔ holds: flawed benchmark, judged against its floor 0.05 (benchmark flawed)" in held
    # The page text has no tags: the policy's rate, then the floor the rule was judged at, in the reference column.
    assert "0.9804 0.05 " in held
    failed = _flawed_page(tmp_path / "b", False)
    assert "✘ fails: flawed benchmark, judged against its floor 0.05 (benchmark flawed)" in failed


def test_a_flawed_rule_that_wants_a_lower_rate_says_ceiling() -> None:
    check = {"flaw": "x", "judged_at": 0.95, "ok": True, "better": "lower"}
    assert "judged against its ceiling 0.95" in site._verdict_text(check)


def test_a_ladder_training_run_that_failed_its_ladder_rules_renders_as_failing(tmp_path: Path) -> None:
    stage = movement_stage(True)
    kinds = list(TERRAIN_KINDS)

    def exam(step: int, ladder_reach: float, other_time: float) -> dict[str, Any]:
        def scores(reach: float, time: float) -> dict[str, float]:
            out: dict[str, float] = {"return": 1.0}
            for k in kinds:
                out |= {f"reach_rate_{k}": 1.0, f"time_{k}": time, f"fall_rate_{k}": 0.0, f"episodes_{k}": 100.0}
            out["reach_rate_ladder"] = reach
            return out

        both = {"policy": scores(ladder_reach, other_time), "scripted": scores(1.0, 10.0)}
        return {"stage": NAME, "step": step, "phase": "ppo", "training": both, "holdout": both}

    # Step 1500 beats step 2500 on every rule but the ladder reach rule, which the default curriculum leaves out.
    exams = [exam(500, 0.2, 10.0), exam(1500, 0.1, 5.0), exam(2500, 0.27, 10.0)]
    results = stage.rule_results(exams[2], exams[0])
    assert any(not r["ok"] for r in results)
    run = tmp_path / "run"
    run.mkdir()
    (run / "curriculum.json").write_text(json.dumps(curriculum_json((stage,))), encoding="utf-8")
    (run / "exams.json").write_text(json.dumps({"exams": exams}), encoding="utf-8")
    entry = {"state": "failed", "passed": False, "checkpoint": 2500, "rule_results": results}
    (run / "stages.json").write_text(json.dumps({"stages": {NAME: entry}}), encoding="utf-8")
    site.write_site(run, tmp_path / "site")
    text = _plain((tmp_path / "site" / f"stage-{NAME}.html").read_text(encoding="utf-8"))
    assert "(step 2500)" in text
    assert "Not used" not in text
    assert "✘ fails" in text
    assert f"{sum(1 for r in results if r['gate'] and r['ok'])} of {sum(1 for r in results if r['gate'])}" in text
