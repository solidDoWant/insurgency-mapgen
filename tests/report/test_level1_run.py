"""The dashboard reads a level-1 run folder: rows on one step axis, tagged with the stage the run trains."""

from __future__ import annotations

import json
from pathlib import Path

from mapgen.report import dashboard
from mapgen.sim.curriculum import LEVEL1_1V1


def _folder(path: Path, curriculum: str) -> Path:
    path.mkdir()
    (path / "config.yaml").write_text(json.dumps({"curriculum": curriculum}), encoding="utf-8")
    rows = [
        {"phase": "bc", "step": 1, "bc_loss": 0.9},
        {"phase": "bc", "step": 2, "bc_loss": 0.5},
        {"phase": "warm_check", "step": 2, "win_rate": 0.4, "ready": True},
        {"phase": "ppo", "step": 0, "policy_loss": 0.1},
        {"phase": "ppo", "step": 1, "policy_loss": 0.2},
    ]
    (path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_level1_rows_follow_the_warm_start_on_one_step_axis(tmp_path: Path) -> None:
    rows = dashboard._read_metrics(_folder(tmp_path / "run", "level1"))
    assert [(r["phase"], r["step"], r["phase_step"]) for r in rows] == [
        ("bc", 1, 1),
        ("bc", 2, 2),
        ("warm_check", 2, 2),
        ("ppo", 3, 0),
        ("ppo", 4, 1),
    ]
    assert {r["stage"] for r in rows} == {LEVEL1_1V1.name}


def test_the_page_of_a_level1_run_draws_the_curves_of_both_phases(tmp_path: Path) -> None:
    page = dashboard.dashboard_html(_folder(tmp_path / "run", "level1"))
    for key in ("bc_loss", "policy_loss", "win_rate"):
        assert f">{key}<" in page or f"{key}</" in page, key
    assert "phase_step" not in page


def test_other_runs_keep_their_own_steps(tmp_path: Path) -> None:
    rows = dashboard._read_metrics(_folder(tmp_path / "run", "level0"))
    assert [r["step"] for r in rows] == [0, 1, 1, 2, 2]
    assert all("stage" not in r for r in rows)
