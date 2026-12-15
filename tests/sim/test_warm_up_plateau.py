"""The cloning part ends early when the hold-out return stops improving."""

import json
from pathlib import Path
from typing import Any

import pytest

from mapgen.report.dashboard import dashboard_html
from mapgen.sim import trainer


def _exam(step: int, value: float) -> dict[str, Any]:
    return {"step": step, "holdout": {"policy": {"return": value}}}


def test_no_plateau_while_the_return_still_rises() -> None:
    exams = [_exam(s, v) for s, v in [(0, -9.0), (10, -5.0), (20, -3.0), (30, -1.0)]]
    assert trainer.warm_up_plateau(exams, 2, 100) is None


def test_a_plateau_is_found_after_the_given_count_of_flat_exams() -> None:
    flat = [_exam(0, -9.0), _exam(10, -5.0), _exam(20, -5.0), _exam(30, -5.01)]
    assert trainer.warm_up_plateau(flat[:3], 2, 100) is None  # one flat exam is not enough
    assert trainer.warm_up_plateau(flat, 2, 100) is not None


def test_an_exam_just_above_the_noise_band_is_an_improvement() -> None:
    # The band is 5% of the best value (2.5 of 50 here).
    assert trainer.warm_up_plateau([_exam(10, 50.0), _exam(20, 52.5)], 1, 100) is not None
    assert trainer.warm_up_plateau([_exam(10, 50.0), _exam(20, 52.6)], 1, 100) is None


def test_the_rule_is_off_at_zero_and_ignores_exams_at_or_after_the_cap() -> None:
    flat = [_exam(10, 1.0), _exam(20, 1.0), _exam(30, 1.0)]
    assert trainer.warm_up_plateau(flat, 0, 100) is None
    assert trainer.warm_up_plateau(flat, 1, 20) is None  # only the exam at step 10 is before the cap


CONFIG = """seed: 3
stage: movement
hidden: 8
bc_steps: 40
bc_episodes: 4
bc_batch: 32
bc_plateau_exams: 1
ppo_iterations: 2
rollout_episodes: 4
ppo_epochs: 2
episode_seconds: 1.0
checkpoint_every: 5
log_every: 5
exam_episodes: 4
"""


def test_a_run_jumps_to_ppo_when_the_rule_fires_and_says_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "config.yaml").write_text(CONFIG, encoding="utf-8")
    seen: list[int] = []

    def rule(exams: list[dict[str, Any]], checks: int, bc_steps: int) -> str | None:
        seen.append(exams[-1]["step"])
        return "flat" if exams[-1]["step"] == 10 else None

    monkeypatch.setattr(trainer, "warm_up_plateau", rule)
    assert trainer.train(folder) == 42
    exams = json.loads((folder / "exams.json").read_text())["exams"]
    assert [e["step"] for e in exams if e["step"] < 40] == [0, 5, 10]
    assert set(exams[1]["holdout"]["spread"]) >= {"return", "path_error"}  # the rule's noise band
    stopped = [e for e in exams if "warm_up_stop" in e]
    assert [e["step"] for e in stopped] == [40]
    assert "flat" in stopped[0]["warm_up_stop"]
    assert exams[-1]["step"] == 42
    assert exams[-1]["phase"] == "ppo"


def test_the_dashboard_marks_the_end_of_an_early_warm_up(tmp_path: Path) -> None:
    exam = {"step": 40, "phase": "bc", "warm_up_stop": "step 10: flat since step 5"}
    document = {"schema": "trainer_exams", "version": 1, "exams": [{"step": 0, "phase": "bc"}, exam]}
    (tmp_path / "exams.json").write_text(json.dumps(document), encoding="utf-8")
    page = dashboard_html(tmp_path)
    assert "Warm-up ended early at step 10: flat since step 5" in page


def test_cloning_lines_log_the_loss_of_each_head(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "config.yaml").write_text(
        CONFIG.replace("bc_plateau_exams: 1", "bc_plateau_exams: 0").replace("bc_steps: 40", "bc_steps: 5"),
        encoding="utf-8",
    )
    trainer.train(folder)
    lines = [json.loads(x) for x in (folder / "metrics.jsonl").read_text().splitlines()]
    cloning = [x for x in lines if x["phase"] == "bc"]
    assert cloning
    for line in cloning:
        assert line["bc_loss"] == pytest.approx(
            line["bc_move_loss"] + line["bc_choice_loss"] + 0.5 * line["bc_value_loss"], abs=1e-4
        )


CURRICULUM = """\
curriculum: level0
hidden: 16
bc_steps: 12
bc_plateau_exams: 1
bc_episodes: 2
bc_batch: 16
ppo_iterations: 2
rollout_episodes: 2
exam_episodes: 4
episode_seconds: 1.0
checkpoint_every: 3
log_every: 3
"""


def test_a_curriculum_movement_stage_jumps_to_ppo_when_the_rule_fires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mapgen.sim import curriculum_trainer  # noqa: PLC0415
    from mapgen.sim.curriculum_run import train_curriculum  # noqa: PLC0415

    calls: list[list[int]] = []

    def rule(exams: list[dict[str, Any]], checks: int, bc_steps: int) -> str | None:
        calls.append([e["step"] for e in exams])
        return "flat" if len(exams) == 2 else None

    monkeypatch.setattr(curriculum_trainer, "warm_up_plateau", rule)
    (tmp_path / "source.yaml").write_text(CURRICULUM, encoding="utf-8")
    train_curriculum(tmp_path, config=tmp_path / "source.yaml", stop_after_checkpoints=3)
    assert calls[:2] == [[3], [3, 6]]  # exam steps are the stage's own, from its start
    exams = json.loads((tmp_path / "exams.json").read_text())["exams"]
    movement = [e for e in exams if e["stage"] == "level0-1-movement"]
    assert [e["step"] for e in movement] == [3, 6, 12]
    assert "warm_up_stop" not in movement[1]
    assert "flat" in movement[2]["warm_up_stop"]
    assert "Warm-up ended early at step 6: flat" in dashboard_html(tmp_path)


def test_the_default_applies_the_rule_to_the_movement_stage_only(tmp_path: Path) -> None:
    from mapgen.sim.aimstage import AimEnvironment  # noqa: PLC0415

    config = trainer.read_config(Path(__file__).parents[2] / "trainer" / "config.yaml")
    assert config.bc_plateau_exams == 3
    assert config.aim_bc_plateau_exams == 0
    small = config.model_copy(update={"hidden": 8, "bc_steps": 2, "exam_episodes": 4, "rollout_episodes": 4})
    assert AimEnvironment(small).trainer.config.bc_plateau_exams == 0


def test_a_plain_aim_run_ignores_the_rule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "config.yaml").write_text(CONFIG.replace("stage: movement", "stage: aim"), encoding="utf-8")
    monkeypatch.setattr(trainer, "warm_up_plateau", lambda exams, checks, bc_steps: "flat" if checks else None)
    trainer.train(folder)
    exams = json.loads((folder / "exams.json").read_text())["exams"]
    assert not [e for e in exams if "warm_up_stop" in e]
    assert [e["step"] for e in exams if e["step"] <= 40] == [0, 5, 10, 15, 20, 25, 30, 35, 40]
