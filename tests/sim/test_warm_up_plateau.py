"""The cloning part ends early when the hold-out return stops improving."""

import json
from pathlib import Path
from typing import Any

import jax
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


def test_the_dashboard_marks_the_end_of_an_early_warm_up(tmp_path: Path) -> None:
    exam = {"step": 40, "phase": "bc", "warm_up_stop": "step 10: flat since step 5"}
    document = {"schema": "trainer_exams", "version": 1, "exams": [{"step": 0, "phase": "bc"}, exam]}
    (tmp_path / "exams.json").write_text(json.dumps(document), encoding="utf-8")
    page = dashboard_html(tmp_path)
    assert "Warm-up ended early at step 10: flat since step 5" in page


CONFIG = """seed: 3
hidden: 8
ppo_iterations: 2
rollout_episodes: 4
ppo_epochs: 2
episode_seconds: 1.0
exam_episodes: 4
"""


def test_cloning_steps_log_the_loss_of_each_head(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text(CONFIG, encoding="utf-8")
    run = trainer.Trainer(tmp_path, cloning=trainer.Cloning(steps=3, episodes=4, batch=32))
    _, logged, _ = run.train_steps(run._initial(), jax.random.key(1), 2)
    assert float(logged["bc_loss"]) == pytest.approx(
        float(logged["bc_move_loss"]) + float(logged["bc_choice_loss"]) + 0.5 * float(logged["bc_value_loss"]),
        abs=1e-4,
    )


def test_the_aim_stage_reads_its_own_plateau_count() -> None:
    from mapgen.sim.aimstage import AimEnvironment  # noqa: PLC0415

    config = trainer.read_config(Path(__file__).parents[2] / "trainer" / "config.yaml")
    assert config.aim_bc_plateau_exams == 0
    small = config.model_copy(update={"hidden": 8, "exam_episodes": 4, "rollout_episodes": 4})
    assert AimEnvironment(small).trainer.cloning.plateau_exams == 0
    assert AimEnvironment(small.model_copy(update={"aim_bc_plateau_exams": 2})).trainer.cloning.plateau_exams == 2
