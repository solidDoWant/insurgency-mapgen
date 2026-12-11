"""The curriculum's hand-over from movement to aim with rehearsal on, after movement passed, on the real gun model:
the path the full run takes and a run whose movement fails never reaches. Only these two stages are built, which
keeps the memory of the test small."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.sim import curriculum_run
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.curriculum import LEVEL0_AIM, LEVEL0_MOVEMENT
from mapgen.sim.curriculum_run import train_curriculum
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.trainer import TrainConfig
from tests.sim.test_curriculum_run import CONFIG, _release_compiled_programs  # noqa: F401  (autouse fixture)

SMALL = (
    CONFIG.replace("ppo_iterations: 2", "ppo_iterations: 1")
    .replace("aim_iterations: 4", "aim_iterations: 1")
    .replace("exam_episodes: 8", "exam_episodes: 4")
    .replace("checkpoint_every: 3", "checkpoint_every: 1")
    + "aim_bc_steps: 0\nforce_pass: true\nrehearsal_share: 0.5\n"
)


def test_aim_rehearses_movement_with_the_gun_tables_of_its_own_gun_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def two_stages(config: TrainConfig, run_dir: Path) -> dict[str, object]:
        return {LEVEL0_MOVEMENT.name: MovementEnvironment(config, run_dir), LEVEL0_AIM.name: AimEnvironment(config)}

    monkeypatch.setattr(curriculum_run, "environments", two_stages)
    (tmp_path / "source.yaml").write_text(SMALL, encoding="utf-8")
    train_curriculum(tmp_path, config=tmp_path / "source.yaml")
    stages = json.loads((tmp_path / "stages.json").read_text())["stages"]
    assert stages[LEVEL0_AIM.name]["rehearsal"]["stages"] == [LEVEL0_MOVEMENT.name]
    assert stages[LEVEL0_AIM.name]["checkpoints"]
