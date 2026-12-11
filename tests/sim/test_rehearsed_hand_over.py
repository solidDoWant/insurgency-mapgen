"""The curriculum's hand-over from each stage to the next with rehearsal on, after every stage passed, on the real
gun model: the path the full run takes and a run whose stages fail never reaches."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.sim import curriculum_run
from mapgen.sim.curriculum import (
    LEVEL0_AIM,
    LEVEL0_GRENADES,
    LEVEL0_MOVE_AND_SHOOT,
    LEVEL0_MOVEMENT,
    LEVEL0_POSITIONAL,
)
from mapgen.sim.curriculum_run import train_curriculum
from tests.sim.test_curriculum_run import (  # noqa: F401  (the autouse fixtures)
    CONFIG,
    _grenade_regions,
    _release_compiled_programs,
)


@pytest.mark.parametrize("rays", [0, 4])
def test_every_stage_hands_over_to_the_next_rehearsing_the_stages_that_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rays: int
) -> None:
    # The grenade stage rehearses nothing and compiles the most: the run stops before it, which keeps the memory
    # of this test inside a stage's budget.
    real = curriculum_run.environments
    monkeypatch.setattr(
        curriculum_run, "environments", lambda *a: {k: v for k, v in real(*a).items() if k != LEVEL0_GRENADES.name}
    )
    tiny = CONFIG.replace("ppo_iterations: 2", "ppo_iterations: 1").replace("_iterations: 4", "_iterations: 1")
    text = (
        tiny.replace("rollout_episodes: 4", "rollout_episodes: 8").replace("checkpoint_every: 3", "checkpoint_every: 1")
        + f"force_pass: true\nrays: {rays}\nrehearsal_share: 0.5\n"
    )
    (tmp_path / "source.yaml").write_text(text, encoding="utf-8")
    train_curriculum(tmp_path, config=tmp_path / "source.yaml")
    stages = json.loads((tmp_path / "stages.json").read_text())["stages"]
    seen = {
        name: sorted(stages[name].get("rehearsal", {}).get("stages", []))
        for name in (LEVEL0_AIM.name, LEVEL0_MOVE_AND_SHOOT.name, LEVEL0_POSITIONAL.name)
    }
    assert seen[LEVEL0_AIM.name] == [LEVEL0_MOVEMENT.name]
    assert seen[LEVEL0_MOVE_AND_SHOOT.name] == sorted([LEVEL0_MOVEMENT.name, LEVEL0_AIM.name])
    assert seen[LEVEL0_POSITIONAL.name] == sorted([LEVEL0_MOVEMENT.name, LEVEL0_AIM.name, LEVEL0_MOVE_AND_SHOOT.name])
