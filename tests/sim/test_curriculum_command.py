"""`mapgen sim train` with the level-0 curriculum config: the command, the shipped configs and the overview page.
Each test plays its own short run or none, so they need no worker that holds the shared runs of
`test_curriculum_run.py` and run in a different stage from it."""

from __future__ import annotations

from pathlib import Path

import pytest

from mapgen.cli import main
from mapgen.report import live
from mapgen.sim.curriculum_run import shared_region_cache, train_curriculum
from mapgen.sim.trainer import read_config
from tests.sim.test_curriculum_run import (  # noqa: F401  (autouse fixtures)
    CONFIG,
    _folder,
    _grenade_regions,
    _release_compiled_programs,
)

REPO = Path(__file__).resolve().parents[2]


def test_the_command_runs_the_curriculum_config(tmp_path: Path) -> None:
    folder = _folder(tmp_path / "command")
    # Wiring only: one iteration per stage, no learning to check.
    tiny = CONFIG.replace("ppo_iterations: 2", "ppo_iterations: 1").replace("_iterations: 4", "_iterations: 1")
    (folder / "source.yaml").write_text(tiny.replace("checkpoint_every: 3", "checkpoint_every: 1"), encoding="utf-8")
    code = main(["sim", "train", "--config", str(folder / "source.yaml"), "--run-dir", str(folder)])
    assert code == 0
    assert (folder / "stages.json").exists()


@pytest.mark.parametrize("name", ["gpu-smoke.yaml", "config.yaml"])
def test_the_shipped_configs_name_the_level0_curriculum(name: str) -> None:
    config = read_config(REPO / "trainer" / name)
    assert config.curriculum == "level0"


def test_the_gpu_smoke_config_gives_two_checkpoints_to_each_stage() -> None:
    config = read_config(REPO / "trainer" / "gpu-smoke.yaml")
    assert config.steps // config.checkpoint_every >= 2
    assert config.aim_iterations // config.checkpoint_every >= 2
    assert config.shoot_iterations // config.checkpoint_every >= 2
    assert config.positional_iterations // config.checkpoint_every >= 2
    assert config.grenade_iterations // config.checkpoint_every >= 2
    assert config.continue_after_cap


def test_the_overview_of_a_running_curriculum_shows_the_rate_and_the_time_left(tmp_path: Path) -> None:
    folder = _folder(tmp_path / "run")
    (folder / "source.yaml").write_text(CONFIG.replace("ppo_iterations: 2", "ppo_iterations: 8"), encoding="utf-8")
    stopped = train_curriculum(folder, config=folder / "source.yaml", stop_after_checkpoints=3)
    assert stopped.stopped is not None
    overview = live.render_pages(folder)["index.html"]
    assert "Left for this stage" in overview
    assert "episodes per minute" in overview


def test_runs_in_one_parent_folder_share_the_default_region_cache(tmp_path: Path) -> None:
    assert shared_region_cache(tmp_path / "runs" / "a") == shared_region_cache(tmp_path / "runs" / "b")
    assert shared_region_cache(tmp_path / "runs" / "a") == (tmp_path / "runs" / "regions").resolve()


def test_the_command_exits_with_two_on_a_missing_config_so_the_launcher_never_retries(tmp_path: Path) -> None:
    assert main(["sim", "train", "--run-dir", str(tmp_path)]) == 2
