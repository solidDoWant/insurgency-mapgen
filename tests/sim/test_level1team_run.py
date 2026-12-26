"""`mapgen sim team-exam` on a tiny level-1 run."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from mapgen.cli import main
from mapgen.sim import level1run
from mapgen.sim.regions import RegionSource
from mapgen.sim.screen import load_sim_map
from tests.sim.test_level1run import BSP, LEVEL1, MESH, TRAINER

pytestmark = [pytest.mark.slow_bench, pytest.mark.xdist_group("level1trainer")]


@pytest.fixture(autouse=True)
def _sources(monkeypatch: pytest.MonkeyPatch) -> None:
    source = RegionSource(load_sim_map(BSP), MESH)
    monkeypatch.setattr(level1run, "shared_sources", lambda *_a, **_k: {"fixture_checkpoint": source})


def _config(folder: Path, mode: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "config.yaml"
    level1 = {
        **LEVEL1,
        **TRAINER,
        "stage": "level1-2-many-v-many",
        "start_from": "untrained",
        "learners": 2,
        "opponents_count": 2,
        "rewards": {"share_mode": mode},
    }
    path.write_text(
        json.dumps({"curriculum": "level1", "region_files": str(folder), "region_count": 2, "level1": level1}),
        encoding="utf-8",
    )
    return path


def test_the_command_labels_the_report_with_the_runs_share_mode(tmp_path: Path) -> None:
    run = tmp_path / "run"
    assert main(["sim", "train", "--sim-backend", "legacy", "--config", str(_config(run, "local"))]) == 0
    out = tmp_path / "team.json"
    args = ["sim", "team-exam", str(run), "--training-regions", "--games", "4", "--regions", "1", "--out", str(out)]
    assert main(args) == 0
    report = json.loads(out.read_text())
    assert report["schema_name"] == "level1_team_exam"
    assert report["share_mode"] == "local"
    assert report["checkpoint"] == "level1-00002"
    assert report["measures"]["rounds"] == 4
    again = tmp_path / "again.json"
    assert main([*args[:-1], str(again)]) == 0
    assert again.read_bytes() == out.read_bytes()


def test_the_command_refuses_a_run_folder_without_checkpoints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["sim", "team-exam", str(tmp_path)]) == 1
    assert "level1-N checkpoint" in capsys.readouterr().err


@pytest.fixture
def trained(tmp_path: Path) -> Path:
    run = tmp_path / "trained"
    assert main(["sim", "train", "--sim-backend", "legacy", "--config", str(_config(run, "team"))]) == 0
    return run


def _team_exam(run: Path, *extra: str) -> int:
    return main(["sim", "team-exam", str(run), "--training-regions", "--regions", "1", *extra])


def test_the_command_refuses_a_checkpoint_without_a_fingerprint_file(
    trained: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "copy"
    shutil.copytree(trained, run)
    for sidecar in (run / "checkpoints").glob("level1-*.fingerprint.json"):
        sidecar.unlink()
    assert _team_exam(run, "--games", "4") == 1
    assert "layout cannot be confirmed" in capsys.readouterr().err


def test_the_command_refuses_a_checkpoint_whose_fingerprint_differs(
    trained: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "copy"
    shutil.copytree(trained, run)
    for sidecar in (run / "checkpoints").glob("level1-*.fingerprint.json"):
        document = json.loads(sidecar.read_text())
        document["layout"] = {**document["layout"], "added_by_an_older_code": 1}
        sidecar.write_text(json.dumps(document))
    assert _team_exam(run, "--games", "4") == 1
    assert "retrain level 1" in capsys.readouterr().err


def test_the_command_refuses_fewer_than_one_game(trained: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _team_exam(trained, "--games", "0") == 1
    assert "games must be at least 1" in capsys.readouterr().err


def test_a_pool_of_spawn_workers_gives_the_serial_reports_bytes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "run"
    assert main(["sim", "train", "--sim-backend", "legacy", "--config", str(_config(run, "team"))]) == 0
    serial, pooled = tmp_path / "serial.json", tmp_path / "pooled.json"
    base = ["sim", "team-exam", str(run), "--training-regions", "--games", "16", "--regions", "2"]
    assert main([*base, "--workers", "1", "--out", str(serial)]) == 0
    assert main([*base, "--workers", "2", "--out", str(pooled)]) == 0
    assert json.loads(serial.read_text())["measures"]["rounds"] == 16
    assert pooled.read_bytes() == serial.read_bytes()
    assert "games 8/8" in capsys.readouterr().err


@pytest.mark.parametrize("count", ["0", "-1"])
def test_the_command_refuses_a_worker_count_below_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], count: str
) -> None:
    run = tmp_path / "run"
    assert main(["sim", "train", "--sim-backend", "legacy", "--config", str(_config(run, "team"))]) == 0
    assert _team_exam(run, "--workers", count) == 1
    assert "workers must be at least 1" in capsys.readouterr().err
