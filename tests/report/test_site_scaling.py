import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from mapgen.report import player, site

FIXTURE = Path(__file__).parents[1] / "fixtures" / "synthetic_run"
TRAJECTORY = {"bot": [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], "hits": [[0, 1]], "time_step": 0.1}


def _big_run(root: Path, steps: int) -> Path:
    """A copy of the synthetic run with `steps` checkpoints, each with a trajectory file and one light record."""
    folder = root / f"run-{steps}"
    shutil.copytree(FIXTURE, folder)
    exams = json.loads((folder / "exams.json").read_text(encoding="utf-8"))
    template = exams["exams"][0]
    exams["exams"] = [{**template, "step": 10_000 + i} for i in range(steps)]
    (folder / "exams.json").write_text(json.dumps(exams), encoding="utf-8")
    replays = folder / "replays"
    for i in range(steps):
        stem = f"step-{10_000 + i:08d}"
        (replays / f"{stem}.json").write_text(json.dumps(TRAJECTORY), encoding="utf-8")
        (replays / f"{stem}.episode-0.light.json").write_text("{}", encoding="utf-8")
    return folder


@pytest.fixture
def counters(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    counts = {"replay_dir_listings": 0, "trajectory_reads": 0}
    real_scandir = os.scandir
    real_read = player._read

    def scandir(path: Any = ".") -> Any:
        if Path(os.fspath(path)).name == "replays":
            counts["replay_dir_listings"] += 1
        return real_scandir(path)

    def read(path: Path, folder: Path) -> Any:
        counts["trajectory_reads"] += 1
        return real_read(path, folder)

    monkeypatch.setattr(os, "scandir", scandir)
    monkeypatch.setattr(player, "_read", read)
    return counts


def _build(root: Path, steps: int) -> dict[str, str]:
    run = site._load(_big_run(root, steps), root / "out")
    return site.build_pages(run)


def test_page_build_reads_each_replay_file_a_fixed_number_of_times(tmp_path: Path, counters: dict[str, int]) -> None:
    small, large = 50, 4000
    _build(tmp_path, small)
    small_reads = dict(counters)
    for key in counters:
        counters[key] = 0
    pages = _build(tmp_path, large)
    assert f"episode-{10_000 + large - 1}-0.html" in pages
    assert counters["trajectory_reads"] <= small_reads["trajectory_reads"] * (large / small) * 1.1
    assert counters["replay_dir_listings"] <= small_reads["replay_dir_listings"] + 2
