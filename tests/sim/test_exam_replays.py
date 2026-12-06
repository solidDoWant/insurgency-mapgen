"""Replay videos of a run folder's exam trajectories, and their link from the dashboard."""

import json
from pathlib import Path

import pytest
from PIL import Image

from mapgen.cli import main
from mapgen.report.dashboard import write_dashboard

STEPS = 12


def _trajectories(step: int, scenarios: int = 5) -> dict[str, object]:
    targets = [[0.5 + 0.1 * i, 0.3] for i in range(scenarios)]
    positions = [[[t[0] * k / STEPS, t[1] * k / STEPS] for k in range(STEPS + 1)] for t in targets]
    return {"schema": "trainer_replay", "version": 1, "step": step, "time_step": 0.05, "targets": targets,
            "positions": positions}  # fmt: skip


def _run(base: Path, steps: tuple[int, ...] = (0, 10)) -> Path:
    run = base / "run"
    (run / "replays").mkdir(parents=True)
    (run / "checkpoints").mkdir()
    for step in steps:
        (run / "replays" / f"step-{step:08d}.json").write_text(json.dumps(_trajectories(step)), encoding="utf-8")
        (run / "checkpoints" / f"step-{step:08d}.msgpack").write_bytes(b"x")
    return run


def _files(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_each_checkpoint_gets_one_video_and_the_dashboard_links_it(tmp_path: Path) -> None:
    run = _run(tmp_path)
    assert main(["sim", "exam-replays", str(run)]) == 0
    for step in (0, 10):
        video = run / "replays" / f"step-{step:08d}.gif"
        with Image.open(video) as image:
            assert getattr(image, "n_frames", 0) > STEPS
    page = write_dashboard(run).read_text(encoding="utf-8")
    assert '(<a href="replays/step-00000010.gif">replay video</a>)' in page
    assert '(<a href="replays/step-00000000.gif">replay video</a>)' in page


def test_a_checkpoint_without_a_video_has_no_video_link(tmp_path: Path) -> None:
    run = _run(tmp_path)
    assert "replay video" not in write_dashboard(run).read_text(encoding="utf-8")


def test_two_renders_of_the_same_trajectories_give_identical_bytes(tmp_path: Path) -> None:
    first, second = _run(tmp_path / "a"), _run(tmp_path / "b")
    assert main(["sim", "exam-replays", str(first)]) == 0
    assert main(["sim", "exam-replays", str(second)]) == 0
    assert _files(first) == _files(second)


def test_rendering_changes_only_the_replays_folder(tmp_path: Path) -> None:
    run = _run(tmp_path)
    before = _files(tmp_path)
    assert main(["sim", "exam-replays", str(run)]) == 0
    after = _files(tmp_path)
    assert {k for k in after if k not in before} == {f"run/replays/step-{s:08d}.gif" for s in (0, 10)}
    assert all(after[k] == v for k, v in before.items())


def test_a_run_without_trajectories_or_with_a_broken_file_fails_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["sim", "exam-replays", str(empty)]) == 1
    run = _run(tmp_path, (0,))
    (run / "replays" / "step-00000000.json").write_text('{"targets": []}', encoding="utf-8")
    assert main(["sim", "exam-replays", str(run)]) == 1
    assert "not a usable trajectory file" in capsys.readouterr().err
