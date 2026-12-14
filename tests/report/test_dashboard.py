import json
import re
from pathlib import Path

import pytest

from mapgen.cli import main
from mapgen.report.dashboard import DashboardError, write_dashboard


def _run_folder(root: Path) -> Path:
    run = root / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "exams").mkdir()
    (run / "replays").mkdir()
    (run / "config.yaml").write_text("name: level0\nstage: L0\nlr: 0.001\n", encoding="utf-8")
    rows = [
        {"step": 10, "rounds_per_minute": 120.0, "workers": 4, "stage": "L0", "return": 0.1},
        {"step": 20, "rounds_per_minute": 150.0, "workers": 4, "stage": "L0", "return": 0.4},
    ]
    (run / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    for name in ("ckpt-0010", "ckpt-0020"):
        (run / "checkpoints" / name).write_bytes(b"x")
    (run / "exams" / "exam-0020.json").write_text(
        json.dumps({"checkpoint": "ckpt-0020", "stage": "L0", "scores": {"aim": 0.62}, "elo": {"scripted": 1210}}),
        encoding="utf-8",
    )
    (run / "replays" / "round one.mp4").write_bytes(b"x")
    (run / "replays" / "round-2.gif").write_bytes(b"x")
    return run


def test_page_names_checkpoints_and_links_replays(tmp_path: Path) -> None:
    page = write_dashboard(_run_folder(tmp_path)).read_text(encoding="utf-8")
    assert "ckpt-0010" in page
    assert "ckpt-0020" in page
    assert 'href="replays/round%20one.mp4"' in page
    assert 'href="replays/round-2.gif"' in page
    assert "aim: 0.62" in page
    assert "scripted: 1210" in page
    assert "L0" in page
    assert "rounds_per_minute" in page
    assert "return" in page


def test_page_needs_no_server_or_network(tmp_path: Path) -> None:
    page = write_dashboard(_run_folder(tmp_path)).read_text(encoding="utf-8")
    assert not re.search(r"https?://", page.replace("http://www.w3.org/2000/svg", ""))
    assert "fetch(" not in page
    assert "<script" not in page
    assert "XMLHttpRequest" not in page


def test_links_are_relative_to_the_page(tmp_path: Path) -> None:
    run = _run_folder(tmp_path)
    out = tmp_path / "pages" / "d.html"
    out.parent.mkdir()
    page = write_dashboard(run, out).read_text(encoding="utf-8")
    assert 'href="../run/replays/round-2.gif"' in page


def test_text_from_the_folder_is_escaped(tmp_path: Path) -> None:
    run = _run_folder(tmp_path)
    (run / "config.yaml").write_text('name: "<script>alert(1)</script>"\n', encoding="utf-8")
    (run / "checkpoints" / "<b>x").write_bytes(b"x")
    (run / "exams" / "exam-0020.json").write_text(
        json.dumps({"summary": "<img src=x onerror=y>", "scores": {"<i>": 1}}), encoding="utf-8"
    )
    page = write_dashboard(run).read_text(encoding="utf-8")
    assert "<script" not in page
    assert "<img" not in page
    assert "<b>x" not in page
    assert "<i>" not in page
    assert "&lt;script&gt;" in page


def test_same_folder_gives_same_bytes(tmp_path: Path) -> None:
    run = _run_folder(tmp_path)
    first = write_dashboard(run).read_bytes()
    assert write_dashboard(run).read_bytes() == first


def test_empty_folder_gives_a_page(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    assert "No checkpoints yet" in write_dashboard(tmp_path / "empty").read_text(encoding="utf-8")


def test_bad_metrics_line_is_an_error(tmp_path: Path) -> None:
    run = _run_folder(tmp_path)
    (run / "metrics.jsonl").write_text("not json\n", encoding="utf-8")
    with pytest.raises(DashboardError):
        write_dashboard(run)


def test_dashboard_command_writes_the_page(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _run_folder(tmp_path)
    assert main(["sim", "dashboard", str(run)]) == 0
    assert (run / "dashboard.html").is_file()
    assert main(["sim", "dashboard", str(tmp_path / "missing")]) == 1
    assert "mapgen:" in capsys.readouterr().err


def _page_with_level0(tmp_path: Path, record: dict[str, object]) -> str:
    run = _run_folder(tmp_path)
    (run / "run.json").write_text(json.dumps({"level0": record}), encoding="utf-8")
    return write_dashboard(run).read_text(encoding="utf-8")


def test_page_shows_no_badge_for_a_current_lower_checkpoint(tmp_path: Path) -> None:
    page = _page_with_level0(
        tmp_path, {"source": "checkpoint", "sha256": "ab" * 32, "fingerprint": {"v": 1}, "check": "ok"}
    )
    assert "<code>abababababab</code>" in page
    assert "&#34;v&#34;: 1" in page
    assert "[stale]" not in page
    assert "[re-examined]" not in page


def test_page_badges_a_stale_lower_checkpoint(tmp_path: Path) -> None:
    page = _page_with_level0(
        tmp_path, {"source": "checkpoint", "sha256": "cd" * 32, "fingerprint": {"a": 1}, "check": "retrain"}
    )
    assert "[stale]" in page
    assert "[re-examined]" not in page


def test_page_badges_a_re_examined_lower_checkpoint(tmp_path: Path) -> None:
    page = _page_with_level0(
        tmp_path,
        {
            "source": "checkpoint",
            "sha256": "ef" * 32,
            "fingerprint": {"a": 1},
            "check": "reexamined",
            "models_changed": ["gun"],
        },
    )
    assert "[re-examined]" in page
    assert "changed: gun" in page
    assert "[stale]" not in page
