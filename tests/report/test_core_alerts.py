"""The alerts of a unified-core run's overview, on small made-up run folders."""

import json
from pathlib import Path
from typing import Any

import pytest

from mapgen.report import copy as texts
from mapgen.report import core_alerts, core_run, core_site


def _run(folder: Path, rows: list[dict[str, float]] | None = None) -> Path:
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps({"schema": "core_train_run", "level": "level0"}))
    rows = [{"step": float(i), "mean_reward": float(i)} for i in range(4)] if rows is None else rows
    (folder / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return folder


def _exams(folder: Path, key: str, values: list[float | None], stage: str = "s") -> list[dict[str, Any]]:
    return [
        {"checkpoint": f"step_{i:06d}", "stage": stage, "passed": False, "scores": {} if v is None else {key: v}}
        for i, v in enumerate(values, 1)
    ]


def _overview(folder: Path, exams: list[dict[str, Any]] | None = None) -> str:
    if exams is not None:
        (folder / "exams.json").write_text(json.dumps(exams))
    return core_site.build_pages(folder)["index.html"]


@pytest.mark.parametrize(
    ("values", "alert"),
    [
        ([0.6, 0.7, 0.5, 0.5, 0.4], True),
        ([0.6, 0.7, 0.7, 0.7, 0.2], False),  # one bad exam
        ([0.7, 0.4, 0.4, 0.69], False),  # recovered
        ([0.7, 0.69, 0.68, 0.69], False),  # inside the noise
        ([0.7, 0.5, 0.5], False),  # too few exams
        ([0.7, None, 0.5, None, 0.5], False),  # too few measured exams
        ([0.7, None, 0.5, 0.5, 0.5], True),  # a missing score is not a zero and is left out
    ],
)
def test_only_a_lasting_drop_raises_an_alert(tmp_path: Path, values: list[float | None], alert: bool) -> None:
    index = _overview(_run(tmp_path / "run"), _exams(tmp_path, "win_rate", values))
    assert ("✘ Regression" in index) is alert


def test_lower_is_better_and_a_zero_without_a_value(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    assert "✘ Regression" in _overview(folder, _exams(folder, "aim_yaw_deg", [3, 5, 5, 5]))
    assert "✘ Regression" not in _overview(folder, _exams(folder, "stuck_walk_frac", [0.0, 0.2, 0.2, 0.2]))
    assert "✘ Regression" not in _overview(folder, _exams(folder, "directive_progress_u", [500, 0.0, 0.0, 0.0]))


def test_stages_are_kept_apart(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    mixed = _exams(folder, "win_rate", [0.9, 0.9], "one") + _exams(folder, "win_rate", [0.3, 0.3, 0.3], "two")
    assert "✘ Regression" not in _overview(folder, mixed)
    index = _overview(folder, _exams(folder, "win_rate", [0.9, 0.3, 0.3, 0.3], "one") + mixed[2:])
    assert index.count("✘ Regression") == 1
    assert "<strong>one</strong>" in index


def test_a_stalled_run(tmp_path: Path) -> None:
    rows = [{"step": float(i), "mean_reward": 0.5, "iterations": 2.0} for i in range(3)]
    index = _overview(_run(tmp_path / "stalled", rows))
    assert "<code>mean_reward</code> unchanged for the last 3 logs." in index
    assert "<code>iterations</code>" not in index
    assert "⚠ Stalled" not in _overview(_run(tmp_path / "moving"))


def _replay(folder: Path, step: int) -> None:
    (folder / "replays").mkdir(exist_ok=True)
    track = [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]
    (folder / "replays" / f"step-{step:08d}.json").write_text(json.dumps({"bot": track, "target_track": track}))


def _audit(folder: Path, **document: object) -> None:
    (folder / core_alerts.AUDIT_FILE).write_text(json.dumps({"schema": "collision_audit/1", **document}))


def test_a_replay_audit_links_to_the_replay(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    _replay(folder, 3600)
    clips = [{"ep": 0, "bot": 2, "frame": f, "map": "made_up"} for f in (40, 41, 42, 90)]
    clips.append({"ep": 0, "frame": 7})  # no bot
    gone = {"replay": "x/step-00000100.json", "clips": [{"ep": 0, "bot": 1, "frame": 5}]}
    _audit(folder, mode="replay", replays=[{"replay": "/a/b/step-00003600.json", "clips": clips}, gone])
    index = _overview(folder)
    assert "Bot 2 clipped into a wall: step 3600, map made_up, episode 0, ticks 40\u201342." in index
    assert 'href="player.html?a=3600&amp;episode=0&amp;tick=40&amp;bot=2"' in index
    assert 'href="player.html?a=3600&amp;episode=0&amp;tick=90&amp;bot=2"' in index
    assert "A bot clipped into a wall: step 3600, episode 0, tick 7." in index
    assert "Bot 1 clipped into a wall: step 100" in index  # no replay of that step
    assert index.count(f">{texts.ALERTS['open']}</a>") == 2


def test_the_movement_test_has_no_link_and_many_findings_are_folded(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    freezes = [{"tick": 10 * i, "bot": 0} for i in range(8)]
    _audit(folder, mode="fuzz", maps=[{"map": "made_up", "clips": [], "mid_air_freezes": freezes}])
    index = _overview(folder)
    assert "Bot 0 froze mid-air: map made_up, tick 0." in index
    assert texts.ALERTS["more"].format(count=3) in index
    assert texts.ALERTS["open"] not in index


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "{",
        "[]",
        '{"replays": [{"clips": [{}]}]}',
        '{"schema": "collision_audit/1", "replays": 3, "maps": [1]}',
    ],
)
def test_a_missing_or_broken_audit_file_gives_no_alert(tmp_path: Path, text: str | None) -> None:
    folder = _run(tmp_path / "run")
    if text is not None:
        (folder / core_alerts.AUDIT_FILE).write_text(text)
    assert core_run.is_core_run(folder)
    assert 'class="alerts"' not in _overview(folder)


def test_exams_in_a_file_that_is_not_read_are_said(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    note = texts.ALERTS["exams_unread"]
    assert note not in _overview(folder)
    (folder / "exams_raw.json").write_text("[]")
    assert note in _overview(folder)
    assert note not in _overview(folder, [])
