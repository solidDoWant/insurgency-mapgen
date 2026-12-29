"""The live server over a folder of runs, each with a folder per level."""

from __future__ import annotations

import json
import shutil
import threading
import urllib.error
import urllib.request
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

from mapgen.report import copy as texts
from mapgen.report import core_alerts, core_run, live, player, runs

ODD = "v9 <b>&#?% 'q'"


def _level(folder: Path, level: int = 0, steps: int = 3) -> Path:
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps({"schema": "core_train_run", "level": f"level{level}"}))
    rows = "".join(json.dumps({"step": i, "mean_reward": i / 10}) + "\n" for i in range(1, steps + 1))
    (folder / "metrics.jsonl").write_text(rows)
    return folder


def _raw_exams(folder: Path) -> None:
    entry = {
        "stage": "l1_8v8",
        "step": 7800,
        "elo": 1000.0,
        "gate_score": 1.17,
        "policy": {"win_rate": 0.25, "aim_yaw_error_deg": 4.5},
        "baselines": {"scripted": {"win_rate": 0.5}},
    }
    (folder / "exams_raw.json").write_text(json.dumps({"exams": [entry]}))


@contextmanager
def _served(folder: Path) -> Generator[str]:
    server = live.make_server(folder, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def _get(url: str) -> tuple[int, str, str]:
    """The status, the address after redirects and the body."""
    try:
        with urllib.request.urlopen(url) as answer:
            return answer.status, answer.url, answer.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, url, ""


def _document(url: str) -> Any:
    return json.loads(_get(url)[2])


def test_a_new_run_appears_and_a_vanished_one_breaks_nothing(tmp_path: Path) -> None:
    _level(tmp_path / "v1" / "l0")
    with _served(tmp_path) as url:
        assert _document(url + "/api/levels")["levels"] == ["v1/l0"]
        half = tmp_path / "v2" / "l0"
        half.mkdir(parents=True)
        assert _document(url + "/api/levels")["levels"] == ["v1/l0"]
        (half / "run.json").write_text('{"schema": "core_train_run", "lev')
        assert _document(url + "/api/levels")["levels"] == ["v2/l0", "v1/l0"]
        assert _get(url + "/index.html")[0] == 200
        assert _get(url + "/v2/l0/index.html")[0] == 200
        assert _get(url + "/v1/l0/index.html")[0] == 200
        shutil.rmtree(tmp_path / "v1")
        assert _document(url + "/api/levels")["levels"] == ["v2/l0"]
        assert _get(url + "/v1/l0/index.html")[0] == 404
        assert _get(url + "/index.html")[0] == 200
        shutil.rmtree(tmp_path / "v2")
        assert texts.RUNS["none"] in _get(url + "/index.html")[2]


def test_the_switcher_keeps_the_page_and_escapes_names(tmp_path: Path) -> None:
    _level(tmp_path / "v1" / "l0")
    _level(tmp_path / ODD / "l0")
    _level(tmp_path / ODD / "l1", level=1)
    with _served(tmp_path) as url:
        status, _, page = _get(f"{url}/v1/l0/metrics.html")
        assert status == 200
        assert f'href="../../{quote(ODD, safe="")}/l0/metrics.html"' in page
        assert "<b>&#" not in page
        status, _, page = _get(f"{url}/{quote(ODD, safe='')}/l1/checkpoints.html")
        assert status == 200
        assert 'href="../../v1/l0/checkpoints.html"' in page
        assert 'href="../../index.html"' in page
        # without the closing slash, and for the run's own page
        assert _get(f"{url}/{quote(ODD, safe='')}/l1")[1].endswith("/l1/")
        assert 'href="l1/index.html"' in _get(f"{url}/{quote(ODD, safe='')}/")[2]
        assert _get(f"{url}/{quote(ODD, safe='')}/l1/site.js")[0] == 200
        # a page this level lacks goes to its overview
        assert _get(f"{url}/v1/l0/player.html")[1].endswith("/v1/l0/index.html")


def test_only_listed_names_are_served(tmp_path: Path) -> None:
    root = tmp_path / "root"
    _level(root / "v1" / "l0")
    _level(tmp_path / "outside" / "l0")
    with _served(root) as url:
        for path in ("/../outside/l0/index.html", "/%2e%2e/outside/l0/index.html", "/v1/%2e%2e/%2e%2e/outside/l0/"):
            assert _get(url + path)[0] == 404, path
        assert _get(url + "/v1/l0/checkpoints/%2e%2e/%2e%2e/%2e%2e/%2e%2e/outside/l0/run.json")[0] == 404


def test_levels_directly_in_the_folder_are_served_as_before(tmp_path: Path) -> None:
    _level(tmp_path / "l0")
    _level(tmp_path / "l1", level=1)
    assert live.is_level_root(tmp_path)
    assert runs.serves_live(tmp_path)
    assert not runs.holds_runs(tmp_path / "l0")
    with _served(tmp_path) as url:
        page = _get(url + "/")[2]
        assert 'href="l0/index.html"' in page
        assert 'href="../l1/run.html"' in _get(url + "/l0/run.html")[2]


def test_exams_raw_is_read_and_a_level_without_exams_is_not_checked(tmp_path: Path) -> None:
    _level(tmp_path / "v1" / "l0")
    level1 = _level(tmp_path / "v1" / "l1", level=1)
    _raw_exams(level1)
    exam = core_run.read_exams(level1)[0]
    assert (exam.checkpoint, exam.stage, exam.passed, exam.elo) == ("step_007800", "l1_8v8", None, 1000.0)
    assert exam.scores["gate_score"] == 1.17
    assert exam.scores["aim_yaw_deg"] == 4.5
    assert exam.scores["baseline.scripted.win_rate"] == 0.5
    without = runs.summary(tmp_path / "v1" / "l0")
    assert (without["Exam"], without["Regressions"], without["Collisions"]) == (runs.NOT_CHECKED,) * 3
    with_exam = runs.summary(level1)
    assert with_exam["Regressions"] == "none"
    assert with_exam["Round win rate"] == "0.25"
    (level1 / core_alerts.AUDIT_FILE).write_text('{"schema": "collision_audit/1", "replays": []}')
    assert runs.summary(level1)["Collisions"] == "none found"
    (level1 / "exams_raw.json").write_text('{"exams": [')
    assert runs.summary(level1)["Exam"] == runs.NOT_CHECKED
    with _served(tmp_path) as url:
        page = _get(url + "/index.html")[2]
        for column in ("L0 (l0)", "L1 (l1)", ">L2<", "not checked"):
            assert column in page


def test_an_unchanged_level_is_not_read_again(tmp_path: Path, monkeypatch: Any) -> None:
    folder = _level(tmp_path / "v1" / "l0")
    first = runs.summary(folder)
    monkeypatch.setattr(core_run, "read_metrics", lambda _: (_ for _ in ()).throw(AssertionError("read again")))
    assert runs.summary(folder) == first
    assert runs.discover(tmp_path)[0].name == "v1"


def test_the_bar_goes_below_the_header_or_on_top_of_a_bare_page() -> None:
    page = "<body><header></header><main>"
    assert runs.add_switcher(page, "<nav></nav>") == "<body><header></header><nav></nav><main>"
    bare = runs.add_switcher('<head></head><body><div class="bar">', "<nav></nav>")
    assert bare.index("<nav></nav>") < bare.index('<div class="bar">')


def test_replay_summaries_are_kept_for_the_folders_opened_last_only(tmp_path: Path) -> None:
    for i in range(player.REPLAY_FOLDERS_KEPT + 3):
        folder = tmp_path / str(i)
        (folder / "replays").mkdir(parents=True)
        (folder / "replays" / "step-00000001.json").write_text("{}")
        assert player.replay_steps(folder) == []
    assert len(player._summaries) == player.REPLAY_FOLDERS_KEPT
    assert folder / "replays" in player._summaries
