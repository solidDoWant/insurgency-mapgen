"""The pages of a unified-core training run, on small made-up run folders."""

import json
import threading
import urllib.request
from pathlib import Path

from mapgen.report import core_run, dashboard, live, site, sweep_site

NOW = 1_800_000_000.0


def _run(folder: Path, level: str = "level0") -> Path:
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(
        json.dumps({"schema": "core_train_run", "version": 1, "level": level, "maps": ["made_up"], "iterations": 2})
    )
    rows = [
        {"step": 1.0, "mean_reward": 0.5, "entropy": 3.0, "explained_variance": float("nan"), "pfsp_episodes": 1.0},
        {"step": 2.0, "mean_reward": float("inf"), "entropy": 3.5, "explained_variance": float("-inf")},
    ]
    # a line cut off by a stopped run, then a resumed run that wrote on after it, then a cut last line
    text = json.dumps(rows[0]) + '\n{"step": 2.0, "mean_re\n' + json.dumps(rows[1]) + '\n{"step": 3.0, "entr'
    (folder / "metrics.jsonl").write_text(text)
    return folder


def _beat(folder: Path, state: str, when: float, reason: str | None = None) -> None:
    (folder / "heartbeat.json").write_text(
        json.dumps({"schema": 1, "time": when, "pid": 1, "state": state, "step": 2, "reason": reason})
    )


def _stages(folder: Path, state: str) -> None:
    (folder / "stages.json").write_text(
        json.dumps({"current": "core-level0", "stages": {"core-level0": {"state": state, "target_steps": 2}}})
    )


def _exam(folder: Path, passed: bool) -> dict[str, object]:
    entry = {"checkpoint": "step_000002", "stage": "x", "passed": passed, "elo": 990.0, "scores": {"win_rate": 0.25}}
    (folder / "exams.json").write_text(json.dumps(entry))
    return entry


def _states(folder: Path) -> list[str]:
    return [s.state for s in core_run.stages(folder, NOW)]


def test_the_schema_alone_makes_a_core_run(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    (folder / "curriculum.json").write_text(json.dumps({"stages": [{"name": "side-script", "level": 0}]}))
    assert core_run.is_core_run(folder)
    pages = _site(folder, tmp_path / "out")
    assert "side-script" not in "".join(pages.values())
    (folder / "run.json").write_text('{"schema": "core_train_run", "maps": [')  # half written
    assert core_run.is_core_run(folder)
    (folder / "run.json").write_text('{"schema": "other"}')
    assert not core_run.is_core_run(folder)


def _site(folder: Path, out: Path) -> dict[str, str]:
    return {p.name: p.read_text() for p in site.write_site(folder, out) if p.suffix == ".html"}


def test_bad_lines_and_values_that_are_not_finite_break_no_page(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    metrics = core_run.read_metrics(folder)
    assert [r["step"] for r in metrics.rows] == [1.0, 2.0]
    assert metrics.unreadable == 2
    index = _site(folder, tmp_path / "out")["index.html"]
    assert "2 line(s) of metrics.jsonl could not be read" in index
    assert "No finite value yet." in index  # explained_variance
    assert "1 value(s) are NaN or infinity" in index  # mean_reward
    assert "not finite" in index  # the newest mean_reward
    assert "<td>nan</td>" not in index
    assert "<td>inf</td>" not in index
    assert "Mean reward per step" in index
    page = dashboard.dashboard_html(folder)
    assert "Mean reward per step" in page
    assert "level0: no state recorded" in page


def test_a_stage_is_passed_only_when_an_exam_says_so(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    _stages(folder, "passed")
    _beat(folder, "stopped", NOW - 1000, "finished")
    assert _states(folder) == ["finished, no exam"]
    index = _site(folder, tmp_path / "a")["index.html"]
    assert "finished, no exam" in index
    assert 'class="badge passed"' not in index
    assert "2 of 2" in index
    _exam(folder, passed=False)
    assert _states(folder) == ["not passed"]
    entry = _exam(folder, passed=True)
    assert _states(folder) == ["passed"]
    pages = _site(folder, tmp_path / "b")
    assert 'class="badge passed"' in pages["index.html"]
    assert "passed at step_000002" in pages["index.html"]
    assert "Round win rate" in pages["index.html"]
    for shape in ([entry, {**entry, "passed": False}], {"exams": [entry, {**entry, "passed": False}]}):
        (folder / "exams.json").write_text(json.dumps(shape))
        assert _states(folder) == ["not passed"]  # the newest
    (folder / "exams.json").write_text('{"exams": [')
    assert _states(folder) == ["finished, no exam"]
    assert "Passed. " not in dashboard.dashboard_html(folder)


def test_the_heartbeat_tells_a_running_stage_from_a_stopped_one(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    _stages(folder, "training")
    _beat(folder, "running", NOW - 5)
    assert _states(folder) == ["training"]
    _beat(folder, "running", NOW - 1000)
    assert _states(folder) == ["stopped"]
    (folder / "heartbeat.json").write_text("{")
    assert _states(folder) == ["training"]


def test_checkpoints_are_listed(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    for name in ("step_000010", "step_000002", "latest"):
        (folder / "checkpoints" / name).mkdir(parents=True)
    page = _site(folder, tmp_path / "out")["checkpoints.html"]
    assert page.index("step_000010") < page.index("step_000002")


def test_a_folder_of_levels_lists_each_level(tmp_path: Path) -> None:
    for name, level in (("l0", "level0"), ("l1", "level1"), ("l2", "level2")):
        _run(tmp_path / "runs" / name, level)
    (tmp_path / "runs" / "l2" / "metrics.jsonl").unlink()  # just started
    assert sweep_site.is_root(tmp_path / "runs")
    sweep_site.write(tmp_path / "runs", tmp_path / "out")
    root = (tmp_path / "out" / "index.html").read_text()
    assert "level1: no state recorded, step 2" in root
    assert "level2: not started" in root
    assert "Level 1: skills" in (tmp_path / "out" / "l1" / "index.html").read_text()


def test_the_live_server_serves_a_core_run(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    server = live.make_server(folder, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def get(path: str) -> str:
        url = f"http://127.0.0.1:{server.server_address[1]}{path}"
        with urllib.request.urlopen(url, timeout=10) as response:
            return response.read().decode()

    try:
        for path in ("/", "/checkpoints.html", "/run.html", "/metrics.html"):
            assert "<main" in get(path)
        assert 'data-field="seen"' in get("/")
        progress = json.loads(get("/api/progress"))
        assert progress["step"] == 2
        assert set(progress["text"]) == {"state", "step", "seen"}
        metrics = json.loads(get("/api/metrics"), parse_constant=lambda name: name)
        assert metrics["series"]["mean_reward"] == [0.5, None]
        assert metrics["missing"] == []
        assert json.loads(get("/api/stages"))["stages"][0]["passed"] is None
        first = server.cache.revision
        _beat(folder, "running", 2e10)
        server.cache.refresh()
        assert server.cache.revision != first
        assert "training" in get("/")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_a_failed_exam_says_which_condition_failed_and_beats_the_state_in_stages_json(tmp_path: Path) -> None:
    folder = _run(tmp_path / "run")
    _stages(folder, "passed")
    _beat(folder, "stopped", NOW - 1000, "finished")
    scores = {
        "win_rate": 0.0,
        "mean_reward": -0.25,
        "baseline.scripted.win_rate": 0.0,
        "baseline.scripted.mean_reward": -0.375,
        "baseline.random.win_rate": 0.0,
        "baseline.random.mean_reward": -0.5,
        "pass.beats_random": 1.0,
        "pass.beats_scripted": 0.0,
    }
    entry = {"checkpoint": "latest", "stage": "core-level0", "passed": False, "elo": 1000.0, "scores": scores}
    (folder / "exams.json").write_text(json.dumps(entry))
    index = _site(folder, tmp_path / "out")["index.html"]
    assert _states(folder) == ["not passed"]
    assert 'class="badge passed"' not in index
    assert "Failed: beats the scripted baseline." in index
    nowrap = '<td style="white-space:nowrap">'
    assert f"<td>Mean reward per episode</td>{nowrap}-0.25</td>{nowrap}-0.375</td>{nowrap}-0.5</td>" in index
    assert "<td>Beats the random baseline</td><td>yes</td>" in index
    assert 'stages.json records "passed" for core-level0' in index
