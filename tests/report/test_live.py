import builtins
import io
import json
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mapgen.cli import main
from mapgen.report import live, site
from mapgen.sim.curriculum import CURRICULUM
from tests.report.test_stage_verdicts import _tie_exam

FIRST = CURRICULUM[0].name

CONFIG = "name: live-test\nsteps: 100\n"


def _row(step: int, **extra: Any) -> str:
    row = {"step": step, "stage": FIRST, "phase": "bc" if step <= 10 else "ppo", **extra}
    return json.dumps(row, sort_keys=True) + "\n"


def _timing(step: int, seconds: float) -> str:
    return json.dumps({"step": step, "time": seconds}) + "\n"


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    (run / "replays").mkdir(parents=True)
    (run / "config.yaml").write_text(CONFIG, encoding="utf-8")
    (run / "metrics.jsonl").write_text(_row(10, bc_loss=2.0) + _row(20, entropy=1.5, kl=0.01, episodes=40), "utf-8")
    (run / "timing.jsonl").write_text(_timing(10, 1000.0) + _timing(20, 1100.0), encoding="utf-8")
    (run / "replays" / "step-00000010.gif").write_bytes(b"GIF89a")
    (tmp_path / "secret.txt").write_text("outside the run folder", encoding="utf-8")
    return run


@pytest.fixture
def base_url(folder: Path) -> Iterator[str]:
    server = live.make_server(folder, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    thread.join()


def _get(url: str, host: str | None = None) -> tuple[int, bytes, str]:
    request = urllib.request.Request(url)
    if host is not None:
        request.add_header("Host", host)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read(), response.headers.get("Content-Type", "")
    except urllib.error.HTTPError as error:
        return error.code, error.read(), ""


def _json(url: str) -> Any:
    status, body, _ = _get(url)
    assert status == 200
    return json.loads(body)


def test_the_server_answers_every_page_and_the_script(base_url: str) -> None:
    for page in ("/", "/index.html", "/run.html", "/checkpoints.html", "/metrics.html", "/site.css", "/live.js"):
        assert _get(base_url + page)[0] == 200, page
    assert b"Training progress" in _get(base_url + "/")[1]
    assert b'src="live.js?v=' in _get(base_url + "/index.html")[1]


def test_the_server_binds_to_the_loopback_address_only(folder: Path) -> None:
    server = live.make_server(folder, 0)
    try:
        assert server.server_address[0] == "127.0.0.1"
    finally:
        server.server_close()


def test_a_new_metrics_line_shows_in_the_next_response(folder: Path, base_url: str) -> None:
    before = _json(base_url + "/api/metrics")
    assert before["steps"] == [10, 20]
    with (folder / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(_row(30, entropy=1.4, grad_norm=0.7))
    after = _json(base_url + "/api/metrics")
    assert after["steps"] == [10, 20, 30]
    assert after["series"]["grad_norm"] == [None, None, 0.7]
    assert _json(base_url + "/api/progress")["step"] == 30


def test_the_revision_changes_when_the_run_folder_changes(folder: Path, base_url: str) -> None:
    first = _json(base_url + "/api/progress")["revision"]
    with (folder / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(_row(30, entropy=1.4))
    assert _json(base_url + "/api/progress")["revision"] != first


@pytest.mark.parametrize(
    "path",
    [
        "/replays/../../secret.txt",
        "/replays/%2e%2e/%2e%2e/secret.txt",
        "/replays/..%2f..%2fsecret.txt",
        "/%2e%2e/secret.txt",
        "/config.yaml",
        "/metrics.jsonl",
        "/secret.txt",
        "/replays/",
        "/replays/missing.gif",
    ],
)
def test_a_path_outside_the_served_folders_is_not_found(base_url: str, path: str) -> None:
    assert _get(base_url + path)[0] == 404


def test_a_link_out_of_the_run_folder_is_not_followed(folder: Path, base_url: str) -> None:
    (folder / "replays" / "leak.txt").symlink_to(folder.parent / "secret.txt")
    assert _get(base_url + "/replays/leak.txt")[0] == 404
    assert _get(base_url + "/replays/step-00000010.gif")[:2] == (200, b"GIF89a")


def test_a_request_for_another_host_name_is_refused(base_url: str) -> None:
    assert _get(base_url + "/api/progress", host="evil.example")[0] == 403


def test_progress_reports_phase_step_total_eta_and_wall_time(folder: Path) -> None:
    doc = live.progress(folder, now=1105.0)
    assert (doc["phase"], doc["step"], doc["total_steps"]) == ("PPO", 20, 100)
    assert doc["eta_seconds"] == 800  # 80 steps left at 0.1 steps per second
    assert doc["wall_seconds"] == 100
    assert doc["episodes_per_minute"] == 24.0  # 40 episodes in 100 s
    assert doc["state"] == "live"
    assert doc["text"]["step"] == "20 of 100"


def test_progress_tells_live_stopped_and_finished_apart(folder: Path) -> None:
    assert live.progress(folder, now=1100.0 + 29)["state"] == "live"
    assert live.progress(folder, now=1100.0 + 3600)["state"] == "stopped"
    with (folder / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(_row(100, entropy=1.0))
    assert live.progress(folder, now=1100.0 + 3600)["state"] == "finished"


def test_progress_says_not_recorded_when_the_folder_lacks_the_device(folder: Path) -> None:
    assert live.progress(folder, now=1100.0)["text"]["device"] == "not recorded"
    (folder / "run.json").write_text(json.dumps({"device": "gpu: test card", "device_memory_bytes": 2**30}), "utf-8")
    assert live.progress(folder, now=1100.0)["text"]["device"] == "gpu: test card (1.0 GiB)"


def test_the_metrics_document_lists_what_the_trainer_has_not_written(folder: Path) -> None:
    doc = live.metrics_document(folder)
    assert doc["keys"] == ["bc_loss", "entropy", "episodes", "kl"]
    assert "grad_norm" in doc["missing"]
    assert "kl" not in doc["missing"]


def test_a_half_written_last_line_is_skipped(folder: Path, base_url: str) -> None:
    with (folder / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"step": 30, "entro')
    assert _json(base_url + "/api/metrics")["steps"] == [10, 20]
    assert _get(base_url + "/index.html")[0] == 200


def test_a_malformed_line_in_the_middle_is_reported_not_served(folder: Path, base_url: str) -> None:
    (folder / "metrics.jsonl").write_text("not json\n" + _row(20), encoding="utf-8")
    deadline = time.monotonic() + 10
    status, body, _ = _get(base_url + "/index.html")
    while status != 503 and time.monotonic() < deadline:
        time.sleep(0.2)
        status, body, _ = _get(base_url + "/index.html")
    assert status == 503
    assert b"line 1" in body


def test_stage_states_and_step_stay_right_across_a_resume(folder: Path, base_url: str) -> None:
    stages: dict[str, Any] = {
        "current": FIRST,
        "stages": {FIRST: {"state": "training"}},
    }
    (folder / "stages.json").write_text(json.dumps(stages), encoding="utf-8")
    (folder / "metrics.jsonl").write_text(_row(10) + _row(20) + _row(30), encoding="utf-8")
    assert _json(base_url + "/api/progress")["step"] == 30
    # The trainer stops, resumes from step 20 and trims the lines after it, then trains on.
    (folder / "metrics.jsonl").write_text(_row(10) + _row(20), encoding="utf-8")
    assert _json(base_url + "/api/progress")["step"] == 20
    stages["stages"] = {FIRST: {"state": "passed", "best_checkpoint": 20}}
    (folder / "stages.json").write_text(json.dumps(stages), encoding="utf-8")
    with (folder / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(_row(25))
    first = _json(base_url + "/api/stages")["stages"][0]
    assert (first["state"], first["passed"], first["best_checkpoint"]) == ("passed", True, 20)
    assert _json(base_url + "/api/progress")["step"] == 25


def test_a_stage_reports_passed_plateaued_window_and_best_checkpoint(folder: Path) -> None:
    record = {
        "state": "failed",
        "plateaued": True,
        "plateau_from": 100,
        "plateau_to": 400,
        "best_checkpoint": 300,
    }
    (folder / "stages.json").write_text(json.dumps({"stages": {FIRST: record}}), encoding="utf-8")
    first = live.stages_document(folder)["stages"][0]
    assert first["passed"] is False
    assert first["plateaued"] is True
    assert first["plateau"] == {"from": 100, "to": 400}
    assert first["best_checkpoint"] == 300
    assert live.metrics_document(folder)["plateaus"] == [{"stage": first["stage"], "from": 100, "to": 400}]
    page = live.render_page(folder, f"stage-{site.slug(first['stage'])}.html")
    assert page is not None
    assert "Best checkpoint" in page
    assert "step 300" in page


def test_a_stage_without_records_says_not_recorded(folder: Path) -> None:
    first = live.stages_document(folder)["stages"][0]
    assert (first["passed"], first["plateaued"], first["best_checkpoint"]) == (None, None, None)
    page = live.render_page(folder, f"stage-{site.slug(first['stage'])}.html")
    assert page is not None
    assert "not recorded" in page


def test_run_folder_text_is_escaped_in_the_live_pages(folder: Path) -> None:
    (folder / "run.json").write_text(json.dumps({"device": "<script>alert(1)</script>"}), encoding="utf-8")
    page = live.render_page(folder, "run.html")
    assert page is not None
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page


def test_the_static_site_does_not_change(folder: Path, tmp_path: Path) -> None:
    out = tmp_path / "site"
    written = site.write_site(folder, out)
    assert "live.js" not in {p.name for p in written}
    for page in (p for p in written if p.suffix == ".html"):
        text = page.read_text(encoding="utf-8")
        assert "live.js" not in text
        assert "live-progress" not in text


def test_the_serve_flag_serves_and_ctrl_c_stops_it(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, int]] = []

    def interrupt(self: Any, *_: Any, **__: Any) -> None:
        seen.append(self.server_address)
        raise KeyboardInterrupt

    monkeypatch.setattr(live.LiveServer, "serve_forever", interrupt)
    assert main(["sim", "dashboard", str(folder), "--serve", "--port", "0"]) == 0
    assert seen[0][0] == "127.0.0.1"


def test_a_folder_with_many_replays_is_served_while_its_pages_are_being_built(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A build takes long in such a folder, so a request must not build, wait for a build or read the replays.
    # The build is held back until every request is answered: no clock decides the result.
    for number in range(1200):
        step = 10 + number % 12
        (folder / "replays" / f"step-{step:08d}.episode-{number:04d}.light.json").write_text("{}", encoding="utf-8")
    server = live.make_server(folder, 0)
    building, release = threading.Event(), threading.Event()
    real_render = live.render_pages
    real_open = io.open
    opened: list[str] = []

    def held(path: Path) -> dict[str, str]:
        building.set()
        release.wait(60)  # hang guard; `_get` gives up first when a request waits here
        return real_render(path)

    def recorded(file: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(file, str | Path) and Path(file).parent == folder / "replays":
            opened.append(Path(file).name)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(live, "render_pages", held)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        with (folder / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(_row(30, entropy=1.4))
        assert building.wait(60)  # the background thread is in the build now
        monkeypatch.setattr(io, "open", recorded)  # what `Path.open` calls
        monkeypatch.setattr(builtins, "open", recorded)
        for path in ("/", "/index.html", "/api/progress", "/api/metrics"):
            assert _get(url + path)[0] == 200, path
        assert opened == []
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join()


def test_a_page_is_built_again_only_when_the_folder_changes(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real = live.render_pages

    def counted(path: Path) -> dict[str, str]:
        calls.append(1)
        return real(path)

    monkeypatch.setattr(live, "render_pages", counted)
    cache = live.PageCache(folder)
    cache.refresh()
    cache.refresh()
    assert len(calls) == 1
    with (folder / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(_row(30, entropy=1.4))
    cache.refresh()
    assert len(calls) == 2


def test_the_host_option_binds_and_accepts_that_address(folder: Path) -> None:
    server = live.make_server(folder, 0, "127.0.0.2")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.2:{server.server_address[1]}/"
        assert _get(url)[0] == 200
        assert _get(url, host="10.9.9.9")[0] == 403
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_every_live_page_carries_a_revision(folder: Path) -> None:
    pages = live.render_pages(folder)
    assert pages
    for name, text in pages.items():
        if name.endswith(".html"):
            assert re.search(r'<main data-revision="[0-9a-f]{16}">', text), name


def test_a_metrics_line_does_not_change_a_pages_revision_but_an_exam_does(folder: Path) -> None:
    def revision(name: str) -> str:
        text = live.render_page(folder, name)
        assert text is not None
        return text.split('<main data-revision="')[1][:16]

    before = revision("checkpoints.html")
    with (folder / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(_row(30, entropy=1.4))
    assert revision("checkpoints.html") == before
    (folder / "exams.json").write_text(json.dumps({"exams": [_tie_exam()]}), encoding="utf-8")
    assert revision("checkpoints.html") != before


@pytest.mark.parametrize(
    ("path", "kind", "magic"),
    [
        ("/favicon.svg", "image/svg+xml", b"<svg"),
        ("/favicon.png", "image/png", b"\x89PNG"),
        ("/apple-touch-icon.png", "image/png", b"\x89PNG"),
        ("/favicon.ico", "image/png", b"\x89PNG"),
    ],
)
def test_the_server_serves_the_icon_files(base_url: str, path: str, kind: str, magic: bytes) -> None:
    status, body, content_type = _get(base_url + path)
    assert status == 200
    assert content_type == kind
    assert body.startswith(magic)


def test_every_live_page_links_the_icons(base_url: str) -> None:
    status, body, _ = _get(base_url + "/index.html")
    assert status == 200
    html = body.decode()
    assert 'rel="icon" href="favicon.svg"' in html
    assert 'rel="apple-touch-icon" href="apple-touch-icon.png"' in html


def test_the_written_site_has_the_icon_files_and_links(folder: Path, tmp_path: Path) -> None:
    out = tmp_path / "site"
    site.write_site(folder, out)
    for name in ("favicon.svg", "favicon.png", "apple-touch-icon.png"):
        assert (out / name).is_file()
    for page in sorted(out.glob("*.html")):
        assert 'href="favicon.svg"' in page.read_text(encoding="utf-8"), page.name


def _memory_line(step: int, seconds: float) -> str:
    return json.dumps({"phase": "memory", "step": step, "time": seconds, "rss_bytes": 1, "rss_anon_bytes": 1}) + "\n"


def test_memory_lines_in_the_timing_log_are_not_step_timings(folder: Path) -> None:
    log = folder / "timing.jsonl"
    log.write_text(_memory_line(0, 5.0) + log.read_text(encoding="utf-8") + _memory_line(20, 2000.0), encoding="utf-8")
    assert site.timing(folder) == {10: 1000.0, 20: 1100.0}


def test_progress_ignores_memory_lines_in_the_timing_log(folder: Path) -> None:
    log = folder / "timing.jsonl"
    log.write_text(_memory_line(0, 5.0) + log.read_text(encoding="utf-8") + _memory_line(20, 2000.0), encoding="utf-8")
    doc = live.progress(folder, now=1105.0)
    assert doc["wall_seconds"] == 100
    assert doc["eta_seconds"] == 800


def test_first_exam_lines_in_the_timing_log_are_not_step_timings(folder: Path) -> None:
    log = folder / "timing.jsonl"
    mark = json.dumps({"phase": "first_exam", "part": "first_exam_reset", "step": 20, "time": 3000.0}) + "\n"
    log.write_text(log.read_text(encoding="utf-8") + mark, encoding="utf-8")
    assert site.timing(folder) == {10: 1000.0, 20: 1100.0}
