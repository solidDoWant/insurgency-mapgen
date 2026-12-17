"""The sweep dashboard: sweep, then trial, then that trial's run pages."""

from __future__ import annotations

import json
import re
import shutil
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from mapgen.report import dashboard as base
from mapgen.report import site, sweep_site
from mapgen.sim import sweep_result
from mapgen.sim.sweep import SweepError
from mapgen.sim.sweep_driver import STATUS_NAME, SweepConfig
from tests.report.sweep_fixture import STAGE, make_sweep
from tests.sim.test_sweep_driver import _driver, skip_heap_trims

RUN = Path(__file__).parents[1] / "fixtures" / "synthetic_run"


@pytest.fixture
def no_heap_trims(monkeypatch: pytest.MonkeyPatch) -> None:
    skip_heap_trims(monkeypatch)


@pytest.fixture
def sweep(tmp_path: Path) -> Path:
    return make_sweep(tmp_path / "sweep")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _tree(out: Path) -> dict[str, bytes]:
    return {str(p.relative_to(out)): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}


def test_the_same_sweep_folder_gives_the_same_bytes(sweep: Path, tmp_path: Path) -> None:
    sweep_site.write(sweep, tmp_path / "a")
    sweep_site.write(sweep, tmp_path / "b")
    assert _tree(tmp_path / "a") == _tree(tmp_path / "b")


def test_the_overview_gives_the_counts_the_best_trial_and_the_gpu(sweep: Path, tmp_path: Path) -> None:
    sweep_site.write(sweep, tmp_path / "out")
    text = _read(tmp_path / "out" / "index.html")
    assert STAGE in text
    assert "5 done · 1 running · 1 pruned · 1 failed" in text
    assert "9000 of 24000 MB" in text
    assert "1 h 02 min" in text  # elapsed
    status = json.loads(_read(sweep / "status.json"))
    best = status["best"]
    assert f'href="trials.html#trial-{best}"' in text
    assert "seeds 0.52 to 0.54" in text


def test_the_trials_table_lists_every_trial_once_with_a_link_to_its_run_pages(sweep: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    sweep_site.write(sweep, out)
    text = _read(out / "trials.html")
    assert re.findall(r'<tr data-trial="(\d+)">', text) == [str(n) for n in range(8)]
    assert "behind the other trials at checkpoint 2" in text
    links = re.findall(r'href="(trial-0003/seed-\d/index\.html)"', text)
    assert links == ["trial-0003/seed-1/index.html", "trial-0003/seed-2/index.html"]
    assert all((out / link).is_file() for link in links)
    assert "0.53 ± 0.01" in text


def test_a_trials_run_pages_link_back_to_their_sweep(sweep: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    sweep_site.write(sweep, out)
    page = _read(out / "trial-0003" / "seed-1" / "stage-level0-movement-aim.html")
    assert '<a href="../../index.html">Sweep level0-movement-aim, trial 3</a>' in page
    assert (out / "trial-0003" / "seed-1" / "../../index.html").resolve() == (out / "index.html").resolve()


def test_a_single_run_site_has_no_breadcrumb_and_is_unchanged(tmp_path: Path) -> None:
    site.write_site(RUN, tmp_path / "run")
    assert "crumb" not in _read(tmp_path / "run" / "index.html")


def test_a_trial_listed_twice_in_the_status_is_shown_once(sweep: Path, tmp_path: Path) -> None:
    status = json.loads(_read(sweep / "status.json"))
    status["trials"] = [*status["trials"], {**status["trials"][2], "status": "done"}]
    (sweep / "status.json").write_text(json.dumps(status))
    out = tmp_path / "out"
    sweep_site.write(sweep, out)
    assert re.findall(r'<tr data-trial="(\d+)">', _read(out / "trials.html")) == [str(n) for n in range(8)]


@pytest.mark.usefixtures("no_heap_trims")
def test_a_sweep_stopped_and_resumed_shows_each_trial_once(tmp_path: Path) -> None:
    stopper: list[Any] = []
    calls = {"n": 0}

    def hook(step: int) -> None:
        calls["n"] += 1
        if calls["n"] == 9:
            stopper[0].stop.set()

    folder = tmp_path / "split"
    first = _driver(folder, hook)
    stopper.append(first)
    assert first.run() is False
    assert _driver(folder).run() is True
    out = tmp_path / "out"
    sweep_site.write(folder, out)
    assert re.findall(r'<tr data-trial="(\d+)">', _read(out / "trials.html")) == [str(n) for n in range(6)]
    assert sorted(p.name for p in out.glob("trial-*")) == [f"trial-{n:04d}" for n in range(6)]


@pytest.mark.usefixtures("no_heap_trims")
def test_the_driver_status_carries_the_parameter_importance(tmp_path: Path) -> None:
    folder = tmp_path / "s"
    _driver(folder).run()
    status = json.loads(_read(folder / STATUS_NAME))
    assert status["importance"]
    assert set(status["importance"]) <= {k for t in status["trials"] for k in t["settings"]}
    assert all(0 <= v <= 1 for v in status["importance"].values())


def _alert(tmp_path: Path, scores: list[float], seeds: tuple[int, ...] = (1,)) -> bool:
    folder = make_sweep(tmp_path / "a", states=("done",) * len(scores), seeds=seeds, scores=scores)
    return "not improving" in sweep_site.pages(folder, sweep_site.read_status(folder))["index.html"]


def test_an_alert_needs_a_long_flat_stretch(tmp_path: Path) -> None:
    flat = [0.5] * 6 + [0.5] * 6
    assert _alert(tmp_path / "x", flat)
    assert not _alert(tmp_path / "y", [0.5] * 6 + [0.5] * 5 + [0.6])  # a new best in the last trials
    assert not _alert(tmp_path / "z", [0.5] * 6)  # too few trials to say


def test_a_gain_within_the_seed_spread_still_alerts_and_a_gain_beyond_it_does_not(tmp_path: Path) -> None:
    # the fixture's seed spread is +-0.02 around the median for three seeds
    base_scores = [0.5] * 6
    assert _alert(tmp_path / "n", [*base_scores, 0.51, 0.5, 0.5, 0.5, 0.5, 0.5], seeds=(1, 2, 3))
    assert not _alert(tmp_path / "b", [*base_scores, 0.53, 0.5, 0.5, 0.5, 0.5, 0.5], seeds=(1, 2, 3))


def test_there_is_at_most_one_alert(sweep: Path, tmp_path: Path) -> None:
    folder = make_sweep(tmp_path / "f", states=("done",) * 14, scores=[0.5] * 14)
    page = sweep_site.pages(folder, sweep_site.read_status(folder))["index.html"]
    assert page.count('class="alert"') == 1


def test_a_run_path_outside_the_sweep_folder_is_not_followed(sweep: Path, tmp_path: Path) -> None:
    status = json.loads(_read(sweep / "status.json"))
    shutil.copytree(RUN, tmp_path / "outside" / "seed-1")
    status["trials"][0]["run"] = "../outside"
    (sweep / "status.json").write_text(json.dumps(status))
    out = tmp_path / "out"
    sweep_site.write(sweep, out)
    assert not (out / "trial-0000").exists()


def test_a_file_that_is_not_a_sweep_status_is_refused(tmp_path: Path) -> None:
    (tmp_path / "status.json").write_text(json.dumps({"schema": "other", "trials": []}))
    with pytest.raises(base.DashboardError):
        sweep_site.write(tmp_path, tmp_path / "out")


def test_the_top_level_lists_sweeps_and_standalone_runs(sweep: Path, tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root).mkdir()
    sweep.rename(root / "tune")
    shutil.copytree(RUN, root / "solo")
    assert sweep_site.is_root(root)
    out = tmp_path / "out"
    sweep_site.write(root, out)
    top = _read(out / "index.html")
    assert 'href="solo/index.html"' in top
    assert 'href="tune/index.html"' in top
    assert (out / "tune" / "trial-0001" / "seed-1" / "index.html").is_file()
    assert '<a href="../index.html">All runs</a>' in _read(out / "solo" / "index.html")
    assert '<a href="../index.html">All runs</a>' in _read(out / "tune" / "index.html")


def test_the_compare_page_has_every_trials_exam_numbers_and_curve(sweep: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    sweep_site.write(sweep, out)
    text = _read(out / "compare.html")
    for n in range(8):
        assert f'<th data-trial="{n}">' in text
        assert f'<polyline class="ln trial-line c{n % 8}" data-trial="{n}"' in text
    assert "<th>hit_rate</th>" in text


def test_the_result_files_list_every_trial_and_the_winner_and_carry_no_path(sweep: Path, tmp_path: Path) -> None:
    config = SweepConfig(stage="level0-1-movement", base={}, seeds=(1, 2))
    (sweep / "sweep.json").write_text(config.to_json())
    status = json.loads(_read(sweep / "status.json"))
    status["stage"] = "level0-1-movement"
    for t in status["trials"]:
        t["settings"] = {"ppo_learning_rate": 0.001, "hidden": 64}
    (sweep / "status.json").write_text(json.dumps(status))
    paths = sweep_result.write_result(sweep, tmp_path / "tuned")
    assert [p.name for p in paths] == ["level0-1-movement-sweep.json", "level0-1-movement.yaml"]
    document = json.loads(_read(paths[0]))
    assert document["schema"] == "sweep_result"
    assert document["schema_version"] == 1
    assert [t["number"] for t in document["trials"]] == list(range(8))
    assert document["chosen"]["number"] == status["best"]
    assert document["seeds"] == [1, 2]
    assert document["ranges"]["ppo_learning_rate"]["kind"] == "float"
    assert str(sweep) not in _read(paths[0])
    assert json.loads(_read(paths[1])) == {"hidden": 64, "ppo_learning_rate": 0.001}
    again = sweep_result.write_result(sweep, tmp_path / "again")
    assert [p.read_bytes() for p in again] == [p.read_bytes() for p in paths]


def test_a_sweep_with_no_finished_trial_has_no_winner_to_write(tmp_path: Path) -> None:
    folder = make_sweep(tmp_path / "s", states=("running",))
    (folder / "sweep.json").write_text(SweepConfig(stage=STAGE, base={}).to_json())
    with pytest.raises(SweepError):
        sweep_result.write_result(folder, tmp_path / "tuned")


def test_the_live_server_serves_the_pages_and_refuses_a_foreign_host(sweep: Path) -> None:
    server = sweep_site.SweepServer(sweep, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        with urllib.request.urlopen(f"{url}/trials.html") as reply:
            assert b'id="trial-table"' in reply.read()
        with urllib.request.urlopen(f"{url}/trial-0001/seed-1/index.html") as reply:
            assert reply.status == 200
        with urllib.request.urlopen(f"{url}/api/revision") as reply:
            assert json.loads(reply.read())["revision"]
        request = urllib.request.Request(f"{url}/index.html", headers={"Host": "evil.example"})
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request)
        assert caught.value.code == 403
        with pytest.raises(urllib.error.HTTPError) as missing:
            urllib.request.urlopen(f"{url}/trial-0001/")
        assert missing.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_the_live_server_follows_a_changed_status(sweep: Path) -> None:
    server = sweep_site.SweepServer(sweep, 0)
    first = server.revision
    status = json.loads(_read(sweep / "status.json"))
    status["trials"][7]["status"] = "done"
    status["trials"][7]["score"] = 0.9
    (sweep / "status.json").write_text(json.dumps(status))
    server.refresh()
    try:
        assert server.revision != first
        assert "6 done" in _read(server.current / "index.html")
    finally:
        server.server_close()
        shutil.rmtree(server.temporary, ignore_errors=True)


def test_a_finished_sweep_says_finished_with_its_end_time_and_no_estimate(tmp_path: Path) -> None:
    folder = make_sweep(tmp_path / "sweep", states=("done", "done", "pruned", "failed"))
    status = json.loads(_read(folder / "status.json"))
    status["trials_planned"] = 4
    (folder / "status.json").write_text(json.dumps(status))
    sweep_site.write(folder, tmp_path / "out")
    text = _read(tmp_path / "out" / "index.html")
    assert "finished" in text
    assert re.search(r"ended \d{4}-\d\d-\d\d \d\d:\d\d UTC", text)
    assert "an estimate" not in text


def test_a_running_sweep_still_shows_the_estimate_of_time_left(sweep: Path, tmp_path: Path) -> None:
    sweep_site.write(sweep, tmp_path / "out")
    text = _read(tmp_path / "out" / "index.html")
    assert "an estimate" in text
    assert "finished" not in text


def test_one_seed_is_not_written_as_plural_and_the_best_trial_tile_has_labels(tmp_path: Path) -> None:
    folder = make_sweep(tmp_path / "sweep", seeds=(1,))
    sweep_site.write(folder, tmp_path / "out")
    text = _read(tmp_path / "out" / "index.html")
    assert "run with 1 seed;" in text
    assert "1 seeds" not in text
    best = json.loads(_read(folder / "status.json"))["best"]
    assert re.search(rf"trial <a href=\"trials.html#trial-{best}\">{best}</a>, score ", text)


def test_only_the_served_site_polls_for_a_revision(sweep: Path, tmp_path: Path) -> None:
    sweep_site.write(sweep, tmp_path / "out")
    assert "var LIVE = false;" in _read(tmp_path / "out" / "sweep.js")
    server = sweep_site.SweepServer(sweep, 0)
    try:
        assert "var LIVE = true;" in _read(server.current / "sweep.js")
    finally:
        server.server_close()
        shutil.rmtree(server.temporary, ignore_errors=True)


def test_sweep_pages_link_the_icons_and_ship_them(sweep: Path, tmp_path: Path) -> None:
    out = tmp_path / "site"
    sweep_site.write(sweep, out)
    assert (out / "favicon.svg").is_file()
    assert (out / "favicon.png").is_file()
    for page in sorted(out.glob("*.html")):
        assert 'href="favicon.svg"' in page.read_text(encoding="utf-8"), page.name


def test_the_trials_table_shows_the_four_training_stats_of_each_trial(sweep: Path, tmp_path: Path) -> None:
    sweep_site.write(sweep, tmp_path / "out")
    text = _read(tmp_path / "out" / "trials.html")
    for label in ("Entropy (last / worst)", "KL (last / worst)", "Clip fraction (last / worst)"):
        assert label in text
    assert "Gradient norm (last / worst)" in text
    row = re.search(r'<tr data-trial="2">(.*?)</tr>', text, re.S)
    assert row is not None
    assert "1.48 / 1.23" in row.group(1)  # entropy: last, then lowest
    assert "0.012 / 0.022" in row.group(1)  # kl
    assert "0.3 / 0.7" in row.group(1)  # grad norm: worst is the highest
    failed = re.search(r'<tr data-trial="4">(.*?)</tr>', text, re.S)
    assert failed is not None
    assert "none yet" in failed.group(1)


def test_the_result_file_carries_the_training_stats_of_each_trial(sweep: Path, tmp_path: Path) -> None:
    (sweep / "sweep.json").write_text(SweepConfig(stage=STAGE, base={}, trials=12).to_json(), encoding="utf-8")
    document = sweep_result.result_document(sweep)
    assert document["trials"][2]["ppo_stats"]["entropy"] == {"last": 1.48, "worst": 1.23}
    assert document["trials"][4]["ppo_stats"] == {}


def test_the_overview_shows_the_chosen_trial_and_the_size_comparison(tmp_path: Path) -> None:
    folder = make_sweep(tmp_path / "s", states=("done", "done", "done"), scores=[0.80, 0.81, 0.30])
    status = json.loads((folder / STATUS_NAME).read_text())
    status["trials"][0]["settings"]["hidden"] = 64
    status["trials"][1]["settings"]["hidden"] = 128
    status["trials"][2]["settings"]["hidden"] = 256
    (folder / STATUS_NAME).write_text(json.dumps(status))
    sweep_site.write(folder, tmp_path / "a")
    first = _read(tmp_path / "a" / "index.html")
    assert "Chosen:" in first
    assert 'trials.html#trial-0"' in first
    assert 'id="size-comparison"' in first
    assert "a tie, so the smaller is kept" in first
    sweep_site.write(folder, tmp_path / "b")
    second = _read(tmp_path / "b" / "index.html")
    assert first == second
