"""The live player embeds no replay: it gets the list and one checkpoint at a time, and reads a replay file
again only when that file changed."""

import json
import shutil
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from mapgen.report import live, player, site
from tests.report.test_live import _get, _row

FIXTURE = Path(__file__).parents[1] / "fixtures" / "synthetic_run"
TICKS = 5


def write_step(run: Path, step: int, x: float = 0.0) -> None:
    document = {
        "step": step,
        "time_step": 0.1,
        "bot": [[[x + t, 0.0, 0.0] for t in range(TICKS)]],
        "target_track": [[[400.0, 0.0, 0.0] for _ in range(TICKS)]],
        "hits": [[0] * TICKS],
    }
    (run / "replays" / f"step-{step:08d}.json").write_text(json.dumps(document), encoding="utf-8")


@pytest.fixture
def run(tmp_path: Path) -> Path:
    folder = tmp_path / "run"
    shutil.copytree(FIXTURE, folder)
    shutil.rmtree(folder / "replays", ignore_errors=True)
    (folder / "replays").mkdir()
    for step in (4000, 4500):
        write_step(folder, step)
    return folder


@pytest.fixture
def base_url(run: Path) -> Iterator[str]:
    server = live.make_server(run, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    thread.join()


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the replay files parsed from now on."""
    names: list[str] = []
    original = player._read

    def counted(path: Path, folder: Path) -> object:
        if path.parent.name == "replays":
            names.append(path.name)
        return original(path, folder)

    monkeypatch.setattr(player, "_read", counted)
    return names


def _add_metrics_line(run: Path) -> None:
    with (run / "metrics.jsonl").open("a", encoding="utf-8") as out:
        out.write(_row(999999))


def test_a_metrics_line_parses_no_replay(run: Path, reads: list[str]) -> None:
    cache = live.PageCache(run)
    before = cache.revision
    reads.clear()
    _add_metrics_line(run)
    cache.refresh()
    assert cache.revision != before
    assert reads == []


def test_only_a_replay_changes_the_replay_revision(run: Path) -> None:
    metrics, replays = live._metrics_revision(run), live._replay_revision(run)
    _add_metrics_line(run)
    assert live._metrics_revision(run) != metrics
    assert live._replay_revision(run) == replays
    write_step(run, 4500, x=100.0)
    assert live._replay_revision(run) != replays


def test_the_live_player_page_holds_no_replay(run: Path, base_url: str) -> None:
    status, body, _ = _get(f"{base_url}/player.html")
    page = body.decode("utf-8")
    assert status == 200
    assert 'data-lazy="yes"' in page
    assert '"checkpoints":[]' in page


def test_the_static_site_keeps_the_replays_in_the_page(run: Path, tmp_path: Path) -> None:
    site.write_site(run, tmp_path / "site")
    page = (tmp_path / "site" / "player.html").read_text(encoding="utf-8")
    assert 'data-lazy="no"' in page
    assert '"step":4500' in page


def test_the_list_names_the_steps_and_one_step_holds_its_data(run: Path, base_url: str, reads: list[str]) -> None:
    status, body, _ = _get(f"{base_url}/api/replays/index.json")
    index = json.loads(body)
    assert status == 200
    assert [c["step"] for c in index["checkpoints"]] == [4000, 4500]
    assert index["checkpoints"][0]["episodes"] == [{"index": 0, "map_name": None}]
    reads.clear()
    status, body, _ = _get(f"{base_url}/api/replays/step-4500.json")
    data = json.loads(body)
    assert status == 200
    assert data["rev"] == index["checkpoints"][1]["rev"]
    assert [name for name in reads if name.startswith("step-00004000")] == []  # the other step is not loaded
    assert data == {**player.player_data(run)["checkpoints"][1], "rev": data["rev"]}


def test_a_rewritten_replay_changes_the_list_and_the_step(run: Path, base_url: str) -> None:
    before = json.loads(_get(f"{base_url}/api/replays/index.json")[1])
    old = json.loads(_get(f"{base_url}/api/replays/step-4500.json")[1])
    write_step(run, 4500, x=100.0)
    after = json.loads(_get(f"{base_url}/api/replays/index.json")[1])
    new = json.loads(_get(f"{base_url}/api/replays/step-4500.json")[1])
    assert after["revision"] != before["revision"]
    assert after["checkpoints"][0]["rev"] == before["checkpoints"][0]["rev"]
    assert new["episodes"][0]["bot"] != old["episodes"][0]["bot"]


@pytest.mark.parametrize("name", ["step-9999.json", "step-x.json", "step-4000.json.bak", "..%2Fconfig.yaml", ""])
def test_only_a_step_number_with_a_replay_is_answered(base_url: str, name: str) -> None:
    assert _get(f"{base_url}/api/replays/{name}")[0] == 404
