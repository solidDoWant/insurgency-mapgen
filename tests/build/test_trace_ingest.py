"""The trace ingest: a good, a broken and a not-yet-known round in a fake bucket."""

from __future__ import annotations

import gzip
import inspect
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import mapgen
import mapgen_trace
from mapgen.build import trace_ingest, workflow
from mapgen.build.trace_ingest import DirectoryStore, Round, counts, ingest_pass
from mapgen.cli import main
from mapgen_trace import convert_trace
from mapgen_trace import v2 as trace_v2

FIXTURE = Path(__file__).parents[1] / "fixtures" / "human_trace" / "round_v2.json.gz"
PREFIX = "v2/"
GOOD = "v2/2026/12/04/good.trace.json.gz"
BROKEN = "v2/2026/12/04/broken.trace.json.gz"
UNKNOWN = "v2/2026/12/04/unknown.trace.json.gz"


def document() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(gzip.decompress(FIXTURE.read_bytes()))
    return loaded


def packed(doc: object) -> bytes:
    return gzip.compress(json.dumps(doc).encode())


@pytest.fixture
def bucket(tmp_path: Path) -> DirectoryStore:
    store = DirectoryStore(tmp_path / "bucket")
    store.write(GOOD, FIXTURE.read_bytes())
    store.write(BROKEN, b"this is not gzip")
    doc = document()
    doc["events"].append(
        {"t": doc["round_seconds"] - 1, "type": "wave", "player": doc["players"][0]["id"], "pos": [1.0, 2.0, 3.0]}
    )
    doc["events"].sort(key=lambda e: e["t"])
    store.write(UNKNOWN, packed(doc))
    return store


def parquet_keys(name: str) -> list[str]:
    return [f"v2/2026/12/04/{name}.{part}.parquet" for part in ("samples", "events", "players")]


def snapshot(store: DirectoryStore) -> dict[str, bytes]:
    return {key: store.read(key) for key in store.list_keys("")}


def test_each_round_gets_its_outcome_and_sources_stay(bucket: DirectoryStore) -> None:
    sources = {k: bucket.read(k) for k in (GOOD, BROKEN, UNKNOWN)}
    found = ingest_pass(bucket, PREFIX, "reader-1")
    keys = set(bucket.list_keys(""))
    assert set(parquet_keys("good")) <= keys
    assert not set(parquet_keys("broken")) & keys
    assert not set(parquet_keys("unknown")) & keys
    assert "v2/2026/12/04/rejected/broken.json" in keys
    assert json.loads(bucket.read("v2/2026/12/04/rejected/broken.json"))["error"]
    assert "v2/2026/12/04/pending/unknown.json" in keys
    assert (found.ingested, found.pending, found.rejected) == (1, 1, 1)
    assert {k: bucket.read(k) for k in sources} == sources


def test_a_second_pass_changes_nothing(bucket: DirectoryStore) -> None:
    ingest_pass(bucket, PREFIX, "reader-1")
    before = snapshot(bucket)
    found = ingest_pass(bucket, PREFIX, "reader-1")
    assert snapshot(bucket) == before
    assert (found.ingested, found.pending, found.rejected) == (1, 1, 1)


def test_a_pending_round_is_ingested_once_the_reader_knows_it(
    bucket: DirectoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    ingest_pass(bucket, PREFIX, "reader-1")
    monkeypatch.setitem(trace_v2.EVENTS, "wave", trace_v2.EVENTS["jump"])
    # The same reader does not try again; a new reader release does.
    assert ingest_pass(bucket, PREFIX, "reader-1").pending == 1
    found = ingest_pass(bucket, PREFIX, "reader-2")
    keys = set(bucket.list_keys(""))
    assert set(parquet_keys("unknown")) <= keys
    assert "v2/2026/12/04/pending/unknown.json" in keys  # a marker is left behind and ignored
    assert {GOOD, UNKNOWN} <= keys
    assert (found.ingested, found.pending, found.rejected) == (2, 0, 1)


def test_a_leftover_pending_marker_does_not_hide_an_ingested_round(bucket: DirectoryStore) -> None:
    ingest_pass(bucket, PREFIX, "reader-1")
    marker = "v2/2026/12/04/pending/good.json"
    bucket.write(marker, json.dumps({"error": "old", "reader": "reader-0"}).encode())
    before = snapshot(bucket)
    found = ingest_pass(bucket, PREFIX, "reader-1")
    assert (found.ingested, found.pending, found.rejected) == (1, 1, 1)
    assert snapshot(bucket) == before


def test_a_round_the_new_reader_still_refuses_is_rejected_when_the_error_is_not_unknown_field(
    bucket: DirectoryStore,
) -> None:
    doc = document()
    doc["rate_hz"] = 1
    bucket.write("v2/2026/12/04/slow.trace.json.gz", packed(doc))
    ingest_pass(bucket, PREFIX, "reader-1")
    assert "v2/2026/12/04/rejected/slow.json" in bucket.list_keys("")


def test_an_identity_field_is_rejected_not_left_pending(bucket: DirectoryStore) -> None:
    doc = document()
    doc["players"][0]["steamid"] = "x"
    bucket.write("v2/2026/12/04/named.trace.json.gz", packed(doc))
    ingest_pass(bucket, PREFIX, "reader-1")
    assert "v2/2026/12/04/rejected/named.json" in bucket.list_keys("")


def test_counts_do_not_change_the_bucket(bucket: DirectoryStore) -> None:
    before = snapshot(bucket)
    assert counts(bucket, PREFIX, "reader-1").unprocessed == 3
    assert snapshot(bucket) == before


def test_round_keys_sit_next_to_the_json() -> None:
    item = Round(GOOD)
    assert item.parquet_key("events") == "v2/2026/12/04/good.events.parquet"
    assert item.rejected_key == "v2/2026/12/04/rejected/good.json"


def test_ingest_status_prints_the_three_counts(
    bucket: DirectoryStore, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAPGEN_BUILDER_TAG", "reader-1")
    ingest_pass(bucket, PREFIX, "reader-1")
    capsys.readouterr()
    assert main(["trace", "ingest-status", "--directory", str(bucket.root)]) == 0
    assert capsys.readouterr().out.splitlines() == ["ingested: 1", "pending: 1", "rejected: 1"]


def test_ingest_status_without_a_bucket_fails_with_one_line(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MAPGEN_TRACE_BUCKET", raising=False)
    assert main(["trace", "ingest-status"]) == 1
    assert "MAPGEN_TRACE_BUCKET" in capsys.readouterr().err


def _convert_raising(error: Exception, only: str) -> Any:
    real = convert_trace

    def convert(source: Path, out: Path) -> list[Path]:
        if gzip.decompress(source.read_bytes()) == only.encode():
            raise error
        return real(source, out)

    return convert


@pytest.mark.parametrize("error", [MemoryError("out of memory"), RuntimeError("boom")])
def test_a_round_that_fails_hard_is_rejected_and_later_rounds_still_convert(
    bucket: DirectoryStore, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    bucket.write("v2/2026/12/04/aaa.trace.json.gz", gzip.compress(b"poison"))
    monkeypatch.setattr(trace_ingest, "convert_trace", _convert_raising(error, "poison"))
    found = ingest_pass(bucket, PREFIX, "reader-1")
    marker = json.loads(bucket.read("v2/2026/12/04/rejected/aaa.json"))
    assert type(error).__name__ in marker["error"] or str(error) in marker["error"]
    assert set(parquet_keys("good")) <= set(bucket.list_keys(""))
    assert found.ingested == 1


def test_the_pass_reports_progress_before_each_round(bucket: DirectoryStore) -> None:
    calls: list[int] = []
    ingest_pass(bucket, PREFIX, "reader-1", lambda: calls.append(1))
    assert len(calls) == 3


def test_the_ingest_workflow_sets_a_heartbeat_timeout() -> None:
    source = inspect.getsource(workflow.IngestTraces)
    assert "heartbeat_timeout=HEARTBEAT" in source


PEAK_RSS_LIMIT_MB = 1024
BIG_ROUND_COPIES = 740

_CHILD = """
import resource, sys
sys.path[:0] = sys.argv[2:4]
from pathlib import Path
from mapgen.build.trace_ingest import DirectoryStore, ingest_pass
store = DirectoryStore(Path(sys.argv[1]))
found = ingest_pass(store, "v2/", "reader-1")
print(found.ingested, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
"""


def _big_round(copies: int) -> bytes:
    rng = random.Random(1)
    doc = document()
    for player in doc["players"]:
        rate = doc["bot_rate_hz"] if player["bot"] else doc["rate_hz"]
        for life in player["lives"]:
            # Full-precision noise on the numeric fields: real positions and angles compress poorly.
            rows = [
                [v + rng.random() if isinstance(v, float) and i < 3 else v for i, v in enumerate(r)]
                for _ in range(copies)
                for r in life["samples"]
            ]
            life["samples"] = rows
            life["end"] = life["start"] + len(rows) / rate
            life["mags"] = [[life["start"] + i, [30, 30, 30]] for i in range(int(life["end"] - life["start"]))]
    doc["round_seconds"] = max(life["end"] for p in doc["players"] for life in p["lives"])
    return packed(doc)


def test_a_round_of_the_largest_real_size_converts_within_the_memory_bound(tmp_path: Path) -> None:
    store = DirectoryStore(tmp_path / "bucket")
    big = _big_round(BIG_ROUND_COPIES)
    assert len(big) >= 7_000_000
    store.write(GOOD, big)
    del big
    package_paths = [str(Path(mapgen.__file__).parents[1]), str(Path(mapgen_trace.__file__).parents[1])]
    run = subprocess.run(
        [sys.executable, "-c", _CHILD, str(store.root), *package_paths],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
    )
    assert run.returncode == 0, run.stderr[-2000:]
    ingested, peak_mb = (int(x) for x in run.stdout.split())
    assert ingested == 1, store.read("v2/2026/12/04/rejected/good.json")
    assert peak_mb < PEAK_RSS_LIMIT_MB


def test_a_round_whose_worker_died_twice_is_rejected_and_later_rounds_convert(bucket: DirectoryStore) -> None:
    bucket.write("v2/2026/12/04/inprogress/good.json", b'{"starts": 2}')
    found = ingest_pass(bucket, PREFIX, "reader-1")
    marker = json.loads(bucket.read("v2/2026/12/04/rejected/good.json"))
    assert marker["error"] == "worker died converting it"
    assert not set(parquet_keys("good")) & set(bucket.list_keys(""))
    assert (found.ingested, found.rejected) == (0, 2)
    assert json.loads(bucket.read("v2/2026/12/04/inprogress/good.json"))["starts"] == 0


def test_an_unreadable_marker_does_not_block_the_pass(bucket: DirectoryStore) -> None:
    bucket.write("v2/2026/12/04/inprogress/good.json", b"not json")
    ingest_pass(bucket, PREFIX, "reader-1")
    assert set(parquet_keys("good")) <= set(bucket.list_keys(""))


def test_a_round_started_once_without_finishing_is_tried_again(bucket: DirectoryStore) -> None:
    bucket.write("v2/2026/12/04/inprogress/good.json", b'{"starts": 1}')
    ingest_pass(bucket, PREFIX, "reader-1")
    assert set(parquet_keys("good")) <= set(bucket.list_keys(""))
    assert json.loads(bucket.read("v2/2026/12/04/inprogress/good.json"))["starts"] == 0


def test_a_round_that_kills_its_worker_is_rejected_on_the_second_restart(
    bucket: DirectoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = gzip.compress(b"x" * 10)  # built once: the gzip header holds the current second
    bucket.write("v2/2026/12/04/aaa.trace.json.gz", payload)
    real = convert_trace

    def die(source: Path, out: Path) -> list[Path]:
        if source.read_bytes() == payload:
            raise KeyboardInterrupt  # the kernel kill ends the process: nothing after the conversion runs
        return real(source, out)

    monkeypatch.setattr(trace_ingest, "convert_trace", die)
    for _ in range(2):
        with pytest.raises(KeyboardInterrupt):
            ingest_pass(bucket, PREFIX, "reader-1")
    found = ingest_pass(bucket, PREFIX, "reader-1")
    assert json.loads(bucket.read("v2/2026/12/04/rejected/aaa.json"))["error"] == "worker died converting it"
    assert found.ingested == 1


def test_rounds_convert_smallest_first(bucket: DirectoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    bucket.write("v2/2026/12/04/aaa.trace.json.gz", gzip.compress(random.Random(2).randbytes(20000)))
    seen: list[int] = []
    real = convert_trace

    def spy(source: Path, out: Path) -> list[Path]:
        seen.append(source.stat().st_size)
        return real(source, out)

    monkeypatch.setattr(trace_ingest, "convert_trace", spy)
    ingest_pass(bucket, PREFIX, "reader-1")
    assert seen == sorted(seen)
    assert len(set(seen)) > 1


def test_the_pass_stops_when_progress_raises(bucket: DirectoryStore) -> None:
    calls: list[int] = []

    def stop() -> None:
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError):
        ingest_pass(bucket, PREFIX, "reader-1", stop)
    assert len(bucket.list_keys("v2/2026/12/04/inprogress/")) == 1
