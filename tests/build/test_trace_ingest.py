"""The trace ingest: a good, a broken and a not-yet-known round in a fake bucket."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from mapgen.build.trace_ingest import DirectoryStore, Round, counts, ingest_pass
from mapgen.cli import main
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
