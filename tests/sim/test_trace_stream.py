"""The streaming conversion of a version 2 trace accepts, refuses and writes what reading the whole document does."""

from __future__ import annotations

import gzip
import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from mapgen_trace import TraceError, convert_trace, load_trace, parquet, stream
from mapgen_trace.fields import UnknownFieldError

V2 = Path(__file__).parents[1] / "fixtures" / "human_trace" / "round_v2.json.gz"
TEXT = gzip.decompress(V2.read_bytes())


def _life(doc: dict[str, Any]) -> dict[str, Any]:
    life: dict[str, Any] = doc["players"][0]["lives"][0]
    return life


def _shuffled(value: Any, rng: random.Random) -> Any:
    """The same document with the keys of every object in another order."""
    if isinstance(value, dict):
        keys = list(value)
        rng.shuffle(keys)
        return {key: _shuffled(value[key], rng) for key in keys}
    return [_shuffled(item, rng) for item in value] if isinstance(value, list) else value


@pytest.mark.parametrize("seed", range(8))
def test_the_order_of_keys_does_not_matter(tmp_path: Path, seed: int) -> None:
    source = tmp_path / "in.json"
    source.write_text(json.dumps(_shuffled(json.loads(TEXT), random.Random(seed))))
    convert_trace(source, tmp_path / "round")
    assert load_trace(tmp_path / "round.trace.parquet") == load_trace(V2)


def test_a_table_longer_than_a_row_group_keeps_every_row_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    whole = pq.read_table(convert_trace(V2, tmp_path / "whole")[0])
    monkeypatch.setattr(parquet, "ROWS_PER_GROUP", 7)
    written = convert_trace(V2, tmp_path / "round")
    metadata = pq.read_metadata(written[0])
    assert metadata.num_row_groups > 1
    assert max(metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)) == 7
    assert pq.read_table(written[0]).to_pylist() == whole.to_pylist()
    assert load_trace(written[0]) == load_trace(V2)


def test_each_sample_has_the_time_of_its_life_and_rate(tmp_path: Path) -> None:
    doc = json.loads(TEXT)
    times: dict[tuple[str, int], list[float]] = {}
    for row in pq.read_table(convert_trace(V2, tmp_path / "round")[0]).to_pylist():
        times.setdefault((row["player"], row["life"]), []).append(row["t"])
    lives = {(p["id"], i): (p, life) for p in doc["players"] for i, life in enumerate(p["lives"]) if life["samples"]}
    assert times.keys() == lives.keys()
    assert any(life["start"] > 0 for _, life in lives.values())
    assert any(player["bot"] for player, _ in lives.values())
    for key, (player, life) in lives.items():
        rate = doc["bot_rate_hz"] if player["bot"] else doc["rate_hz"]
        assert times[key] == pytest.approx([life["start"] + i / rate for i in range(len(life["samples"]))])


def _set(path: str, value: object) -> Callable[[dict[str, Any]], None]:
    *parents, last = (int(part) if part.isdigit() else part for part in path.split("."))

    def change(doc: dict[str, Any]) -> None:
        target: Any = doc
        for part in parents:
            target = target[part]
        target[last] = value

    return change


SAMPLES = "players.0.lives.0.samples"
CHANGES = {
    "top is version 1": _set("version", 1),
    "unknown top key": _set("weather", "rain"),
    "identity key at the top": _set("steamid", "x"),
    "players not a list": _set("players", {"a": 1}),
    "player not an object": _set("players.0", [1]),
    "lives not a list": _set("players.0.lives", 3),
    "life not an object": _set("players.0.lives.0", "x"),
    "unknown life key": _set("players.0.lives.0.mood", 1),
    "samples not a list": _set(SAMPLES, {"a": [1, 2]}),
    "sample not a list": _set(f"{SAMPLES}.5", 7),
    "short sample": _set(f"{SAMPLES}.5", [1.0, 2.0]),
    "list inside a sample": _set(f"{SAMPLES}.5.2", [1, [2], {"a": 3}]),
    "sample out of range": _set(f"{SAMPLES}.5.0", 1e9),
    "sample beyond 64 bits": _set(f"{SAMPLES}.5.0", 10**30),
    "SteamID as a weapon": _set(f"{SAMPLES}.5.12", "STEAM_0:1:12345"),
    "more samples than the life holds": lambda doc: _life(doc)["samples"].extend(_life(doc)["samples"] * 9),
    "no players": _set("players", []),
    "repeated player": lambda doc: doc["players"].append(doc["players"][0]),
    "events not a list": _set("events", {"t": 1}),
    "event not an object": _set("events.3", 4),
    "unknown event type": _set("events.3.type", "wave"),
    "unknown event field": _set("events.3.mood", 1),
    "event names nobody": _set("events.4.player", "f" * 32),
    "events out of order": lambda doc: doc["events"].reverse(),
    "IP address in an event": _set("events.4.weapon", "10.1.2.3"),
}


@pytest.mark.parametrize("change", CHANGES.values(), ids=CHANGES.keys())
def test_a_bad_trace_is_refused_as_the_reader_refuses_it_and_leaves_no_file(
    tmp_path: Path, change: Callable[[dict[str, Any]], None]
) -> None:
    doc = json.loads(TEXT)
    change(doc)
    source = tmp_path / "in.json"
    source.write_text(json.dumps(doc))
    with pytest.raises(TraceError) as whole:
        load_trace(source)
    with pytest.raises(TraceError) as streamed:
        convert_trace(source, tmp_path / "round")
    assert isinstance(streamed.value, UnknownFieldError) == isinstance(whole.value, UnknownFieldError)
    if not str(streamed.value).endswith("not JSON"):  # the streaming parser itself refuses an integer beyond 64 bits
        assert str(streamed.value) == str(whole.value)
    assert [path.name for path in tmp_path.iterdir()] == ["in.json"]


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"hello",
        TEXT[: len(TEXT) // 2],
        TEXT + b"{}",
        TEXT.replace(b"weapon_m4a1", b"weapon_\xff"),
        gzip.compress(TEXT)[:-200],
        gzip.compress(TEXT)[:-4] + b"\0\0\0\0",
    ],
    ids=["empty", "not json", "cut", "text after the end", "not utf-8", "cut gzip", "wrong gzip length"],
)
def test_a_damaged_file_is_refused_and_leaves_no_file(tmp_path: Path, data: bytes) -> None:
    source = tmp_path / "in.trace.json.gz"
    source.write_bytes(data)
    with pytest.raises(TraceError):
        convert_trace(source, tmp_path / "round")
    assert [path.name for path in tmp_path.iterdir()] == [source.name]


def test_a_repeated_key_is_refused(tmp_path: Path) -> None:
    source = tmp_path / "in.json"
    source.write_bytes(TEXT.rstrip()[:-1] + b', "events": []}')
    with pytest.raises(TraceError, match="trace: a key is repeated"):
        convert_trace(source, tmp_path / "round")


def test_the_json_size_limit_is_exact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stream, "MAX_FILE_BYTES", len(TEXT))
    convert_trace(V2, tmp_path / "round")
    load_trace(V2)
    monkeypatch.setattr(stream, "MAX_FILE_BYTES", len(TEXT) - 1)
    for read in (load_trace, lambda path: convert_trace(path, tmp_path / "other")):
        with pytest.raises(TraceError, match=f"more than {len(TEXT) - 1} bytes of JSON"):
            read(V2)


def test_the_event_limit_is_exact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    count = len(json.loads(TEXT)["events"])
    monkeypatch.setattr(stream, "MAX_EVENTS", count)
    convert_trace(V2, tmp_path / "round")
    monkeypatch.setattr(stream, "MAX_EVENTS", count - 1)
    with pytest.raises(TraceError, match=f"events: more than {count - 1} entries"):
        convert_trace(V2, tmp_path / "other")
