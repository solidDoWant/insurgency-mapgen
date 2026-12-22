"""The Parquet copy of a version 2 human trace reads back into the same structures as the JSON."""

from __future__ import annotations

import gzip
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mapgen.cli import main
from mapgen.sim.trace import TraceError, convert_trace, load_trace, read_trace
from mapgen_trace.parquet import write_copy
from tests.sim.test_trace_v2 import (
    with_item_and_misc_events,
    with_ladder_and_jump,
    with_timer_blind_and_light_events,
)

V2 = Path(__file__).parents[1] / "fixtures" / "human_trace" / "round_v2.json.gz"
TABLES = ("samples", "events", "players")


def document() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(gzip.decompress(V2.read_bytes()))
    return loaded


def test_json_to_parquet_to_read_gives_the_structures_of_the_json(tmp_path: Path) -> None:
    written = convert_trace(V2, tmp_path / "round")
    assert [p.name for p in written] == [f"round.{name}.parquet" for name in TABLES]
    for path in written:
        assert load_trace(path) == load_trace(V2)
        assert read_trace(path) == read_trace(V2)


def test_trace_parquet_name_points_at_the_three_files(tmp_path: Path) -> None:
    convert_trace(V2, tmp_path / "round.trace.parquet")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f"round.{name}.parquet" for name in TABLES)
    assert load_trace(tmp_path / "round.trace.parquet") == load_trace(V2)


def test_conversion_is_byte_identical_across_runs(tmp_path: Path) -> None:
    first = convert_trace(V2, tmp_path / "a")
    second = convert_trace(V2, tmp_path / "b")
    assert [p.read_bytes() for p in first] == [p.read_bytes() for p in second]


def test_player_with_no_life_round_trips(tmp_path: Path) -> None:
    doc = document()
    doc["players"].append({"id": "e" * 32, "bot": True, "team": 3, "lives": []})
    source = tmp_path / "in.json"
    source.write_text(json.dumps(doc))
    convert_trace(source, tmp_path / "round")
    trace = load_trace(tmp_path / "round.players.parquet")
    assert trace == load_trace(source)
    assert trace.players[-1].lives == ()


def test_the_columns_follow_the_documented_layout(tmp_path: Path) -> None:
    convert_trace(V2, tmp_path / "round")
    samples = pq.read_schema(tmp_path / "round.samples.parquet")
    assert samples.names[:3] == ["player", "life", "t"]
    assert samples.field("weapon").type == pa.dictionary(pa.int32(), pa.string())
    events = pq.read_schema(tmp_path / "round.events.parquet")
    assert events.field("pellets").type == pa.list_(pa.list_(pa.float64()))
    players = pq.read_schema(tmp_path / "round.players.parquet")
    assert players.field("primary_attachments").type == pa.list_(pa.string())
    header = json.loads(players.metadata[b"trace"])
    assert "players" not in header
    assert header["settings"] == document()["settings"]


def test_convert_command_writes_the_copy(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["trace", "convert", str(V2), str(tmp_path / "round")]) == 0
    assert capsys.readouterr().out.split() == [str(tmp_path / f"round.{name}.parquet") for name in TABLES]
    assert load_trace(tmp_path / "round.events.parquet") == load_trace(V2)


def test_convert_command_refuses_a_bad_trace(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    doc = document()
    doc["players"][0]["name"] = "someone"
    source = tmp_path / "bad.json"
    source.write_text(json.dumps(doc))
    assert main(["trace", "convert", str(source), str(tmp_path / "round")]) == 1
    assert "unknown field 'name'" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.parquet"))


def test_parquet_copy_gets_the_same_checks_as_json(tmp_path: Path) -> None:
    doc = document()
    doc["settings"]["cvars"]["mp_cp_note"] = "STEAM_0:1:12345"
    write_copy(doc, tmp_path / "round")
    with pytest.raises(TraceError, match=r"round\.events\.parquet: settings\.cvars\.mp_cp_note"):
        read_trace(tmp_path / "round.events.parquet")


def test_extra_column_is_refused(tmp_path: Path) -> None:
    convert_trace(V2, tmp_path / "round")
    path = tmp_path / "round.players.parquet"
    table = pq.read_table(path)
    pq.write_table(table.append_column("steamid", pa.array(["x"] * table.num_rows)), path)
    with pytest.raises(TraceError, match="players: the columns"):
        read_trace(path)


def test_missing_table_file_is_refused(tmp_path: Path) -> None:
    convert_trace(V2, tmp_path / "round")
    (tmp_path / "round.samples.parquet").unlink()
    with pytest.raises(TraceError, match=r"round\.samples\.parquet"):
        read_trace(tmp_path / "round.events.parquet")


def test_field_an_event_type_does_not_have_is_refused(tmp_path: Path) -> None:
    convert_trace(V2, tmp_path / "round")
    path = tmp_path / "round.events.parquet"
    table = pq.read_table(path)
    reasons = table.column("reason").to_pylist()
    reasons[0] = "time"  # the first event is round_start, which has no reason
    index = table.schema.get_field_index("reason")
    pq.write_table(table.set_column(index, "reason", pa.array(reasons, pa.string())), path)
    with pytest.raises(TraceError, match="events table row 0: round_start has no field 'reason'"):
        read_trace(path)


def test_grenade_events_cooked_and_sliding_round_trip(tmp_path: Path) -> None:
    doc = document()
    a = doc["players"][0]["id"]
    at = next(i for i, e in enumerate(doc["events"]) if e["type"] == "throw")
    doc["events"][at:at] = [
        {"t": 8.5, "type": "rack", "player": a, "weapon": "weapon_m4a1"},
        {"t": 8.6, "type": "pin_pulled", "player": a, "weapon": "weapon_m67"},
        {"t": 8.8, "type": "throw_cancelled", "player": a, "weapon": "weapon_m67"},
    ]
    doc["events"][at + 3]["cooked"] = 2.5
    doc["players"][0]["lives"][0]["samples"][3][8] = 3
    doc["events"].insert(
        at + 4,
        {
            "t": 9.0,
            "type": "throw",
            "player": a,
            "weapon": "weapon_m67",
            "origin": [1.0, 2.0, 3.0],
            "dropped": True,
            "cooked": 1.5,
        },
    )
    source = tmp_path / "in.json"
    source.write_text(json.dumps(doc))
    written = convert_trace(source, tmp_path / "round")
    expected = load_trace(source)
    assert expected.events[at + 3].cooked == 2.5
    assert expected.events[at + 4].dropped is True
    assert expected.events[at + 4].dir is None
    for path in written:
        assert load_trace(path) == expected
    assert pq.read_table(tmp_path / "round.events.parquet").schema.field("cooked").nullable


def test_item_and_misc_events_round_trip_through_parquet(tmp_path: Path) -> None:
    source = tmp_path / "in.json"
    source.write_text(json.dumps(with_item_and_misc_events()))
    expected = load_trace(source)
    for path in convert_trace(source, tmp_path / "round"):
        assert load_trace(path) == expected


def test_ladder_stance_and_jump_event_round_trip_through_parquet(tmp_path: Path) -> None:
    source = tmp_path / "in.json"
    source.write_text(json.dumps(with_ladder_and_jump()))
    expected = load_trace(source)
    for path in convert_trace(source, tmp_path / "round"):
        assert load_trace(path) == expected


def test_timer_hammer_blinded_light_and_nvg_events_round_trip_through_parquet(tmp_path: Path) -> None:
    source = tmp_path / "in.json"
    source.write_text(json.dumps(with_timer_blind_and_light_events()))
    expected = load_trace(source)
    for path in convert_trace(source, tmp_path / "round"):
        assert load_trace(path) == expected


def test_events_copy_written_before_the_health_column_still_reads(tmp_path: Path) -> None:
    convert_trace(V2, tmp_path / "round")
    path = tmp_path / "round.events.parquet"
    table = pq.read_table(path)
    pq.write_table(table.drop_columns(["health"]), path)
    old = load_trace(path)
    current = load_trace(V2)
    assert [e for e in old.events if e.type == "cache_damage"] != []
    assert all(e.health is None for e in old.events)
    assert [replace(e, health=None) for e in current.events] == list(old.events)


def test_a_cache_damaged_event_reads_from_the_copy_as_from_the_json(tmp_path: Path) -> None:
    doc = document()
    for event in doc["events"]:
        if event["type"] == "cache_damage":
            event["type"] = "cache_damaged"
            event["by"] = event.pop("attacker", None)
    source = tmp_path / "in.json"
    source.write_text(json.dumps(doc))
    copy = convert_trace(source, tmp_path / "round")[1]
    assert "cache_damaged" in pq.read_table(copy).column("type").to_pylist()
    assert any(e.type == "cache_damage" and e.attacker for e in load_trace(copy).events)
    assert load_trace(copy) == load_trace(source)
