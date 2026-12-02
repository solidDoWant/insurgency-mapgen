"""Human traces read into the same distributions the calibration computes."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from mapgen.sim.calibrate import distributions, engine_round
from mapgen.sim.trace import TraceError, parse, read_trace

FIXTURE = Path(__file__).parents[1] / "fixtures" / "human_trace" / "round.json"


def document() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(FIXTURE.read_text())
    return loaded


def test_fixture_matches_the_distributions_of_the_same_events_as_engine_samples() -> None:
    # Player A lives 0..12 s at 40 units/s from x=100.
    # Player B lives 2.5..11 s at -20 units/s from x=500 (450 at 5 s, 350 at 10 s).
    # Engine-style samples every 5 s: A at 0, 5, 10 s; B at 5 and 10 s. B is killed at 11 s where it stands.
    samples = [
        (1, 100.0, 200.0, 0.0),
        (1, 300.0, 200.0, 5.0),
        (1, 500.0, 200.0, 10.0),
        (2, 450.0, 200.0, 5.0),
        (2, 350.0, 200.0, 10.0),
    ]
    expected = engine_round(samples, [8.0], 20.0, 2, kills=[(330.0, 200.0)])
    actual = read_trace(FIXTURE)
    assert distributions([actual]) == distributions([expected])
    assert actual.censored_seconds == expected.censored_seconds == 12.0


def test_reading_twice_gives_equal_records() -> None:
    assert read_trace(FIXTURE) == read_trace(FIXTURE)


@pytest.mark.parametrize("field", ["name", "steamid", "steam_id", "nickname"])
def test_identifying_player_field_is_refused(field: str) -> None:
    doc = document()
    doc["players"][0][field] = "76561198000000000"
    with pytest.raises(TraceError, match="unknown field"):
        parse(doc)


def test_identifying_top_level_field_is_refused() -> None:
    doc = document()
    doc["steamid"] = "76561198000000000"
    with pytest.raises(TraceError, match="steamid"):
        parse(doc)


def test_session_id_that_is_not_random_hex_is_refused() -> None:
    doc = document()
    doc["players"][0]["id"] = "76561198000000000"
    with pytest.raises(TraceError, match="hex id"):
        parse(doc)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("rate_hz",), 15.9),
        (("players", 0, "team"), 4),
        (("players", 0, "samples", 0, 0), 65536.5),
        (("players", 0, "samples", 0, 3), 180.5),
        (("players", 0, "samples", 0, 4), -90.5),
        (("players", 0, "samples", 0, 1), float("nan")),
        (("events", 0, "t"), 20.5),
    ],
)
def test_out_of_range_value_is_refused(path: tuple[str | int, ...], value: float) -> None:
    doc = copy.deepcopy(document())
    target: Any = doc
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(TraceError):
        parse(doc)


@pytest.mark.parametrize(("rate", "ok"), [(16, True), (15, False)])
def test_rate_boundary(rate: int, ok: bool) -> None:
    doc = document()
    doc["rate_hz"] = rate
    if ok:
        parse(doc)
    else:
        with pytest.raises(TraceError):
            parse(doc)


def test_kill_of_unknown_player_is_refused() -> None:
    doc = document()
    doc["events"][1]["victim"] = "f" * 32
    with pytest.raises(TraceError, match="no such player"):
        parse(doc)


def test_unreadable_file_names_the_path(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    with pytest.raises(TraceError, match=r"bad\.json"):
        read_trace(bad)
