"""The light `mapgen-trace` package: its command, and mapgen reading traces through it unchanged."""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
from pathlib import Path

import pytest

import mapgen.sim.trace
import mapgen_trace
from mapgen.cli import main as mapgen_main
from mapgen_trace.cli import main as trace_main

FIXTURES = Path(__file__).parents[1] / "fixtures" / "human_trace"
V2 = FIXTURES / "round_v2.json.gz"
V1 = FIXTURES / "round.json"

# SHA-256 of what `mapgen trace convert` wrote and of the round records `read_trace` returned for the
# fixtures before the reader moved into its own package. The Parquet files name the pyarrow version
# that wrote them, so a pyarrow upgrade changes the first three: confirm the tables are unchanged
# (`read_trace` still matches) before taking the new digests.
CONVERTED = {
    "round.samples.parquet": "7725386a7853907f201f2716e9f8361b3ca5554fc267f70724acae4fe22f7475",
    "round.events.parquet": "c9e5f0e6af37e9be966ea11b515daca8d5834ca0bb7a3f3b13af27199ac573e1",
    "round.players.parquet": "c3de55a7533de42d45768f23b18b13e0990fef4907d439b5dc7230db88137d4c",
}
RECORDS = {
    V1: "255fde24177b55cbd3a842350c391e183c4ebdf7385e31649ca3a301d46259a6",
    V2: "308afe5288ba0056217afac5343ec124607f90f584ec3743bf62217f8cc0b997",
}


def _digests(paths: list[Path]) -> dict[str, str]:
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def test_mapgen_trace_convert_writes_the_same_bytes_as_before(tmp_path: Path) -> None:
    assert mapgen_main(["trace", "convert", str(V2), str(tmp_path / "round")]) == 0
    assert _digests(sorted(tmp_path.iterdir())) == CONVERTED


@pytest.mark.parametrize("source", [V1, V2], ids=["v1", "v2"])
def test_read_trace_gives_the_same_round_record_as_before(source: Path) -> None:
    record = mapgen.sim.trace.read_trace(source)
    text = json.dumps(dataclasses.asdict(record), sort_keys=True)
    assert hashlib.sha256(text.encode()).hexdigest() == RECORDS[source]


def test_mapgen_reads_traces_with_the_package_itself() -> None:
    assert mapgen.sim.trace.read_trace is mapgen_trace.read_trace
    assert mapgen.sim.trace.convert_trace is mapgen_trace.convert_trace
    assert mapgen.sim.trace.TraceError is mapgen_trace.TraceError


@pytest.mark.parametrize("source", [V1, V2], ids=["v1", "v2"])
def test_check_command_accepts_a_valid_trace(source: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert trace_main(["check", str(source)]) == 0
    assert capsys.readouterr().out == f"{source}: ok\n"


def test_check_command_refuses_a_trace_with_an_identity(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    document = json.loads(gzip.decompress(V2.read_bytes()))
    document["steamid"] = "STEAM_0:1:1"
    source = tmp_path / "round.trace.json.gz"
    source.write_bytes(gzip.compress(json.dumps(document).encode()))
    assert trace_main(["check", str(source)]) == 1
    error = capsys.readouterr().err
    assert error.startswith("mapgen-trace: ")
    assert "STEAM_0" not in error


def test_check_command_reads_the_parquet_copy(tmp_path: Path) -> None:
    assert trace_main(["convert", str(V2), str(tmp_path / "round")]) == 0
    assert trace_main(["check", str(tmp_path / "round.trace.parquet")]) == 0


def test_convert_command_writes_what_mapgen_writes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert trace_main(["convert", str(V2), str(tmp_path / "round")]) == 0
    written = sorted(tmp_path.iterdir())
    assert sorted(capsys.readouterr().out.split()) == [str(path) for path in written]
    assert _digests(written) == CONVERTED


def test_convert_command_refuses_a_version_1_trace(tmp_path: Path) -> None:
    assert trace_main(["convert", str(V1), str(tmp_path / "round")]) == 1
    assert not list(tmp_path.iterdir())
