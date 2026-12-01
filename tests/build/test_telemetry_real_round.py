"""The telemetry reader on the log of a real round (``tests/fixtures/telemetry/first-round.log``)."""

from itertools import pairwise
from pathlib import Path

from mapgen.build import telemetry as tm

LOG = Path(__file__).parents[1] / "fixtures" / "telemetry" / "first-round.log"


def read() -> tm.RoundTelemetry:
    return tm.parse_round(LOG.read_text(encoding="utf-8", errors="replace").splitlines())


def test_the_real_round_reads_without_skipped_lines() -> None:
    assert read().skipped == 0


def test_the_real_round_starts_at_stage_zero_and_reached_no_stage() -> None:
    lines = LOG.read_text(encoding="utf-8", errors="replace").splitlines()
    assert any(line.endswith("mapgen_telemetry stage_start i=0") for line in lines)
    result = read()
    assert result.stages_reached == 0
    assert result.captures == []


def test_the_real_round_has_position_samples_every_five_game_seconds() -> None:
    times = sorted({sample.t for sample in read().samples})
    assert times[:3] == [5.07, 10.07, 15.07]
    steps = [b - a for a, b in pairwise(times)]
    assert all(abs(step - 5.0) < 0.2 for step in steps)


def test_the_real_round_gives_the_same_telemetry_file_bytes_twice(tmp_path: Path) -> None:
    for name in ("a.jsonl", "b.jsonl"):
        tm.write_telemetry(tmp_path / name, read().samples, None)
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    assert (tmp_path / "a.jsonl").stat().st_size > 0
