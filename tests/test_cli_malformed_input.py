"""Malformed inputs end a command with one `mapgen:` line and exit 1, never a traceback."""

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from srctools.bsp import BSP, BSP_LUMPS

from mapgen.cli import main
from tests.bsp_bombs import lzma_bomb_bsp

FIXTURE = Path(__file__).parent / "fixtures" / "fixture_checkpoint"
NAME = "base"
DISPINFO_SIZE = 176
DISPINFO_POWER_OFFSET = 20


def _original(extension: str) -> bytes:
    return (FIXTURE / f"fixture_checkpoint.{extension}").read_bytes()


def _truncated(extension: str, divisor: int) -> Callable[[Path], bytes]:
    return lambda _scratch: _original(extension)[: len(_original(extension)) // divisor]


def _malformed_script(_scratch: Path) -> bytes:
    return b'"c" { "checkpoint" { "AttackingTeam" "security" } }'


def _bad_dispinfo(scratch: Path) -> bytes:
    path = scratch / "disp.bsp"
    path.write_bytes(_original("bsp"))
    bsp = BSP(path)
    bsp.lumps[BSP_LUMPS.DISPINFO].data = (
        bytes(DISPINFO_POWER_OFFSET) + (9).to_bytes(4, "little") + bytes(DISPINFO_SIZE - DISPINFO_POWER_OFFSET - 4)
    )
    bsp.save()
    return path.read_bytes()


def _lzma_bomb(_scratch: Path) -> bytes:
    return lzma_bomb_bsp(_original("bsp"), claimed_size=1, real_size=4 << 20)


def _manifest(corpus: Path) -> None:
    files = {
        p.name: {"size": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in sorted((corpus / NAME).iterdir())
    }
    (corpus / "MANIFEST.json").write_text(json.dumps({"maps": {NAME: files}}))


def _corpus(tmp_path: Path) -> Path:
    corpus = tmp_path / "corpus"
    (corpus / NAME).mkdir(parents=True)
    for ext in ("bsp", "nav", "txt"):
        shutil.copyfile(FIXTURE / f"fixture_checkpoint.{ext}", corpus / NAME / f"{NAME}.{ext}")
    _manifest(corpus)
    return corpus


BROKEN = [
    pytest.param("nav", _truncated("nav", 2), id="truncated-nav"),
    pytest.param("txt", _malformed_script, id="malformed-script"),
    pytest.param("bsp", _truncated("bsp", 3), id="truncated-bsp"),
    pytest.param("bsp", _bad_dispinfo, id="bad-displacement-lump"),
    pytest.param("bsp", _lzma_bomb, id="lzma-bomb"),
]


# `plan` and `report` only read the objectives, so they never touch the displacement lump.
COMMANDS = [
    (command, case)
    for case in BROKEN
    for command in ("analyze", "plan", "report", "corpus-run")
    if not (case.id == "bad-displacement-lump" and command in {"plan", "report"})
]


@pytest.mark.parametrize(
    ("command", "extension", "make"),
    [pytest.param(c, *case.values, id=f"{case.id}-{c}") for c, case in COMMANDS],
)
def test_malformed_input_is_one_error_line(
    command: str,
    extension: str,
    make: Callable[[Path], bytes],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus = _corpus(tmp_path)
    analyzed = tmp_path / "analyzed"
    ranges = tmp_path / "ranges.json"
    assert main(["analyze", "all", NAME, "--corpus", str(corpus), "--out", str(analyzed)]) == 0
    assert main(["corpus", "metrics", "--corpus", str(corpus), "--analyzed", str(analyzed), "--out", str(ranges)]) == 0
    capsys.readouterr()
    (corpus / NAME / f"{NAME}.{extension}").write_bytes(make(tmp_path))
    _manifest(corpus)
    out = str(tmp_path / "out")
    base = ["--corpus", str(corpus), "--out", out]
    argv = {
        "analyze": ["analyze", "all", NAME, *base],
        "plan": ["plan", NAME, *base],
        "report": ["report", NAME, *base, "--analyzed", str(analyzed), "--ranges", str(ranges)],
        "corpus-run": ["corpus", "run", *base, "--jobs", "1"],
    }[command]
    assert main(argv) == 1
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("mapgen: ")
