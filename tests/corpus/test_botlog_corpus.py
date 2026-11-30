"""The botlog command on the committed logs and a corpus map."""

import json
from pathlib import Path

import pytest

from mapgen.cli import main

pytestmark = pytest.mark.corpus

LOGS = Path(__file__).parent.parent / "botlogs"


def test_botlog_command_writes_staged_events_for_a_committed_log(corpus_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "events.json"
    log = LOGS / "ministry_coop-shipped-nav.log"
    assert main(["botlog", str(log), "ministry_coop", "--out", str(out), "--corpus", str(corpus_dir)]) == 0
    doc = json.loads(out.read_text())
    assert (len(doc["kills"]), len(doc["stuck"]), doc["skipped_lines"]) == (6, 12, 0)
    assert all(e["stage"] == 1 for e in doc["events"])


def test_position_assigns_stages_when_there_is_no_stages_file(corpus_dir: Path, tmp_path: Path) -> None:
    log = tmp_path / "copy.log"
    log.write_text((LOGS / "ministry_coop-shipped-nav.log").read_text())
    out = tmp_path / "events.json"
    assert main(["botlog", str(log), "ministry_coop", "--out", str(out), "--corpus", str(corpus_dir)]) == 0
    doc = json.loads(out.read_text())
    assert doc["stage_method"] == "objective-position"
    assert all(isinstance(e["stage"], int) for e in doc["events"])
