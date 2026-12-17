"""Every stage that runs under `timeout` stops pytest with SIGINT, so pytest prints its failures."""

import re
from pathlib import Path

CI_YAML = Path(__file__).resolve().parents[2] / "ci.yaml"


def test_stage_timeouts_send_sigint() -> None:
    commands = re.findall(r"\btimeout\b[^|;&]*?\bmake\b|\btimeout\b[^|;&]*?fast-lane\.sh", CI_YAML.read_text())
    assert commands
    for command in commands:
        guard = re.search(r"timeout -s INT -k 10 (\d+) ", command)
        assert guard, command
        # No stage's hang guard is over 30 minutes.
        assert int(guard.group(1)) <= 1800, command
