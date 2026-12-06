"""Every stage that runs under `timeout` stops pytest with SIGINT, so pytest prints its failures."""

import re
from pathlib import Path

CI_YAML = Path(__file__).resolve().parents[2] / "ci.yaml"


def test_stage_timeouts_send_sigint() -> None:
    commands = re.findall(r"\btimeout\b[^|;&]*?\bmake\b|\btimeout\b[^|;&]*?fast-lane\.sh", CI_YAML.read_text())
    assert commands
    for command in commands:
        assert "timeout -s INT -k 10 1800 " in command, command
