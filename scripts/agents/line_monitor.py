"""Pytest hooks that record which lines of a few files run. changed-lines.py puts this file into its throwaway checkout as
the top `conftest.py`, with `changed-lines.json` ({file: [lines]}) beside it.

It uses `sys.monitoring`: Python reports the first run of each line of those files and nothing else, so the cost does not grow
with the length of the run. The first load of conftest files is before any import of `mapgen`, so module-level lines count.
"""

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
MARK = "changed-lines-data: "
changed = json.loads((ROOT / "changed-lines.json").read_text())
wanted = {str(ROOT / name): name for name in changed}
ran = {name: set() for name in wanted.values()}
names = {}

monitoring = sys.monitoring
TOOL = monitoring.COVERAGE_ID


def name_of(code):
    filename = code.co_filename
    if filename not in names:
        names[filename] = wanted.get(os.path.realpath(filename))
    return names[filename]


def on_start(code, _offset):
    if name_of(code):
        monitoring.set_local_events(TOOL, code, monitoring.events.LINE)
    return monitoring.DISABLE


def on_line(code, line):
    ran[name_of(code)].add(line)
    return monitoring.DISABLE


monitoring.use_tool_id(TOOL, "changed-lines")
monitoring.register_callback(TOOL, monitoring.events.PY_START, on_start)
monitoring.register_callback(TOOL, monitoring.events.LINE, on_line)
monitoring.set_events(TOOL, monitoring.events.PY_START)


def stop():
    """Without this, the hooks still run while Python shuts down, and fail there."""
    for event in (monitoring.events.PY_START, monitoring.events.LINE):
        monitoring.register_callback(TOOL, event, None)


def pytest_sessionfinish(session):
    # An xdist worker hands its lines to the main process.
    if hasattr(session.config, "workeroutput"):
        stop()
        session.config.workeroutput["changed_lines"] = {name: sorted(lines) for name, lines in ran.items()}


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node):
    for name, lines in getattr(node, "workeroutput", {}).get("changed_lines", {}).items():
        ran[name].update(lines)


@pytest.hookimpl(trylast=True)
def pytest_terminal_summary(terminalreporter):
    stop()
    terminalreporter.write_line(
        "\n" + MARK + json.dumps({name: sorted(lines & set(changed[name])) for name, lines in ran.items()})
    )
