"""Puppet players in a recorded engine baseline: they join Security, take the brain's commands, move, aim and fire.

The run folder is the operator's and never enters git; the test skips when it is missing. It carries the
``corpus`` marker because it needs files only the VM has, and it runs with ``MAPGEN_LIVE_TESTS=1 make corpus-check``.
The run folders hold no request, so the number of puppets asked for comes from the plugin's own
``mapgen_puppet start count=N`` line, which it writes from the round's request. The lines are read with plain
regular expressions here, never through the readers under test.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.corpus

RUN_ENV = "MAPGEN_PUPPET_BASELINE"
DEFAULT_RUN = "/workspace/ops-logs/1099/engine/buhriz_coop/run1"
SECURITY = 2
# One server tick; the brain's first answer lands this close to the first decision step of 0.1 s.
TICK = 1 / 64

_LOG = re.compile(r"^L \S+ - \S+: (?P<text>.*)$")
_JOIN = re.compile(r'^"mapgen_puppet_(?P<n>\d+)<(?P<uid>\d+)><BOT><[^>]*>" joined team "#Team_Security"$')
_START = re.compile(r"^mapgen_puppet start count=(?P<n>\d+)$")
_STEER = re.compile(r"^mapgen_puppet steer uid=(?P<uid>\d+) .* t=(?P<t>[\d.]+)$")
_INPUT = re.compile(r"^mapgen_puppet input uid=(?P<uid>\d+) .* angles=(?P<angles>\S+) .*t=(?P<t>[\d.]+)$")
_POS = re.compile(
    r"^mapgen_telemetry pos uid=(?P<uid>\d+) team=(?P<team>\d+) x=(?P<x>\S+) y=(?P<y>\S+) z=(?P<z>\S+) "
    r"pitch=(?P<pitch>\S+) yaw=(?P<yaw>\S+) t=(?P<t>[\d.]+)$"
)
_FIRE = re.compile(r"^mapgen_telemetry weapon_fire uid=(?P<uid>\d+) team=(?P<team>\d+) ")
_KILL = re.compile(r'^"mapgen_puppet_\d+<(?P<uid>\d+)><BOT><#Team_Security>" killed ')


@pytest.fixture(scope="module")
def run() -> Path:
    folder = Path(os.environ.get(RUN_ENV, DEFAULT_RUN))
    if not (folder / "console.log").is_file() or not (folder / "summary.json").is_file():
        pytest.skip(f"no recorded puppet baseline in {folder}; set {RUN_ENV} to a run folder")
    return folder


@pytest.fixture(scope="module")
def lines(run: Path) -> list[str]:
    texts = []
    for raw in (run / "console.log").read_text(errors="replace").splitlines():
        match = _LOG.match(raw)
        if match is not None:
            texts.append(match["text"])
    return texts


def _joined(lines: list[str]) -> set[int]:
    return {int(m["uid"]) for text in lines if (m := _JOIN.match(text)) is not None}


def test_exactly_the_requested_puppets_join_security(run: Path, lines: list[str]) -> None:
    counts = {int(m["n"]) for text in lines if (m := _START.match(text)) is not None}
    assert len(counts) == 1, counts
    (asked,) = counts
    assert asked > 0
    assert len(_joined(lines)) == asked
    first_round = json.loads((run / "summary.json").read_text())["rounds"][0]
    assert first_round["security_bots"] == asked


def test_the_first_brain_commands_arrive_at_the_first_decision_step(lines: list[str]) -> None:
    puppets = _joined(lines)
    first: dict[int, float] = {}
    for text in lines:
        match = _STEER.match(text)
        if match is not None and match["uid"] not in first and int(match["uid"]) in puppets:
            first[int(match["uid"])] = float(match["t"])
            if len(first) == len(puppets):
                break
    assert set(first) == puppets
    for uid, t in first.items():
        assert 0.1 - 0.0051 <= t <= 0.1 + TICK, (uid, t)


def test_every_puppet_moves_aims_and_fires(lines: list[str]) -> None:
    puppets = _joined(lines)
    positions: dict[int, set[tuple[str, str]]] = {uid: set() for uid in puppets}
    views: dict[int, set[str]] = {uid: set() for uid in puppets}
    fired: set[int] = set()
    for text in lines:
        if (m := _POS.match(text)) is not None and int(m["uid"]) in puppets:
            positions[int(m["uid"])].add((m["x"], m["y"]))
        elif (m := _INPUT.match(text)) is not None and int(m["uid"]) in puppets:
            views[int(m["uid"])].add(m["angles"])
        elif (m := _FIRE.match(text)) is not None and int(m["uid"]) in puppets:
            fired.add(int(m["uid"]))
        elif (
            m := re.match(r'^"mapgen_puppet_\d+<(\d+)><BOT><#Team_Security>" (?:killed|attacked) ', text)
        ) is not None:
            fired.add(int(m[1]))
    assert all(len(p) > 1 for p in positions.values()), {u: len(p) for u, p in positions.items()}
    assert all(len(v) > 1 for v in views.values()), {u: len(v) for u, v in views.items()}
    assert fired == puppets


def test_puppet_positions_are_in_the_telemetry_like_any_player(lines: list[str]) -> None:
    puppets = _joined(lines)
    seen = {int(m["uid"]) for text in lines if (m := _POS.match(text)) is not None and int(m["team"]) == SECURITY}
    assert puppets <= seen
