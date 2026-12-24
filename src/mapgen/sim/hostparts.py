"""What levels 1 and 2 still copy between the host and the device while they play and train. The aim is nothing, as in
level 0: a play and its training step run on the device alone.

`tests/sim/test_learned_transfers.py` compares this list with what a play copies, in both directions: a new copy makes
it fail, and so does a line that is no longer true. The plays there last seconds, so what only a rare
event copies can be missing here. A run of level 1 or 2 prints the list at its start."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class HostPart:
    """One part of a play or of a training step that is not on the device alone yet."""

    what: str
    reads: tuple[str, ...] = ()  # the functions that copy from the device
    uploads: tuple[str, ...] = ()  # and those that copy to it


LEVEL1: Final = "level 1"
LEVEL1_EXAM: Final = "the exam of level 1"
LEVEL2: Final = "level 2"
LEVEL2_SCRIPTED: Final = "level 2 without kit choice"
LEVEL2_LEARNED: Final = "level 2 over a learned level 1"
LEVEL2_EXAM: Final = "the exam of level 2"
LEVEL2_EXAM_LEARNED: Final = "the exam of level 2 over a learned level 1"

HOST_PARTS: Final[dict[str, tuple[HostPart, ...]]] = {
    LEVEL2_SCRIPTED: (),
    LEVEL1: (),
    LEVEL1_EXAM: (),
    LEVEL2: (),
    LEVEL2_LEARNED: (),
    LEVEL2_EXAM: (),
    LEVEL2_EXAM_LEARNED: (),
}


def host_lines(play: str) -> list[str]:
    """What `play` still copies, for the start of a run."""
    parts = HOST_PARTS[play]
    if not parts:
        return [f"{play}: plays and trains on the device alone"]
    return [f"{play}: still copied between host and device in a play or a training step:"] + [
        f"  {part.what} ({len(part.reads)} functions read, {len(part.uploads)} upload)" for part in parts
    ]
