"""The round record: one round reduced to what the calibration's distributions need.

Engine telemetry, simulated rounds and human traces all reduce to it, so the
calibration compares them on the same terms. It lives here, beside the trace
reader, so the reader needs nothing but the standard library and pyarrow.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

# The engine's telemetry writes one position for each living player this often.
SAMPLE_SECONDS: Final = 5.0


@dataclass(frozen=True)
class RoundRecord:
    """One round, whichever side it came from, reduced to what the distributions need."""

    cells: tuple[tuple[float, float], ...]  # a sampled player position for each sample
    lives: tuple[float, ...]  # seconds of each life, in whole samples
    kills: tuple[tuple[float, float], ...]  # victim positions
    objective_seconds: tuple[float, ...]  # durations of the objectives taken
    censored_seconds: float | None  # time from the last capture to the end, when objectives remain
    stuck_episodes: int | None = None


def objectives(captures: Sequence[float], end: float, stages: int) -> tuple[tuple[float, ...], float | None]:
    """The duration of each objective taken and, when objectives remain, the time from the last capture to `end`."""
    times = sorted(captures)[:stages]
    previous = 0.0
    durations = []
    for t in times:
        durations.append(max(t - previous, 0.0))
        previous = t
    return tuple(durations), (max(end - previous, 0.0) if len(times) < stages else None)
