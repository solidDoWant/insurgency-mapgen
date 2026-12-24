"""The informative-death diagnostic of the level-2 exam (`docs/design/level-contract.md`, "Deaths and reports").

An own death at time `t_d` is informative when a sighting event of the dead bot from `[t_d - SIGHT_WINDOW, t_d]`
reached the commander after `t_d`: the bot paid a life and the commander still learned what the bot saw. The exam
reports both death counts and the chance of an objective within `OBJECTIVE_WINDOW` seconds after each, with a
seeded percentile bootstrap interval. It is a diagnostic: no rule reads it and no reward pays for it.

The log has one entry for each commander step, so a death is dated to the end of the step it fell in
(one `COMMANDER_STEP`), and of a bot's sightings in a step the last one is kept: no earlier one says more. A death
with no objective in the following window and a round that ended before the window closed is censored: it is counted
apart and left out of the chance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from mapgen.sim.constants import TICK

if TYPE_CHECKING:
    from collections.abc import Sequence

# Seconds before a death in which a sighting of the dead bot counts.
SIGHT_WINDOW: Final = 3.0
# Seconds after a death in which an objective counts.
OBJECTIVE_WINDOW: Final = 60.0
BOOTSTRAP_RESAMPLES: Final = 2000
BOOTSTRAP_SEED: Final = 31737
_EPS: Final = 1e-6

# One sighting event: (reporter, time, report delay).
_Event = tuple[int, float, float]


@dataclass
class _Round:
    events: list[_Event] = field(default_factory=list)
    deaths: list[tuple[int, float]] = field(default_factory=list)  # (bot, time)
    objectives: list[float] = field(default_factory=list)
    end: float = 0.0


@dataclass
class DeathLog:
    """The attackers' deaths, sighting events and objective times of the rounds of the plays given to `add_play`."""

    rounds: list[_Round] = field(default_factory=list)

    def start_cell(self, rounds: int) -> list[int]:
        """Open `rounds` new rounds; the indices of those rounds in this log."""
        first = len(self.rounds)
        self.rounds.extend(_Round() for _ in range(rounds))
        return list(range(first, first + rounds))

    def extend(self, other: DeathLog) -> None:
        """Append the rounds of `other` (the log of a cell played elsewhere) after this log's."""
        self.rounds.extend(other.rounds)

    def add_play(  # noqa: PLR0917 - the arrays of a play, by round and second
        self,
        indices: Sequence[int],
        ends: Sequence[float],
        delay: float,
        died: np.ndarray[Any, Any],
        objectives: np.ndarray[Any, Any],
        sent: np.ndarray[Any, Any],
    ) -> None:
        """Take a play into the rounds `indices`. `ends` are the times (s) at the end of each second of it, and the
        arrays have the rounds first, then the seconds: `died` how often each own bot died, `objectives` how many
        fell, `sent` the last tick in which each own bot sent a sighting that was not lost (negative: none). `delay`
        is the commander's report delay."""
        for r, index in enumerate(indices):
            log = self.rounds[index]
            log.events += [(int(bot), sent[r, s, bot] * TICK, delay) for s, bot in np.argwhere(sent[r] >= 0)]
            log.deaths += [(int(bot), ends[s]) for s, bot in np.argwhere(died[r] > 0)]
            log.objectives += [end for end, fell in zip(ends, objectives[r], strict=True) if fell]
            log.end = ends[-1]

    def classify(self) -> dict[str, Any]:
        """Both death counts and the chance of an objective within the window after each, with intervals."""
        outcomes: dict[bool, list[bool]] = {True: [], False: []}
        censored = {True: 0, False: 0}
        for log in self.rounds:
            for bot, t_d in log.deaths:
                informative = any(
                    who == bot and t_d - SIGHT_WINDOW - _EPS <= time <= t_d + _EPS and time + delay > t_d + _EPS
                    for who, time, delay in log.events
                )
                hit = any(t_d < t <= t_d + OBJECTIVE_WINDOW + _EPS for t in log.objectives)
                if not hit and log.end < t_d + OBJECTIVE_WINDOW - _EPS:
                    censored[informative] += 1
                else:
                    outcomes[informative].append(hit)
        return {
            "sight_window_s": SIGHT_WINDOW,
            "objective_window_s": OBJECTIVE_WINDOW,
            "informative": _summary(outcomes[True], censored[True]),
            "uninformative": _summary(outcomes[False], censored[False]),
        }


def _summary(hits: list[bool], censored: int) -> dict[str, Any]:
    """The count, the chance of an objective and its 95% bootstrap interval (None with no death)."""
    out: dict[str, Any] = {"deaths": len(hits) + censored, "censored": censored, "objective_chance": None}
    out["interval"] = None
    if hits:
        values = np.asarray(hits, np.float64)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        means = values[rng.integers(0, values.size, (BOOTSTRAP_RESAMPLES, values.size))].mean(axis=1)
        out["objective_chance"] = float(values.mean())
        out["interval"] = [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]
    return out
