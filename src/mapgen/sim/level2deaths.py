"""The informative-death diagnostic of the level-2 exam (`docs/design/level-contract.md`, "Deaths and reports").

An own death at time `t_d` is informative when a sighting event of the dead bot from `[t_d - SIGHT_WINDOW, t_d]`
reached the commander after `t_d`: the bot paid a life and the commander still learned what the bot saw. The exam
reports both death counts and the chance of an objective within `OBJECTIVE_WINDOW` seconds after each, with a
seeded percentile bootstrap interval. It is a diagnostic: no rule reads it and no reward pays for it.

The log reads the environment once for each commander step, so a death is dated to the end of the step it fell in
(one `COMMANDER_STEP`). A death with no objective in the following window and a round that ended before the window
closed is censored: it is counted apart and left out of the chance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mapgen.sim.level2env import Level2Env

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
    """The attackers' deaths, sighting events and objective times of the rounds played through `observe`."""

    rounds: list[_Round] = field(default_factory=list)
    _seen: list[float] = field(default_factory=list)

    def start_cell(self, rounds: int) -> list[int]:
        """Open `rounds` new rounds; the indices of those rounds in this log."""
        first = len(self.rounds)
        self.rounds.extend(_Round() for _ in range(rounds))
        self._seen.extend([-math.inf] * rounds)
        return list(range(first, first + rounds))

    def extend(self, other: DeathLog) -> None:
        """Append the rounds of `other` (the log of a cell played elsewhere) after this log's."""
        self.rounds.extend(other.rounds)
        self._seen.extend(other._seen)

    def observe(
        self, env: Level2Env, indices: Sequence[int], died: np.ndarray[Any, Any], stages_before: np.ndarray[Any, Any]
    ) -> None:
        """Take what the last step did. `died` is R x A (`MemberCredit.lost`) and `stages_before` the stages taken
        (R) before the step; `indices` maps the environment's rounds to the log's."""
        queue = env._sides["attack"].sightings
        if queue is None:
            raise ValueError("the death log needs the level contract (sighting events)")
        delay = env.episode.knobs.report_delay
        players = env._players("attack")
        done = np.asarray(env.batch.state["stages_done"])
        for r, index in enumerate(indices):
            log = self.rounds[index]
            for time, reporter, *_ in queue.events[r]:
                if time > self._seen[index] + _EPS:
                    log.events.append((reporter, time, delay))
            if queue.events[r]:
                self._seen[index] = max(self._seen[index], queue.events[r][-1][0])
            log.deaths += [(p, env.time) for p, agent in enumerate(players) if died[r, agent] > 0]
            if done[r] > stages_before[r]:
                log.objectives.append(env.time)
            log.end = env.time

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
