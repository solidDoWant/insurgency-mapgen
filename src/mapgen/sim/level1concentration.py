"""Damage concentration of level 1: did a team's damage go into enemies who died, or spread over survivors?

A diagnostic, never a rule or a reward term. `StepInfo.dealt` is kill credit only (a kill is one `FULL_HEALTH`),
so the damage comes from the health of the players: each step, the health every player lost (never below 0)
counts as damage dealt by the other team. The step does not say who caused a loss, so a frag blast that hurts its
thrower or the thrower's teammates is credited to the other team too. The damage is split by the ratio of alive
counts at the start of the step in which it was dealt (the dealing team's alive players against the other
team's): `outnumbered`, `even` or `outnumbering`. The damage a player took before it died counts as concentrated
(a player that respawns starts with none on record); the damage a player that never died took counts as spread.
Only a run with `Level1Config.combat` has damage below a kill; without it no bot fires, so the diagnostic is not
applicable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

import numpy as np

if TYPE_CHECKING:
    from mapgen.sim.level1film import Film

SCHEMA_VERSION: Final = 1
RATIOS: Final = ("outnumbered", "even", "outnumbering")
SIDES: Final = ("learner", "opponent")
NOT_APPLICABLE: Final = {"not_applicable": "Level1Config.combat is off: no round takes health"}


class Concentration:
    """The damage of each side by ratio, split by whether the victim died: `totals[side, ratio, died]`."""

    def __init__(self) -> None:
        self.totals = np.zeros((2, len(RATIOS), 2), np.float64)

    def add(self, film: Film, team: Any, learner_team: int) -> None:
        """Add the damage of a play, whose log holds alive, health and respawns."""
        from mapgen.sim.level1learn import damage_by_ratio  # noqa: PLC0415 - it reads `RATIOS`

        frames = {n: film.frames[n] for n in ("alive", "health", "respawns")}
        before, after = ({n: x[part] for n, x in frames.items()} for part in (slice(None, -1), slice(1, None)))
        played = np.ones(len(after["alive"]), bool)
        self.totals += np.asarray(damage_by_ratio(before, after, played, np.where(team == learner_team, 0, 1)))

    def report(self) -> dict[str, Any]:
        """Per side and ratio: the damage into enemies who died and into enemies who survived, and the share of
        the first in the sum (None without damage). Rounded, so the bytes do not depend on summing order."""
        sides: dict[str, Any] = {}
        for s, side in enumerate(SIDES):
            cells: dict[str, Any] = {}
            for r, ratio in enumerate(RATIOS):
                died, survived = (float(self.totals[s, r, k]) for k in (1, 0))
                total = died + survived
                cells[ratio] = {
                    "into_dead": round(died, 3),
                    "into_survivors": round(survived, 3),
                    "dead_share": round(died / total, 4) if total > 0.0 else None,
                }
            sides[side] = cells
        return {"schema_version": SCHEMA_VERSION, "ratios": list(RATIOS), "sides": sides}

    def flat(self) -> dict[str, float]:
        """The shares as flat metric keys (`concentration_<side>_<ratio>`), without the ones that have no damage."""
        out: dict[str, float] = {}
        for side, cells in self.report()["sides"].items():
            for ratio, cell in cells.items():
                if cell["dead_share"] is not None:
                    out[f"concentration_{side}_{ratio}"] = float(cell["dead_share"])
        return out


__all__ = ["NOT_APPLICABLE", "RATIOS", "SCHEMA_VERSION", "SIDES", "Concentration"]
