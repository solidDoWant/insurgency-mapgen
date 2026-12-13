"""Damage concentration of level 1: did a team's damage go into enemies who died, or spread over survivors?

A diagnostic, never a rule or a reward term. `StepInfo.dealt` is kill credit only (a kill is one `FULL_HEALTH`),
so the damage comes from the health of the players: each step, the health every player lost (never below 0)
counts as damage dealt by the other team. The step does not say who caused a loss, so a frag blast that hurts its
thrower or the thrower's teammates is credited to the other team too. The damage is split by the ratio of alive
counts at the start of the step in which it was dealt (the dealing team's alive players against the other
team's): `outnumbered`, `even` or `outnumbering`. The damage a player took before it died counts as concentrated
(a player that respawns starts with none on record); the damage a player that never died took counts as spread.
Only a run with `Level1Config.bullet_damage` has damage below a kill; without it every hit is a kill and the share
would be 1 by construction, so the diagnostic is not applicable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

import numpy as np

if TYPE_CHECKING:
    from mapgen.sim.level1env import Level1Env

SCHEMA_VERSION: Final = 1
RATIOS: Final = ("outnumbered", "even", "outnumbering")
SIDES: Final = ("learner", "opponent")
NOT_APPLICABLE: Final = {"not_applicable": "Level1Config.bullet_damage is off: every hit is a kill"}


class Concentration:
    """The damage of each side by ratio, split by whether the victim died: `totals[side, ratio, died]`."""

    def __init__(self) -> None:
        self.totals = np.zeros((2, len(RATIOS), 2), np.float64)

    def watch(self, env: Level1Env, learner_team: int) -> _Watch:
        """A watch over the rounds of `env`; call `before` ahead of each step and `after` behind it."""
        return _Watch(self, env, learner_team)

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


class _Watch:
    def __init__(self, owner: Concentration, env: Level1Env, learner_team: int) -> None:
        self.owner, self.env = owner, env
        team = np.asarray(env.batch.team)
        self.side = np.where(team == learner_team, 0, 1)  # P: 0 the learner's side, 1 the other
        rounds, players = np.asarray(env.batch.state["alive"]).shape
        self.damage = np.zeros((2, rounds, players, len(RATIOS)), np.float64)  # dealing side x R x victim x ratio
        self._start: tuple[Any, Any, Any] | None = None

    def before(self) -> None:
        state = self.env.batch.state
        self._start = (
            np.asarray(state["alive"]).copy(),
            np.asarray(state["health"], np.float64).copy(),
            np.asarray(state["respawns"]).copy(),
        )

    def after(self) -> None:
        assert self._start is not None
        alive, health, respawns = self._start
        state = self.env.batch.state
        now = np.maximum(np.asarray(state["health"], np.float64), 0.0)
        # A death and its respawn can happen in one step, so a player counts as dead when it is not alive now or
        # its respawn count went up. Such a player lost all the health it had at the start of the step.
        died = alive & (~np.asarray(state["alive"]) | (np.asarray(state["respawns"]) > respawns))  # R x P
        lost = np.where(alive, np.where(died, health, np.maximum(health - now, 0.0)), 0.0)  # R x P
        counts = np.stack([(alive & (self.side == s)).sum(axis=1) for s in (0, 1)])  # side x R
        for dealer in (0, 1):
            ratio = np.sign(counts[dealer] - counts[1 - dealer]).astype(np.int64) + 1  # R
            victims = self.side != dealer
            for r in range(len(RATIOS)):
                self.damage[dealer, :, :, r] += np.where(victims[None, :] & (ratio == r)[:, None], lost, 0.0)
                # A player that died keeps no damage on record, so a respawn starts clean.
                into = self.damage[dealer, :, :, r]
                self.owner.totals[dealer, r, 1] += float(into[died].sum())
                into[died] = 0.0

    def finish(self) -> None:
        """Add the damage left on record, all of it into players that never died, to the owner's totals."""
        for dealer in (0, 1):
            for r in range(len(RATIOS)):
                self.owner.totals[dealer, r, 0] += float(self.damage[dealer, :, :, r].sum())


__all__ = ["NOT_APPLICABLE", "RATIOS", "SCHEMA_VERSION", "SIDES", "Concentration"]
