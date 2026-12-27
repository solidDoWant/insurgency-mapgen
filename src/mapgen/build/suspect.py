"""Flagging a baseline whose result says little about the map.

A baseline stacked so far for one side (the attackers kill far more than they die, or win every round fast)
gives win, loss and stage counts that describe the stacking, not the map. Calibration leaves such a baseline out.
"""

from __future__ import annotations

from collections.abc import Sequence

from mapgen.build.models import RoundResult

# The attackers (Security) are suspect above this kill/death ratio over the baseline.
MAX_KILL_DEATH_RATIO = 5.0
# A baseline in which the attackers win every round is suspect when no round used more than this share of
# its time limit.
FAST_WIN_SHARE = 0.5
ATTACKERS = "security"


def suspect_reasons(rounds: Sequence[RoundResult], round_minutes: int) -> list[str]:
    """Why the baseline is suspect; empty when it is not. The time limit of a round is `round_minutes` for each
    objective the round reached (at least one)."""
    reasons: list[str] = []
    kills = sum(r.security_kills for r in rounds)
    deaths = sum(r.security_deaths for r in rounds)
    if kills > MAX_KILL_DEATH_RATIO * deaths and kills > 0:
        reasons.append(
            f"attackers' kill/death ratio is above {MAX_KILL_DEATH_RATIO:g} ({kills} kills, {deaths} deaths)"
        )
    if rounds and round_minutes > 0 and all(r.winner == ATTACKERS for r in rounds):
        used = [r.minutes / (round_minutes * max(1, r.stages_reached or 0)) for r in rounds]
        if max(used) <= FAST_WIN_SHARE:
            reasons.append(f"attackers won every round, and none used more than {FAST_WIN_SHARE:.0%} of its time limit")
    return reasons


def team_size_mismatches(rounds: Sequence[RoundResult], security: int, insurgents: int) -> list[str]:
    """One line for each team of each round that did not play with the asked number of bots."""
    return [
        f"round {number}: asked for {asked} {team}, {played} played"
        for number, result in enumerate(rounds, 1)
        for team, asked, played in (
            (ATTACKERS, security, result.security_bots),
            ("insurgent", insurgents, result.insurgent_bots),
        )
        if played != asked
    ]
