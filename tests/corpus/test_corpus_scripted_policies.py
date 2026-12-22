"""The scripted policies on every stock map.

Definitions the checks use (fixed here, not fitted):
- A *round* is one of 50 seeded rounds of 6 attackers against 6 defenders, 600 game seconds, with the
  default engagement model and checkpoint rules.
- A stage's *approaches* are its routes (`stage_routes`): paths to the objective that share no nav area.
  An approach is *used* in a round when some attacker's group was sent on it.
- "A share of rounds" is at least 15% of the 50 rounds for each of two approaches (about 8 rounds: a
  smaller share would not tell a policy that spreads from one that picks a second route by chance),
  and at least 20% of rounds (10) for the first objective (a policy that never wins would show no
  capture; one that always wins would show no fighting).
- "Near" the objective is within 800 units, about the longest range at which a defender covers the
  zone from cover; defenders must spend 60% of their alive time there.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mapgen.sim.jaxplay import DefenderTally, play, ray_map
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.map import build_sim_map
from mapgen.sim.scripted import stage_routes
from tests.corpus.passes import run_per_map

pytestmark = pytest.mark.corpus

ROUNDS = 50
SIDE = 6
TIME_LIMIT = 600.0
NEAR = 800.0
ROUTE_SHARE = 0.15
FIRST_OBJECTIVE_SHARE = 0.20
HOLD_SHARE = 0.60
ATTACK, DEFEND = 2, 3


def check_policies(corpus_dir: Path, name: str) -> str:
    """The problems of the scripted policies on one map, joined; empty when there are none."""
    sim = build_sim_map(corpus_dir / name / f"{name}.bsp")
    sim = ray_map(sim, sim.collision_mesh())
    tally = DefenderTally(sim, SIDE, NEAR)
    played = play(
        sim,
        lambda agents: scripted_policies(sim, attackers=ATTACK, defenders=DEFEND),
        attackers=SIDE,
        defenders=SIDE,
        seed=1,
        rounds=ROUNDS,
        time_limit=TIME_LIMIT,
        probes=(tally,),
    )
    tallied = played.own(tally)
    routes = stage_routes(sim, 0)
    problems = []
    if len(routes) >= 2:
        per_route = np.zeros(len(routes), dtype=int)
        # The attack policy keeps the route of each (stage, group); the first stage's row says which were chosen.
        group_routes = played.team_state(ATTACK).group_route[:, 0, :]
        for r in range(ROUNDS):
            for c in {int(c) for c in group_routes[r] if c >= 0}:
                per_route[c] += 1
        used = int((per_route >= ROUTE_SHARE * ROUNDS).sum())
        if used < 2:
            problems.append(f"routes used per round counts {per_route.tolist()}")
    first = sum(1 for r in range(ROUNDS) if played.rounds[r]["stages_done"][0] is not None)
    if first < FIRST_OBJECTIVE_SHARE * ROUNDS:
        problems.append(f"first objective taken in {first} of {ROUNDS} rounds")
    share = int(tallied["near"].sum()) / max(int(tallied["alive"].sum()), 1)
    if share < HOLD_SHARE:
        problems.append(f"defenders near the objective {share:.2f} of alive time")
    return "; ".join(problems)


def test_scripted_attackers_spread_over_routes_take_the_first_objective_and_defenders_hold_near_it(
    corpus_dir: Path, corpus_maps: list[str]
) -> None:
    results = run_per_map(check_policies, corpus_dir, corpus_maps)
    failures = {name: problems for name, problems in results.items() if problems}
    assert not failures, failures
