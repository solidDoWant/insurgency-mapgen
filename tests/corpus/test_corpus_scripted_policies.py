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

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.checkpoint import CheckpointRules
from mapgen.sim.core import Batch
from mapgen.sim.drive import PolicyDriver
from mapgen.sim.engagement import Engagement
from mapgen.sim.map import SimMap, build_sim_map
from mapgen.sim.scripted import BatchAttackers, ScriptedAttackerFactory, ScriptedDefenderFactory, stage_routes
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


class _Alive:
    """Counts, per defender, the ticks it is alive and the ticks it is near the objective."""

    def __init__(self, sim: SimMap, rules: CheckpointRules) -> None:
        self.sim = sim
        self.rules = rules
        self.alive = 0
        self.near = 0

    def __call__(self, batch: Batch, sight: object) -> None:
        stage = self.rules.stage
        for r in range(batch.alive.shape[0]):
            if batch.round_over[r]:
                continue
            objective = self.sim.stages[int(stage[r])].objective
            if objective is None:
                continue
            for a in range(SIDE, 2 * SIDE):
                if batch.alive[r, a]:
                    self.alive += 1
                    self.near += int(np.linalg.norm(batch.positions[r, a] - np.array(objective.position)) <= NEAR)


def _play(sim: SimMap, seed: int = 1) -> tuple[Batch, PolicyDriver, CheckpointRules, _Alive]:
    zone = sim.stages[0].attacker_spawn
    defend = sim.stages[0].defender_spawn
    assert zone is not None
    assert defend is not None
    attack_areas = zone.nav_areas
    defend_areas = defend.nav_areas
    agents = [AgentSpec(ATTACK, ((attack_areas[i % len(attack_areas)],),)) for i in range(SIDE)] + [
        AgentSpec(DEFEND, ((defend_areas[i % len(defend_areas)],),)) for i in range(SIDE)
    ]
    rules = CheckpointRules(sim)
    driver = PolicyDriver(sim, {ATTACK: ScriptedAttackerFactory(), DEFEND: ScriptedDefenderFactory()}, rules)
    tally = _Alive(sim, rules)
    engagement = Engagement(["rifle"] * (2 * SIDE))
    batch = Batch(
        sim,
        agents,
        seed=seed,
        rounds=ROUNDS,
        time_limit=TIME_LIMIT,
        hooks=(driver, engagement, rules, tally),
        ends_on_arrival=False,
    )
    batch.run()
    return batch, driver, rules, tally


def check_policies(corpus_dir: Path, name: str) -> str:
    """The problems of the scripted policies on one map, joined; empty when there are none."""
    sim = build_sim_map(corpus_dir / name / f"{name}.bsp")
    sim = sim.with_ray_visibility(sim.collision_mesh())
    _, driver, rules, tally = _play(sim)
    routes = stage_routes(sim, 0)
    problems = []
    if len(routes) >= 2:
        per_route = np.zeros(len(routes), dtype=int)
        attackers = driver.team_policies[ATTACK]
        assert isinstance(attackers, BatchAttackers)
        for r in range(ROUNDS):
            chosen = {attackers.route_choice(r, a, 0) for a in range(SIDE)} - {None}
            for c in chosen:
                per_route[c] += 1
        used = int((per_route >= ROUTE_SHARE * ROUNDS).sum())
        if used < 2:
            problems.append(f"routes used per round counts {per_route.tolist()}")
    first = int(np.count_nonzero(~np.isnan(rules.stage_done[:, 0])))
    if first < FIRST_OBJECTIVE_SHARE * ROUNDS:
        problems.append(f"first objective taken in {first} of {ROUNDS} rounds")
    share = tally.near / max(tally.alive, 1)
    if share < HOLD_SHARE:
        problems.append(f"defenders near the objective {share:.2f} of alive time")
    return "; ".join(problems)


def test_scripted_attackers_spread_over_routes_take_the_first_objective_and_defenders_hold_near_it(
    corpus_dir: Path, corpus_maps: list[str]
) -> None:
    results = run_per_map(check_policies, corpus_dir, corpus_maps)
    failures = {name: problems for name, problems in results.items() if problems}
    assert not failures, failures
