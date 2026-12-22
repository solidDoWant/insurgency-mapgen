"""Enemy blocking in the level-1 environment, where every area is a respawn place."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.hullfield import HULL_HALF_WIDTH
from mapgen.sim.level1env import OPPONENT_TEAM, Level1Config, Level1Env
from tests.sim.test_level1env import _region_map, _tables

# One of the biggest files of its stage: it shares the group of the other heavy simulator tests.
pytestmark = pytest.mark.xdist_group("heavy-sim-files")

RESPAWNS = 2
# How far short of contact a blocked bot may stop: one tick of a run (a cut move keeps part of the step).
CONTACT_SLACK = 17.0


def test_two_enemies_walking_at_each_other_stop_at_contact_with_respawns_on() -> None:
    config = Level1Config(stage=LEVEL1[RESPAWNS].stage, learners=1, opponents_count=1, rounds=1, episode_seconds=30.0)
    env = Level1Env(_region_map(), config, 5, explosive_tables=_tables())
    batch = env.batch
    team = batch.team
    mine, theirs = int(np.flatnonzero(team != OPPONENT_TEAM)[0]), int(np.flatnonzero(team == OPPONENT_TEAM)[0])
    centers = {a.id: np.array(a.center[:2]) for a in env.sim_map.areas}
    edges = [(e.source, e.target) for e in env.sim_map.edges]
    start, goal = max(edges, key=lambda e: float(np.linalg.norm(centers[e[0]] - centers[e[1]])))
    assert float(np.linalg.norm(centers[start] - centers[goal])) > 4 * HULL_HALF_WIDTH
    mask = np.zeros((1, len(team)), dtype=bool)
    mask[0, [mine, theirs]] = True
    areas = np.zeros((1, len(team)), dtype=np.int64)
    areas[0, mine], areas[0, theirs] = start, goal
    batch.place(mask, areas)
    # The motor moves every bot from where it stands: stand each on its area's centre.
    places = np.asarray(batch.state["positions"]).copy()
    places[0, mine] = next(a.center for a in env.sim_map.areas if a.id == start)
    places[0, theirs] = next(a.center for a in env.sim_map.areas if a.id == goal)
    batch.state["positions"] = places
    # They see each other in the open and shoot. Neither may die, or the two never meet.
    batch.state["health"] = jnp.full_like(batch.state["health"], 1e6)
    assert batch.set_route(0, mine, goal)
    assert batch.set_route(0, theirs, start)
    gaps, sides = [], []
    axis = centers[goal] - centers[start]
    for _ in range(120):
        batch.step()
        p = batch.positions[0]
        gaps.append(float(np.linalg.norm(p[mine, :2] - p[theirs, :2])))
        sides.append(float(np.dot(p[theirs, :2] - p[mine, :2], axis)))
    # They meet: the walker stops at the other's hull, never inside it, and does not pass him.
    assert np.asarray(batch.state["alive"])[0, [mine, theirs]].all()
    assert min(gaps) >= 2 * HULL_HALF_WIDTH - 0.01
    assert min(gaps) <= 2 * HULL_HALF_WIDTH + CONTACT_SLACK
    assert min(sides) > 0
