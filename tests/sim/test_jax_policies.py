"""The scripted policies played inside the JAX core's jitted loop, on the checkpoint fixture map."""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules, JaxEngagement
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.kits import kit_guns
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.screen import load_sim_map
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.support import on_motor, with_rays_like_nav

# One worker runs the module, so the plays its tests cache are made once.
pytestmark = pytest.mark.xdist_group("jax_policies")

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
SIDE = 4
ROUNDS = 4
# Long enough for the first capture, short enough to keep the rounds that fail it cheap.
TIME_LIMIT = 90.0


def _corner_map() -> SimMap:
    """A way of two straights around a corner. The attackers spawn at one end and the objective, where the defenders
    spawn, is at the other: neither end sees the other, and the corner sees both."""
    spots = {1: (0.0, 0.0), 2: (0.0, 500.0), 3: (0.0, 1000.0), 4: (500.0, 1000.0), 5: (1000.0, 1000.0)}
    areas = tuple(
        SimArea(
            i,
            (x, y, 0.0),
            0,
            ((x - 200, y - 200, 0.0), (x + 200, y - 200, 0.0), (x + 200, y + 200, 0.0), (x - 200, y + 200, 0.0)),
            None,
        )
        for i, (x, y) in spots.items()
    )
    edges = tuple(
        SimEdge(a, b, 500.0, 500.0 / 220.0, "walk")
        for s, t in ((1, 2), (2, 3), (3, 4), (4, 5))
        for a, b in ((s, t), (t, s))
    )
    sees = visibility_matrix(list(spots), {1: [2, 3], 2: [1, 3], 3: [1, 2, 4, 5], 4: [3, 5], 5: [3, 4]})
    stage = SimStage(
        0,
        SimObjective("capture_zone", (*spots[5], 0.0), (5,)),
        SimZone("a", 2, ((*spots[1], 0.0),), (1,)),
        SimZone("d", 3, ((*spots[5], 0.0),), (5,)),
    )
    return with_rays_like_nav(SimMap("corner", 2, areas, edges, sees, (stage,)))


def _play(
    *,
    rounds: int,
    first_round: int = 0,
    seed: int = 3,
    sim: SimMap | None = None,
    defending: int = SIDE,
    defenders_hit: float = 1.0,
) -> tuple[JaxBatch, JaxCheckpointRules]:
    guns = None if sim is None else kit_guns(["weapon_akm"] * (SIDE + defending))
    sim = load_sim_map(BSP) if sim is None else sim
    assert sim.attacking_team is not None
    attackers = sim.attacking_team
    defenders = next(t for t in (2, 3) if t != attackers)
    stage = sim.stages[0]
    assert stage.attacker_spawn is not None
    assert stage.defender_spawn is not None
    agents = [AgentSpec(attackers, ((stage.attacker_spawn.nav_areas[0],),)) for _ in range(SIDE)] + [
        AgentSpec(defenders, ((stage.defender_spawn.nav_areas[0],),)) for _ in range(defending)
    ]
    rules = JaxCheckpointRules(sim, ROUND_SERVER)
    hooks = (
        on_motor(scripted_policies(sim, attackers=attackers, defenders=defenders), (attackers, defenders)),
        JaxEngagement(
            ["rifle"] * (SIDE + defending), rate_scales=[1.0] * SIDE + [defenders_hit] * defending, guns=guns
        ),
        rules,
    )
    batch = JaxBatch(
        sim,
        agents,
        seed=seed,
        rounds=rounds,
        first_round=first_round,
        time_limit=TIME_LIMIT,
        hooks=hooks,
        ends_on_arrival=False,
    )
    batch.run()
    return batch, rules


def _round_bytes(batch: JaxBatch, rules: JaxCheckpointRules, r: int) -> bytes:
    played = batch.document()["rounds"]
    ruled = rules.document(batch)["rounds"]
    assert isinstance(played, list)
    assert isinstance(ruled, list)
    return dumps({"round": played[r], "rules": ruled[r], "positions": batch.positions[r].tolist()})


@functools.cache
def _batch_bytes(rounds: int, first_round: int = 0) -> tuple[bytes, ...]:
    batch, rules = _play(rounds=rounds, first_round=first_round)
    return tuple(_round_bytes(batch, rules, r) for r in range(rounds))


@pytest.mark.parametrize(("defenders_hit", "at_least"), [(1.0, 10), (0.0, 64)])
def test_scripted_attackers_capture_the_first_objective_on_the_fixture_map(defenders_hit: float, at_least: int) -> None:
    # The defenders spawn on the objective, in sight of the attackers' spawn. Measured over 64 rounds, before the
    # attackers fired as early as the defenders: 22 captures, and in the other rounds all attackers are dead. Against
    # defenders who cannot hit, every round is a capture: nothing stops the attackers on their way.
    batch, rules = _play(rounds=64, defenders_hit=defenders_hit)
    rounds = rules.document(batch)["rounds"]
    assert isinstance(rounds, list)
    taken = np.array([r["stages_done"][0] is not None for r in rounds])
    assert taken.sum() >= at_least
    assert (taken | ~np.asarray(batch.alive)[:, :SIDE].any(axis=1)).all()


@pytest.mark.parametrize(("defenders_hit", "at_least"), [(1.0, 16), (0.0, 64)])
def test_scripted_attackers_capture_an_objective_around_the_corner(defenders_hit: float, at_least: int) -> None:
    # A walking bot looks along its way, so the attackers come to the corner with the 3 defenders to their side, and
    # the defenders watch the way in: measured 23 captures of 64 rounds. Against defenders who cannot hit, every round
    # is a capture: the way around the corner stops nobody. In the other rounds all attackers are dead.
    batch, rules = _play(rounds=64, sim=_corner_map(), defending=3, defenders_hit=defenders_hit)
    rounds = rules.document(batch)["rounds"]
    assert isinstance(rounds, list)
    taken = np.array([r["stages_done"][0] is not None for r in rounds])
    assert taken.sum() >= at_least
    assert (taken | ~np.asarray(batch.alive)[:, :SIDE].any(axis=1)).all()


def test_a_round_gives_the_same_bytes_in_a_batch_of_one_and_of_many() -> None:
    whole = _batch_bytes(ROUNDS)
    for r in (0, ROUNDS - 1):
        assert _batch_bytes(1, r) == (whole[r],)


def test_the_same_seed_gives_the_same_bytes_run_twice() -> None:
    batch, rules = _play(rounds=ROUNDS)
    again = tuple(_round_bytes(batch, rules, r) for r in range(ROUNDS))
    assert again == _batch_bytes(ROUNDS)
    # The rounds differ from one another, so the comparison is about more than one round's bytes.
    assert len(set(again)) > 1
