"""The scripted policies played inside the JAX core's jitted loop, on the checkpoint fixture map."""

from __future__ import annotations

import functools
from pathlib import Path

import pytest

from mapgen.analyze.output import dumps
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules, JaxEngagement
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.screen import load_sim_map
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.support import on_motor

# One worker runs the module, so the plays its tests cache are made once.
pytestmark = pytest.mark.xdist_group("jax_policies")

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
SIDE = 4
ROUNDS = 4
# Long enough for the first capture, short enough to keep the rounds that fail it cheap.
TIME_LIMIT = 90.0


def _play(*, rounds: int, first_round: int = 0, seed: int = 3) -> tuple[JaxBatch, JaxCheckpointRules]:
    sim = load_sim_map(BSP)
    assert sim.attacking_team is not None
    attackers = sim.attacking_team
    defenders = next(t for t in (2, 3) if t != attackers)
    stage = sim.stages[0]
    assert stage.attacker_spawn is not None
    assert stage.defender_spawn is not None
    agents = [AgentSpec(attackers, ((stage.attacker_spawn.nav_areas[0],),)) for _ in range(SIDE)] + [
        AgentSpec(defenders, ((stage.defender_spawn.nav_areas[0],),)) for _ in range(SIDE)
    ]
    rules = JaxCheckpointRules(sim, ROUND_SERVER)
    hooks = (
        on_motor(scripted_policies(sim, attackers=attackers, defenders=defenders), (attackers, defenders)),
        JaxEngagement(["rifle"] * (2 * SIDE)),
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


def test_scripted_attackers_capture_the_first_objective_on_the_fixture_map() -> None:
    batch, rules = _play(rounds=1)
    rounds = rules.document(batch)["rounds"]
    assert isinstance(rounds, list)
    assert rounds[0]["stages_done"][0] is not None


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
