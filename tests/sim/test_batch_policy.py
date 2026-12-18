"""The batch form of the policy call gives the same commands and the same rounds as the one-round form."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace

import pytest

from mapgen.analyze.output import dumps
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.checkpoint import CheckpointRules
from mapgen.sim.core import Batch
from mapgen.sim.drive import PolicyDriver
from mapgen.sim.engagement import Engagement
from mapgen.sim.map import SimMap, visibility_matrix
from mapgen.sim.parallel import play_split
from mapgen.sim.policy import Command, Observation, Policy, PolicyFactory, StageState, derive_seed, team_step
from mapgen.sim.scripted import ScriptedAttackerFactory, ScriptedDefenderFactory, ScriptedParams
from tests.sim.support import OPEN_AIR
from tests.sim.test_scripted import ATTACK, DEFEND, two_route_map

ROUNDS = 12
AGENTS = 8

# (team, time) -> round -> (observations, commands)
Record = dict[tuple[int, float], dict[int, tuple[Sequence[Observation], list[Command]]]]


class _Recording:
    def __init__(self, inner: Policy, record: Record, team: int, r: int) -> None:
        self.inner, self.record, self.team, self.r = inner, record, team, r

    def act(self, observations: Sequence[Observation]) -> Sequence[Command]:
        commands = list(self.inner.act(observations))
        self.record[(self.team, observations[0].time)][self.r] = (observations, commands)
        return commands


class _RecordingFactory:
    """A one-round factory that records every call; it has no batch form, so the driver calls it per round."""

    def __init__(self, inner: PolicyFactory, record: Record, seed: int) -> None:
        self.inner, self.record, self.seed = inner, record, seed

    def __call__(self, sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy:
        r = next(r for r in range(ROUNDS) if derive_seed(self.seed + r, team) == seed)
        return _Recording(self.inner(sim_map, stage, seed, team), self.record, team, r)


def _play(sim: SimMap, factories: dict[int, PolicyFactory], *, one_round: bool) -> tuple[Batch, CheckpointRules]:
    agents = [AgentSpec(ATTACK, ((1,),)) for _ in range(6)] + [AgentSpec(DEFEND, ((8,),)) for _ in range(2)]
    rules = CheckpointRules(sim)
    driver = PolicyDriver(sim, factories, rules, one_round=one_round)
    batch = Batch(
        sim,
        agents,
        seed=5,
        rounds=ROUNDS,
        time_limit=90.0,
        hooks=(driver, Engagement(["rifle"] * AGENTS), rules),
        ends_on_arrival=False,
        mesh=OPEN_AIR,
    )
    batch.run()
    return batch, rules


def _open_map() -> SimMap:
    """The two-route map where every area sees every other, so the agents fight, die and respawn."""
    sim = two_route_map()
    ids = [a.id for a in sim.areas]
    return replace(sim, ray_visibility=visibility_matrix(ids, dict.fromkeys(ids, ids)))


def _factories(params: ScriptedParams) -> dict[int, PolicyFactory]:
    return {ATTACK: ScriptedAttackerFactory(params), DEFEND: ScriptedDefenderFactory(params)}


@pytest.mark.parametrize("sight", ["none", "everywhere"])
def test_the_batch_call_gives_the_one_round_commands_on_recorded_observations(sight: str) -> None:
    sim = _open_map() if sight == "everywhere" else two_route_map()
    params = ScriptedParams(aggression=0.3, rotate_seconds=5.0)
    record: Record = defaultdict(dict)
    factories = _factories(params)
    recording: dict[int, PolicyFactory] = {t: _RecordingFactory(f, record, 5) for t, f in factories.items()}
    _play(sim, recording, one_round=True)
    fresh = _factories(params)
    players = {ATTACK: tuple(range(6)), DEFEND: (6, 7)}
    policies = {
        team: fresh[team].batch(sim, StageState(0), [derive_seed(5 + r, team) for r in range(ROUNDS)], team)  # type: ignore[attr-defined]
        for team in (ATTACK, DEFEND)
    }
    compared = 0
    for team, time in sorted(record):
        calls = record[(team, time)]
        step = team_step([calls[r][0] if r in calls else () for r in range(ROUNDS)], players[team], AGENTS)
        commands = policies[team].act_batch(step)
        for r, (observations, expected) in calls.items():
            got = [commands.command(r, players[team].index(o.player)) for o in observations]
            assert got == expected, (team, time, r)
            compared += len(expected)
    assert compared > 1000


@pytest.mark.parametrize("sight", ["none", "everywhere"])
def test_the_batch_call_plays_the_same_rounds_as_the_one_round_call(sight: str) -> None:
    sim = _open_map() if sight == "everywhere" else two_route_map()
    params = ScriptedParams(aggression=0.3, rotate_seconds=5.0)
    one, one_rules = _play(sim, _factories(params), one_round=True)
    many, many_rules = _play(sim, _factories(params), one_round=False)
    assert many.positions.tobytes() == one.positions.tobytes()
    assert many_rules.document_bytes(many) == one_rules.document_bytes(one)


class _Job:
    """Plays rounds of the two-route map with the scripted policies and the checkpoint rules."""

    def __init__(self, sim: SimMap) -> None:
        self.sim = sim

    def __call__(self, first: int, rounds: int) -> list[dict[str, object]]:
        agents = [AgentSpec(ATTACK, ((1,),)) for _ in range(6)] + [AgentSpec(DEFEND, ((8,),)) for _ in range(2)]
        rules = CheckpointRules(self.sim)
        driver = PolicyDriver(self.sim, _factories(ScriptedParams(aggression=0.3)), rules)
        batch = Batch(
            self.sim,
            agents,
            seed=9,
            rounds=rounds,
            time_limit=60.0,
            hooks=(driver, Engagement(["rifle"] * AGENTS), rules),
            ends_on_arrival=False,
            mesh=OPEN_AIR,
            first_round=first,
        )
        batch.run()
        return [batch.document(), rules.document(batch)]


def test_one_process_and_eight_give_the_same_bytes() -> None:
    job = _Job(_open_map())
    one = [dumps(d) for d in play_split(job, rounds=20, processes=1)]
    eight = [dumps(d) for d in play_split(job, rounds=20, processes=8)]
    assert eight == one
