"""Padding a map's areas, edges and tables to bucket shapes leaves its rounds unchanged."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mapgen.analyze.output import dumps
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules, JaxEngagement, JaxPolicies, next_power_of_two
from mapgen.sim.jaxstock import FIT_PARAMETERS, fit_inputs, stock_policies
from mapgen.sim.map import SimMap
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

MIDDLE = [(lo + hi) / 2 for _, lo, hi in FIT_PARAMETERS]
TEAMS = [ATTACK] * 4 + [DEFEND] * 3


def _batch(sim: SimMap, bucket: Callable[[int], int] | None) -> tuple[JaxBatch, JaxCheckpointRules]:
    inputs = fit_inputs(MIDDLE)
    stage = sim.stages[0]
    assert stage.attacker_spawn is not None
    assert stage.defender_spawn is not None
    spawn = {ATTACK: stage.attacker_spawn.nav_areas[0], DEFEND: stage.defender_spawn.nav_areas[0]}
    agents = [AgentSpec(t, ((spawn[t],),)) for t in TEAMS]
    rules = JaxCheckpointRules(sim, ROUND_SERVER)
    hooks = (
        stock_policies(sim, attackers=ATTACK, defenders=DEFEND, attack=inputs.attack, defend=inputs.defend),
        JaxEngagement(
            ["rifle"] * len(TEAMS),
            inputs.engagement,
            reactions=inputs.reactions(TEAMS, DEFEND),
            rate_scales=inputs.rate_scales(TEAMS, DEFEND),
        ),
        rules,
    )
    batch = JaxBatch(
        sim, agents, seed=11, rounds=3, time_limit=180.0, hooks=hooks, ends_on_arrival=False, bucket=bucket
    )
    return batch, rules


def _rounds(sim: SimMap, bucket: Callable[[int], int] | None) -> bytes:
    batch, rules = _batch(sim, bucket)
    batch.run()
    document = dumps({"rounds": batch.document()["rounds"], "rules": rules.document(batch)["rounds"]})
    # Every hook's final state too, bit for bit, so a change no document shows still fails.
    states = b"".join(own[name].tobytes() for own in batch.hook_state for name in sorted(own))
    return document + states + str(batch.tick).encode()


_UNPADDED: dict[str, bytes] = {}


def _unpadded() -> bytes:
    if "corridor" not in _UNPADDED:
        _UNPADDED["corridor"] = _rounds(_map(), None)
    return _UNPADDED["corridor"]


def _map() -> SimMap:
    # The origin is in the middle of the map, where a padded entry left at zero would be a real place.
    return corridor_map(shift=(-110.0, -50.0), sight=3)


def test_the_default_bucket_is_the_next_power_of_two() -> None:
    assert [next_power_of_two(n) for n in (0, 1, 2, 3, 4, 5, 17, 1024, 1025)] == [1, 1, 2, 4, 4, 8, 32, 1024, 2048]


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(extra=st.integers(min_value=1, max_value=40), power=st.booleans())
def test_padding_a_map_to_a_larger_bucket_plays_the_same_rounds(extra: int, power: bool) -> None:
    def bucket(n: int) -> int:
        return next_power_of_two(n + extra) if power else n + extra

    sim = _map()
    padded, _ = _batch(sim, bucket)
    # The tables really are wider: the areas, the edges, the routes and the walk targets.
    areas, edges = len(sim.areas), len(padded.geometry.seconds)
    assert padded._vis.shape == (bucket(areas), bucket(areas))
    assert padded._legs.shape[0] == bucket(edges)
    assert padded.state["route_edges"].shape[2] >= 1 + extra
    policies = padded.hooks[0]
    assert isinstance(policies, JaxPolicies)
    assert policies._hops.shape == (bucket(len(policies.targets)), bucket(areas))
    assert _rounds(sim, bucket) == _unpadded()


def test_a_bucket_rule_smaller_than_the_axis_is_refused() -> None:
    with pytest.raises(ValueError, match="at least as many"):
        _batch(corridor_map(), lambda n: n - 1)
