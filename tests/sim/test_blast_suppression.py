"""Blasts against suppression and armour: a blast suppresses each agent it reaches, and armour does not change
the damage of a blast (the game applies armour to bullets only)."""

from __future__ import annotations

import itertools
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.sim import explosives, jaxsuppression
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.armour import HIT_GROUPS
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import ExplosiveCommand, ExplosiveFeatures
from mapgen.sim.guns import GUNS
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxexplosives import JaxExplosives
from tests.sim.jax_support import DEFEND, corridor_map
from tests.sim.test_explosive_use import FRAG_FUSE, NO_WALL

GOLDEN = Path(__file__).parent.parent / "fixtures" / "engine_golden.json"
FRAG = ExplosiveFeatures(frag=True)


def _weak_frag() -> dict[str, dict[str, explosives.Fact]]:
    """The stock facts with a frag of 30 damage, so the agents it reaches live."""
    facts = explosives.explosive_facts()
    frag = facts["grenade_m67"]
    return {**facts, "grenade_m67": {**frag, "damage": replace(frag["damage"], value=30.0)}}


def _batch(armour: list[float], *, engagement_first: bool = False, suppression: bool = True) -> JaxBatch:
    """The thrower (agent 0) in area 1 and the others in area 6 with the given armour factors. All are on one
    team, so nobody fires. One frag lands on area 6."""
    sim = corridor_map()
    n = len(armour) + 1
    gun = GUNS["weapon_m4a1"]
    engagement = JaxEngagement(
        ["rifle"] * n,
        reactions=[0.1] * n,
        rate_scales=[0.0] * n,
        guns=[gun] * n,
        bullet_weapons=["weapon_m4a1"] * n,
        suppression=suppression,
        armour_rounds=np.asarray([[[f] * len(HIT_GROUPS) for f in [1.0, *armour]]], np.float32),
    )
    hook = JaxExplosives(
        explosives.build_tables(sim, NO_WALL),
        [{"frag": 1}] + [{}] * len(armour),
        [ExplosiveCommand(0, 1, 0, "frag", 6)],
        features=FRAG,
        facts=_weak_frag(),
    )
    agents = [AgentSpec(DEFEND, ((1,),))] + [AgentSpec(DEFEND, ((6,),)) for _ in armour]
    hooks = (engagement, hook) if engagement_first else (hook, engagement)
    return JaxBatch(sim, agents, seed=1, rounds=1, time_limit=30.0, hooks=hooks, ends_on_arrival=False)


def _run(batch: JaxBatch, ticks: int) -> list[np.ndarray[Any, Any]]:
    seen = []
    for _ in range(ticks):
        batch.step()
        seen.append(np.asarray(batch.state["suppression"])[0].copy() if "suppression" in batch.state else np.zeros(1))
    return seen


def test_an_armoured_and_an_unarmoured_agent_take_the_same_blast_damage() -> None:
    batch = _batch([1.0, 0.1, 0.0])
    _run(batch, FRAG_FUSE + 2)
    health = np.asarray(batch.state["health"])[0]
    assert health[1] < 100.0
    assert health[2] == health[1]
    assert health[3] == health[1]


@pytest.mark.parametrize("engagement_first", [False, True])
def test_a_blast_suppresses_the_agents_it_reaches_by_100_and_not_the_thrower(engagement_first: bool) -> None:
    seen = _run(_batch([1.0, 0.1], engagement_first=engagement_first), FRAG_FUSE + 2)
    assert max(float(s[1]) for s in seen[:FRAG_FUSE]) == 0.0
    peak = np.max(seen, axis=0)
    assert peak[1] == jaxsuppression.MAX_LEVEL
    assert peak[2] == jaxsuppression.MAX_LEVEL


def test_a_blast_has_no_hold_so_the_level_falls_at_once() -> None:
    seen = _run(_batch([1.0]), FRAG_FUSE + 12)
    top = max(range(len(seen)), key=lambda t: float(seen[t][1]))
    assert float(seen[top][1]) == 100.0
    # No hold: the tick after the blast already loses a tick of the measured decay.
    values = {v["name"]: v.get("expected") for v in json.loads(GOLDEN.read_text())["values"]}
    assert float(seen[top + 1][1]) == pytest.approx(100.0 - values["suppression_decay.rate"] * TICK, abs=1e-3)


def test_a_blast_suppresses_once_and_only_with_the_switch_on() -> None:
    seen = _run(_batch([1.0]), FRAG_FUSE + 30)
    assert sum(1 for a, b in itertools.pairwise(seen) if b[1] > a[1]) == 1
    off = _batch([1.0], suppression=False)
    off.step()
    assert "suppression" not in off.state
