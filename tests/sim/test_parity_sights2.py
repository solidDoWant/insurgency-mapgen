"""The raised sights at level 2 against level 0: how far a bot walks, and what share of its kick a gun keeps.

No order of level 2 raises the sights: a rule does (`mapgen.sim.level0order.sights_wanted`, played in
`test_sights_hook.py`). These cases hold its answer, so they compare what raised sights do and not who raises them. The
commander's own bots have no kick, so the kick is that of a stock bot, which stands for a bot of the game."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0hook, level2env
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env, attacker_weapons
from tests.sim import parity_cases_sights
from tests.sim import parity_world as world
from tests.sim import test_parity_guard as guard
from tests.sim.test_stock_fire import _line

WALK_STEPS = 15
KICK_STEPS = 60


def _hold_sights(monkeypatch: pytest.MonkeyPatch, *, up: bool) -> None:
    monkeypatch.setattr(level0hook, "sights_wanted", lambda order: jnp.full(jnp.shape(order.fire), up))


def test_a_bot_of_level_2_walks_as_far_with_its_sights_up_as_at_level_0(monkeypatch: pytest.MonkeyPatch) -> None:
    _hold_sights(monkeypatch, up=True)
    source, start = world.yard(), parity_cases_sights.START
    env = world.level2_env(source, start, parity_cases_sights.GOAL, sights=True)
    # The rack of a fresh gun keeps its sights down, and level 0's walk starts after it.
    world._ready_guns(env)
    for _ in range(WALK_STEPS):
        env.tick()
    assert np.asarray(env.batch.state["sights"])[0, 0] == 1.0
    walked = float(np.linalg.norm(np.asarray(env.batch.positions)[0, 0, :2] - np.asarray(start[:2])))
    measure, tolerance = parity_cases_sights.RULES["sights_distance"]
    reference = measure("level0")
    assert walked == pytest.approx(reference, abs=tolerance), f"level0 {reference}, level2 {walked}"


def _stock_kicks(monkeypatch: pytest.MonkeyPatch, *, up: bool) -> dict[str, np.ndarray[Any, Any]]:
    """What each step's rounds of a stock bot do to its aim (degrees; steps x rounds), each step from a gun at rest, and
    how many rounds they were, how the bot stood and how far its sights were up."""
    _hold_sights(monkeypatch, up=up)
    config = Level2Config(
        stage=LEVEL2_STAGES[1],
        attackers=1,
        defenders=1,
        rounds=8,
        stock_defenders=True,
        time_limit=60.0,
        sights=True,
    )
    batch = Level2Env(_line(300.0, 1.0), config, 5).batch
    batch.state["health"] = np.full_like(np.asarray(batch.state["health"]), 1e6)
    guns = batch.hook_state[next(i for i, hook in enumerate(batch.hooks) if isinstance(hook, JaxEngagement))]
    slot = next(i for i, state in enumerate(batch.hook_state) if state is guns)
    rest = {name: np.array(value) for name, value in guns.items() if name.startswith("punch.")}
    assert rest
    seen: dict[str, list[np.ndarray[Any, Any]]] = {n: [] for n in ("kick", "shots", "crouched", "prone", "sights")}
    for _ in range(KICK_STEPS):
        guns = batch.hook_state[slot]
        guns.update({name: value.copy() for name, value in rest.items()})
        # The attacker has no rounds: a bot under fire does not hold still.
        for name in ("gun_clip", "gun_estimate"):
            rounds = np.array(guns[name])
            rounds[:, 0] = 0
            guns[name] = rounds
        batch.step()
        seen["kick"].append(np.asarray(batch.hook_state[slot]["punch.pitch"])[:, 1].copy())
        for name, key in (("shots", "shots_fired"), ("crouched", "crouched"), ("prone", "prone"), ("sights", "sights")):
            seen[name].append(np.asarray(batch.state[key])[:, 1].copy())
    return {name: np.stack(values) for name, values in seen.items()}


def test_raised_sights_leave_a_stock_bot_of_level_2_the_share_of_the_kick_of_level_0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The gun of level 0's case: the share is the weapon's own.
    gun = attacker_weapons(1)[0]
    monkeypatch.setattr(level2env, "defender_weapons", lambda count: [gun] * count)
    hip, aimed = _stock_kicks(monkeypatch, up=False), _stock_kicks(monkeypatch, up=True)
    assert hip["sights"].max() == 0.0
    # The two runs have the same random key, so a step in which both fire the same rounds has the same draws.
    same = (hip["shots"] > 0) & (aimed["sights"] == 1.0)
    for name in ("shots", "crouched", "prone"):
        same &= hip[name] == aimed[name]
    assert same.sum() >= 20
    share = float(np.median(aimed["kick"][same] / hip["kick"][same]))
    measure, tolerance = guard.RULES["recoil_sights"]
    reference = measure("level0")
    assert share == pytest.approx(reference, abs=tolerance), f"level0 {reference}, level2 {share}"
