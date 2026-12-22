"""The spares that a level-1 bot reads: full loads of its gun, from the same count as the engagement publishes."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level1env
from mapgen.sim.level0order import to_intents
from tests.sim import parity_world

TUBE = 8  # shells in the tube of the m590


def _asks_to_reload(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    del params, own
    return to_intents(order)._replace(reload=jnp.bool_(True)), carry


def _spares(env: level1env.Level1Env, team: int = level1env.LEARNER_TEAM) -> float:
    return float(np.asarray(env.observation(team).magazines)[0, 0])


def test_the_spares_of_a_shotgun_fall_with_each_shell_and_those_of_a_magazine_gun_are_its_magazines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(level1env, "attacker_weapons", lambda count: ["weapon_m590", "weapon_mk18"][:count])
    env = parity_world.level1_env(parity_world.yard(sees=False), parity_world.FLOOR_START, _asks_to_reload)
    guns = parity_world._held_guns(env)
    # The first observation, before any tick, already has the counts of the spawn.
    carried = np.asarray(guns["gun_mags"])[0]
    assert carried[0, 0] > TUBE
    assert _spares(env) == carried[0, 0] / TUBE
    assert _spares(env, level1env.OPPONENT_TEAM) == (carried[1] > 0).sum() > 1

    shells, clip = np.asarray(guns["gun_mags"]).copy(), np.asarray(guns["gun_clip"]).copy()
    shells[0, 0] = 0
    shells[0, 0, 0], clip[0, 0] = 3, 2
    guns["gun_mags"], guns["gun_clip"] = shells, clip
    parity_world._ready_guns(env)
    stay = parity_world.move_to_area(env, parity_world.nearest_area(parity_world.yard(), parity_world.FLOOR_START))
    seen = [_spares(env)]
    for _ in range(60):
        env.step(stay)
        core = np.asarray(env.batch.state["magazines"])[0]
        assert _spares(env) * TUBE == core[0]
        assert _spares(env, level1env.OPPONENT_TEAM) == core[1]
        if _spares(env) != seen[-1]:
            seen.append(_spares(env))
    assert seen == [3 / TUBE, 2 / TUBE, 1 / TUBE, 0.0]
