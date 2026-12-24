"""One level-2 network commands teams of any size: the exam plays other numbers of defenders than the training."""

from __future__ import annotations

from dataclasses import replace

import jax
import numpy as np
import pytest

from mapgen.sim.level2env import Level2Env, Side
from mapgen.sim.level2policy import Inputs, Net, features, masks_of
from mapgen.sim.level2stage import commander_of
from tests.sim.test_level2env import CONFIG, _sim

LIMIT = 60.0
NET = Net(width=16)


def _env(attackers: int, defenders: int) -> Level2Env:
    return Level2Env(_sim(), replace(CONFIG, attackers=attackers, defenders=defenders, opponent_commanded=True), 3)


@pytest.mark.parametrize("defenders", [5, 24])
def test_a_network_that_began_with_three_against_three_commands_both_sides(defenders: int) -> None:
    small, large = _env(3, 3), _env(6, defenders)
    obs = small.observation("attack")
    params = NET.init(jax.random.key(1), features(obs, LIMIT), obs.alive, masks_of(small.tables, obs))
    sides: tuple[tuple[Side, int], ...] = (("attack", 6), ("defend", defenders))
    for side, bots in sides:
        seen = large.observation(side)
        orders = commander_of(NET, params, large.tables, LIMIT)(seen)
        assert seen.alive.shape == (CONFIG.rounds, bots)
        assert np.shape(orders.area) == (CONFIG.rounds, bots)

        # Bots that are dead from the start change nothing for the living ones.
        inputs, masks = features(seen, LIMIT), masks_of(large.tables, seen)
        logits, value = NET.apply(params, inputs, seen.alive, masks)
        filled = Inputs(np.pad(inputs.tokens, ((0, 0), (0, 4), (0, 0)), constant_values=7.0), *inputs[1:])
        wide = masks._replace(
            here=np.pad(masks.here, ((0, 0), (0, 4))),
            here_features=np.pad(masks.here_features, ((0, 0), (0, 4), (0, 0))),
        )
        more, more_value = NET.apply(params, filled, np.pad(seen.alive, ((0, 0), (0, 4))), wide)
        for a, b in zip((*logits, value), (*more, more_value), strict=True):
            np.testing.assert_allclose(np.asarray(b)[:, :bots], np.asarray(a), rtol=1e-5, atol=1e-5)
