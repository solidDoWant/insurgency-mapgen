"""Recoil in level 1: the kick turns the view, and the aim punch turns no bullet of a learner."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest

from tests.sim.test_perception_reads import VALUE


def test_an_aim_punch_in_the_batch_state_lifts_a_stock_bots_rounds_above_its_view() -> None:
    from mapgen.sim.jaxbatch import JaxEngagement  # noqa: PLC0415

    core = {
        "view": jnp.asarray([[0.0, 0.0], [np.nan, np.nan]], jnp.float32),
        "positions": jnp.asarray([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], jnp.float32),
        "aim_punch": jnp.asarray([1.5, 0.0], jnp.float32),
        "kick_ahead": jnp.zeros((2, 2), jnp.float32),
    }
    error = np.asarray(JaxEngagement._view_error(core, jnp.asarray([1, 0])))
    assert error[0, 0] == pytest.approx(0.0)
    assert error[0, 1] == pytest.approx(math.radians(1.5))
    assert np.isnan(error[1]).all()


def test_a_learner_holding_the_trigger_in_level_1_kicks_its_view_up_by_each_round() -> None:
    from tests.sim import parity_world  # noqa: PLC0415

    climb = parity_world.climb_level1()
    # The weapon's vertical kick is 2 to 3 degrees a round, and 45 to 60 percent of it turns the view.
    assert 0.5 < climb < 4.0


def test_a_learners_aim_punch_builds_up_and_clears_on_respawn_but_never_reaches_the_engagement() -> None:
    from tests.sim import parity_world  # noqa: PLC0415

    held = parity_world.hold_level1()
    assert held.own_punch > 0.0
    assert held.bullet_punch == 0.0
    # A player's picture goes up with the punch that their rounds do not follow.
    assert held.screen_punch == pytest.approx(VALUE["view_recoil_tracking"] * held.own_punch, rel=1e-4)
    back = parity_world.hold_level1(respawn=True)
    assert back.own_punch == back.screen_punch == 0.0


def test_the_rounds_of_a_burst_held_in_level_1_land_as_without_recoil_when_the_view_holds_still() -> None:
    from tests.sim import parity_world  # noqa: PLC0415

    # The whole kick goes to the aim punch, so the view holds still. A round that left up by the punch of
    # the third round already would pass over the enemy's head.
    still = parity_world.hold_level1(ticks=18, punch_share=1.0)
    none = parity_world.hold_level1(ticks=18, punch_share=1.0, kick=0.0)
    assert still.own_punch > 5.0
    assert none.own_punch == 0.0
    burst = still.lost[int(np.argmax(still.lost > 0.0)) :]
    assert len(burst) >= 10
    assert (burst > 0.0).all()
    assert still.lost.tolist() == none.lost.tolist()
