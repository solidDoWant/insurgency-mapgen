"""The grenade stage's reward pays the scripted thrower more than each degenerate one, and a target runs off a grenade
that lies (tests/sim/degenerate_shared.py)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from mapgen.sim import grenadeenv
from mapgen.sim.grenade_reaction import REACTION_SECONDS
from mapgen.sim.grenadeenv import MAX_COOK, Action
from mapgen.sim.movement import RUN_SPEED
from tests.sim import degenerate_shared as ds


def _grenade_policies() -> dict[str, Callable[[Any, int], Action]]:
    def away(ep: Any, seed: int) -> Action:
        action = grenadeenv.scripted_policy(ep, seed)
        return action._replace(yaw=np.full_like(action.yaw, np.pi))

    def into_the_ground(ep: Any, seed: int) -> Action:
        action = grenadeenv.scripted_policy(ep, seed)
        return action._replace(pitch=np.full_like(action.pitch, -1.2))

    def held_to_the_end(ep: Any, seed: int) -> Action:
        action = grenadeenv.scripted_policy(ep, seed)
        return action._replace(cook=np.full_like(action.cook, MAX_COOK))

    def hesitating(ep: Any, seed: int) -> Action:
        """Cooks the grenade for half the longest cook, however far the target is."""
        action = grenadeenv.scripted_policy(ep, seed)
        return action._replace(cook=np.full_like(action.cook, MAX_COOK / 2))

    def wandering(ep: Any, seed: int) -> Action:
        """Throws in a direction that turns with the episode, on no target."""
        action = grenadeenv.scripted_policy(ep, seed)
        return action._replace(yaw=action.yaw + np.arange(action.yaw.shape[0]) * 0.7)

    return {
        "throw away from the target": away,
        "hesitate with the cook": hesitating,
        "wander": wandering,
        "throw into the ground": into_the_ground,
        "hold the grenade": held_to_the_end,
    }


@pytest.mark.parametrize("name", sorted(_grenade_policies()))
def test_the_scripted_thrower_beats_a_degenerate_thrower(name: str) -> None:
    episode, config = ds.throws()
    scripted = float(np.mean(grenadeenv.throw(episode, grenadeenv.scripted_policy(episode, 11), config).reward))
    got = float(np.mean(grenadeenv.throw(episode, _grenade_policies()[name](episode, 11), config).reward))
    assert scripted > got + ds.MARGIN


def test_a_target_runs_off_a_grenade_at_the_run_speed_once_the_reaction_time_has_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode, config = ds.throws()
    action = grenadeenv.aimed(episode, 11)
    # Without the run-off, the blast point is exact; then a target standing on it only leaves it by running.
    with monkeypatch.context() as never:
        never.setattr(grenadeenv, "REACTION_SECONDS", 1e9)
        blast = ds.blast_points(episode, action, config)
        still = grenadeenv.throw(episode, action, config)
    on_blast = episode._replace(target=blast)
    with monkeypatch.context() as never:
        never.setattr(grenadeenv, "REACTION_SECONDS", 1e9)
        assert float(np.max(grenadeenv.throw(on_blast, action, config).error)) < 1e-3
    ran = grenadeenv.throw(on_blast, action, config)
    lay = ran.dwell > REACTION_SECONDS
    assert np.any(lay)
    np.testing.assert_allclose(
        ran.error, RUN_SPEED * np.maximum(ran.dwell - REACTION_SECONDS, 0.0), rtol=1e-6, atol=1e-3
    )
    # The same throw at the original target is off by the same run-off in distance, on top of its own miss.
    moved = grenadeenv.throw(episode, action, config)
    assert np.all(moved.error[lay] >= still.error[lay] - 1e-9)
    np.testing.assert_allclose(
        moved.error - still.error, RUN_SPEED * np.maximum(moved.dwell - REACTION_SECONDS, 0.0), atol=1e-6
    )
    assert np.any(~ran.success)
    assert np.all(ran.success[~lay])


def test_a_grenade_that_lies_past_the_reaction_time_misses_a_target_that_ran_off() -> None:
    """A throw let go at once lands the same blast point as a cooked one, but the target has left it by then."""
    episode, config = ds.throws()
    scripted = grenadeenv.throw(episode, grenadeenv.scripted_policy(episode, 11), config)
    hurried = grenadeenv.throw(episode, grenadeenv.aimed(episode, 11), config)
    lay = hurried.dwell > REACTION_SECONDS
    assert np.any(lay)
    assert np.all(hurried.reward[lay] < scripted.reward[lay])
    assert np.all(scripted.dwell <= REACTION_SECONDS)
