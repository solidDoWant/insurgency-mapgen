"""The aim stage's reward pays the scripted policy more than each degenerate one (tests/sim/degenerate_shared.py)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam
from tests.sim import degenerate_shared as ds


def test_firing_without_pause_in_the_aim_stage_spends_time_reloading_that_aimed_fire_does_not() -> None:
    config = ds.config_of("aim")
    stage = ds.STAGES["aim"]

    def reload_seconds(policy: ds.Policy) -> float:
        played = stage.play(jax.random.key(7), config, policy)
        return float(np.asarray(played.info.reload_running).sum()) * config.dt / ds.BATCH

    spray = reload_seconds(stage.degenerate["fire continuously"])
    # The scripted policy holds the trigger too; this one fires only with its view on the target.
    aimed = reload_seconds(ds.with_fields(aimexam.stop_and_aim_policy, reload=False))
    assert spray > aimed + 1.0, (spray, aimed)


@pytest.mark.parametrize("name", ds.judged("aim"))
def test_the_scripted_policy_beats_a_degenerate_policy_at_the_starting_skill(name: str) -> None:
    ds.assert_scripted_beats("aim", name)


def test_a_vertical_aim_episode_never_puts_the_target_on_the_bot() -> None:
    """On a map without a height difference the above and below kinds play as static ones; a target at the bot's own
    position would be hit by any round whatever the aim error."""
    config = ds.config_of("aim")
    kinds = jnp.arange(ds.BATCH) % len(aimexam.KINDS)
    state, _ = aimexam.reset_kinds(jax.random.key(7), config, kinds)
    position = np.asarray(state.motors.position)
    gap = np.linalg.norm(position[:, 1] - position[:, 0], axis=1)
    assert gap.min() > 1.0, np.nonzero(gap <= 1.0)[0]
