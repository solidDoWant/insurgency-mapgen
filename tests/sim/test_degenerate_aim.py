"""The aim stage's reward pays the scripted policy more than each degenerate one (tests/sim/degenerate_shared.py)."""

from __future__ import annotations

import functools
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.level0env import Level0Config
from mapgen.sim.level0exam import exam_config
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


AIM_WARM_START_SPREAD_FACTOR = 3.0


@functools.cache
def _aim_at_warm_start() -> tuple[Level0Config, float]:
    """The gate's aim stage with the target's health on and the aim spread pinned so the scripted aim hits 1-3% of
    the rounds it fires in sight, and what the scripted aim earns there."""
    gate = ds.gate_config(orders=False)
    config = ds.pinned_spread(
        replace(exam_config(AimEnvironment(gate).train_config, "low", ds.BATCH), target_health=True),
        AIM_WARM_START_SPREAD_FACTOR,
    )
    played = ds.STAGES["aim"].play(jax.random.key(7), config, ds.STAGES["aim"].scripted)
    fired_in_sight = float(np.asarray(played.info.fired * played.info.hit_sight).sum())
    share = float(np.asarray(played.info.hit).sum()) / fired_in_sight
    assert ds.HIT_SHARE[0] <= share <= ds.HIT_SHARE[1], (
        f"the scripted aim hits {share:.3f} of the rounds fired in sight"
    )
    return config, ds.mean_return(played)


@pytest.mark.parametrize("name", sorted(ds.STAGES["aim"].degenerate))
def test_the_gate_config_file_keeps_the_scripted_aim_ahead_at_the_warm_start_skill(name: str) -> None:
    """With the config file's weights at a 1-3% hit share, firing at the target must still beat each degenerate
    policy."""
    got = ds.returns(_aim_at_warm_start()[0], ds.STAGES["aim"], ds.STAGES["aim"].degenerate[name])
    assert ds.beats("aim", name, _aim_at_warm_start()[1], got)


def test_a_vertical_aim_episode_never_puts_the_target_on_the_bot() -> None:
    """On a map without a height difference the above and below kinds play as static ones; a target at the bot's own
    position would be hit by any round whatever the aim error."""
    config = ds.config_of("aim")
    kinds = jnp.arange(ds.BATCH) % len(aimexam.KINDS)
    state, _ = aimexam.reset_kinds(jax.random.key(7), config, kinds)
    position = np.asarray(state.motors.position)
    gap = np.linalg.norm(position[:, 1] - position[:, 0], axis=1)
    assert gap.min() > 1.0, np.nonzero(gap <= 1.0)[0]
