"""The gate's aim stage pays the scripted aim more than each degenerate policy at the skill of a warm start
(tests/sim/degenerate_shared.py)."""

from __future__ import annotations

import functools
from dataclasses import replace

import jax
import numpy as np
import pytest

from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.level0env import Level0Config
from mapgen.sim.level0exam import exam_config
from tests.sim import degenerate_shared as ds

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
