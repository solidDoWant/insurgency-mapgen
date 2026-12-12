"""On stock maps, bots that fall over time (not in the air or in the ground) neither clip nor float."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest

from mapgen.sim.clipcheck import clip_check
from mapgen.sim.level0env import Level0Config, reset, scripted_policy, step
from mapgen.sim.regions import load_sources

pytestmark = pytest.mark.corpus

MAPS = ("ministry_coop", "market_coop")
# The most bot positions that may clip, and that may float, as a share of the positions.
BAR = 0.01


@pytest.mark.parametrize("name", MAPS)
def test_bots_that_fall_over_time_clip_and_float_in_at_most_a_share_of_the_ticks(corpus_dir: Path, name: str) -> None:
    source = load_sources(corpus_dir, [name])[name]
    config = replace(
        Level0Config(batch=16, episode_seconds=20.0, falling=True),
        region_sources={name: source},
        region_count=4,
        held_out=(),
    )
    state, obs = reset(jax.random.key(5), config)
    stepper = jax.jit(step)
    feet, airborne = [], []
    for k in range(config.steps):
        result = stepper(state, scripted_policy(obs, jax.random.key(k)))
        state, obs = result.state, result.observation
        present = np.stack([np.ones(config.batch, bool), np.asarray(state.has_target)], axis=1)
        feet.append(np.asarray(state.motors.position)[present])
        airborne.append(np.asarray(state.fall_speed)[present] > 0.0)
    points, in_air = np.concatenate(feet), np.concatenate(airborne)
    assert source.mesh is not None
    clipped, floating = clip_check(source.mesh, points, np.zeros(len(points), np.int64))
    print(
        f"{name}: {len(points)} positions, clipped {clipped.mean():.4f}, "
        f"floating {floating[~in_air].mean():.4f} of the {int((~in_air).sum())} on the ground, "
        f"{int(in_air.sum())} in the air"
    )
    assert clipped.mean() <= BAR
    assert floating[~in_air].mean() <= BAR
