"""The inputs of level 1 that depend on the round: training shows a bot the values that it meets under level 2."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mapgen.sim import level1env
from mapgen.sim.jaxresupply import QUICK_COUNT
from mapgen.sim.level1cache import cache_round, cache_sites
from mapgen.sim.level1env import OPPONENT_TEAM, Level1Config, Level1Env, drawn_clocks
from mapgen.sim.level1exam import Task
from mapgen.sim.level1trainer import Level1TrainConfig
from mapgen.sim.settings import ROUND_SERVER, SETTING_RANGES
from tests.sim.level0_shared import quick_compiles
from tests.sim.test_level1env import _config, _region_map, _tables


def test_the_clocks_of_training_cover_those_of_level_2() -> None:
    seconds = Level1Config().episode_seconds
    clocks = drawn_clocks(3, 0, 2000, seconds)
    # Level 2 starts each stage with the server's round time and plays it down to 0. A round of training plays the last
    # `seconds` of the shortest clock.
    assert clocks.min() - seconds < 0.02 * ROUND_SERVER.round_time
    assert clocks.max() > 0.95 * SETTING_RANGES["round_time"].high >= ROUND_SERVER.round_time
    low = (clocks < ROUND_SERVER.round_time / 3).mean()
    assert 0.15 < low < 0.35
    # A round has the same clock in every batch.
    assert np.array_equal(drawn_clocks(3, 5, 2, seconds), clocks[5:7])


def test_the_attackers_of_a_cache_round_have_the_protection_and_the_resupply_of_level_2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An episode draws its server settings. This one plays the game's own.
    monkeypatch.setattr(level1env, "sample_settings", lambda _seed, base: base)
    # The run plays such rounds in every stage.
    assert Level1TrainConfig().cache_share > 0.0
    site = cache_sites(_region_map())[-1]
    tasks = (Task("take", site, 0.5, cache=True), Task("hold", site, 0.5, cache=True))
    # Both teams have skills, as in the run: a passive opponent has none to read.
    config = _config(0, heads=True, contract=True, area_rows=6, opponents="goals")
    config = replace(config, episode_seconds=30.0)
    sim, config = cache_round(_region_map(), config, tasks)
    with quick_compiles():
        env = Level1Env(sim, config, 5, explosive_tables=_tables())
        held = ROUND_SERVER.spawn_protect_time - ROUND_SERVER.preround_time
        assert np.asarray(env.observation().own_protected).all()
        assert not np.asarray(env.observation(OPPONENT_TEAM).own_protected).any()
        # A new life gets a few new kits at once. After these a bot waits the full time, and reads how long.
        timers = env.batch.hook_state[env.batch.hooks.index(env._resupply)]
        timers["count"] = np.full_like(np.asarray(timers["count"]), QUICK_COUNT)
        timers["last_tick"] = np.zeros_like(np.asarray(timers["last_tick"]))
        env.step(None)
        wait = np.asarray(env.observation().resupply_in)
        assert (wait > 0.9 * ROUND_SERVER.resupply_delay).all()
        assert (wait <= ROUND_SERVER.resupply_delay).all()
        while env.time <= held:
            env.step(None)
    assert not np.asarray(env.observation().own_protected).any()
