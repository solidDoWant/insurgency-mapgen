"""Training rounds of level 1 with a supply place: who starts with little, and who gets a new kit there."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mapgen.sim.level1cache import cache_round
from mapgen.sim.level1contract import AREA_COLUMNS
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Env
from mapgen.sim.level1exam import Task, give_orders, group_inputs
from mapgen.sim.level1order import GOALS
from mapgen.sim.level1policy import ScriptedLevel1Policy
from tests.sim.level0_shared import quick_compiles
from tests.sim.test_level1env import _config, _region_map, _tables


def test_bots_that_start_with_little_get_their_whole_kit_in_their_zone_and_only_there() -> None:
    region = _region_map()
    site = sorted(a.id for a in region.areas)[0]
    tasks = (Task("move", site, 0.5, supply=True), Task("hold", site, 0.5, supply=True))
    base = replace(_config(0, heads=True, contract=True, area_rows=6), rounds=16, opponents="passive")
    sim, config = cache_round(region, base, tasks)
    stage = sim.stages[0]
    assert stage.attacker_spawn is not None
    assert stage.defender_spawn is not None
    assert site in stage.attacker_spawn.nav_areas
    assert not set(stage.attacker_spawn.nav_areas) & set(stage.defender_spawn.nav_areas)
    with quick_compiles():
        env = Level1Env(sim, config, 5, explosive_tables=_tables())
        give_orders(env, tasks, 5)
        full = np.asarray(Level1Env(region, base, 5, explosive_tables=_tables()).batch.state["explosive_count"])
        batch = env.batch
        low = (np.asarray(batch.state["explosive_count"]) == 0).all(axis=-1)
        guns = batch.hook_state[batch.hooks.index(env._engagement)]
        # Some start with the rounds in the gun and nothing else, and the others with all.
        assert low.any()
        assert not low.all()
        assert np.array_equal(np.asarray(guns["gun_mags"]).sum(axis=-1) == 0, low)
        assert (np.asarray(guns["gun_clip"]) > 0).all()
        # In one half of the rounds the learners stand in their zone, in the other half in that of the other side. The
        # others are dead: nobody asks for a kit with an enemy in sight.
        mine = batch.team == LEARNER_TEAM
        # Every second round of those with a learner that has little, and of the others.
        home = np.zeros(config.rounds, bool)
        home[np.argsort(low[:, mine].any(axis=-1), kind="stable")[::2]] = True
        place = np.where(home, site, stage.defender_spawn.nav_areas[0])
        batch.place(np.ones(low.shape, bool), np.broadcast_to(place[:, None], low.shape))
        batch.state["alive"] = np.broadcast_to(mine, low.shape).copy()
        order = env.observation()
        assert np.asarray(order.order_kind)[0, 0].tolist() == [goal == "move" for goal in GOALS]
        still = ScriptedLevel1Policy(env, None)
        # A resupply is marked in one tick and fills the kit in the next; a step is one tick.
        env.step(still(order))
        env.step(still(env.observation()))
        after = np.asarray(batch.state["explosive_count"])
        refilled = (after == full).all(axis=-1)
        assert low[home][:, mine].any()
        assert low[~home][:, mine].any()
        assert refilled[home][:, mine].all()
        assert np.array_equal(refilled[~home][:, mine], ~low[~home][:, mine])


def test_the_bots_see_which_areas_are_their_supply_place() -> None:
    region = _region_map()
    site = sorted(a.id for a in region.areas)[-1]
    tasks = (Task("move", site, 0.5, supply=True), Task("hold", site, 0.5, supply=True))
    base = replace(_config(0, heads=True, contract=True, area_rows=6), opponents="goals")
    sim, config = cache_round(region, base, tasks)
    with quick_compiles():
        env = Level1Env(sim, config, 5, explosive_tables=_tables())
        for team, zone in ((LEARNER_TEAM, sim.stages[0].attacker_spawn), (OPPONENT_TEAM, sim.stages[0].defender_spawn)):
            obs = env.observation(team)
            assert zone is not None
            ids, columns = np.asarray(obs.area_ids), np.asarray(obs.area_features)
            marked = columns[..., -len(AREA_COLUMNS) + AREA_COLUMNS.index("resupply_zone")] == 1.0
            assert np.array_equal(marked, np.isin(ids, zone.nav_areas) & np.asarray(obs.area_mask).astype(bool))


@pytest.mark.parametrize("cache_share", [0.0, 0.25])
def test_the_share_draws_supply_games_and_leaves_the_others_as_they_were(cache_share: float) -> None:
    regions, config = [_region_map()], _config(0, heads=True, contract=True, area_rows=6)
    before = [group_inputs(regions, config, group, 3, cache_share) for group in range(400)]
    after = [group_inputs(regions, config, group, 3, cache_share, 0.1) for group in range(400)]
    supply = [tasks for _, tasks, _ in after if tasks[0].supply]
    assert 20 <= len(supply) <= 60
    assert all((a.kind, b.kind) == ("move", "hold") and a.area == b.area and not a.cache for a, b in supply)
    assert all(b == a for b, a in zip(before, after, strict=True) if not a[1][0].supply)
    assert [b[2] for b in before] == [a[2] for a in after]


def test_in_a_stage_with_respawns_bullets_and_grenades_know_the_same_supply_places() -> None:
    # A teammate in its zone takes the damage of the spawn area, from a bullet as from a grenade.
    region = _region_map()
    site = sorted(a.id for a in region.areas)[0]
    tasks = (Task("move", site, 0.5, supply=True), Task("hold", site, 0.5, supply=True))
    base = _config(2, heads=True, contract=True, area_rows=6)
    assert base.stage.features.respawns
    sim, config = cache_round(region, base, tasks)
    env = Level1Env(sim, config, 5, explosive_tables=_tables())
    assert env._explosives is not None
    bullets, grenades = (np.asarray(hook._spawn_zone) for hook in (env._engagement, env._explosives))
    assert bullets.any()
    assert np.array_equal(bullets, grenades)
