"""The level-1 stage with a weapon cache in every round: its setups and its exam cell."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from mapgen.sim.curriculum import LEVEL1_CACHE, LEVEL1_FIRE
from mapgen.sim.fingerprint import level1_fingerprint
from mapgen.sim.league import SELF_PLAY, League
from mapgen.sim.level1cache import area_rounds, cache_round, cache_sites
from mapgen.sim.level1cacheexam import CASES, cache_attack, rules
from mapgen.sim.level1env import OPPONENT_TEAM, Level1Config, Level1Env, Level1Episode
from mapgen.sim.level1exam import (
    ExamError,
    Outcome,
    Task,
    give_orders,
    group_inputs,
    opponent_policy,
    play_setup,
    scripted_benchmark,
    skill_knobs,
)
from mapgen.sim.level1league import _draw_pairs
from mapgen.sim.level1learned import network_input
from mapgen.sim.level1policy import IdleLevel1Policy
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.level0_shared import quick_compiles
from tests.sim.test_level1env import _region_map, _region_world, _tables

STAGE = LEVEL1_CACHE.stage


def _stage_config(seconds: float = 25.0, **kw: Any) -> Level1Config:
    kw = {"learners": 2, "opponents_count": 2, "rounds": 2, "area_rows": 6, "heads": True, "contract": True, **kw}
    return Level1Config(stage=STAGE, episode_seconds=seconds, **kw)


@pytest.fixture
def frags(monkeypatch: pytest.MonkeyPatch) -> Level1Config:
    """The stage with two frags in the kit and no rocket, which on the small map also kills who fires it."""
    monkeypatch.setattr("mapgen.sim.level1env.CACHE_KIT", ())
    return _stage_config(kit=(("frag", 2),))


def test_every_setup_is_about_a_cache_and_a_share_is_unguarded() -> None:
    region, config = _region_map(), _stage_config()
    blind = replace(region, ray_visibility=None)
    drawn = [group_inputs([blind, region], config, g, 3, unguarded_share=0.25) for g in range(200)]
    assert all(sim is region and tasks[0].cache and tasks[1].cache for sim, tasks, _ in drawn)
    assert all(tasks[0].area in cache_sites(region) and tasks[0].guarded for _, tasks, _ in drawn)
    assert 30 <= sum(not tasks[1].guarded for _, tasks, _ in drawn) <= 70
    # The exam draws the same places, each with its guards.
    exam = [group_inputs([region], config, g, 3)[1] for g in range(200)]
    assert all(tasks[1].guarded for tasks in exam)
    assert [t[0].area for t in exam] == [t[0].area for _, t, _ in drawn]
    with pytest.raises(ExamError, match="no region has a place"):
        group_inputs([blind], config, 0, 3)


def test_an_unguarded_attack_is_no_game_against_a_member_of_the_league() -> None:
    args = ([_region_map()], _stage_config(), 0, 200, 3, ROUND_SERVER)
    pairs = _draw_pairs(League(seed=1), *args, unguarded_share=0.25)
    unguarded = [p for p in pairs if not p.tasks[1].guarded]
    assert unguarded
    assert {p.opponent for p in unguarded} == {SELF_PLAY}
    assert {p.opponent for p in pairs} != {SELF_PLAY}


def test_the_cells_about_areas_play_the_stage_without_its_cache() -> None:
    config = _stage_config()
    plain = area_rounds(config).stage.features
    assert plain == replace(STAGE.features, objectives="none")
    assert area_rounds(replace(config, stage=replace(STAGE, features=plain))).stage.features == plain


def _tasks(*, guarded: bool) -> tuple[Task, Task]:
    site = cache_sites(_region_map())[-1]
    return Task("take", site, 0.5, cache=True), Task("hold", site, 0.5, cache=True, guarded=guarded)


def test_the_team_of_an_unguarded_cache_stands_still_and_holds_its_fire(frags: Level1Config) -> None:
    tasks = _tasks(guarded=False)
    sim, config = cache_round(_region_map(), replace(frags, opponents="goals"), tasks)
    knobs = (*skill_knobs("mid", 2, 5), *skill_knobs("mid", 2, 6))
    with quick_compiles():
        env = Level1Env(sim, config, 5, episode=Level1Episode(knobs, ROUND_SERVER), explosive_tables=_tables())
        give_orders(env, tasks, 5)
        own, enemy = scripted_benchmark(env, tasks[0]), opponent_policy(env, tasks[1], scripted_benchmark)
        theirs = env.batch.team == OPPONENT_TEAM
        start = np.asarray(env.batch.positions)[:, theirs].copy()
        first_life, ammo = np.ones(start.shape[:2], bool), None
        outcome = Outcome(env, *tasks)
        while not env.done and env.time < 6.0:
            env.step(own(env.observation()), enemy(env.observation(OPPONENT_TEAM)))
            outcome.watch()
            first_life &= np.asarray(env.batch.state["alive"])[:, theirs] & (env.death_counts[:, theirs] == 0)
            if env.time < 1.05:
                assert first_life.any()
            held = np.asarray(env.batch.state["ammo_estimate"])[:, theirs].copy()
            ammo = held if ammo is None else ammo
            np.testing.assert_allclose(
                np.asarray(env.batch.positions)[:, theirs][first_life], start[first_life], atol=1.0
            )
            np.testing.assert_array_equal(held[first_life], ammo[first_life], err_msg=f"at {env.time} s")


def test_the_stage_takes_over_the_network_of_the_fire_stage() -> None:
    switches = {"live_grenades": True, "fire_rows": True}
    cache = _stage_config(**switches)
    fire = replace(cache, stage=LEVEL1_FIRE.stage)
    layouts = [dict(level1_fingerprint(c)["layout"]) for c in (fire, cache)]
    observations = [dict(layout.pop("observation")) for layout in layouts]
    assert observations[0] == observations[1]
    assert layouts[0] == layouts[1]
    sim, played = cache_round(_region_map(), cache, _tasks(guarded=True))
    inputs = [
        network_input(Level1Env(m, c, 5, explosive_tables=_tables()).observation())
        for m, c in ((_region_map(), fire), (sim, played))
    ]
    assert inputs[0].shape == inputs[1].shape


def _idle(env: Level1Env, _task: Task) -> IdleLevel1Policy:
    return IdleLevel1Policy(env)


def test_the_exam_cell_asks_for_destroyed_caches(frags: Level1Config) -> None:
    kw: dict[str, Any] = {"settings": ROUND_SERVER, "games": 2, "seed": 3, "tables_for": lambda _m: _tables()}
    with quick_compiles():
        report = cache_attack(_idle, [_region_world()], frags, **kw)
    assert set(report["policy"]) == set(report["benchmark"]) == set(CASES)
    # The scripted attack destroys what nobody guards; a policy that does nothing destroys none and keeps none better.
    assert report["benchmark"]["attack_unguarded"]["destroyed_rate"] == 1.0
    assert 0.0 < report["benchmark"]["attack_unguarded"]["mean_seconds"] < frags.episode_seconds
    assert report["policy"]["attack_unguarded"] == {"rounds": 2.0, "destroyed_rate": 0.0, "mean_seconds": None}
    assert not report["rules"]["destroys_an_unguarded_cache"]


def test_the_rules_compare_each_case_with_the_benchmark() -> None:
    def cases(*rates: float) -> dict[str, dict[str, float]]:
        return {case: {"destroyed_rate": rate} for case, rate in zip(CASES, rates, strict=True)}

    assert all(rules(cases(0.9, 0.5, 0.4), cases(0.9, 0.5, 0.4)).values())
    assert list(rules(cases(0.8, 0.5, 0.4), cases(0.9, 0.5, 0.4)).values()) == [False, True, True]
    assert list(rules(cases(0.9, 0.4, 0.4), cases(0.9, 0.5, 0.4)).values()) == [True, False, True]
    assert list(rules(cases(0.9, 0.5, 0.5), cases(0.9, 0.5, 0.4)).values()) == [True, True, False]


def test_a_cache_setup_is_played_once_with_each_team_attacking(frags: Level1Config) -> None:
    tasks = _tasks(guarded=True)
    knobs = (*skill_knobs("mid", 2, 5), *skill_knobs("mid", 2, 6))
    with quick_compiles():
        first, second = play_setup(
            _region_world(), frags, scripted_benchmark, tasks, Level1Episode(knobs, ROUND_SERVER), 5, _tables()
        )
    # A cache falls or stands, so no round is a draw.
    assert set(np.concatenate([first, second])) <= {0.0, 1.0}
