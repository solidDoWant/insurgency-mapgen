"""Combat, skill knobs, server settings and respawns in the level-1 environment."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from mapgen.sim.core import TICK
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.level1env import (
    KNOB_NAMES,
    KNOB_RANGES,
    LEARNER_TEAM,
    SETTING_NAMES,
    Level1Config,
    Level1Env,
    Level1Episode,
    sample_episode,
)
from mapgen.sim.limits import SHARE_DELAY
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.test_level1env import _region_map, _tables

MANY, RESPAWNS = 1, 2


def _env(stage: int, seed: int = 5, **kw: Any) -> Level1Env:
    episode = kw.pop("episode", None)
    config = Level1Config(
        stage=LEVEL1[stage].stage, learners=4, opponents_count=2, rounds=3, episode_seconds=20.0, **kw
    )
    return Level1Env(_region_map(), config, seed, explosive_tables=_tables(), episode=episode)


def _bytes(seed: int) -> bytes:
    env = _env(MANY, seed, opponents="shooting")
    env.play(None, seconds=3.0)
    obs = env.observation()
    return b"".join(np.asarray(leaf).tobytes() for leaf in (*obs, env.batch.positions, env.batch.state["alive"]))


def test_a_short_run_with_combat_gives_the_same_bytes_twice() -> None:
    assert _bytes(7) == _bytes(7)
    assert _bytes(7) != _bytes(8)


def test_the_sampled_knobs_and_settings_are_in_the_observation() -> None:
    obs = _env(MANY).observation()
    knobs = np.asarray(obs.knobs)
    assert knobs.shape == (4, len(KNOB_NAMES))
    for column, name in enumerate(KNOB_NAMES):
        low, high = KNOB_RANGES[name]
        assert ((knobs[:, column] >= low) & (knobs[:, column] <= high)).all()
    assert np.asarray(obs.settings).shape == (len(SETTING_NAMES),)


def test_knobs_and_settings_change_between_seeds() -> None:
    first, second = _env(MANY, 1).observation(), _env(MANY, 2).observation()
    assert not np.array_equal(np.asarray(first.knobs), np.asarray(second.knobs))
    assert not np.array_equal(np.asarray(first.settings), np.asarray(second.settings))


def test_the_same_seed_samples_the_same_episode() -> None:
    config = Level1Config(stage=LEVEL1[MANY].stage)
    assert sample_episode(config, 4, 6) == sample_episode(config, 4, 6)


def test_a_bot_that_fires_uses_ammo_and_reloads() -> None:
    env = _env(MANY, opponents="shooting")
    start = np.asarray(env.observation().ammo)
    assert (start > 0).all()
    low = np.asarray(env.batch.hook_state[env.batch.hooks.index(env._engagement)]["gun_clip"]).copy()
    low[:] = 2
    env.batch.hook_state[env.batch.hooks.index(env._engagement)]["gun_clip"] = low
    spares = np.asarray(env.observation().magazines)
    seen_empty_or_reload = False
    for _ in range(40):
        env.step(None)
        obs = env.observation()
        if (np.asarray(obs.magazines) < spares).any():
            seen_empty_or_reload = True
            break
    assert seen_empty_or_reload
    assert (np.asarray(env.observation().ammo) != 2).any()


def _kill_first_learner(env: Level1Env) -> None:
    alive = np.asarray(env.batch.state["alive"]).copy()
    alive[:, 0] = False
    env.batch.state["alive"] = alive


def _episode(**settings: Any) -> Level1Episode:
    base = sample_episode(Level1Config(stage=LEVEL1[RESPAWNS].stage), 3, 6)
    return Level1Episode(base.knobs, replace(ROUND_SERVER, **settings))


def test_a_dead_bot_respawns_in_a_spawn_area_when_the_wave_is_called() -> None:
    env = _env(
        RESPAWNS, episode=_episode(wave_dpr_attackers=0.2, wave_dpr_attackers_finale=0.2, wave_count_attackers=5)
    )
    _kill_first_learner(env)
    env.step(None)
    alive = np.asarray(env.batch.state["alive"])
    assert alive[:, 0].all()
    spawn_areas = {a.id for a in env.sim_map.areas}
    assert set(env.batch.area_ids[:, 0].tolist()) <= spawn_areas
    assert env.batch.team[0] == LEARNER_TEAM
    assert (env.batch.hook_state[-1]["waves"][:, 0] == 4).all()


def test_the_wave_waits_until_enough_of_the_team_is_dead() -> None:
    env = _env(
        RESPAWNS, episode=_episode(wave_dpr_attackers=0.4, wave_dpr_attackers_finale=0.4, wave_count_attackers=5)
    )
    _kill_first_learner(env)
    for _ in range(5):
        env.step(None)
    assert not np.asarray(env.batch.state["alive"])[:, 0].any()


def test_nobody_respawns_with_the_switch_off() -> None:
    env = _env(MANY, episode=_episode(wave_dpr_attackers=0.2, wave_dpr_attackers_finale=0.2, wave_count_attackers=5))
    _kill_first_learner(env)
    for _ in range(5):
        env.step(None)
    assert not np.asarray(env.batch.state["alive"])[:, 0].any()


def test_a_run_without_combat_has_no_ammunition() -> None:
    env = _env(MANY, combat=False)
    assert (np.asarray(env.observation().ammo) == 0).all()


def test_the_ammo_a_learner_sees_is_its_own_estimate_not_the_true_count() -> None:
    env = _env(MANY, opponents="shooting")
    index = env.batch.hooks.index(env._engagement)
    state = dict(env.batch.hook_state[index])
    estimate = np.asarray(state["gun_estimate"]).copy()
    estimate[:] = 17.5
    state["gun_estimate"] = estimate
    env.batch.hook_state[index] = state
    seen = np.asarray(env.observation().ammo)
    assert (seen == 17.5).all()
    assert (seen != np.asarray(state["gun_clip"])[:, : seen.shape[1]]).any()


def test_a_learner_sees_where_its_teammates_are_and_what_they_are_doing() -> None:
    env = _env(MANY)
    env.step(None)
    obs = env.observation()
    rounds, learners = np.asarray(obs.alive).shape
    assert np.asarray(obs.ally_position).shape == (rounds, learners, learners, 3)
    mask = np.asarray(obs.ally_mask)
    assert not mask[:, np.arange(learners), np.arange(learners)].any()  # never itself
    assert mask.sum() == rounds * learners * (learners - 1)
    position = np.asarray(obs.position)
    expected = position[:, 1, :] - position[:, 0, :]
    assert np.allclose(np.asarray(obs.ally_position)[:, 0, 1], expected)  # relative to the viewer
    assert np.array_equal(np.asarray(obs.ally_goal_kind)[:, 0, 1], np.asarray(obs.goal_kind)[:, 1])
    assert np.array_equal(np.asarray(obs.ally_sees_enemy)[:, 0, 1], np.asarray(obs.sees_enemy)[:, 1])


def test_a_dead_teammate_is_marked_dead_and_does_not_report_a_sighting() -> None:
    env = _env(MANY)
    _kill_first_learner(env)
    obs = env.observation()
    assert not np.asarray(obs.ally_alive)[:, 1, 0].any()
    assert not np.asarray(obs.ally_sees_enemy)[:, 1, 0].any()
    assert np.asarray(obs.ally_alive)[:, 0, 1].all()


def _forget(env: Level1Env) -> None:
    memory = env.batch.hooks.index(env._memory)
    state = dict(env.batch.hook_state[memory])
    env.batch.hook_state[memory] = {
        "last_position": np.zeros_like(np.asarray(state["last_position"])),
        "last_tick": np.full_like(np.asarray(state["last_tick"]), -1),
    }


def _look(env: Level1Env, looker: int, seen: int, position: tuple[float, float, float], tick: int) -> None:
    """Stand in for the sight table: `looker` saw `seen` at `position` on `tick`."""
    memory = env.batch.hooks.index(env._memory)
    state = dict(env.batch.hook_state[memory])
    last_position, last_tick = np.asarray(state["last_position"]).copy(), np.asarray(state["last_tick"]).copy()
    last_position[:, looker, seen], last_tick[:, looker, seen] = position, tick
    env.batch.hook_state[memory] = {"last_position": last_position, "last_tick": last_tick}


def test_a_learner_knows_where_it_last_saw_each_enemy_and_how_long_ago() -> None:
    env = _env(MANY)
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    obs = env.observation()
    assert not np.asarray(obs.enemy_known).any()  # nothing hidden is known at the start
    env.play(None, seconds=2.0)
    _forget(env)
    here = np.asarray(env.observation().position)[:, 0]
    _look(env, 0, enemy, (10.0, 20.0, 30.0), tick=env.batch.tick - 5)
    obs = env.observation()
    known = np.asarray(obs.enemy_known)
    assert known[:, 0].sum(axis=-1).tolist() == [1] * known.shape[0]
    assert known[:, 1].sum(axis=-1).tolist() == [1] * known.shape[0]  # told by the teammate
    slot = int(np.flatnonzero(known[0, 0])[0])
    assert np.allclose(np.asarray(obs.enemy_position)[:, 0, slot], np.array([10.0, 20.0, 30.0]) - here)
    assert np.allclose(np.asarray(obs.enemy_seen_ago)[:, 0, slot], 0.5)


def test_the_enemy_slots_are_ordered_by_the_time_since_they_were_seen() -> None:
    env = _env(MANY)
    enemies = np.flatnonzero(env.batch.team != LEARNER_TEAM)
    env.play(None, seconds=2.0)
    _forget(env)
    now = env.batch.tick
    _look(env, 0, int(enemies[1]), (1.0, 0.0, 0.0), tick=now - 2)
    _look(env, 0, int(enemies[0]), (2.0, 0.0, 0.0), tick=now - 9)
    obs = env.observation()
    ago = np.asarray(obs.enemy_seen_ago)[0, 0]
    assert ago[0] < ago[1]
    assert np.asarray(obs.enemy_known)[0, 0].tolist() == [True, True]


def test_a_real_sighting_fills_the_memory_of_the_one_who_saw() -> None:
    env = _env(MANY)
    env.play(None, seconds=6.0)
    memory = np.asarray(env.batch.hook_state[env.batch.hooks.index(env._memory)]["last_tick"])
    enemies = env.batch.team != LEARNER_TEAM
    assert (memory[:, enemies][:, :, enemies] == -1).all()  # sight links opponents only
    assert (memory[:, ~enemies][:, :, enemies] > 0).any()


def test_a_teammate_s_sighting_arrives_only_after_the_share_delay() -> None:
    env = _env(MANY)
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    env.play(None, seconds=2.0)
    delay = round(SHARE_DELAY / TICK)
    for age, told in ((delay - 1, False), (delay, True)):
        _forget(env)
        _look(env, 0, enemy, (5.0, 5.0, 5.0), tick=env.batch.tick - age)
        obs = env.observation()
        assert np.asarray(obs.enemy_known)[:, 1].any() == told
        assert np.asarray(obs.enemy_known)[:, 0].any()  # the one who saw it always knows


def test_an_enemy_is_in_sight_only_on_the_tick_it_was_seen() -> None:
    env = _env(MANY)
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    env.play(None, seconds=2.0)
    _forget(env)
    _look(env, 0, enemy, (5.0, 5.0, 5.0), tick=env.batch.tick)
    obs = env.observation()
    assert np.asarray(obs.enemy_in_sight)[:, 0].any()
    assert not np.asarray(obs.enemy_in_sight)[:, 1].any()  # a teammate was told, it does not see it
    assert np.asarray(obs.sees_enemy)[:, 0].all()
    assert not np.asarray(obs.sees_enemy)[:, 1].any()
    _forget(env)
    _look(env, 0, enemy, (5.0, 5.0, 5.0), tick=env.batch.tick - 1)
    obs = env.observation()
    assert not np.asarray(obs.enemy_in_sight).any()
    assert not np.asarray(obs.sees_enemy).any()
