"""The commander hears of the fire its own bots perceived, a report delay late, and of nothing else."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import fingerprint
from mapgen.sim.fireperception import nearest_area
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env
from mapgen.sim.soundreport import LOUDEST, SOUND_KINDS, SOUND_SLOTS, SoundReports, all_kinds, loudest, team_sounds
from tests.sim.test_level2_sightings import CONFIG, _env, _sim

FIRE = SOUND_KINDS.index("fire")


def _hook(env: Level2Env) -> dict[str, Any]:
    return next(h for h in env.batch.hook_state if f"area_fire.{env.attack_team}" in h)


def _put(env: Level2Env, team: int, area: int, amount: float) -> None:
    """What a team's bots hear: only `amount` of fire in the area with this index."""
    hook = _hook(env)
    fire = np.zeros_like(np.asarray(hook[f"area_fire.{team}"]))
    fire[:, area] = amount
    hook[f"area_fire.{team}"] = fire


def test_every_stage_hears_the_fire_in_training_and_in_the_exam() -> None:
    assert all(Level2Config(stage=stage).recent_fire for stage in LEVEL2_STAGES)
    off = Level2Env(_sim(), replace(CONFIG, recent_fire=False), 4)
    assert off.observation().sound_amount is None


def test_the_commander_hears_what_its_own_bots_heard_a_report_delay_ago_and_not_what_the_enemy_heard() -> None:
    env = _env(report_delay=1.0, report_drop=0.0)
    _put(env, env.attack_team, 3, 5.0)
    _put(env, env.defend_team, 1, 9.0)
    env.tick()
    heard = env.time
    assert not np.asarray(env.observation().sound_amount).any()
    while env.time < heard + 1.0 - 1e-6:
        env.tick()
    obs = env.observation()
    amount, place = np.asarray(obs.sound_amount)[0], np.asarray(obs.sound_place)[0]
    np.testing.assert_allclose(place[0], np.asarray(env.batch.geometry.centers)[3], atol=0.1)
    assert 4.0 < amount[0, FIRE] <= 5.0
    assert not amount[1:].any()


def test_a_report_loss_of_one_silences_the_fire_and_a_loss_of_a_half_loses_some_of_it() -> None:
    reports = SoundReports()
    reports.record(0.0, loudest(jnp.ones((8, 40, len(SOUND_KINDS))), jnp.ones((40, 3))), 0.0)
    left = [np.asarray(reports.delivered(0.0, 0.0, drop, [1, 2, 0]).amount).mean() for drop in (0.0, 0.5, 1.0)]
    assert left[0] == 1.0
    assert 0.3 < left[1] < 0.7
    assert left[2] == 0.0


def test_the_loudest_areas_come_first_and_a_small_map_leaves_slots_empty() -> None:
    amounts = jnp.asarray([[0.0, 2.0, 5.0]])[..., None] * jnp.asarray([1.0, 0.0, 0.0])
    sounds = loudest(amounts, jnp.arange(9.0).reshape(3, 3))
    assert np.asarray(sounds.amount).shape == (1, SOUND_SLOTS, len(SOUND_KINDS))
    assert np.asarray(sounds.amount)[0, :3, FIRE].tolist() == [5.0, 2.0, 0.0]
    assert np.asarray(sounds.place)[0, :3].tolist() == [[6.0, 7.0, 8.0], [3.0, 4.0, 5.0], [0.0, 0.0, 0.0]]


def test_a_kind_of_sound_counts_as_soon_as_the_hook_keeps_it() -> None:
    fire, steps = np.asarray([[1.0, 0.0]], np.float32), np.asarray([[0.0, 0.2]], np.float32)
    heard = loudest(all_kinds({"area_fire.2": fire, "area_step.2": steps}, 2), jnp.zeros((2, 3)))
    amount = np.asarray(heard.amount)[0]
    np.testing.assert_allclose(amount[:2], [[1.0, 0.0, 0.0], [0.0, 0.0, 0.2]])


def test_the_state_holds_the_loudest_areas_of_every_tick_and_the_host_reads_nothing_larger() -> None:
    env = _env(report_delay=1.0, report_drop=0.0)
    _put(env, env.attack_team, 3, 5.0)
    _put(env, env.defend_team, 1, 9.0)
    for _ in range(3):
        env.tick()
        for team in (env.attack_team, env.defend_team):
            hook = _hook(env)
            wanted = loudest(all_kinds(hook, team), jnp.asarray(env.batch.geometry.centers, jnp.float32))
            assert np.asarray(wanted.amount).any()
            for one, other in zip(team_sounds(hook, team), wanted, strict=True):
                assert one.tobytes() == np.asarray(other).tobytes()
    read = env.batch._read[1][0]
    assert {f"{name}.{env.attack_team}" for name in LOUDEST} <= set(read)
    assert not [name for name in read if name.startswith("area_")]


def test_the_nearest_area_is_the_first_of_equally_near_ones_and_none_for_no_point() -> None:
    centers = jnp.asarray([[9.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 5.0]])
    points = jnp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 4.0], [jnp.nan, 0.0, 0.0]])
    assert nearest_area(points, centers).tolist() == [1, 3, -1]


def test_the_reports_are_the_same_after_a_save_and_a_load() -> None:
    first, second = SoundReports(), SoundReports()
    for now in (0.0, 1.0):
        fire = {"area_fire.2": np.asarray([[1.0, 4.0 * (now + 1.0)]], np.float32)}
        first.record(now, loudest(all_kinds(fire, 2), jnp.arange(6.0).reshape(2, 3)), 0.0)
    arrays: dict[str, np.ndarray[Any, Any]] = {}
    times = first.save(arrays, "sounds")
    second.load(arrays, "sounds", times)
    for now in (1.0, 2.0):
        one, other = (reports.delivered(now, 1.0, 0.0, [1, 2, 0]) for reports in (first, second))
        assert np.asarray(one.amount)[0, 0, FIRE] == 4.0 * now
        for a, b in zip(one, other, strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_a_saved_state_goes_on_with_what_was_heard() -> None:
    env, other = (_env(report_delay=1.0, report_drop=0.0) for _ in range(2))
    _put(env, env.attack_team, 3, 5.0)
    env.tick()
    other.load(env.save())
    for one in (env, other):
        for _ in range(12):
            one.tick()
    want = np.asarray(env.observation().sound_amount)
    assert want.any()
    np.testing.assert_array_equal(np.asarray(other.observation().sound_amount), want)


@pytest.mark.parametrize("on", [True, False])
def test_the_checkpoint_layout_names_the_sounds(on: bool) -> None:
    layout = fingerprint.level2_fingerprint(replace(CONFIG, recent_fire=on))["layout"]["observation"]["sounds"]
    assert (layout is not None) is on
