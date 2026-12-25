"""Combat, skill knobs, server settings and respawns in the level-1 environment."""

from __future__ import annotations

import copy
import functools
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level1guns, level1recall, turning, weapon_stats
from mapgen.sim.areafeatures import FEATURES
from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.healthbit import HURT
from mapgen.sim.jaxbatch import DeviceState
from mapgen.sim.kits import SECURITY_VEST, attacker_weapons, kit_guns
from mapgen.sim.level1env import (
    KNOB_NAMES,
    KNOB_RANGES,
    LEARNER_TEAM,
    SETTING_NAMES,
    Level1Config,
    Level1Env,
    Level1EnvError,
    Level1Episode,
    sample_episode,
)
from mapgen.sim.level1exam import Outcome, Task, outcome_entries
from mapgen.sim.level1learned import network_input
from mapgen.sim.settings import ROUND_SERVER, Concealment, Darkness, Glare, HealthNoise, PositionNoise, TrainingWaves
from mapgen.sim.skillknobs import TeamSkills
from mapgen.sim.teamchannels import CHANNELS
from tests.sim.film_by_steps import FilmSteps
from tests.sim.level1_mind import put
from tests.sim.test_level1env import _no_habits, _region_map, _tables

# The three biggest files of their stage (2 to 3.5 GiB each) share one group, so no two run on the workers at once.
pytestmark = pytest.mark.xdist_group("heavy-sim-files")

MANY, RESPAWNS = 1, 2


def _env(stage: int, seed: int = 5, **kw: Any) -> Level1Env:
    """With `habits=False` every habit of every bot is 1: each rule plays as the settings say."""
    episode, own_habits = kw.pop("episode", None), kw.pop("habits", True)
    kw.setdefault("contract", False)  # combat on its own, played without orders
    config = Level1Config(
        stage=kw.pop("curriculum_stage", LEVEL1[stage].stage),
        learners=4,
        opponents_count=2,
        rounds=3,
        episode_seconds=20.0,
        **kw,
    )
    if not own_habits:
        episode = _no_habits(config, seed)
    return Level1Env(_region_map(), config, seed, explosive_tables=_tables(), episode=episode)


# Every hook of a batch is part of the key its compiled steps are kept under, so a config that changes one hook compiles
# all of them again (about 15 s). The tests of the perception noise therefore share one env config, with every switch
# of the position noise and the health noise on, and give the observation the noise they test after the play.
NOISY: dict[str, Any] = {
    "position_noise": PositionNoise(concealment=Concealment(), glare=Glare(lit=(5,))),
    "health_noise": HealthNoise(),
}
# Long enough for a sighting to be three seconds old.
PLAYED_SECONDS = 3.5


@functools.cache
def _played(seed: int, noisy: bool) -> tuple[Level1Env, dict[str, Any], list[dict[str, Any]]]:
    """An env that has played `PLAYED_SECONDS`, and copies of its state and hook states at that time."""
    env = _env(MANY, seed, **(NOISY if noisy else {}))
    env.play(None, seconds=PLAYED_SECONDS)
    return env, env.batch.state.copy(), [state.copy() for state in env.batch.hook_state]


@pytest.fixture(autouse=True, scope="module")
def _forget_played() -> Iterator[None]:
    yield
    _played.cache_clear()


def _after_play(
    seed: int, noise: PositionNoise | None, light: float | None = None, dark: Darkness | None = None
) -> Level1Env:
    """The env of `seed` after its play, as if no test had touched it, whose observation has `noise` (None: the switch
    off, also during the play), in its own light or in a map lit to `light` everywhere, with the low light `dark` at its
    full strength."""
    env, state, hooks = _played(seed, noise is not None)
    env = copy.copy(env)
    # What the env worked out from its own noise and light does not hold for this one.
    for name in ("_recall_rules", "_recall_tables", "_look_rules", "_area_light", "_miss_dark"):
        env.__dict__.pop(name, None)
    env.batch = copy.copy(env.batch)
    env.batch.state = DeviceState(copy.deepcopy(state))
    env.batch.hook_state = [DeviceState(copy.deepcopy(own)) for own in hooks]
    env.config = replace(env.config, position_noise=noise)
    env.batch.low_light = dark
    env.batch.state["low_light_strength"] = np.ones(len(env.batch.keys), np.float32)
    if light is not None:
        areas = tuple(replace(a, light=light) for a in env.batch.sim_map.areas)
        env.batch.sim_map = replace(env.batch.sim_map, areas=areas)
    return env


def _held_fire(env: Level1Env) -> Level1Env:
    """`env` in which no gun can fire: a round starts with every gun ready, and these tests stand in for the shots."""
    own = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
    own["gun_wait"] = np.full(np.shape(own["gun_wait"]), 1e6, np.float32)
    own["gun_racked"] = np.zeros(np.shape(own["gun_racked"]), np.bool_)
    return env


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


@pytest.mark.drawn_server
def test_knobs_and_settings_change_between_seeds() -> None:
    first, second = _env(MANY, 1).observation(), _env(MANY, 2).observation()
    assert not np.array_equal(np.asarray(first.knobs), np.asarray(second.knobs))
    assert not np.array_equal(np.asarray(first.settings), np.asarray(second.settings))


def test_the_same_seed_samples_the_same_episode() -> None:
    config = Level1Config(stage=LEVEL1[MANY].stage)
    assert sample_episode(config, 4, 6) == sample_episode(config, 4, 6)


def test_a_bot_that_fires_uses_ammo_and_does_not_reload_by_itself() -> None:
    """Level 0's gun has no automatic reload: a bot that fires its clip empty stays empty until it asks to reload."""
    env = _env(MANY, opponents="shooting")
    start = np.asarray(env.observation().ammo)
    assert (start > 0).all()
    engagement = env.batch.hooks.index(env._engagement)
    low = np.asarray(env.batch.hook_state[engagement]["gun_clip"]).copy()
    low[:] = 2
    env.batch.hook_state[engagement]["gun_clip"] = low
    spares = np.asarray(env.observation().magazines)
    for _ in range(40):
        env.step(None)
        empty = np.asarray(env.batch.hook_state[engagement]["gun_clip"])[:, : env.learners] == 0
        if empty.any():
            break
    # In the step in which a gun runs empty nobody has asked for its reload yet. A bot with no enemy in sight may have
    # asked for one before that, at two rounds left.
    assert empty.any()
    # The bot counts its own shots.
    assert (np.asarray(env.observation().ammo)[empty] < start[empty]).all()
    np.testing.assert_array_equal(np.asarray(env.observation().magazines)[empty], spares[empty])


def _kill_first_learner(env: Level1Env) -> None:
    alive = np.asarray(env.batch.state["alive"]).copy()
    alive[:, 0] = False
    env.batch.state["alive"] = alive


def _episode(**waves: Any) -> Level1Episode:
    base = sample_episode(Level1Config(stage=LEVEL1[RESPAWNS].stage), 3, 6)
    return Level1Episode(base.knobs, ROUND_SERVER, TrainingWaves(**waves))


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


def test_with_respawns_but_no_training_waves_the_dead_stay_dead() -> None:
    stage = LEVEL1[RESPAWNS].stage
    game_only = replace(stage, features=replace(stage.features, training_waves=False))
    env = _env(RESPAWNS, curriculum_stage=game_only, episode=_episode(wave_dpr_attackers_finale=0.2))
    _kill_first_learner(env)
    for _ in range(5):
        env.step(None)
    assert not np.asarray(env.batch.state["alive"])[:, 0].any()


def test_the_wave_waits_until_enough_of_the_team_is_dead() -> None:
    env = _env(
        RESPAWNS, episode=_episode(wave_dpr_attackers=0.4, wave_dpr_attackers_finale=0.4, wave_count_attackers=5)
    )
    _kill_first_learner(env)
    for _ in range(5):
        env.step(None)
    assert not np.asarray(env.batch.state["alive"])[:, 0].any()


def _kill_learner_in_engagement(env: Level1Env, victim: int) -> None:
    """Make the engagement hook kill `victim` in every tick from now, as a bullet would."""
    hook, batch = env._engagement, env.batch
    real = hook.tick

    def tick(batch: Any, core: Any, own: Any, **kw: Any) -> Any:
        core, own = real(batch, core, own, **kw)
        core = {**core, "alive": core["alive"].at[victim].set(False), "health": core["health"].at[victim].set(0.0)}
        return core, own

    hook.tick = tick  # type: ignore[method-assign]
    # The batch finds its compiled tick by the hooks' settings, which this patch does not change: it would play the
    # plain tick of an earlier env, or leave the patched one for a later env. So this env gets a program of its own.
    assert batch.one_program
    batch._jit_frames = jax.jit(batch._frames_fn())


def test_a_death_that_a_wave_undoes_in_the_same_step_is_still_a_death() -> None:
    env = _env(
        RESPAWNS, episode=_episode(wave_dpr_attackers=0.2, wave_dpr_attackers_finale=0.2, wave_count_attackers=5)
    )
    _kill_learner_in_engagement(env, 0)
    info = env.step(None)
    assert np.asarray(env.batch.state["alive"])[:, 0].all()
    assert info.died[:, 0].all()
    assert not info.died[:, 1:].any()
    assert (info.deaths == 1).all()
    assert (info.taken[:, 0] == 100.0).all()
    assert (info.kills == 0).all()


def test_the_group_score_counts_a_death_that_a_wave_brought_back() -> None:
    env = _env(
        RESPAWNS, episode=_episode(wave_dpr_attackers=0.2, wave_dpr_attackers_finale=0.2, wave_count_attackers=5)
    )
    victim = int(np.flatnonzero(env.batch.team == LEARNER_TEAM)[0])
    _kill_learner_in_engagement(env, victim)
    steps = FilmSteps(env, outcome_entries(env))
    env.step(None)
    steps.step()
    assert np.asarray(env.batch.state["alive"])[:, victim].all()
    _, kills, deaths = Outcome(env, (Task("hold", 0), Task("hold", 0)), steps.film()).scores()
    assert deaths.tolist() == [1.0, 1.0, 1.0]
    assert kills.tolist() == [0.0, 0.0, 0.0]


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


def only_callouts(env: Level1Env) -> Level1Env:
    """`env`, whose bots see no teammate, so that a place comes from a callout or the tactical map alone."""

    def nobody() -> np.ndarray[Any, Any]:
        rounds, count = np.shape(env.batch.state["alive"])
        return np.zeros((rounds, count, count), bool)

    env._teammates_seen = nobody
    return env


NO_MAP = TeamSkills(map_period=0.0)


def test_a_learner_hears_where_its_teammates_were_called_out_with_noise() -> None:
    env = only_callouts(_env(MANY, team_skills=NO_MAP))
    while env.time < 2.6:  # the callout of second 2 has arrived by 2.5
        env.step(None)
    obs = env.observation()
    rounds, learners = np.asarray(obs.alive).shape
    assert np.asarray(obs.ally_position).shape == (rounds, learners, learners, 3)
    mask = np.asarray(obs.ally_mask)
    assert not mask[:, np.arange(learners), np.arange(learners)].any()  # never itself
    assert mask.sum() == rounds * learners * (learners - 1)
    position = np.asarray(obs.position)
    exact = position[:, 1, :] - position[:, 0, :]
    heard = np.asarray(obs.ally_position)[:, 0, 1]
    assert not np.allclose(heard, exact)  # noisy and old, never the live state
    assert np.abs(heard - exact).max() < 6 * CHANNELS.position_sigma + 200.0
    assert not hasattr(obs, "ally_goal_kind")


def test_a_callout_has_not_arrived_in_the_first_moments() -> None:
    env = only_callouts(_env(MANY, team_skills=NO_MAP))
    env.step(None)
    assert not np.asarray(env.observation().ally_position).any()


def test_a_dead_teammate_is_marked_dead_and_does_not_report_a_sighting() -> None:
    env = _env(MANY)
    _kill_first_learner(env)
    obs = env.observation()
    assert not np.asarray(obs.ally_alive)[:, 1, 0].any()
    assert not np.asarray(obs.ally_sees_enemy)[:, 1, 0].any()
    assert np.asarray(obs.ally_alive)[:, 0, 1].all()


def _memory_state(env: Level1Env) -> dict[str, np.ndarray[Any, Any]]:
    state = env.batch.hook_state[env.batch.hooks.index(env._memory)]
    return {k: np.asarray(v).copy() for k, v in state.items()}


def _forget(env: Level1Env) -> None:
    state = _memory_state(env)
    state["last_position"][:] = 0.0
    state["last_tick"][:] = -1
    env.batch.hook_state[env.batch.hooks.index(env._memory)] = state
    put(env, "told.tick", -1)
    put(env, "mark.tick", -1)


def _look(
    env: Level1Env, looker: int, seen: int, position: tuple[float, float, float], tick: int, *, arrived: bool = False
) -> None:
    """Stand in for the sight table: `looker` saw `seen` at `position` on `tick`; with `arrived` the sighting is
    also one its teammates have been told."""
    state = _memory_state(env)
    state["last_position"][:, looker, seen], state["last_tick"][:, looker, seen] = position, tick
    if arrived:
        put(env, "told.position", position, (slice(None), looker, seen))
        put(env, "told.tick", tick, (slice(None), looker, seen))
    env.batch.hook_state[env.batch.hooks.index(env._memory)] = state


def test_a_learner_knows_where_it_last_saw_each_enemy_and_how_long_ago() -> None:
    env = _env(MANY)
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    obs = env.observation()
    assert not np.asarray(obs.enemy_known).any()  # nothing hidden is known at the start
    env.play(None, seconds=2.0)
    _forget(env)
    here = np.asarray(env.observation().position)[:, 0]
    _look(env, 0, enemy, (10.0, 20.0, 30.0), tick=env.batch.tick - 5, arrived=True)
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


def test_a_teammate_hears_only_the_sightings_that_have_arrived() -> None:
    env = _env(MANY)
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    env.play(None, seconds=2.0)
    now = env.batch.tick
    _forget(env)
    _look(env, 0, enemy, (5.0, 5.0, 5.0), tick=now - 1)  # not yet told
    assert not np.asarray(env.observation().enemy_known)[:, 1].any()
    assert np.asarray(env.observation().enemy_known)[:, 0].any()  # the one who saw it always knows
    _look(env, 0, enemy, (5.0, 5.0, 5.0), tick=now - 1, arrived=True)
    assert np.asarray(env.observation().enemy_known)[:, 1].any()


def test_a_new_sighting_inside_the_delay_does_not_hide_the_one_that_arrived() -> None:
    env = _env(MANY)
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    env.play(None, seconds=2.0)
    now = env.batch.tick
    _forget(env)
    _look(env, 0, enemy, (1.0, 0.0, 0.0), tick=now - 10, arrived=True)
    _look(env, 0, enemy, (9.0, 0.0, 0.0), tick=now - 2)
    obs = env.observation()
    here = np.asarray(obs.position)[:, 1]
    assert np.allclose(np.asarray(obs.enemy_seen_ago)[:, 1, 0], 1.0)
    assert np.allclose(np.asarray(obs.enemy_position)[:, 1, 0], np.array([1.0, 0.0, 0.0]) - here)
    assert np.allclose(np.asarray(obs.enemy_seen_ago)[:, 0, 0], 0.2)  # the one who saw it knows the new one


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


def _set_health(env: Level1Env, agent: int, value: float) -> None:
    health = np.asarray(env.batch.state["health"]).copy()
    health[:, agent] = value
    env.batch.state["health"] = health


def test_with_the_health_noise_off_a_bot_reads_only_whether_it_is_hurt_with_age_zero() -> None:
    env = _held_fire(_env(MANY, health_noise=None))
    env.play(None, seconds=2.0)
    _set_health(env, 0, 60.0)
    env.step(None)
    obs = env.observation()
    assert np.allclose(np.asarray(obs.health)[:, 0], HURT)
    assert np.allclose(np.asarray(obs.health)[:, 1], 100.0)
    assert (np.asarray(obs.health_age) == 0.0).all()


def test_a_dead_bot_reads_no_health() -> None:
    env = _env(MANY)
    _kill_first_learner(env)
    assert (np.asarray(env.observation().health)[:, 0] == 0.0).all()


def _hear(env: Level1Env, listener: int, *, heard_at: float, bearing: float, distance: float) -> None:
    """Stand in for the fire perception hook: the learner `listener` heard one shot (in every round)."""
    own = env.batch.hook_state[0]
    for name, value in (("heard_time", heard_at), ("heard_yaw", bearing), ("heard_distance", distance)):
        key = f"perceived.{name}.{LEARNER_TEAM}"
        buffer = np.full(np.shape(own[key]), np.nan, np.float32)
        buffer[:, listener, 0] = value
        own[key] = buffer


def test_a_learner_gets_the_shots_it_heard_with_their_age_and_noisy_place() -> None:
    env = _held_fire(_env(MANY))
    env.play(None, seconds=1.0)
    _hear(env, 1, heard_at=env.time - 0.5, bearing=-90.0, distance=700.0)
    obs = env.observation()
    known = np.asarray(obs.heard_known)
    assert known[:, 1, 0].all()
    assert not known[:, 1, 1:].any()
    assert not known[:, 0].any()
    assert np.allclose(np.asarray(obs.heard_ago)[:, 1, 0], 0.5, atol=0.11)
    assert np.allclose(np.asarray(obs.heard_bearing)[:, 1, 0], -90.0)
    assert np.allclose(np.asarray(obs.heard_distance)[:, 1, 0], 700.0)
    assert (np.asarray(obs.heard_ago)[~known] == 0.0).all()
    assert (np.asarray(obs.heard_bearing)[~known] == 0.0).all()


def test_a_learner_gets_the_impacts_it_saw_relative_to_itself() -> None:
    env = _held_fire(_env(MANY))
    env.play(None, seconds=1.0)
    obs = env.observation()
    assert not np.asarray(obs.seen_fire_known).any()
    before = np.asarray(network_input(obs))
    own = env.batch.hook_state[0]
    spot = np.asarray(obs.position)[:, 1] + np.array([64.0, -32.0, 8.0])
    for name, value in (("time", env.time - 0.5), ("kind", 0), ("position", spot)):
        key = f"perceived.seen_fire_{name}.{LEARNER_TEAM}"
        buffer = np.array(own[key])
        buffer[:, 1, 0] = value
        own[key] = buffer
    obs = env.observation()
    known = np.asarray(obs.seen_fire_known)
    assert known[:, 1, 0].all()
    assert known.sum() == known.shape[0]
    assert np.allclose(np.asarray(obs.seen_fire_ago)[:, 1, 0], 0.5, atol=0.01)
    assert np.allclose(np.asarray(obs.seen_fire_position)[:, 1, 0], (64.0, -32.0, 8.0), atol=0.01)
    assert np.asarray(obs.seen_fire_kind)[:, 1, 0].tolist() == [[True, False, False]] * known.shape[0]
    after = np.asarray(network_input(obs))
    assert (before[:, 1] != after[:, 1]).any(axis=-1).all()
    assert np.array_equal(before[:, 0], after[:, 0])


def test_a_learner_feels_its_own_suppression_where_a_hook_plays_it() -> None:
    env = _env(MANY)
    assert not np.asarray(env.observation().own_suppression).any()
    level = np.zeros(np.shape(env.batch.state["alive"]), np.float32)
    level[:, 0] = 60.0
    env.batch.state["suppression"] = level
    calm = env.observation()._replace(own_suppression=jnp.zeros_like(env.observation().own_suppression))
    changed = np.asarray(network_input(env.observation())) != np.asarray(network_input(calm))
    assert changed[:, 0].any(axis=-1).all()
    assert not changed[:, 1:].any()


def test_nobody_has_heard_a_shot_before_any_is_fired() -> None:
    env = _env(MANY)
    assert not np.asarray(env.observation().heard_known).any()


def test_a_learner_hears_the_gunfire_of_a_fight() -> None:
    env = _env(MANY, opponents="shooting")
    heard = []
    for _ in range(150):
        env.step(None)
        heard.append(env.observation())
    known = np.stack([np.asarray(o.heard_known) for o in heard])
    assert known.any()
    ago = np.stack([np.asarray(o.heard_ago) for o in heard])
    # 5 s, longer or shorter by the bot's own habit.
    memory = np.asarray(heard[0].knobs)[:, KNOB_NAMES.index("fire_memory")]
    assert (known <= (ago <= 5.0 * memory[:, None] + 1e-3)).all()


def test_the_time_left_is_the_clock_of_the_stage_and_does_not_tell_the_end_of_the_round() -> None:
    env = _env(MANY)
    start = np.asarray(env.observation().time_left)
    assert len(set(start.tolist())) == len(start)
    env.play(None, seconds=5.0)
    obs = env.observation()
    assert np.allclose(np.asarray(obs.time_left), start - np.asarray(obs.time))
    env.clock[:] = 6.0
    env.play(None, seconds=30.0)
    assert (np.asarray(env.observation().time_left) == 0.0).all()


def test_a_stage_without_objectives_gives_an_empty_objective() -> None:
    obs = _env(MANY).observation()
    assert not np.asarray(obs.objective_status).any()
    assert not np.asarray(obs.capture_progress).any()


def _area_column(obs: Any, name: str) -> Any:
    return np.asarray(obs.area_features)[..., FEATURES.index(name)]


def test_without_area_rows_the_observation_has_no_area_set() -> None:
    obs = _env(MANY).observation()
    assert np.asarray(obs.area_features).shape[2] == 0
    assert np.asarray(obs.area_ids).shape[2] == 0


def test_each_learner_reads_the_areas_nearest_it_with_its_own_area_first() -> None:
    env = _env(MANY, area_rows=5)
    obs = env.observation()
    ids, mask = np.asarray(obs.area_ids), np.asarray(obs.area_mask)
    assert ids.shape == (3, 4, 5)
    assert (ids[:, :, 0] == np.asarray(obs.area)).all()
    assert (ids[mask] >= 0).all()
    assert (ids[~mask] == -1).all()
    assert mask[:, :, 0].all()
    assert np.asarray(obs.area_features).shape == (3, 4, 5, len(FEATURES))
    assert np.allclose(_area_column(obs, "rel_x")[:, :, 0], 0.0)  # the first row is the learner's own area


def test_the_area_set_marks_where_an_enemy_was_last_seen_and_where_a_teammate_stands() -> None:
    env = _env(MANY, area_rows=40, team_skills=NO_MAP)
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    env.play(None, seconds=CHANNELS.position_delay - TICK)  # one step before the first callout
    _forget(env)
    areas = list(env.sim_map.areas)
    far = max(
        areas, key=lambda a: float(np.linalg.norm(np.asarray(a.center) - np.asarray(env.observation().position)[0, 0]))
    )
    _look(env, 0, enemy, (far.center[0], far.center[1], far.center[2]), tick=env.batch.tick - 2)
    obs = env.observation()
    ids = np.asarray(obs.area_ids)[0, 0]
    here = _area_column(obs, "enemy_here")[0, 0]
    assert here[ids == far.id].tolist() == [1.0]
    assert here.sum() == 1.0
    # Before the first callout a bot knows only the teammates it sees.
    learners = env.learners
    sees = np.asarray(env.mate_sight(env.batch.state, env.batch.tick))[:, :learners, :learners]
    area = np.asarray(obs.area)
    marked = _area_column(obs, "mate_here") == 1.0
    for r in range(sees.shape[0]):
        for i in range(learners):
            known = set(np.asarray(obs.area_ids)[r, i][marked[r, i]].tolist())
            assert known == set(area[r][sees[r, i]].tolist())


def test_the_area_set_repeats_for_the_same_seed() -> None:
    a = _env(MANY, area_rows=6).observation()
    b = _env(MANY, area_rows=6).observation()
    assert np.asarray(a.area_features).tobytes() == np.asarray(b.area_features).tobytes()


def _struck(env: Level1Env, victim: int, *, offset: tuple[float, float], view_degrees: float, tick_back: int) -> None:
    """Stand in for the explosives hook: a blast `offset` from the learner `victim` struck it `tick_back` ticks ago,
    while its view pointed `view_degrees` (+x is 0, +y is 90)."""
    state = env.batch.state
    where = np.asarray(state["positions"]).copy()
    source = np.full(np.shape(state["blast_from"]), np.nan, np.float32)
    source[:, victim, :2] = where[:, victim, :2] + np.asarray(offset, np.float32)
    source[:, victim, 2] = where[:, victim, 2]
    ticks = np.full(np.shape(state["blast_hit_tick"]), -1, np.int32)
    ticks[:, victim] = int(env.batch.tick) - tick_back
    state["blast_from"], state["blast_hit_tick"] = source, ticks
    yaw = np.zeros(np.shape(env.batch.hook_state[0]["perceived.view_yaw"]), np.float32)
    yaw[:, victim] = np.radians(view_degrees)
    env.batch.hook_state[0]["perceived.view_yaw"] = yaw


def _mark(env: Level1Env) -> np.ndarray[Any, Any]:
    return np.asarray(env.observation().hit_direction)


def test_a_hit_mark_gives_the_quarter_of_the_view_in_the_map_frame() -> None:
    env = _held_fire(_env(MANY))
    env.play(None, seconds=1.0)
    assert (_mark(env) == 0.0).all()
    # The view points along +y (90 degrees). Each source reads as the middle of its quarter of the view.
    cases = {
        (0.0, 100.0): (0.0, 1.0),
        (-30.0, 100.0): (0.0, 1.0),
        (-100.0, 100.0): (0.0, 1.0),  # the edge of the front quarter is still in front
        (-100.0, 99.0): (-1.0, 0.0),
        (100.0, 0.0): (1.0, 0.0),
        (20.0, -100.0): (0.0, -1.0),
    }
    for k, (offset, expected) in enumerate(cases.items()):
        _struck(env, 1, offset=offset, view_degrees=90.0, tick_back=k)
        assert np.allclose(_mark(env)[:, 1], expected, atol=1e-6), offset
        assert np.allclose(np.asarray(env.observation().hit_ago)[:, 1], k * TICK)
        assert (_mark(env)[:, [0, 2, 3]] == 0.0).all()


def test_a_hit_mark_keeps_its_direction_when_the_player_turns_and_moves() -> None:
    env = _held_fire(_env(MANY))
    env.play(None, seconds=1.0)
    _struck(env, 1, offset=(-100.0, 0.0), view_degrees=90.0, tick_back=2)
    before = _mark(env)
    yaw = np.full_like(np.asarray(env.batch.hook_state[0]["perceived.view_yaw"]), np.radians(-45.0))
    env.batch.hook_state[0]["perceived.view_yaw"] = yaw
    env.batch.state["positions"] = np.asarray(env.batch.state["positions"]) + np.float32([-400.0, 300.0, 0.0])
    assert np.array_equal(_mark(env), before)
    assert np.allclose(before[:, 1], (-1.0, 0.0), atol=1e-6)


def test_a_hit_mark_ends_after_its_time_with_the_default_settings() -> None:
    env = _env(MANY)
    env.play(None, seconds=3.0)
    last = round(1.0 / TICK)  # `cl_hud_damageindicator_time`
    _struck(env, 1, offset=(-100.0, 0.0), view_degrees=90.0, tick_back=last)
    assert np.allclose(_mark(env)[:, 1], (-1.0, 0.0), atol=1e-6)
    _struck(env, 1, offset=(-100.0, 0.0), view_degrees=90.0, tick_back=last + 1)
    assert (_mark(env) == 0.0).all()
    assert (np.asarray(env.observation().hit_ago) == 0.0).all()


def test_a_player_that_comes_back_to_life_has_no_mark_of_its_last_life() -> None:
    env = _env(MANY)
    env.play(None, seconds=1.0)
    _struck(env, 1, offset=(-100.0, 0.0), view_degrees=90.0, tick_back=1)
    assert _mark(env)[:, 1].any()
    alive = np.asarray(env.batch.state["alive"]).copy()
    alive[:, 1] = False
    env.batch.state["alive"] = alive
    assert (_mark(env) == 0.0).all()  # a dead player sees none
    mask = np.zeros(alive.shape, bool)
    mask[:, 1] = True
    env.batch.place(mask, np.full(alive.shape, env.sim_map.areas[0].id))
    assert np.asarray(env.batch.state["alive"])[:, 1].all()
    assert (_mark(env) == 0.0).all()


def test_an_enemy_gun_is_known_only_to_the_learner_that_saw_it_and_stays_the_last_one_seen() -> None:
    env = _env(MANY, kit_stats=True, weapon_misread=0.0)
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    assert not np.asarray(env.observation().enemy_gun).any()  # nobody has seen an enemy yet
    env.play(None, seconds=2.0)
    _forget(env)
    put(env, "glance.in_sight", False)
    _look(env, 0, enemy, (10.0, 20.0, 30.0), tick=env.batch.tick, arrived=True)
    env._record()
    obs = env.observation()
    known = np.asarray(obs.enemy_known)
    seen_slot, told_slot = (int(np.flatnonzero(known[0, k])[0]) for k in (0, 1))
    guns = np.asarray(obs.enemy_gun)
    expected = np.append(_played_stats(env)[enemy], 1.0).astype(np.float32)
    assert (guns[:, 0, seen_slot] == expected).all()
    # The teammate was told where the enemy is, which does not show it the enemy's weapon.
    assert not guns[:, 1, told_slot].any()
    assert not np.delete(guns[:, 0], seen_slot, axis=1).any()
    # The enemy takes another gun, first out of sight and then in sight.
    other = 1 if enemy != 1 else 0
    state = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
    state["gun_kit"] = np.array(state["gun_kit"])
    state["gun_kit"][:, enemy] = other
    _look(env, 0, enemy, (10.0, 20.0, 30.0), tick=env.batch.tick - 5, arrived=True)
    env._record()
    assert (np.asarray(env.observation().enemy_gun)[:, 0, seen_slot] == expected).all()
    _look(env, 0, enemy, (10.0, 20.0, 30.0), tick=env.batch.tick, arrived=True)
    env._record()
    now = np.append(_played_stats(env)[other], 1.0).astype(np.float32)
    assert (now != expected).any()
    assert (np.asarray(env.observation().enemy_gun)[:, 0, seen_slot] == now).all()


def _played_stats(env: Level1Env) -> np.ndarray:
    weapons = attacker_weapons(len(env.batch.team))
    # The vest adds spare magazines.
    return level1guns.vectors(weapons, kit_guns(weapons, vests=[SECURITY_VEST] * len(weapons)))


def test_each_learner_reads_the_stats_of_the_gun_it_plays() -> None:
    env = _env(MANY, kit_stats=True)
    weapons = attacker_weapons(len(env.batch.team))
    expected = _played_stats(env).astype(np.float32)
    obs = env.observation()
    rows, mask = np.asarray(obs.gun_rows), np.asarray(obs.gun_mask)
    assert (mask.sum(axis=-1) == 1).all()  # one gun without the second-gun switch
    held = rows[mask].reshape(*mask.shape[:2], -1)
    assert (held[..., level1guns.FIELDS.index("in_hand")] == 1.0).all()
    for column, agent in enumerate(np.flatnonzero(env.batch.team == LEARNER_TEAM)):
        assert (held[:, column, : len(weapon_stats.LAYOUT)] == expected[agent]).all()
    # Every round hits by hit group, so the damage columns are always filled, and so is the spread.
    damage, spread = (weapon_stats.LAYOUT.index(n) for n in ("damage_chest_none_10", "spread"))
    rifle = weapons.index("weapon_mk18")
    assert expected[rifle, damage] != 0
    assert expected[rifle, spread] != 0


def test_the_gun_rows_need_combat() -> None:
    with pytest.raises(Level1EnvError, match="combat"):
        _env(MANY, kit_stats=True, combat=False)


def test_the_kit_switch_off_leaves_the_kit_fields_empty() -> None:
    obs = _env(MANY).observation()
    assert obs.gun_rows is None
    assert obs.enemy_gun is None


def test_a_bot_reads_the_hurt_bit_and_the_flash_of_a_hit_with_the_default_settings() -> None:
    env = _held_fire(_env(MANY))
    env.play(None, seconds=1.0)
    obs = env.observation()
    assert (np.asarray(obs.health)[:, 0] == 100.0).all()
    assert (np.asarray(obs.health_age) == 0.0).all()
    _set_health(env, 0, 60.0)
    env.step(None)
    obs = env.observation()
    assert (np.asarray(obs.health)[:, 0] == HURT).all()
    assert (np.asarray(obs.health_age)[:, 0] > 0.0).all()
    # Measured: the flash is there within 40 ms, so in the first step, and fades in about 0.5 s.
    assert (np.asarray(obs.health_age)[:, 0] <= TICK + 1e-6).all()
    assert (np.asarray(obs.health_age)[:, 1] == 0.0).all()
    env.play(None, seconds=0.4)
    assert (np.asarray(env.observation().health_age)[:, 0] > 0.0).all()
    env.play(None, seconds=0.2)
    obs = env.observation()
    assert (np.asarray(obs.health)[:, 0] == HURT).all()
    # Only of the bot that was hurt here: the fight goes on, and a round may hit another one meanwhile.
    assert (np.asarray(obs.health_age)[:, 0] == 0.0).all()


def test_with_the_switch_on_the_view_turns_no_faster_than_the_motor_limit_a_tick() -> None:
    env = _env(MANY, 3, **NOISY)
    env.play(None, seconds=0.5)
    # Each bot turns no faster than the rate it drew, and no stance turns faster than the active limit.
    rates = np.asarray([knobs.turn_rate for knobs in env.episode.knobs[: len(env.batch.team)]])
    limit = np.radians(np.minimum(rates, turning.ACTIVE_BASE_TURN_RATE)) * TICK
    most = np.zeros(limit.shape)
    for _ in range(20):
        before = np.asarray(env.batch.state["view_yaw"]).copy()
        env.batch.step()
        delta = np.asarray(env.batch.state["view_yaw"]) - before
        most = np.maximum(most, np.abs((delta + np.pi) % (2 * np.pi) - np.pi).max(axis=0))
    assert most.max() > 0.0
    assert (most <= limit + 1e-5).all(), (most, limit)


def _remembered_error(seconds_ago: float, noise: PositionNoise | None, seeds: int) -> np.ndarray[Any, Any]:
    """The error of the position a learner remembers of an enemy it saw `seconds_ago` ago, over several seeds."""
    # The sighting is placed in the past, so the round must have run at least that long.
    assert seconds_ago < PLAYED_SECONDS
    errors = []
    for seed in range(seeds):
        env = _after_play(seed, noise)
        enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
        _forget(env)
        here = np.asarray(env.observation().position)[:, 0]
        _look(env, 0, enemy, (10.0, 20.0, 30.0), tick=env.batch.tick - round(seconds_ago / TICK))
        obs = env.observation()
        slot = int(np.flatnonzero(np.asarray(obs.enemy_known)[0, 0])[0])
        errors.append(np.asarray(obs.enemy_position)[:, 0, slot] - (np.array([10.0, 20.0, 30.0]) - here))
    return np.asarray(errors)


def test_a_remembered_enemy_position_is_exact_without_the_switch_and_less_exact_the_longer_ago_with_it() -> None:
    assert np.all(_remembered_error(3.0, None, 4) == 0.0)
    noise = PositionNoise(near=1.0, per_range=0.0, per_second_unseen=5.0)
    recent = np.std(_remembered_error(0.5, noise, 10))
    old = np.std(_remembered_error(3.0, noise, 10))
    assert 0.6 * (1.0 + 5.0 * 0.5) < recent < 1.5 * (1.0 + 5.0 * 0.5)
    assert 0.6 * (1.0 + 5.0 * 3.0) < old < 1.5 * (1.0 + 5.0 * 3.0)


def _seen_now(noise: PositionNoise, *, smoke: bool, seed: int) -> Any:
    """The observation of a learner that sees an enemy at a point this tick, with a smoke cloud on the point or none."""
    env = _after_play(seed, noise)
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    _forget(env)
    if smoke:
        state = env.batch.state
        assert env.batch.smoke_radius is not None
        centers, until = np.asarray(state["smoke_center"]).copy(), np.asarray(state["smoke_until"]).copy()
        centers[:, 0], until[:, 0] = (10.0, 20.0, 30.0), env.batch.tick + 100
        state["smoke_center"], state["smoke_until"] = centers, until
    _look(env, 0, enemy, (10.0, 20.0, 30.0), tick=env.batch.tick)
    return env.observation()


def test_smoke_over_a_seen_enemy_adds_error_to_its_remembered_position() -> None:
    cover = PositionNoise(
        near=1.0, per_range=0.0, per_second_unseen=0.0, concealment=Concealment(per_depth=0.5, miss_per_depth=0.0)
    )

    def spread(noise: PositionNoise, smoke: bool) -> float:
        errors = []
        for run in range(6):
            obs = _seen_now(noise, smoke=smoke, seed=run)
            slot = int(np.flatnonzero(np.asarray(obs.enemy_known)[0, 0])[0])
            errors.append(
                np.asarray(obs.enemy_position)[:, 0, slot]
                - (np.array([10.0, 20.0, 30.0]) - np.asarray(obs.position)[:, 0])
            )
        return float(np.std(np.asarray(errors)))

    assert spread(cover, smoke=False) < 1.5  # no cloud: only the 1-unit error
    assert spread(cover, smoke=True) > 5.0  # the cloud adds half a unit for each unit of depth


def _remembered_in_light(noise: PositionNoise, light: float, seed: int, dark: Darkness) -> Any:
    """The observation of a learner that saw an enemy this tick, in a map lit to `light` everywhere."""
    env = _after_play(seed, noise, light, dark)
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    _forget(env)
    _look(env, 0, enemy, (10.0, 20.0, 30.0), tick=env.batch.tick)
    return env.observation()


def test_a_remembered_enemy_in_the_dark_has_more_position_error() -> None:
    noise = PositionNoise(near=1.0, per_range=0.0, per_second_unseen=0.0)
    dark = Darkness(full_light=100.0, per_dark=10.0, miss_dark=0.0)

    def spread(light: float) -> float:
        errors = []
        for run in range(6):
            obs = _remembered_in_light(noise, light, run, dark)
            slot = int(np.flatnonzero(np.asarray(obs.enemy_known)[0, 0])[0])
            errors.append(
                np.asarray(obs.enemy_position)[:, 0, slot]
                - (np.array([10.0, 20.0, 30.0]) - np.asarray(obs.position)[:, 0])
            )
        return float(np.std(np.asarray(errors)))

    assert spread(100.0) < 1.5  # full light: only the 1-unit error
    assert spread(0.0) > 5.0


def test_a_learner_reads_the_weapon_lights_that_are_on_and_its_own_night_vision() -> None:
    dark = Darkness(full_light=100.0, per_dark=0.0, miss_dark=1.0)
    env = _env(MANY, 1)
    rounds, count = np.asarray(env.batch.state["alive"]).shape
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    env.batch.sim_map = replace(env.batch.sim_map, areas=tuple(replace(a, light=0.0) for a in env.batch.sim_map.areas))
    where = np.zeros((rounds, 1, 1, 3), np.float32)

    def missing(in_sight: bool = True, **state: Any) -> float:
        fields = {
            "beam_light": np.zeros((rounds, count, count), np.float32),
            "light_shows": np.zeros((rounds, count, count), bool),
            "night_vision_order": np.zeros((rounds, count), bool),
            "night_vision_gear": np.zeros((rounds, count), bool),
        }
        for name, cell in state.items():
            fields[name][(slice(None), *cell)] = 0.75 if name == "beam_light" else True
        for name, value in fields.items():
            env.batch.state[name] = value
        agent, seen = np.full((rounds, 1, 1), enemy), np.full((rounds, 1, 1), in_sight)
        rules = env._recall_rules._replace(noise=PositionNoise(glare=None), dark=dark)
        tables = env._recall_tables._replace(light=jnp.zeros(len(env.batch.sim_map.areas)))
        share = jax.vmap(
            lambda core, w, a, s: level1recall._dark_share(
                rules, tables, core, players=jnp.array([0]), where=w, agent=a, in_sight=s
            )
        )(fields, where, agent, seen)
        assert np.ptp(share) == 0.0
        return float(share[0, 0, 0])

    assert missing() == 1.0
    assert missing(beam_light=(0, enemy)) == 0.25  # a beam on the enemy, in the player's own picture
    assert missing(beam_light=(enemy, enemy)) == 1.0  # in the picture of another player
    assert missing(in_sight=False, beam_light=(0, enemy)) == 1.0  # not on the place where it was seen before
    assert missing(light_shows=(0, enemy)) == 0.0  # its lamp faces the player
    assert missing(light_shows=(enemy, 0)) == 1.0  # the player's lamp faces it
    assert missing(night_vision_order=(0,), night_vision_gear=(0,)) == 0.0
    assert missing(night_vision_order=(0,)) == 1.0
