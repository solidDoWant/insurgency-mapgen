"""Combat, skill knobs, server settings and respawns in the level-1 environment."""

from __future__ import annotations

import copy
import functools
from collections.abc import Iterator
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import turning, weapon_stats, weaponlights
from mapgen.sim.areafeatures import FEATURES
from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.healthbit import HURT
from mapgen.sim.jaxbatch import DeviceState
from mapgen.sim.jaxsightmemory import JaxSightMemory
from mapgen.sim.kits import SECURITY_VEST, attacker_weapons, kit_guns, secondary_of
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
from mapgen.sim.level1exam import Outcome, Task
from mapgen.sim.level1learned import network_input
from mapgen.sim.limits import SHARE_DELAY
from mapgen.sim.settings import ROUND_SERVER, Concealment, Darkness, Glare, HealthNoise, PositionNoise, TrainingWaves
from mapgen.sim.skillknobs import TeamSkills
from mapgen.sim.teamchannels import CHANNELS
from tests.sim.test_level1env import _region_map, _tables

# The three biggest files of their stage (2 to 3.5 GiB each) share one group, so no two run on the workers at once.
pytestmark = pytest.mark.xdist_group("heavy-sim-files")

MANY, RESPAWNS = 1, 2


def _env(stage: int, seed: int = 5, **kw: Any) -> Level1Env:
    episode = kw.pop("episode", None)
    kw.setdefault("contract", False)  # combat on its own, played without orders
    config = Level1Config(
        stage=kw.pop("curriculum_stage", LEVEL1[stage].stage),
        learners=4,
        opponents_count=2,
        rounds=3,
        episode_seconds=20.0,
        **kw,
    )
    return Level1Env(_region_map(), config, seed, explosive_tables=_tables(), episode=episode)


# Every hook of a batch is part of the key its compiled steps are kept under, so a config that changes one hook compiles
# all of them again (about 15 s). The tests of the perception noise therefore share one env config, with every switch
# of the position noise and the health noise on, and give the observation the noise they test after the play.
NOISY: dict[str, Any] = {
    "position_noise": PositionNoise(concealment=Concealment(), darkness=Darkness(), glare=Glare(lit=(5,))),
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


def _after_play(seed: int, noise: PositionNoise | None, light: float | None = None) -> Level1Env:
    """The env of `seed` after its play, as if no test had touched it, whose observation has `noise` (None: the switch
    off, also during the play), in its own light or in a map lit to `light` everywhere."""
    env, state, hooks = _played(seed, noise is not None)
    env = copy.copy(env)
    env.batch = copy.copy(env.batch)
    env.batch.state = DeviceState(copy.deepcopy(state))
    env.batch.hook_state = [DeviceState(copy.deepcopy(own)) for own in hooks]
    env.config = replace(env.config, position_noise=noise)
    if light is not None:
        areas = tuple(replace(a, light=light) for a in env.batch.sim_map.areas)
        env.batch.sim_map = replace(env.batch.sim_map, areas=areas)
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
    assert (np.asarray(env.batch.hook_state[engagement]["gun_clip"]) == 0).any()
    assert (np.asarray(env.observation().ammo) < 2).any()
    np.testing.assert_array_equal(np.asarray(env.observation().magazines), spares)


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
    """Make the engagement hook kill `victim` in the first tick it runs, as a bullet would."""
    hook, batch = env._engagement, env.batch
    real = hook.tick
    done: list[bool] = []

    def tick(batch: Any, core: Any, own: Any, **kw: Any) -> Any:
        core, own = real(batch, core, own, **kw)
        if not done:
            done.append(True)
            core = {**core, "alive": core["alive"].at[victim].set(False), "health": core["health"].at[victim].set(0.0)}
        return core, own

    hook.tick = tick  # type: ignore[method-assign]
    # The batch finds its compiled steps by the hooks' settings, which this patch does not change: under the hook's own
    # name it would play the plain step of an earlier env, or leave the patched one for a later env.
    index = batch.hooks.index(hook)
    name = ("hook", index, "kills", victim)
    batch._jit_hooks[index] = batch._tick_fn(name, functools.partial(batch._hook_fn, index), (0, 0, 0, 0, None))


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
    outcome = Outcome(env, Task("hold", 0), Task("hold", 0))
    env.step(None)
    assert np.asarray(env.batch.state["alive"])[:, victim].all()
    _, kills, deaths = outcome.scores()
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

    def nobody(state: Any, _tick: Any) -> np.ndarray[Any, Any]:
        rounds, count = np.shape(state["alive"])
        return np.zeros((rounds, count, count), bool)

    env.mate_sight = nobody  # ty: ignore[invalid-assignment]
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
    for name in ("last", "arrived"):
        state[f"{name}_position"][:] = 0.0
        state[f"{name}_tick"][:] = -1
    env.batch.hook_state[env.batch.hooks.index(env._memory)] = state
    env._told_tick[:] = -1


def _look(
    env: Level1Env, looker: int, seen: int, position: tuple[float, float, float], tick: int, *, arrived: bool = False
) -> None:
    """Stand in for the sight table: `looker` saw `seen` at `position` on `tick`; with `arrived` the sighting is
    also one its teammates have been told."""
    state = _memory_state(env)
    for name in ("last", "arrived") if arrived else ("last",):
        state[f"{name}_position"][:, looker, seen], state[f"{name}_tick"][:, looker, seen] = position, tick
    if arrived:
        env._told_position[:, looker, seen], env._told_tick[:, looker, seen] = position, tick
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


def test_the_sight_memory_passes_a_sighting_on_exactly_the_share_delay_later() -> None:
    delay = round(SHARE_DELAY / TICK)
    memory = JaxSightMemory()
    batch = SimpleNamespace(alive=np.ones((1, 2), bool))
    setup: Any = memory.setup
    own = {k: jnp.asarray(v[0]) for k, v in setup(batch).items()}
    core = {"alive": jnp.ones(2, bool), "positions": jnp.asarray([[0.0, 0, 0], [7.0, 0, 0]])}
    seen = jnp.asarray([[False, True], [False, False]])
    arrived = []
    for tick in range(1, delay + 3):
        sight = seen if tick == 1 else jnp.zeros((2, 2), bool)
        _, own = memory.tick(batch, core, own, sight=sight, key=None, tick=tick)  # type: ignore[arg-type]
        arrived.append(int(own["arrived_tick"][0, 1]))
    assert arrived[delay - 1] == -1  # tick `delay`: the sighting of tick 1 is delay - 1 ticks old
    assert arrived[delay] == 1  # tick `delay` + 1: it is `delay` ticks old
    assert float(own["arrived_position"][0, 1, 0]) == 7.0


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
    env = _env(MANY)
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
    env = _env(MANY)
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
    env = _env(MANY)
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
    assert env.observation().own_suppression is None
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
    assert (ago[known] <= 5.0 + 1e-3).all()


def test_the_time_left_counts_down_to_the_round_limit_and_stops_at_zero() -> None:
    env = _env(MANY)
    assert np.allclose(np.asarray(env.observation().time_left), 20.0)
    env.play(None, seconds=5.0)
    obs = env.observation()
    assert np.allclose(np.asarray(obs.time_left), 20.0 - np.asarray(obs.time))
    env.play(None, seconds=30.0)
    assert (np.asarray(env.observation().time_left) >= 0.0).all()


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
    env = _env(MANY)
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
    env = _env(MANY)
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
    last = round(HealthNoise().mark / TICK)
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


def test_an_enemy_kit_is_known_only_to_the_learner_that_saw_that_enemy() -> None:
    env = _env(MANY, kit_stats=True, weapon_misread=0.0)
    weapons = attacker_weapons(len(env.batch.team))
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    obs = env.observation()
    unknown = weapon_stats.unknown_kit()
    assert (np.asarray(obs.enemy_kit) == unknown).all()  # nobody has seen an enemy yet
    env.play(None, seconds=2.0)
    _forget(env)
    _look(env, 0, enemy, (10.0, 20.0, 30.0), tick=env.batch.tick - 5, arrived=True)
    obs = env.observation()
    kits = np.asarray(obs.enemy_kit)
    known = np.asarray(obs.enemy_known)
    seen_slot = int(np.flatnonzero(known[0, 0])[0])
    expected = _played_kits(weapons)[enemy]
    assert np.array_equal(kits[:, 0, seen_slot], np.broadcast_to(expected, kits[:, 0, seen_slot].shape))
    # The teammate was told where the enemy is, which does not show it the enemy's weapon.
    told_slot = int(np.flatnonzero(known[0, 1])[0])
    assert (kits[:, 1, told_slot] == unknown).all()
    assert (np.delete(kits[:, 0], seen_slot, axis=1) == unknown).all()


def _played_kits(weapons: list[str]) -> np.ndarray:
    guns = kit_guns(weapons, vests=[SECURITY_VEST] * len(weapons))  # the vest adds spare magazines
    return weapon_stats.played_kit_vectors(
        weapon_stats.load(),
        weapons,
        guns,
        bullet_damage=True,
        secondaries=[secondary_of(w) for w in weapons],
    )


def test_each_learner_kit_ends_with_the_secondary_of_its_class_kit() -> None:
    env = _env(MANY, kit_stats=True)
    weapons = attacker_weapons(len(env.batch.team))
    table = weapon_stats.load()
    at = weapon_stats.KIT_LAYOUT.index("secondary_none")
    own = np.asarray(env.observation().own_kit)
    learners = np.flatnonzero(env.batch.team == LEARNER_TEAM)
    for column, agent in enumerate(learners):
        assert (own[:, column, at] == -1.0).all()
        secondary = secondary_of(weapons[agent])
        assert secondary is not None
        pistol = weapon_stats.vector(table, secondary)
        assert (own[:, column, at + 1 :] == pistol).all(), weapons[agent]


def test_a_learner_whose_primary_has_no_secondary_gets_the_none_row(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mapgen.sim.level1env.attacker_weapons", lambda count: ["weapon_m249"] * count)
    assert secondary_of("weapon_m249") is None
    env = _env(MANY, kit_stats=True)
    at = weapon_stats.KIT_LAYOUT.index("secondary_none")
    own = np.asarray(env.observation().own_kit)
    assert (own[:, :, at] == 1.0).all()
    assert (own[:, :, at + 1 :] == 0.0).all()


def test_each_learner_reads_the_block_of_the_gun_it_plays() -> None:
    env = _env(MANY, kit_stats=True)
    weapons = attacker_weapons(len(env.batch.team))
    expected = _played_kits(weapons)
    own = np.asarray(env.observation().own_kit)
    learners = np.flatnonzero(env.batch.team == LEARNER_TEAM)
    for column, agent in enumerate(learners):
        assert np.array_equal(own[:, column], np.broadcast_to(expected[agent], own[:, column].shape))
    # Every round hits by hit group, so the damage columns are always filled, and so is the spread.
    damage = 1 + weapon_stats.LAYOUT.index("damage_chest_none_10")
    spread = 1 + weapon_stats.LAYOUT.index("spread")
    rifle = weapons.index("weapon_mk18")
    assert expected[rifle, damage] != 0
    assert expected[rifle, spread] != 0


def test_the_kit_blocks_need_combat() -> None:
    with pytest.raises(Level1EnvError, match="combat"):
        _env(MANY, kit_stats=True, combat=False)


def test_the_kit_switch_off_leaves_the_kit_fields_empty() -> None:
    obs = _env(MANY).observation()
    assert obs.own_kit is None
    assert obs.enemy_kit is None


def test_with_the_health_noise_on_a_bot_reads_the_hurt_bit_and_the_flash_of_a_hit() -> None:
    env = _env(MANY, **NOISY)
    env.play(None, seconds=1.0)
    obs = env.observation()
    assert (np.asarray(obs.health)[:, 0] == 100.0).all()
    assert (np.asarray(obs.health_age) == 0.0).all()
    _set_health(env, 0, 60.0)
    env.step(None)
    obs = env.observation()
    assert (np.asarray(obs.health)[:, 0] == HURT).all()
    assert (np.asarray(obs.health_age)[:, 0] > 0.0).all()
    assert (np.asarray(obs.health_age)[:, 0] <= HealthNoise().flash).all()
    assert (np.asarray(obs.health_age)[:, 1] == 0.0).all()
    env.play(None, seconds=HealthNoise().flash + 0.5)
    obs = env.observation()
    assert (np.asarray(obs.health)[:, 0] == HURT).all()
    assert (np.asarray(obs.health_age) == 0.0).all()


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


def test_smoke_over_a_seen_enemy_adds_error_to_its_remembered_position_and_may_hide_it_from_sight() -> None:
    cover = PositionNoise(
        near=1.0, per_range=0.0, per_second_unseen=0.0, concealment=Concealment(per_depth=0.5, miss_per_depth=0.0)
    )
    hidden = PositionNoise(
        near=1.0, per_range=0.0, per_second_unseen=0.0, concealment=Concealment(per_depth=0.0, miss_per_depth=1.0)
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
    assert np.asarray(_seen_now(hidden, smoke=False, seed=1).enemy_in_sight)[:, 0].any()
    assert not np.asarray(_seen_now(hidden, smoke=True, seed=1).enemy_in_sight)[:, 0].any()


def _remembered_in_light(noise: PositionNoise, light: float, seed: int) -> Any:
    """The observation of a learner that saw an enemy this tick, in a map lit to `light` everywhere."""
    env = _after_play(seed, noise, light)
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    _forget(env)
    _look(env, 0, enemy, (10.0, 20.0, 30.0), tick=env.batch.tick)
    return env.observation()


def test_a_remembered_enemy_in_the_dark_has_more_position_error_and_may_be_missed() -> None:
    def noise(per_dark: float, miss_dark: float) -> PositionNoise:
        dark = Darkness(full_light=100.0, per_dark=per_dark, miss_dark=miss_dark)
        return PositionNoise(near=1.0, per_range=0.0, per_second_unseen=0.0, darkness=dark)

    def spread(light: float) -> float:
        errors = []
        for run in range(6):
            obs = _remembered_in_light(noise(10.0, 0.0), light, run)
            slot = int(np.flatnonzero(np.asarray(obs.enemy_known)[0, 0])[0])
            errors.append(
                np.asarray(obs.enemy_position)[:, 0, slot]
                - (np.array([10.0, 20.0, 30.0]) - np.asarray(obs.position)[:, 0])
            )
        return float(np.std(np.asarray(errors)))

    assert spread(100.0) < 1.5  # full light: only the 1-unit error
    assert spread(0.0) > 5.0
    assert np.asarray(_remembered_in_light(noise(0.0, 1.0), 100.0, 1).enemy_in_sight)[:, 0].any()
    assert not np.asarray(_remembered_in_light(noise(0.0, 1.0), 0.0, 1).enemy_in_sight)[:, 0].any()


def test_a_remembered_enemy_with_a_lit_flashlight_is_not_hidden_by_the_dark() -> None:
    probe = _env(MANY, 1)
    enemy = int(np.flatnonzero(probe.batch.team != LEARNER_TEAM)[0])
    dark = Darkness(full_light=100.0, per_dark=0.0, miss_dark=1.0)

    def in_sight(glare: Glare) -> Any:
        noise = PositionNoise(near=1.0, per_range=0.0, per_second_unseen=0.0, darkness=dark, glare=glare)
        return np.asarray(_remembered_in_light(noise, 0.0, 1).enemy_in_sight)[:, 0].any(axis=-1)

    # No glare: the lamps of the map would dazzle the learner in about half of the rounds.
    assert in_sight(Glare(scale=0.0, lit=(enemy,), flashlight_light=1.0)).all()
    assert not in_sight(Glare(scale=0.0, lit=(), flashlight_light=1.0)).any()


def test_a_learner_reads_the_weapon_lights_that_are_on_and_its_own_night_vision() -> None:
    noise = PositionNoise(darkness=Darkness(full_light=100.0, per_dark=0.0, miss_dark=1.0))
    env = _env(MANY, 1)
    rounds, count = np.asarray(env.batch.state["alive"]).shape
    enemy = int(np.flatnonzero(env.batch.team != LEARNER_TEAM)[0])
    env.batch.sim_map = replace(env.batch.sim_map, areas=tuple(replace(a, light=0.0) for a in env.batch.sim_map.areas))
    where = np.zeros((rounds, 1, 1, 3), np.float32)

    def missing(in_sight: bool = True, **state: Any) -> float:
        fields = {
            "beam_light": np.zeros((rounds, count), np.float32),
            "light_shows": np.zeros((rounds, count, count), bool),
            "night_vision_order": np.zeros((rounds, count), bool),
            "night_vision_gear": np.zeros((rounds, count), bool),
        }
        for name, cell in state.items():
            fields[name][(slice(None), *cell)] = 0.75 if name == "beam_light" else True
        for name, value in fields.items():
            env.batch.state[name] = value
        agent, seen = np.full((rounds, 1, 1), enemy), np.full((rounds, 1, 1), in_sight)
        share = env._dark_share(np.array([0]), where, agent, seen, noise)
        assert np.ptp(share) == 0.0
        return float(share[0, 0, 0])

    assert missing() == 1.0
    assert missing(beam_light=(enemy,)) == 0.25  # a beam on the enemy
    assert missing(in_sight=False, beam_light=(enemy,)) == 1.0  # not on the place where it was seen before
    assert missing(light_shows=(0, enemy)) == 0.0  # its lamp faces the player
    assert missing(light_shows=(enemy, 0)) == 1.0  # the player's lamp faces it
    assert missing(night_vision_order=(0,), night_vision_gear=(0,)) == 0.0
    assert missing(night_vision_order=(0,)) == 1.0


def _glare_scene(glare: Glare | None, aimed_at_learner: bool, seed: int, switched_on: bool = False) -> Any:
    """A learner at the origin looks along +x at an enemy seen beside another enemy's lit flashlight 60 units ahead."""
    noise = PositionNoise(near=1.0, per_range=0.0, per_second_unseen=0.0, glare=glare)
    env = _after_play(seed, noise)
    enemies = np.flatnonzero(env.batch.team != LEARNER_TEAM)
    seen, bearer = int(enemies[0]), int(enemies[1])
    _forget(env)
    state = env.batch.state
    where = np.asarray(state["positions"]).copy()
    where[:, 0], where[:, bearer] = (0.0, 0.0, 0.0), (60.0, 0.0, 0.0)
    state["positions"] = where
    state["alive"] = np.ones_like(np.asarray(state["alive"]))
    if switched_on:
        on = np.zeros_like(np.asarray(state["siderail_on"]))
        on[:, bearer] = True
        state["siderail_on"], state["siderail_kind"] = on, np.where(on, weaponlights.FLASHLIGHT, 0)
    own = env.batch.hook_state[0]
    yaw = np.asarray(own["perceived.view_yaw"]).copy()
    yaw[:, 0], yaw[:, bearer] = 0.0, np.pi if aimed_at_learner else 0.0
    own["perceived.view_yaw"] = yaw
    _look(env, 0, seen, (60.0, 0.0, 0.0), tick=env.batch.tick)
    return np.asarray(env.observation().enemy_in_sight)[:, 0], bearer


def test_a_lit_flashlight_aimed_at_a_learner_hides_the_enemy_beside_it_and_not_when_aimed_away() -> None:
    probe, bearer = _glare_scene(None, True, seed=1)
    lit = Glare(lit=(bearer,), range=1e9)  # full strength at any range, so the hiding is certain
    aimed = np.concatenate([_glare_scene(lit, True, seed=s)[0].ravel() for s in range(4)])
    away = np.concatenate([_glare_scene(lit, False, seed=s)[0].ravel() for s in range(4)])
    assert probe.any()
    assert not aimed.any()
    assert away.sum() == probe.sum() * 4  # aimed away: seen as often as with no light at all
    # A flashlight that its bearer switched on hides the enemy as one that the settings light.
    assert not _glare_scene(Glare(range=1e9), True, seed=1, switched_on=True)[0].any()
