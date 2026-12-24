"""The fire rows of the level-1 observation: the fires a learner sees and hears, never the time they have left."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosive_use import (
    FIRE,
    FIRE_KINDS,
    INCENDIARY,
    ExplosiveFeatures,
    ticks,
)
from mapgen.sim.fire import FireValues
from mapgen.sim.jaxbatch import round_keys
from mapgen.sim.level1env import LEARNER_TEAM, Level1Config, Level1Env
from mapgen.sim.level1learned import flat_input
from mapgen.sim.limits import SHARE_DELAY
from mapgen.sim.observation_sources import LEVEL1 as SOURCES
from mapgen.sim.observation_sources import Source
from tests.sim.level1_mind import put
from tests.sim.test_level1env import _region_map, _tables

FIELDS = (
    "flame_seen_position",
    "flame_seen_ago",
    "flame_seen_known",
    "flame_heard_bearing",
    "flame_heard_distance",
    "flame_heard_known",
)


def _stage(mates: bool = False) -> Any:
    stage = LEVEL1[1 if mates else 0].stage
    features = replace(stage.features, explosives=ExplosiveFeatures(frag=True, smoke=True, fire=True))
    return replace(stage, features=features)


def _env(
    *, rows: bool = True, lifetime: float = 7.0, hidden: bool = False, sound_db: float = 70.0, mates: bool = False
) -> Level1Env:
    config = Level1Config(
        stage=_stage(mates),
        learners=2,
        opponents_count=2,
        rounds=2,
        episode_seconds=30.0 if mates else 3.0,
        fire_rows=rows,
        scripted_fire=False,
        kit=(("frag", 1), ("fire", 1)),
    )
    sim = _region_map()
    count = len(sim.areas)
    # Every area sees every other one (the own area included), or none does.
    table = np.packbits(np.full((count, count), not hidden, bool), axis=1)
    sim = replace(sim, ray_visibility=table)
    env = Level1Env(sim, config, 3, explosive_tables=_tables())
    for _ in range(8):
        env.step(None)
    assert env._explosives is not None
    values = FireValues(
        radius=240.0,
        start_radius=240.0,
        spread_seconds=1.0,
        lifetime=lifetime,
        tick_seconds=0.5,
        damage=10.0,
        sound_db=sound_db,
    )
    env._explosives.fire_values = dict.fromkeys(FIRE_KINDS, values)
    _burns_for(env, lifetime, lifetime)
    return env


def _burns_for(env: Level1Env, molotov: float, incendiary: float) -> None:
    """Give the fires of the two kinds these lifetimes in the columns that the hook made when the batch was built, and
    drop what was worked out from the values of the stage."""
    hook = env._explosives
    assert hook is not None
    hook._fire_ticks = hook._fire_ticks.at[FIRE].set(ticks(molotov)).at[INCENDIARY].set(ticks(incendiary))
    env.__dict__.pop("_sense_rules", None)
    env.__dict__.pop("_sense_tables", None)


def _light(
    env: Level1Env, offset: tuple[float, float, float], *, since: int = 0, elsewhere: bool = False, kind: int = FIRE
) -> None:
    """Start a fire `offset` from the first learner of every round `since` ticks ago, in the learner's area or
    (`elsewhere`) in the next one. The learner looks at it."""
    state = env.batch.state
    position = np.asarray(state["positions"])[:, 0]
    area = np.asarray(state["area_index"])[:, 0]
    tick = int(env.batch.tick)
    centre = np.asarray(state["fire_center"]).copy()
    centre[:, 0, 0] = position + np.asarray(offset, np.float32)
    start = np.full(np.asarray(state["fire_start"]).shape, -1, np.int32)
    start[:, 0, 0] = tick - since
    areas = np.zeros(start.shape, np.int32)
    areas[:, 0, 0] = (area + 1) % len(env.batch.geometry.ids) if elsewhere else area
    state["fire_center"], state["fire_start"], state["fire_area"] = (jnp.asarray(v) for v in (centre, start, areas))
    state["fire_kind"] = jnp.full_like(state["fire_kind"], kind)
    yaw = float(np.arctan2(offset[1], offset[0]))
    own = env.batch.hook_state[0]
    own["perceived.view_yaw"] = np.array(own["perceived.view_yaw"])
    own["perceived.view_yaw"][:, 0] = yaw
    if "view" in state:
        view = np.asarray(state["view"]).copy()
        view[:, 0] = (np.degrees(yaw), 0.0)
        state["view"] = jnp.asarray(view)


def test_the_rows_are_absent_unless_switched_on_and_the_input_width_follows() -> None:
    off, on = _env(rows=False), _env()
    assert all(getattr(off.observation(), f) is None for f in FIELDS)
    assert flat_input(on.observation()).shape[-1] > flat_input(off.observation()).shape[-1]


def test_the_rows_are_all_zero_in_a_stage_without_fire() -> None:
    config = Level1Config(stage=LEVEL1[0].stage, learners=2, opponents_count=2, rounds=2, fire_rows=True)
    without = Level1Env(_region_map(), config, 3, explosive_tables=_tables()).observation()
    burning = _env().observation()
    for name in FIELDS:
        rows = np.asarray(getattr(without, name))
        assert not rows.any(), name
        assert rows.shape[2:] == np.asarray(getattr(burning, name)).shape[2:], name


def test_every_fire_row_has_a_perception_source() -> None:
    assert all(SOURCES[f] is Source.PERCEPTION for f in FIELDS)


def test_a_seen_fire_gives_its_place_relative_to_the_learner_and_its_age() -> None:
    env = _env()
    _light(env, (100.0, 0.0, 0.0), since=7)
    obs = env.observation()
    assert np.asarray(obs.flame_seen_known)[:, 0].tolist() == [[True, False]] * 2
    assert np.allclose(np.asarray(obs.flame_seen_position)[:, 0, 0], [100.0, 0.0, 0.0])
    assert np.allclose(np.asarray(obs.flame_seen_ago)[:, 0], [[0.0, 0.0]] * 2), "seen for the first time now"
    env.step(None)
    later = np.asarray(env.observation().flame_seen_ago)[:, 0, 0]
    assert (later > 0.0).all(), "the age counts from the first sight of this learner"
    assert np.asarray(obs.flame_seen_position)[:, 0, 1].tolist() == np.zeros((2, 3)).tolist(), "the empty slot is 0"


def test_a_fire_that_is_out_is_gone_from_the_rows() -> None:
    env = _env(lifetime=1.0)
    _light(env, (100.0, 0.0, 0.0), since=10)
    obs = env.observation()
    assert not np.asarray(obs.flame_seen_known).any()
    assert not np.asarray(obs.flame_heard_known).any()


def test_a_fire_the_learner_does_not_see_is_heard_with_noise_and_not_seen() -> None:
    env = _env(hidden=True)
    _light(env, (500.0, 0.0, 0.0), elsewhere=True)
    obs = env.observation()
    assert not np.asarray(obs.flame_seen_known)[:, 0].any()
    assert np.asarray(obs.flame_heard_known)[:, 0, 0].all()
    heard = np.asarray(obs.flame_heard_distance)[:, 0, 0]
    assert not np.allclose(heard, 500.0), "the distance carries noise"
    # The error at a quarter of the hearing range of 2,000 units is 14% of the distance (one standard deviation).
    assert np.all(np.abs(heard - 500.0) < 4 * 0.1375 * 500.0)


def test_a_fire_out_of_sight_and_out_of_hearing_never_appears() -> None:
    env = _env(hidden=True, sound_db=70.0)  # a 2000 unit hearing range
    _light(env, (5000.0, 0.0, 0.0), elsewhere=True)
    obs = env.observation()
    for field in FIELDS:
        assert not np.asarray(getattr(obs, field))[:, 0].any(), field


def test_a_quieter_fire_is_heard_from_less_far() -> None:
    loud, quiet = _env(hidden=True, sound_db=70.0), _env(hidden=True, sound_db=55.0)
    for env in (loud, quiet):
        _light(env, (1000.0, 0.0, 0.0), elsewhere=True)
    assert np.asarray(loud.observation().flame_heard_known)[:, 0, 0].all()
    assert not np.asarray(quiet.observation().flame_heard_known)[:, 0, 0].any()


def test_the_time_a_fire_has_left_never_reaches_the_observation() -> None:
    short, long = _env(lifetime=7.0), _env(lifetime=20.0)
    for env in (short, long):
        _light(env, (100.0, 0.0, 0.0), since=7)
    a, b = short.observation(), long.observation()
    for field in FIELDS:
        assert np.asarray(getattr(a, field)).tobytes() == np.asarray(getattr(b, field)).tobytes(), field


def test_two_fires_with_the_same_first_sight_read_the_same_whatever_their_start() -> None:
    early, late = _env(lifetime=20.0), _env(lifetime=20.0)
    _light(early, (100.0, 0.0, 0.0), since=8)
    _light(late, (100.0, 0.0, 0.0), since=1)
    a, b = early.observation(), late.observation()
    for field in FIELDS[:3]:
        assert np.asarray(getattr(a, field)).tobytes() == np.asarray(getattr(b, field)).tobytes(), field


def _cloud(env: Level1Env, offset: float, *, side: float = 0.0, ticks_up: int = 190) -> None:
    """A cloud, up for `ticks_up` more ticks, `offset` units in front of and `side` units beside the first learner of
    every round, on the floor where a smoke grenade lands. At the default it is at full size for the next 100 ticks."""
    state = env.batch.state
    centre = np.asarray(state["smoke_center"]).copy()
    centre[:, 0] = np.asarray(state["positions"])[:, 0] + np.array([offset, side, 0.0], np.float32)
    until = np.asarray(state["smoke_until"]).copy()
    until[:, 0] = int(env.batch.tick) + ticks_up
    state["smoke_center"], state["smoke_until"] = jnp.asarray(centre), jnp.asarray(until)


def _seen_share(env: Level1Env, samples: int = 80) -> float:
    """The share of `samples` ticks (in every round) at which the first learner first sees the fire. The memory of
    a seen fire is cleared each time, and the rounds get new sight keys, so every tick is a new first look (else a look
    holds for `mapgen.sim.sight.LOOK_SECONDS`)."""
    base, seen = int(env.batch.tick), []
    for i in range(samples):
        env.batch.tick = base + i
        put(env, f"fire.{LEARNER_TEAM}.tag", -1)
        env.batch.state["sight_key"] = round_keys(i, 0, len(env.batch.keys))
        seen.append(np.asarray(env.observation().flame_seen_known)[:, 0, 0])
    return float(np.mean(seen))


def _smoked(distance: float, *, offset: float, side: float = 0.0) -> Level1Env:
    env = _env(lifetime=1000.0, sound_db=70.0)
    _light(env, (distance, 0.0, 0.0))
    _cloud(env, offset, side=side)
    return env


@pytest.mark.parametrize(
    ("distance", "offset", "side", "chance"),
    [
        (300.0, 0.0, 200.0, 0.9),  # nearer than 400: no extrapolation
        (400.0, 100.0, 0.0, 0.9),
        (700.0, 200.0, 0.0, 0.7),  # straight line between the two points
        (1000.0, 300.0, 0.0, 0.5),
        (1500.0, 300.0, 0.0, 0.5),  # farther than 1,000: no extrapolation
    ],
)
def test_a_cloud_between_the_learner_and_the_fire_hides_it_by_the_range(
    distance: float, offset: float, side: float, chance: float
) -> None:
    assert _seen_share(_smoked(distance, offset=offset, side=side)) == pytest.approx(chance, abs=0.1)


def test_a_fire_with_no_smoke_is_seen_at_every_range() -> None:
    for distance in (400.0, 1000.0, 1500.0):
        env = _env(lifetime=1000.0)
        _light(env, (distance, 0.0, 0.0))
        assert _seen_share(env, 20) == 1.0


def test_smoke_hides_the_fire_the_same_way_on_every_run() -> None:
    first, second = _smoked(700.0, offset=200.0), _smoked(700.0, offset=200.0)
    assert _seen_share(first, 40) == _seen_share(second, 40)


def test_a_cloud_that_is_gone_hides_nothing() -> None:
    env = _env(lifetime=1000.0)
    _light(env, (1000.0, 0.0, 0.0))
    _cloud(env, 300.0, ticks_up=0)
    assert _seen_share(env, 100) == 1.0


def test_a_cloud_landed_on_the_fire_never_hides_it() -> None:
    env = _env(lifetime=1000.0)
    _light(env, (1000.0, 0.0, 0.0))
    _cloud(env, 1000.0)
    assert _seen_share(env, 100) == 1.0


def test_smoke_between_the_learner_and_the_fire_leaves_it_heard() -> None:
    env = _smoked(600.0, offset=150.0)
    assert np.asarray(env.observation().flame_heard_known)[:, 0, 0].all()


def test_a_learner_blinded_by_a_fresh_flash_does_not_see_the_fire() -> None:
    env = _env()
    _light(env, (100.0, 0.0, 0.0))
    state = env.batch.state
    peak = np.zeros(np.asarray(state["blind_peak"]).shape, np.float32)
    peak[:, 0] = 1.0
    state["blind_peak"] = jnp.asarray(peak)
    state["blind_from"] = jnp.full(peak.shape, int(env.batch.tick), jnp.int32)
    state["blind_ticks"] = jnp.full(peak.shape, 200, jnp.int32)
    assert not np.asarray(env.observation().flame_seen_known)[:, 0].any()


def test_the_heard_noise_of_a_fire_does_not_change_from_tick_to_tick() -> None:
    env = _env(hidden=True, lifetime=20.0)
    _light(env, (500.0, 0.0, 0.0), elsewhere=True)
    first = np.asarray(env.observation().flame_heard_bearing)[:, 0, 0]
    # Later, with nothing else moved, a policy must read the same error again, or it could average it away.
    env.batch.tick = int(env.batch.tick) + 3
    again = np.asarray(env.observation().flame_heard_bearing)[:, 0, 0]
    assert first.tobytes() == again.tobytes()
    assert np.all(first != 0.0)


def test_a_teammate_who_saw_the_fire_tells_a_learner_who_cannot() -> None:
    env = _env(lifetime=20.0, mates=True)
    _light(env, (100.0, 0.0, 0.0))
    state = env.batch.state
    peak = np.zeros(np.asarray(state["blind_peak"]).shape, np.float32)
    peak[:, 0] = 1.0
    state["blind_peak"] = jnp.asarray(peak)
    state["blind_from"] = jnp.full(peak.shape, int(env.batch.tick), jnp.int32)
    state["blind_ticks"] = jnp.full(peak.shape, 10_000, jnp.int32)
    assert not np.asarray(env.observation().flame_seen_known)[:, 0].any(), "nobody has called it out yet"
    for _ in range(ticks(SHARE_DELAY) + 1):
        env.step(None)
    assert np.asarray(env.observation().flame_seen_known)[:, 0, 0].any()


def test_a_dead_learner_sees_and_hears_nothing() -> None:
    env = _env()
    _light(env, (100.0, 0.0, 0.0))
    alive = np.array(env.batch.state["alive"])
    alive[:, 0] = False
    env.batch.state["alive"] = jnp.asarray(alive)
    obs = env.observation()
    for field in FIELDS:
        assert not np.asarray(getattr(obs, field))[:, 0].any(), field


def test_the_rows_are_the_same_bytes_twice() -> None:
    def run() -> bytes:
        env = _env(hidden=True)
        _light(env, (500.0, 0.0, 0.0), elsewhere=True)
        obs = env.observation()
        return b"".join(np.asarray(getattr(obs, f)).tobytes() for f in FIELDS)

    assert run() == run()


def test_a_fire_in_another_area_is_seen_when_that_area_sees_it() -> None:
    env = _env()
    _light(env, (500.0, 0.0, 0.0), elsewhere=True)
    assert np.asarray(env.observation().flame_seen_known)[:, 0, 0].all()


def _two_kinds(env: Level1Env) -> None:
    """A molotov that is short-lived (5 ticks) and quiet, an incendiary that is long-lived and loud."""
    base = {"radius": 240.0, "start_radius": 240.0, "spread_seconds": 1.0, "tick_seconds": 0.5, "damage": 10.0}
    assert env._explosives is not None
    env._explosives.fire_values = {
        "fire": FireValues(lifetime=0.5, sound_db=55.0, **base),
        "incendiary": FireValues(lifetime=20.0, sound_db=75.0, **base),
    }
    _burns_for(env, 0.5, 20.0)


@pytest.mark.parametrize(("kind", "present"), [(FIRE, False), (INCENDIARY, True)])
def test_each_fire_kind_burns_for_its_own_lifetime(kind: int, present: bool) -> None:
    env = _env()
    _two_kinds(env)
    _light(env, (100.0, 0.0, 0.0), since=7, kind=kind)
    assert bool(np.asarray(env.observation().flame_seen_known)[:, 0, 0].all()) is present


@pytest.mark.parametrize(("kind", "present"), [(FIRE, False), (INCENDIARY, True)])
def test_each_fire_kind_is_heard_at_its_own_sound_level(kind: int, present: bool) -> None:
    env = _env(hidden=True)
    _two_kinds(env)
    _light(env, (1000.0, 0.0, 0.0), elsewhere=True, kind=kind)
    assert bool(np.asarray(env.observation().flame_heard_known)[:, 0, 0].all()) is present


def _set_flames(env: Level1Env, until: list[int]) -> None:
    """Put flames on the first learner of every round, ending at the given ticks (-1: an empty place)."""
    flames = np.asarray(env.batch.state["flame_until"]).copy()
    flames[:, int(env._players[0]), : len(until)] = until
    env.batch.state["flame_until"] = jnp.asarray(flames)


def test_a_learner_reads_how_many_flames_burn_on_itself() -> None:
    env = _env()
    tick = int(env.batch.tick)
    assert np.asarray(env.observation().own_flames)[:, 0].tolist() == [0.0, 0.0]
    _set_flames(env, [tick + 5, tick + 9, tick, -1])
    obs = env.observation()
    assert np.asarray(obs.own_flames)[:, 0].tolist() == [2.0, 2.0], "an ended flame is not counted"


def test_the_own_flame_count_is_in_the_input_and_is_an_own_state_source() -> None:
    from mapgen.sim.observation_sources import Source as S  # noqa: PLC0415

    assert SOURCES["own_flames"] is S.OWN_STATE
    env = _env()
    plain = np.asarray(flat_input(env.observation()))
    _set_flames(env, [int(env.batch.tick) + 5] * 4)
    burning = np.asarray(flat_input(env.observation()))
    assert (burning != plain).sum() == 2, "one column changes, in each of the two rounds"


def test_the_own_flame_count_is_absent_without_the_rows() -> None:
    assert _env(rows=False).observation().own_flames is None
