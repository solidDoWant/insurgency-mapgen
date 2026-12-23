"""A launcher round is seen in flight, its firing and impact are heard, and the aim point is never shown."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosive_use import GONE_OFF, KINDS, PENDING
from mapgen.sim.fireperception import hearing_range
from mapgen.sim.grenadeperception import DUD_DB, IMPACT_DB, LAUNCHER_DB
from mapgen.sim.hullfield import build_field
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.jaxmotor import STAND_EYE_HEIGHT
from mapgen.sim.launcher_flight import round_values
from mapgen.sim.level1env import Level1Env, Observation
from mapgen.sim.sightfield import grid_of
from tests.sim.hearing_by_hand import round_events
from tests.sim.items_by_hand import grenade_tables
from tests.sim.support import BACKENDS
from tests.sim.test_hull_clip import _box_mesh
from tests.sim.test_launcher_flight import _fired
from tests.sim.test_level1env import _config, _region_map, _tables
from tests.sim.test_live_grenades import _facing, _listen, _offset, _stand

LAUNCHER = KINDS.index("launcher")


def _look(env: Level1Env) -> Observation:
    """What the bots see after the tick has been recorded, which is when they take in what lies there."""
    env._hear()
    return env.observation()


def _env() -> Level1Env:
    features = replace(LEVEL1[1].stage.features, explosives=replace(LEVEL1[1].stage.features.explosives, launcher=True))
    config = replace(_config(1, live_grenades=True), stage=replace(LEVEL1[1].stage, features=features))
    return Level1Env(_region_map(), config, 3, explosive_tables=_tables())


def _hook(env: Level1Env) -> JaxExplosives:
    for hook in env.batch.hooks:
        if isinstance(hook, JaxExplosives):
            return hook
    raise AssertionError("no explosives hook")


def _hook_state(env: Level1Env) -> dict[str, Any]:
    for hook, own in zip(env.batch.hooks, env.batch.hook_state, strict=True):
        if isinstance(hook, JaxExplosives):
            state: dict[str, Any] = own
            return state
    raise AssertionError("no explosives hook")


def _round(
    env: Level1Env,
    *,
    shooter: int,
    origin: Any,
    stop: Any,
    fired_ago: int,
    flight: int,
    area: int = 0,
    armed: bool = True,
) -> None:
    """Put a round of `shooter` in a command slot: fired `fired_ago` ticks ago, on a flight of `flight` ticks."""
    own = _hook_state(env)
    tick = int(env.batch.tick)
    slot = own["command_agent"].shape[1] - env.batch.team.shape[0] + shooter
    landed = fired_ago >= flight
    for key, value in (
        ("command_tick", tick - fired_ago),
        ("command_kind", LAUNCHER),
        ("command_agent", shooter),
        ("command_target", area),
        ("command_state", GONE_OFF if landed else PENDING),
        ("blast_tick", tick - fired_ago + flight),
        ("launch_origin", np.asarray(origin, np.float32)),
        ("launch_point", np.asarray(stop, np.float32)),
        ("launch_armed", armed),
    ):
        own[key][:, slot] = value


@pytest.mark.parametrize("backend", BACKENDS)
def test_both_cores_keep_the_same_round_state(backend: str) -> None:
    batch, hook = _fired(backend, 6)
    from tests.sim.test_explosive_use import _own  # noqa: PLC0415

    own = _own(backend, batch, hook)
    assert int(own["command_tick"][0]) == 2
    assert int(own["blast_tick"][0]) > 2
    origin, point = np.asarray(own["launch_origin"][0]), np.asarray(own["launch_point"][0])
    # The muzzle is the shooter's eye over its feet, and the round stops further down the corridor.
    assert origin[2] == pytest.approx(np.asarray(batch.positions)[0, 0, 2] + STAND_EYE_HEIGHT, abs=1e-3)
    assert point[0] > origin[0] + 300.0


def test_a_round_in_flight_in_view_shows_where_it_is_now_and_not_its_aim_point() -> None:
    env = _env()
    spot = np.asarray(_hook_tables(env)["centers"])[0]
    origin, stop = _offset(spot, 0.0), _offset(spot, 400.0)
    _round(env, shooter=2, origin=origin, stop=stop, fired_ago=5, flight=10, area=0)
    _facing(env, 0, _offset(spot, 200.0), area=0, back=100.0)
    obs = _look(env)
    assert np.asarray(obs.grenade_known)[:, 0, 0].all()
    assert np.asarray(obs.grenade_kind)[0, 0, 0] == LAUNCHER
    # Half way along its line, seen from 100 units behind the half way point of that line.
    np.testing.assert_allclose(np.asarray(obs.grenade_position)[:, 0, 0], [[100.0, 0.0, 0.0]] * 2, atol=1e-3)
    np.testing.assert_allclose(np.asarray(obs.grenade_first_ago)[:, 0, 0], 5 * TICK, atol=1e-6)


def test_a_round_behind_the_bot_is_not_seen() -> None:
    env = _env()
    spot = np.asarray(_hook_tables(env)["centers"])[0]
    _round(env, shooter=2, origin=spot, stop=_offset(spot, 400.0), fired_ago=5, flight=10)
    _stand(env, 0, _offset(spot, 600.0, 0.0), 0.0, 0)  # past the round, looking away from it
    assert not np.asarray(_look(env).grenade_known)[:, 0].any()


def test_the_firing_is_heard_by_everyone_but_the_shooter_inside_its_range() -> None:
    env = _env()
    spot = np.asarray(_hook_tables(env)["centers"])[0]
    reach = float(hearing_range(LAUNCHER_DB["rocket_rpg7"]))
    _round(env, shooter=0, origin=spot, stop=_offset(spot, 400.0), fired_ago=2, flight=10)
    _stand(env, 0, _offset(spot, 0.0), 0.0, 0)
    _stand(env, 1, _offset(spot, -500.0), 180.0, 0)  # behind it, heard but not seen
    _listen(env, 2)
    obs = _look(env)
    assert not np.asarray(obs.grenade_heard_known)[:, 0].any()
    known = np.asarray(obs.grenade_heard_known)[:, 1]
    assert known[:, 0].all()
    np.testing.assert_allclose(np.asarray(obs.grenade_heard_ago)[:, 1, 0], 2 * TICK, atol=1e-6)
    assert reach > 500.0


def test_the_firing_is_not_heard_past_its_range() -> None:
    env = _env()
    spot = np.asarray(_hook_tables(env)["centers"])[0]
    reach = float(hearing_range(LAUNCHER_DB["rocket_rpg7"]))
    _round(env, shooter=2, origin=spot, stop=_offset(spot, 400.0), fired_ago=2, flight=10)
    _stand(env, 0, _offset(spot, -(reach + 1.0)), 180.0, 0)
    _stand(env, 1, _offset(spot, -(reach - 1.0)), 180.0, 0)
    _listen(env, 2)
    obs = _look(env)
    assert not np.asarray(obs.grenade_heard_known)[:, 0].any()
    assert np.asarray(obs.grenade_heard_known)[:, 1, 0].all()


def test_the_impact_is_heard_and_seen_where_it_is_and_the_shooter_hears_it_too() -> None:
    env = _env()
    spot = np.asarray(_hook_tables(env)["centers"])[0]
    stop = _offset(spot, 400.0)
    _round(env, shooter=0, origin=spot, stop=stop, fired_ago=12, flight=10)  # stopped 2 ticks ago
    _stand(env, 0, _offset(spot, 0.0), 0.0, 0)
    _listen(env, 12)
    obs = _look(env)
    assert np.asarray(obs.grenade_heard_known)[:, 0, 0].all()
    np.testing.assert_allclose(np.asarray(obs.grenade_heard_ago)[:, 0, 0], 2 * TICK, atol=1e-6)
    # About 400 units away: the heard distance carries its noise (a few percent at this range).
    assert np.all(np.abs(np.asarray(obs.grenade_heard_distance)[:, 0, 0] - 400.0) < 120.0)
    assert np.asarray(obs.grenade_known)[:, 0, 0].all()
    np.testing.assert_allclose(np.asarray(obs.grenade_position)[:, 0, 0], [[400.0, 0.0, 0.0]] * 2, atol=1e-3)


# A rocket impact was filmed: clearly visible for 6 s (60 ticks of 0.1 s).
@pytest.mark.parametrize(("since", "seen"), [(59, True), (60, False)])
def test_a_rocket_impact_stays_in_sight_for_six_seconds_and_no_longer(since: int, seen: bool) -> None:
    env = _env()
    spot = np.asarray(_hook_tables(env)["centers"])[0]
    _round(env, shooter=0, origin=spot, stop=_offset(spot, 400.0), fired_ago=10 + since, flight=10)
    _stand(env, 0, _offset(spot, 0.0), 0.0, 0)
    assert bool(np.asarray(_look(env).grenade_known)[:, 0, 0].all()) is seen


def test_a_dud_is_heard_at_its_own_level_and_never_seen() -> None:
    env = _env()
    spot = np.asarray(_hook_tables(env)["centers"])[0]
    # Past the dud's range but inside an armed impact's: only an armed round's impact reaches the listener.
    gap = float(hearing_range(DUD_DB)) + 100.0
    assert gap < float(hearing_range(IMPACT_DB))
    for armed in (True, False):
        env = _env()
        _round(env, shooter=2, origin=spot, stop=_offset(spot, 400.0), fired_ago=12, flight=10, armed=armed)
        _stand(env, 0, _offset(spot, 400.0 - gap), 0.0, 0)  # the impact is `gap` units ahead
        _listen(env, 12)
        obs = _look(env)
        heard = np.asarray(obs.grenade_heard_ago)[:, 0, np.asarray(obs.grenade_heard_known)[0, 0]]
        assert bool((np.abs(heard - 2 * TICK) < 1e-6).any()) is armed
        assert not np.asarray(obs.grenade_known)[:, 0].any() or armed


def _wall(env: Level1Env, spot: Any, ahead: float, height: float) -> None:
    """The world is a flat floor at `spot`, with a wall across the +x line `ahead` units from it."""
    x, y, z = (float(v) for v in spot)
    boxes: list[tuple[float, ...]] = [(x - 700.0, y - 300.0, z - 20.0, x + 700.0, y + 300.0, z)]
    boxes.append((x + ahead, y - 200.0, z, x + ahead + 20.0, y + 200.0, z + height))
    around = np.array([x - 600.0, y - 200.0, x + 600.0, y + 200.0])
    env.batch._sight_grid = grid_of(build_field(_box_mesh(boxes), around, (z - 100.0, z + 256.0)))


def test_a_round_in_flight_is_seen_where_it_is_not_where_it_stops() -> None:
    # A low wall before the round hides it. The eye sees over that wall to the place where the round will stop.
    env = _env()
    spot = np.asarray(_hook_tables(env)["centers"])[0]
    stop = _offset(spot, 500.0)
    _round(env, shooter=3, origin=_offset(spot, -200.0), stop=stop, fired_ago=5, flight=10, area=2)
    _facing(env, 0, _offset(spot, 150.0), area=1, back=662.0)
    _wall(env, spot, 100.0, 16.0)
    clear = env.batch.eyes_to_floor(np.broadcast_to(stop, (env.config.rounds, 1, 3)))
    assert clear is not None
    assert clear[:, 0].all()
    assert not np.asarray(_look(env).grenade_known)[:, 0].any()


def test_a_round_in_flight_before_a_wall_is_seen_though_the_wall_hides_where_it_stops() -> None:
    env = _env()
    spot = np.asarray(_hook_tables(env)["centers"])[0]
    stop = _offset(spot, 500.0)
    _round(env, shooter=3, origin=_offset(spot, -200.0), stop=stop, fired_ago=5, flight=10, area=2)
    _facing(env, 0, _offset(spot, 150.0), area=1, back=662.0)
    _wall(env, spot, 300.0, 100.0)
    clear = env.batch.eyes_to_floor(np.broadcast_to(stop, (env.config.rounds, 1, 3)))
    assert clear is not None
    assert not clear[:, 0].any()
    assert np.asarray(_look(env).grenade_known)[:, 0, 0].all()


def _hook_tables(env: Level1Env) -> dict[str, Any]:
    hook = env._grenade_hook()[0]
    return {**grenade_tables(hook), "centers": np.asarray(hook._centers)}


def test_the_rows_are_the_same_bytes_in_two_runs() -> None:
    def run() -> bytes:
        env = _env()
        spot = np.asarray(_hook_tables(env)["centers"])[0]
        _round(env, shooter=2, origin=spot, stop=_offset(spot, 400.0), fired_ago=3, flight=10)
        _facing(env, 0, _offset(spot, 150.0), area=0)
        _listen(env, 3)
        obs = _look(env)
        return b"".join(np.asarray(getattr(obs, f)).tobytes() for f in obs._fields if f.startswith("grenade_"))

    assert run() == run()


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_round_state_keeps_where_the_round_stopped_and_never_the_aim_point(backend: str) -> None:
    from tests.sim.test_explosive_use import _own  # noqa: PLC0415

    # Aimed at area 6, behind a wall after area 3: the state names the area where it stopped.
    own = _own(backend, *_fired(backend, 6, sight=3))
    assert int(own["command_target"][0]) == 3
    assert float(own["launch_point"][0][0]) < 400.0


@pytest.mark.parametrize(
    ("entity", "db"),
    [
        ("rocket_rpg7", 140.0),
        ("rocket_at4", 140.0),
        ("grenade_m203_he", 90.0),
        ("grenade_gp25_he", 90.0),
        ("grenade_m79", 90.0),
        ("grenade_rifle_enfield", 90.0),
    ],
)
def test_each_launcher_has_its_measured_firing_level(entity: str, db: float) -> None:
    assert LAUNCHER_DB[entity] == db


def _events(armed: bool, since: int, impact_seen: float, dud_seen: float) -> Any:
    shape = (1, 1)
    return round_events(
        is_round=np.ones(shape, bool),
        state=np.full(shape, GONE_OFF),
        fired_tick=np.zeros(shape, np.int64),
        impact_tick=np.full(shape, 5),
        origin=np.zeros((1, 1, 3)),
        stop=np.full((1, 1, 3), 100.0),
        armed=np.full(shape, armed),
        tick=5 + since,
        pending=PENDING,
        gone_off=GONE_OFF,
        impact_seen_seconds=impact_seen,
        dud_seen_seconds=dud_seen,
    )


@pytest.mark.parametrize(("since", "seen"), [(79, True), (80, False)])
def test_a_40mm_impact_is_seen_for_the_particle_lifetime_of_eight_seconds(since: int, seen: bool) -> None:
    table = round_values("grenade_m203_he")
    assert table.impact_seen_seconds == 8.0
    ev = _events(True, since, table.impact_seen_seconds, table.dud_seen_seconds)
    assert bool(ev.impact_live[0, 0]) is seen


@pytest.mark.parametrize(("since", "seen"), [(19, True), (20, False)])
def test_a_dud_has_no_explosion_and_its_round_is_seen_for_two_seconds(since: int, seen: bool) -> None:
    table = round_values("grenade_m203_he")
    ev = _events(False, since, table.impact_seen_seconds, table.dud_seen_seconds)
    assert bool(ev.impact_live[0, 0]) is seen
    assert float(ev.impact_db[0, 0]) == DUD_DB


def test_the_seen_time_follows_the_round_type_not_one_global_value() -> None:
    rocket, forty = round_values("rocket_rpg7"), round_values("grenade_m203_he")
    assert (rocket.impact_seen_seconds, forty.impact_seen_seconds) == (6.0, 8.0)
    assert (rocket.dud_seen_seconds, forty.dud_seen_seconds) == (0.0, 2.0)


def test_the_armed_impact_is_140_and_a_dud_is_80_decibels() -> None:
    assert IMPACT_DB == 140.0
    assert DUD_DB == 80.0


@pytest.mark.parametrize(("db", "radius"), [(80.0, 3000.0), (90.0, 4000.0), (140.0, 9000.0)])
def test_the_hearing_radius_is_100_times_the_decibels_over_50(db: float, radius: float) -> None:
    assert float(hearing_range(db)) == radius


@pytest.mark.parametrize(("entity", "db"), [("rocket_rpg7", 140.0), ("grenade_m203_he", 90.0)])
def test_the_firing_is_heard_at_the_level_of_the_launcher_the_environment_plays(entity: str, db: float) -> None:
    reach = float(hearing_range(db))
    other = float(hearing_range(230.0 - db))  # the other launcher's range: 4000 for 90 dB, 9000 for 140 dB
    assert other != reach
    for distance, heard in ((reach - 1.0, True), (reach + 1.0, False)):
        env = _env()
        _hook(env).launcher_entity = entity
        env.__dict__.pop("_hearing_rules")  # worked out at the start, from the launcher of the stage
        spot = np.asarray(_hook_tables(env)["centers"])[0]
        _round(env, shooter=2, origin=spot, stop=_offset(spot, 400.0), fired_ago=2, flight=10)
        _stand(env, 0, _offset(spot, -distance), 180.0, 0)
        _listen(env, 2)
        known = np.asarray(_look(env).grenade_heard_known)[:, 0]
        assert bool(known[:, 0].all()) == heard
