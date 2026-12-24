"""A sound plays once: who hears it, and from where, is decided in the tick it is made, as for gunfire."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosive_use import FRAG, GONE_OFF, PENDING, WAITING
from mapgen.sim.fireperception import RECENT_SECONDS
from mapgen.sim.level1env import LEARNER_TEAM, Level1Env, Observation
from tests.sim.blasts_by_steps import BlastSteps
from tests.sim.test_level1env import _config, _goto, _no_habits, _region_map, _tables
from tests.sim.test_live_grenades import _facing, _offset, _own, _set_state, _stand, _throw
from tests.sim.test_round_perception import LAUNCHER, _round

SPOT = np.array([10000.0, 0.0, 0.0])
MAKER = 2
WALKER, STAYER = 0, 1
RECENT_TICKS = 50


def _env(*, voices: bool = True) -> Level1Env:
    stage = LEVEL1[1].stage
    features = replace(stage.features, explosives=replace(stage.features.explosives, launcher=True))
    config = replace(
        _config(1, live_grenades=True, voice_lines=voices),
        stage=replace(stage, features=features),
        episode_seconds=20.0,
    )
    return Level1Env(
        _region_map(),
        config,
        3,
        explosive_tables=_tables(),
        record_blast_damage=True,
        episode=_no_habits(config, 3),
    )


def _tick(env: Level1Env, ticks: int = 1) -> Observation:
    """Let `ticks` ticks pass in which nobody moves by itself, recorded as the ticks of a step are."""
    for _ in range(ticks):
        env.batch.tick += 1
        env._record()
    return env.observation()


def _landing(env: Level1Env) -> np.ndarray[Any, Any]:
    return _throw(env, thrower=MAKER, target=0, fuse_left=200)


def _firing(env: Level1Env) -> np.ndarray[Any, Any]:
    _round(env, shooter=MAKER, origin=SPOT, stop=_offset(SPOT, 0.0, 90000.0), fired_ago=0, flight=200)
    return SPOT


def _impact(env: Level1Env) -> np.ndarray[Any, Any]:
    # Fired 90,000 units away, so nobody here hears the firing.
    _round(env, shooter=MAKER, origin=_offset(SPOT, 0.0, 90000.0), stop=SPOT, fired_ago=10, flight=10)
    return SPOT


def _shout(env: Level1Env) -> np.ndarray[Any, Any]:
    _stand(env, MAKER, SPOT, 0.0, 0)
    _set_state(env, "reloading", {MAKER: True})
    return SPOT


# Each sound, and the distances inside and outside its hearing range: 4,000 units at 90 dB, 9,000 at 140 dB and 1,000
# for the close voice.
SOUNDS: dict[str, tuple[Callable[[Level1Env], np.ndarray[Any, Any]], float, float]] = {
    "landing": (_landing, 3900.0, 4500.0),
    "launcher firing": (_firing, 8900.0, 9500.0),
    "launcher impact": (_impact, 8900.0, 9500.0),
    "shout": (_shout, 950.0, 1050.0),
}
every_sound = pytest.mark.parametrize("sound", SOUNDS)


def _made(sound: str, *, walker_at: float) -> tuple[Level1Env, np.ndarray[Any, Any]]:
    """`sound` is made in this tick; the walker stands `walker_at` units from it and the other learner inside its
    range, both with their backs to it."""
    env = _env()
    _tick(env)
    make, near, _ = SOUNDS[sound]
    spot = make(env)
    _stand(env, WALKER, _offset(spot, walker_at), 0.0, 0)
    _stand(env, STAYER, _offset(spot, near), 0.0, 0)
    env._record()
    return env, spot


def _known(obs: Observation, agent: int) -> list[int]:
    """The heard rows of `agent` in each round."""
    count: list[int] = np.asarray(obs.grenade_heard_known)[:, agent].sum(axis=-1).tolist()
    return count


def _place(obs: Observation, agent: int) -> bytes:
    return b"".join(
        np.asarray(getattr(obs, f))[:, agent].tobytes()
        for f in ("grenade_heard_known", "grenade_heard_bearing", "grenade_heard_distance")
    )


@every_sound
def test_a_listener_who_walks_into_range_after_the_sound_gets_no_row(sound: str) -> None:
    _, near, outside = SOUNDS[sound]
    env, spot = _made(sound, walker_at=outside)
    assert _known(env.observation(), STAYER) == [1, 1]
    _stand(env, WALKER, _offset(spot, near), 0.0, 0)
    for _ in range(4):
        obs = _tick(env, 10)
        assert _known(obs, WALKER) == [0, 0]
        assert _known(obs, STAYER) == [1, 1]


@every_sound
def test_a_listener_who_was_dead_at_the_sound_gets_no_row_after_the_respawn(sound: str) -> None:
    near = SOUNDS[sound][1]
    env = _env()
    _tick(env)
    spot = SOUNDS[sound][0](env)
    for agent in (WALKER, STAYER):
        _stand(env, agent, _offset(spot, near), 0.0, 0)
    _set_state(env, "alive", {WALKER: False})
    env._record()
    _set_state(env, "alive", {WALKER: True})
    obs = _tick(env, 10)
    assert _known(obs, WALKER) == [0, 0]
    assert _known(obs, STAYER) == [1, 1]


@every_sound
def test_the_row_of_a_listener_who_walks_on_changes_only_in_its_age(sound: str) -> None:
    near, outside = SOUNDS[sound][1:]
    env, spot = _made(sound, walker_at=near)
    first = env.observation()
    assert _known(first, WALKER) == [1, 1]
    for passed, at in enumerate((_offset(spot, 0.0, near / 2), _offset(spot, -near), _offset(spot, outside * 3)), 1):
        _stand(env, WALKER, at, 0.0, 0)
        obs = _tick(env, 10)
        assert _place(obs, WALKER) == _place(first, WALKER)
        np.testing.assert_allclose(np.asarray(obs.grenade_heard_ago)[:, WALKER, 0], passed * 10 * TICK, atol=1e-6)


@every_sound
def test_a_row_ends_after_the_recent_window(sound: str) -> None:
    assert round(RECENT_SECONDS / TICK) == RECENT_TICKS
    env, _ = _made(sound, walker_at=SOUNDS[sound][1])
    assert _known(_tick(env, RECENT_TICKS), WALKER) == [1, 1]
    assert _known(_tick(env), WALKER) == [0, 0]


def test_the_bearing_and_distance_are_from_where_the_listener_stood() -> None:
    env, _ = _made("landing", walker_at=2000.0)
    _stand(env, WALKER, _offset(SPOT, 50000.0, 50000.0), 0.0, 0)
    obs = _tick(env, 5)
    # The sound came from the -x side. Half way out in the range, the errors stay well under these bounds.
    assert np.abs(np.abs(np.asarray(obs.grenade_heard_bearing)[:, WALKER, 0]) - 180.0).max() < 90.0
    assert np.abs(np.asarray(obs.grenade_heard_distance)[:, WALKER, 0] - 2000.0).max() < 1900.0


def test_a_second_landing_from_the_same_thrower_leaves_the_first_row_in_place() -> None:
    env, _ = _made("landing", walker_at=3000.0)  # too far for the voice of the thrower
    first = env.observation()
    _tick(env, 30)
    _throw(env, thrower=MAKER, target=0, fuse_left=200)
    env._record()
    obs = env.observation()
    assert _known(obs, WALKER) == [2, 2]
    np.testing.assert_allclose(np.asarray(obs.grenade_heard_ago)[:, WALKER, :2], [[0.0, 3.0]] * 2, atol=1e-6)
    for field in ("grenade_heard_bearing", "grenade_heard_distance"):
        now, then = np.asarray(getattr(obs, field)), np.asarray(getattr(first, field))
        np.testing.assert_array_equal(now[:, WALKER, 1], then[:, WALKER, 0])


def _order(env: Level1Env, kind: int) -> None:
    """The maker throws or fires `kind` at area 0 in the next tick, by the rules of the explosives hook."""
    own = _own(env)
    slot = own["command_agent"].shape[1] - env.batch.team.shape[0] + MAKER
    for key, value in (
        ("command_tick", int(env.batch.tick) + 1),
        ("command_kind", kind),
        ("command_agent", MAKER),
        ("command_target", 0),
        ("command_state", WAITING),
    ):
        leaf = np.array(own[key])
        leaf[:, slot] = value
        own[key] = leaf
    count = np.array(own["count"])
    count[:, MAKER, kind] = 1
    own["count"] = count


@pytest.mark.parametrize("kind", [FRAG, LAUNCHER])
def test_a_throw_and_a_shot_played_by_the_simulator_are_heard_in_their_tick_and_stay_as_they_were(kind: int) -> None:
    env = _env(voices=False)  # the maker's own shout would hide a landing that nobody heard
    # A frag is cooked to go off as it lands, so its maker holds it for about five seconds: nobody may die before that.
    env.batch.state["health"] = np.full_like(np.asarray(env.batch.state["health"]), 1e6)
    _order(env, kind)
    own_slot = _own(env)["command_agent"].shape[1] - env.batch.team.shape[0] + MAKER
    heard: list[tuple[int, Observation]] = []
    for _ in range(60 if kind == FRAG else 20):
        env.step(_goto(env, max(a.id for a in env.sim_map.areas)))
        obs = env.observation()
        if _known(obs, WALKER)[0]:
            heard.append((int(env.batch.tick), obs))
    own = _own(env)
    assert int(np.asarray(own["command_state"])[0, own_slot]) in (PENDING, GONE_OFF)
    made = int(np.asarray(own["release" if kind == FRAG else "command_tick"])[0, own_slot])
    if kind == FRAG:  # the throw makes no sound of its own: the frag is heard as it lands
        made += round(float(np.asarray(own["land_air"])[0, own_slot]) / TICK)
    # The premise: the listener was alive and moved while the row was there.
    where, bearings = set(), set()
    for tick, obs in heard:
        ago = np.asarray(obs.grenade_heard_ago)[0, WALKER]
        row = int(np.argmin(np.abs(ago - (tick - made) * TICK)))
        assert ago[row] == pytest.approx((tick - made) * TICK, abs=1e-5)
        where.add(np.asarray(obs.position)[0, WALKER].tobytes())
        bearings.add(np.asarray(obs.grenade_heard_bearing)[0, WALKER, row].tobytes())
    assert heard[0][0] == made
    assert len(where) > 1
    assert len(bearings) == 1


def test_the_blast_diagnostics_do_not_count_a_landing_the_bot_was_out_of_range_of() -> None:
    def perceived(at: float) -> Any:
        env = _env()
        _tick(env)
        spot = _throw(env, thrower=MAKER, target=0, fuse_left=200)
        _stand(env, STAYER, _offset(spot, 9000.0), 0.0, 0)
        _stand(env, 3, _offset(spot, 9000.0, 500.0), 0.0, 0)
        _stand(env, MAKER, _offset(spot, 9000.0, 900.0), 0.0, 0)
        _stand(env, WALKER, _offset(spot, at), 0.0, 0)
        env._record()
        # Before the blast the bot has come close, with its back to the grenade.
        _facing(env, WALKER, spot, area=0, back=-30.0)
        _tick(env, 10)
        blasts = BlastSteps(env, LEARNER_TEAM)
        blasts.decide()
        return (np.asarray(blasts.watch.first)[:, WALKER] <= int(env.batch.tick)).any(axis=-1).tolist()

    assert perceived(4500.0) == [False, False]
    assert perceived(3900.0) == [True, True]
