"""Level 1 sees the live grenades a player would: in sight, heard landings and teammates' callouts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mapgen.sim import grenadeperception
from mapgen.sim.core import TICK
from mapgen.sim.explosive_use import FLASH, FRAG, GONE_OFF, PENDING
from mapgen.sim.fireperception import RECENT_SECONDS, hearing_range
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.level1env import Level1Env, Level1EnvError, Observation
from mapgen.sim.level1learned import flat_input
from mapgen.sim.teamchannels import CHANNELS
from tests.sim.test_level1env import _config, _region_map, _tables

SECOND = round(1 / TICK)


def _env(**kw: Any) -> Level1Env:
    return Level1Env(_region_map(), _config(1, live_grenades=True, **kw), 3, explosive_tables=_tables())


def _own(env: Level1Env) -> dict[str, Any]:
    for hook, own in zip(env.batch.hooks, env.batch.hook_state, strict=True):
        if isinstance(hook, JaxExplosives):
            state: dict[str, Any] = own
            return state
    raise AssertionError("no explosives hook")


def _set_state(env: Level1Env, key: str, rows: dict[int, Any]) -> None:
    leaf = np.array(env.batch.state[key])
    for agent, value in rows.items():
        leaf[:, agent] = value
    env.batch.state[key] = (
        type(env.batch.state[key])(leaf) if not isinstance(env.batch.state[key], np.ndarray) else leaf
    )


def _stand(env: Level1Env, agent: int, at: Any, yaw: float, area: int) -> None:
    """Put `agent` at `at`, in area index `area`, looking along `yaw` degrees."""
    _set_state(env, "positions", {agent: np.asarray(at, np.float32)})
    _set_state(env, "area_index", {agent: area})
    view = np.array(env.batch.hook_state[0]["perceived.view_yaw"])
    view[:, agent] = np.radians(yaw)
    env.batch.hook_state[0]["perceived.view_yaw"] = view


def _throw(
    env: Level1Env, *, thrower: int, target: int, kind: int = FRAG, landed_ago: int = 0, fuse_left: int = 40
) -> np.ndarray[Any, Any]:
    """Put a grenade of `thrower` on area index `target` that landed `landed_ago` ticks ago and goes off in
    `fuse_left` ticks; returns where it lies."""
    own = _own(env)
    tick = int(env.batch.tick)
    slot = own["command_agent"].shape[1] - env.batch.team.shape[0] + thrower
    state = GONE_OFF if fuse_left <= 0 else PENDING
    for key, value in (
        ("command_tick", tick - landed_ago),
        ("command_kind", kind),
        ("command_agent", thrower),
        ("command_target", target),
        ("command_state", state),
        ("blast_tick", tick + fuse_left),
    ):
        own[key][:, slot] = value
    hook = next(h for h in env.batch.hooks if isinstance(h, JaxExplosives))
    centre: np.ndarray[Any, Any] = np.asarray(hook._centers)[target]
    return centre


def _offset(spot: Any, dx: float, dy: float = 0.0) -> np.ndarray[Any, Any]:
    moved: np.ndarray[Any, Any] = np.asarray(spot, np.float64) + np.array([dx, dy, 0.0])
    return moved


def _view(obs: Observation) -> bytes:
    fields = [f for f in obs._fields if f.startswith("grenade_") or f == "ally_saw_grenade"]
    return b"".join(np.asarray(getattr(obs, f)).tobytes() for f in fields)


def _facing(env: Level1Env, agent: int, spot: Any, area: int, *, yaw: float = 0.0, back: float = 100.0) -> None:
    """`agent` stands `back` units behind `spot` on the -yaw side, looking at it."""
    direction = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0.0])
    _stand(env, agent, np.asarray(spot) - back * direction, yaw, area)


def test_a_live_grenade_in_view_shows_its_place_kind_and_age_but_nothing_of_its_fuse() -> None:
    env = _env()
    spot = _throw(env, thrower=2, target=0, kind=FLASH, landed_ago=15)
    _facing(env, 0, spot, area=0)
    obs = env.observation()
    assert np.asarray(obs.grenade_known)[:, 0].tolist() == [[True, False, False, False]] * 2
    np.testing.assert_allclose(np.asarray(obs.grenade_position)[:, 0, 0], [[100.0, 0.0, 0.0]] * 2, atol=1e-3)
    np.testing.assert_allclose(np.asarray(obs.grenade_landed_ago)[:, 0, 0], 1.5, atol=1e-6)
    assert np.asarray(obs.grenade_kind)[0, 0].tolist() == [FLASH, -1, -1, -1]


def test_the_fuse_time_left_changes_no_observed_field() -> None:
    near, far = _env(), _env()
    for env, fuse in ((near, 12), (far, 38)):
        spot = _throw(env, thrower=2, target=0, landed_ago=2, fuse_left=fuse)
        _facing(env, 0, spot, area=0)
        _facing(env, 1, spot, area=0, yaw=90.0)
    assert _view(near.observation()) == _view(far.observation())
    assert np.asarray(near.observation().grenade_known).any()


def test_a_grenade_outside_the_view_and_the_hearing_range_never_appears() -> None:
    env = _env()
    spot = _throw(env, thrower=2, target=0, landed_ago=5)
    reach = float(hearing_range(grenadeperception.LANDING_DB))
    _stand(env, 0, _offset(spot, reach + 1.0, 0.0), 0.0, 0)  # beyond hearing, looking away
    _stand(env, 1, _offset(spot, reach + 1.0, 50.0), 0.0, 0)
    obs = env.observation()
    assert not np.asarray(obs.grenade_known)[:, :2].any()
    assert not np.asarray(obs.grenade_heard_known)[:, :2].any()
    assert not np.asarray(obs.ally_saw_grenade).any()


def test_a_landing_behind_the_bot_is_heard_but_not_seen() -> None:
    env = _env()
    spot = _throw(env, thrower=2, target=0, landed_ago=3)
    _stand(env, 0, _offset(spot, -500.0, 0.0), 180.0, 0)  # the grenade is behind, 500 units away
    obs = env.observation()
    assert not np.asarray(obs.grenade_known)[:, 0].any()
    known = np.asarray(obs.grenade_heard_known)[:, 0]
    assert known[:, 0].all()
    assert not known[:, 1:].any()
    np.testing.assert_allclose(np.asarray(obs.grenade_heard_ago)[:, 0, 0], 0.3, atol=1e-6)
    assert np.abs(np.asarray(obs.grenade_heard_distance)[:, 0, 0] - 500.0).max() < 500.0 * 0.4 * 4
    assert np.asarray(obs.grenade_heard_distance)[:, 0, 1:].max() == 0.0


def test_a_landing_is_heard_for_the_recent_window_only_and_never_by_its_thrower() -> None:
    old, fresh = _env(), _env()
    edge = round(RECENT_SECONDS * SECOND)
    for env, ago in ((old, edge + 1), (fresh, edge)):
        spot = _throw(env, thrower=0, target=0, landed_ago=ago, fuse_left=0)
        _stand(env, 1, _offset(spot, -500.0, 0.0), 180.0, 0)
    assert np.asarray(fresh.observation().grenade_heard_known)[:, 1, 0].all()
    assert not np.asarray(fresh.observation().grenade_heard_known)[:, 0].any()  # the thrower
    assert not np.asarray(old.observation().grenade_heard_known)[:, 1].any()


def test_a_grenade_that_has_gone_off_is_no_longer_seen() -> None:
    env = _env()
    spot = _throw(env, thrower=2, target=0, landed_ago=30, fuse_left=0)
    _facing(env, 0, spot, area=0)
    assert not np.asarray(env.observation().grenade_known).any()


def _callouts(env: Level1Env, steps: int) -> list[tuple[float, bool]]:
    """Per step: the game time and whether learner 0 heard learner 1 call out in every round."""
    out = []
    for _ in range(steps):
        env.step(None)
        out.append((env.time, bool(np.asarray(env.observation().ally_saw_grenade)[:, 0, 1].all())))
    return out


def test_a_teammates_callout_arrives_after_the_share_delay() -> None:
    env = _env()
    _throw(env, thrower=2, target=3)  # in front of both learners
    called = _callouts(env, 12)
    first = min(t for t, heard in called if heard)
    assert first >= CHANNELS.sighting_delay + 0.1 - 1e-6  # seen at the first step, told one share delay later
    assert not any(heard for t, heard in called if t < first)


def test_no_callout_comes_for_a_grenade_nobody_saw() -> None:
    env = _env()
    _throw(env, thrower=2, target=3, landed_ago=30, fuse_left=0)  # gone off before anyone could see it
    assert not any(heard for _, heard in _callouts(env, 12))


def test_the_observation_is_the_same_bytes_in_two_runs() -> None:
    def run() -> bytes:
        env = _env()
        spot = _throw(env, thrower=2, target=0, landed_ago=4)
        _facing(env, 0, spot, area=0)
        _stand(env, 1, _offset(spot, -700.0, 0.0), 180.0, 0)
        out = b""
        for _ in range(3):
            env.step(None)
            out += _view(env.observation())
        return out

    assert run() == run()


def test_the_fields_are_absent_with_the_switch_off_and_the_input_grows_by_the_new_columns_with_it_on() -> None:
    off = Level1Env(_region_map(), _config(1), 3, explosive_tables=_tables()).observation()
    on = _env().observation()
    assert off.grenade_known is None
    assert off.ally_saw_grenade is None
    slots = grenadeperception.SLOTS
    learners = np.asarray(on.alive).shape[1]
    added = slots * 3 + slots + slots + slots * 4 + 4 * slots + learners
    assert flat_input(on).shape[-1] - flat_input(off).shape[-1] == added


def test_live_grenades_need_a_stage_with_explosives() -> None:
    with pytest.raises(Level1EnvError):
        Level1Env(_region_map(), _config(1, live_grenades=True), 3, explosive_tables=None)
