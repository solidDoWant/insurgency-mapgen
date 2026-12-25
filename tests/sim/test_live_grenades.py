"""Level 1 sees the live grenades a player would: in sight, heard landings and teammates' callouts."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from mapgen.sim import grenadeperception, level1hearing, level1known, level1sight
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import C4, EYE_HEIGHT, FLASH, FRAG, GONE_OFF, PENDING
from mapgen.sim.fireperception import RECENT_SECONDS, hearing_range
from mapgen.sim.hullfield import build_field
from mapgen.sim.jaxexplosives import LYING, JaxExplosives
from mapgen.sim.level1env import Level1Env, Level1EnvError, Observation
from mapgen.sim.level1hearing import GRENADE_LOOK_STREAM, LAUNCHER_LOOK_STREAM
from mapgen.sim.level1learned import flat_input
from mapgen.sim.settings import Concealment, Darkness, PositionNoise
from mapgen.sim.sightfield import grid_of
from mapgen.sim.teamchannels import CHANNELS
from mapgen.sim.weaponlights import CONE_FULL, FLASHLIGHT
from tests.sim.test_hull_clip import _box_mesh
from tests.sim.test_level1env import _config, _no_habits, _region_map, _tables

SECOND = round(1 / TICK)


# Smoke that our bots never see through, to test that smoke hides a grenade: by default they partly see into it.
THICK_SMOKE = PositionNoise(near=0.0, per_range=0.0, concealment=Concealment(miss_per_depth=1.0))


def _look(env: Level1Env) -> Observation:
    """What the bots see after the tick has been recorded, which is when they take in what lies there."""
    env._hear()
    return env.observation()


def _env(**kw: Any) -> Level1Env:
    config = _config(1, live_grenades=True, **kw)
    return Level1Env(_region_map(), config, 3, explosive_tables=_tables(), episode=_no_habits(config, 3))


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
    # Its flight took no time: it left the hand in the tick it landed.
    for key, value in (("land_release", tick - landed_ago), ("land_air", 0.0), ("land_point", centre)):
        own[key] = np.array(own[key])
        own[key][:, slot] = value
    return centre


def _listen(env: Level1Env, ago: int) -> None:
    """The sounds of the last `ago` ticks are made while every bot stands where it stands now."""
    now = int(env.batch.tick)
    for tick in range(now - ago, now + 1):
        env.batch.tick = tick
        env._hear()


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
    obs = _look(env)
    assert np.asarray(obs.grenade_known)[:, 0].tolist() == [[True] + [False] * 7] * 2
    np.testing.assert_allclose(np.asarray(obs.grenade_position)[:, 0, 0], [[100.0, 0.0, 0.0]] * 2, atol=1e-3)
    # The bot did not see it land: its times are those of its own sight.
    np.testing.assert_allclose(np.asarray(obs.grenade_first_ago)[:, 0, 0], 0.0)
    assert np.asarray(obs.grenade_kind)[0, 0].tolist() == [FLASH] + [-1] * 7


def test_the_fuse_time_left_changes_no_observed_field() -> None:
    near, far = _env(), _env()
    for env, fuse in ((near, 12), (far, 38)):
        spot = _throw(env, thrower=2, target=0, landed_ago=2, fuse_left=fuse)
        _facing(env, 0, spot, area=0)
        _facing(env, 1, spot, area=0, yaw=90.0)
    assert _view(_look(near)) == _view(_look(far))
    assert np.asarray(_look(near).grenade_known).any()


def test_a_grenade_outside_the_view_and_the_hearing_range_never_appears() -> None:
    env = _env()
    spot = _throw(env, thrower=2, target=0, landed_ago=5)
    reach = float(hearing_range(grenadeperception.LANDING_DB))
    _stand(env, 0, _offset(spot, reach + 1.0, 0.0), 0.0, 0)  # beyond hearing, looking away
    _stand(env, 1, _offset(spot, reach + 1.0, 50.0), 0.0, 0)
    _listen(env, 5)
    obs = _look(env)
    assert not np.asarray(obs.grenade_known)[:, :2].any()
    assert not np.asarray(obs.grenade_heard_known)[:, :2].any()
    assert not np.asarray(obs.ally_saw_grenade).any()


def test_a_landing_behind_the_bot_is_heard_but_not_seen() -> None:
    env = _env()
    spot = _throw(env, thrower=2, target=0, landed_ago=3)
    _stand(env, 0, _offset(spot, -500.0, 0.0), 180.0, 0)  # the grenade is behind, 500 units away
    _listen(env, 3)
    obs = _look(env)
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
        _listen(env, ago)
    assert np.asarray(fresh.observation().grenade_heard_known)[:, 1, 0].all()
    assert not np.asarray(fresh.observation().grenade_heard_known)[:, 0].any()  # the thrower
    assert not np.asarray(old.observation().grenade_heard_known)[:, 1].any()


def test_a_grenade_that_has_gone_off_is_no_longer_seen() -> None:
    env = _env()
    spot = _throw(env, thrower=2, target=0, landed_ago=30, fuse_left=0)
    _facing(env, 0, spot, area=0)
    assert not np.asarray(_look(env).grenade_known).any()


def _callouts(env: Level1Env, steps: int) -> list[tuple[float, bool]]:
    """Per step: the game time and whether learner 0 heard learner 1 call out in every round."""
    out = []
    for _ in range(steps):
        env.step(None)
        out.append((env.time, bool(np.asarray(_look(env).ally_saw_grenade)[:, 0, 1].all())))
    return out


def test_a_teammates_callout_arrives_after_the_share_delay() -> None:
    env = _env(low_light=None)  # in the dark a bot can miss the grenade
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
        _listen(env, 4)
        out = b""
        for _ in range(3):
            env.step(None)
            out += _view(_look(env))
        return out

    assert run() == run()


def test_the_fields_are_absent_with_the_switch_off_and_the_input_grows_by_the_new_columns_with_it_on() -> None:
    off = Level1Env(_region_map(), _config(1), 3, explosive_tables=_tables()).observation()
    on = _env().observation()
    assert off.grenade_known is None
    assert off.ally_saw_grenade is None
    slots, seen = grenadeperception.SLOTS, level1known.ROWS
    learners = np.asarray(on.alive).shape[1]
    # The last column is how deaf the bot is.
    added = seen * (3 + 4 + 1 + len(level1known.VALUES)) + 4 * slots + learners + 1
    assert flat_input(on).shape[-1] - flat_input(off).shape[-1] == added


def test_live_grenades_need_a_stage_with_explosives() -> None:
    with pytest.raises(Level1EnvError):
        Level1Env(_region_map(), _config(1, live_grenades=True), 3, explosive_tables=None)


def _put(env: Level1Env, key: str, leaf: Any) -> None:
    old = env.batch.state[key]
    env.batch.state[key] = leaf if isinstance(old, np.ndarray) else type(old)(leaf)


def _cloud(env: Level1Env, observer: int, spot: Any, slot: int = 0) -> None:
    """A smoke cloud halfway between the observer's eye and `spot`, up for a long time."""
    state, tick = env.batch.state, int(env.batch.tick)
    eye = np.asarray(state["positions"])[0, observer].copy()
    eye[2] = np.asarray(state["eye_z"])[0, observer] + EYE_HEIGHT
    centre, until = np.array(state["smoke_center"]), np.array(state["smoke_until"])
    centre[:, slot], until[:, slot] = (eye + np.asarray(spot, np.float32)) / 2, tick + 1000
    _put(env, "smoke_center", centre)
    _put(env, "smoke_until", until)


@pytest.mark.parametrize("wall", [False, True])
def test_a_wall_on_the_eye_line_hides_a_grenade_in_an_area_in_sight(wall: bool) -> None:
    env = _env()
    spot = _throw(env, thrower=2, target=0)
    _facing(env, 0, spot, area=0)
    x, y, z = (float(v) for v in spot)
    boxes: list[tuple[float, ...]] = [(x - 300.0, y - 300.0, z - 20.0, x + 300.0, y + 300.0, z)]
    if wall:
        boxes.append((x - 60.0, y - 100.0, z, x - 40.0, y + 100.0, z + 120.0))
    around = np.array([x - 200.0, y - 200.0, x + 200.0, y + 200.0])
    env.batch._sight_grid = grid_of(build_field(_box_mesh(boxes), around, (z - 100.0, z + 256.0)))
    assert bool(np.asarray(_look(env).grenade_known)[0, 0].any()) is not wall


def test_a_smoke_cloud_between_the_bot_and_a_grenade_hides_it() -> None:
    clear, smoked = _env(position_noise=THICK_SMOKE), _env(position_noise=THICK_SMOKE)
    for env in (clear, smoked):
        spot = _throw(env, thrower=2, target=0, landed_ago=2)
        _facing(env, 0, spot, area=0, back=300.0)
    _cloud(smoked, 0, spot)
    assert np.asarray(_look(clear).grenade_known)[:, 0, 0].all()
    assert not np.asarray(_look(smoked).grenade_known)[:, 0].any()


def test_a_level_1_round_plays_a_smoke_that_is_gone_after_25_seconds() -> None:
    assert _env().batch.smoke_life_ticks * TICK == pytest.approx(25.0)


def test_nobody_calls_out_a_grenade_that_smoke_hides_from_every_teammate() -> None:
    env = _env(position_noise=THICK_SMOKE)
    spot = _throw(env, thrower=2, target=0)  # midway between the learners
    centre, until = np.array(env.batch.state["smoke_center"]), np.array(env.batch.state["smoke_until"])
    centre[:, 0], until[:, 0] = spot, int(env.batch.tick) + 1000  # the cloud sits on the grenade
    _put(env, "smoke_center", centre)
    _put(env, "smoke_until", until)
    assert not any(heard for _, heard in _callouts(env, 12))
    open_air = _env(position_noise=THICK_SMOKE)
    _throw(open_air, thrower=2, target=0)
    assert any(heard for _, heard in _callouts(open_air, 12))  # the same world without the cloud


def test_a_fully_blinded_bot_sees_no_grenade() -> None:
    sighted, blind = _env(), _env()
    for env in (sighted, blind):
        spot = _throw(env, thrower=2, target=0, landed_ago=2)
        _facing(env, 0, spot, area=0)
    tick = int(blind.batch.tick)
    for key, value in (("blind_peak", 1.0), ("blind_from", tick), ("blind_ticks", 1000)):
        leaf = np.array(blind.batch.state[key])
        leaf[:, 0] = value
        _put(blind, key, leaf)
    assert np.asarray(_look(sighted).grenade_known)[:, 0, 0].all()
    assert not np.asarray(_look(blind).grenade_known)[:, 0].any()


def test_a_grenade_dropped_by_a_dead_holder_lies_where_the_holder_fell_from_the_drop() -> None:
    env = _env()
    env.batch.tick = 50
    spot = _throw(env, thrower=2, target=0, fuse_left=30)  # a 40 tick fuse, so dropped 10 ticks ago
    own = _own(env)
    local = np.zeros(own["command_kind"].shape, bool)
    local[:, own["command_agent"].shape[1] - env.batch.team.shape[0] + 2] = True
    own["local"] = local
    own["drop_tick"] = np.where(local, int(env.batch.tick) - 10, -1).astype(np.int32)
    fell = _offset(spot, 0.0, 40.0).astype(np.float32)
    own["drop_at"] = np.where(local[..., None], fell, np.asarray(own["drop_at"]))
    own["drop_area"] = np.where(local, 0, np.asarray(own["drop_area"]))
    _set_state(env, "alive", {2: False})
    _set_state(env, "positions", {2: fell})
    _facing(env, 0, spot, area=0)
    obs = _look(env)
    assert np.asarray(obs.grenade_known)[:, 0, 0].all()
    np.testing.assert_allclose(np.asarray(obs.grenade_position)[:, 0, 0], [[100.0, 40.0, 0.0]] * 2, atol=1e-3)
    np.testing.assert_allclose(np.asarray(obs.grenade_first_ago)[:, 0, 0], 0.0)


def _in_hand_grenade_of_a_dead_holder(env: Level1Env, *, fuse_left: int, drop_ago: int | None) -> np.ndarray[Any, Any]:
    """A cooked grenade in the hand of agent 2, who is dead; `drop_ago` ticks ago the hook dropped it (None: it
    never did, the holder died of the blast itself)."""
    env.batch.tick = 50
    spot = _throw(env, thrower=2, target=0, fuse_left=fuse_left, landed_ago=20)
    own = _own(env)
    slot = own["command_agent"].shape[1] - env.batch.team.shape[0] + 2
    local = np.zeros(own["command_kind"].shape, bool)
    local[:, slot] = True
    own["local"] = local
    drop = np.full(own["command_kind"].shape, -1, np.int32)
    if drop_ago is not None:
        drop[:, slot] = int(env.batch.tick) - drop_ago
    own["drop_tick"] = drop
    own["release"] = np.full(own["command_kind"].shape, int(env.batch.tick) + 50, np.int32)
    _set_state(env, "alive", {2: False})
    _set_state(env, "positions", {2: _offset(spot, 0.0, 40.0).astype(np.float32)})
    _facing(env, 0, spot, area=0)
    return spot


def test_a_dropped_in_hand_grenade_shows_the_time_since_it_was_seen_whatever_fuse_is_left() -> None:
    ages = []
    for fuse_left in (15, 35):
        env = _env()
        _in_hand_grenade_of_a_dead_holder(env, fuse_left=fuse_left, drop_ago=6)
        obs = _look(env)
        assert np.asarray(obs.grenade_known)[:, 0, 0].all()
        ages.append(np.asarray(obs.grenade_first_ago)[:, 0, 0])
    np.testing.assert_allclose(ages[0], 0.0)
    np.testing.assert_array_equal(ages[0], ages[1])


def test_a_holder_killed_by_its_own_in_hand_grenade_leaves_no_landing_to_see_or_hear() -> None:
    env = _env()
    spot = _in_hand_grenade_of_a_dead_holder(env, fuse_left=0, drop_ago=None)
    _stand(env, 1, _offset(spot, -500.0), 180.0, 0)
    _listen(env, 20)
    obs = _look(env)
    assert not np.asarray(obs.grenade_known)[:, 0].any()
    assert not np.asarray(obs.grenade_heard_distance)[:, 1].any()


def test_two_landings_from_one_thrower_are_heard_with_their_own_errors() -> None:
    def heard(landed_ago: int) -> Any:
        env = _env()
        spot = _throw(env, thrower=2, target=0, landed_ago=landed_ago)
        _stand(env, 0, _offset(spot, -1500.0), 180.0, 0)
        _listen(env, landed_ago)
        obs = _look(env)
        return np.asarray(obs.grenade_heard_bearing)[0, 0, 0], np.asarray(obs.grenade_heard_distance)[0, 0, 0]

    first, second = heard(3), heard(4)
    assert first == heard(3)  # the same landing keeps its error
    assert first != second  # another landing of the same thrower, in the same slot, gets its own


def test_the_kind_and_thrower_of_an_unseen_grenade_change_neither_the_heard_rows_nor_the_callouts() -> None:
    def view(kind: int, thrower: int) -> bytes:
        env = _env()
        spot = _throw(env, thrower=thrower, target=0, kind=kind, landed_ago=3)
        _stand(env, 0, _offset(spot, -500.0), 180.0, 0)  # behind the bot: heard, not seen
        _listen(env, 3)
        obs = _look(env)
        assert np.asarray(obs.grenade_heard_known)[:, 0, 0].all()
        fields = [f for f in obs._fields if f.startswith("grenade_heard") or f == "ally_saw_grenade"]
        return b"".join(np.asarray(getattr(obs, f))[:, 0].tobytes() for f in fields)

    assert view(FRAG, 2) == view(FLASH, 3)


def _charge(env: Level1Env, owner: int, spot: Any, area: int) -> None:
    own = _own(env)
    for key, value in (("charge_state", LYING), ("charge_at", spot), ("charge_area", area)):
        own[key][:, owner] = value


def _charge_env() -> Level1Env:
    config = _config(1, live_grenades=True)
    features = replace(config.stage.features, explosives=replace(config.stage.features.explosives, c4=True))
    config = replace(config, stage=replace(config.stage, features=features))
    return Level1Env(_region_map(), config, 3, explosive_tables=_tables())


@pytest.mark.parametrize("owner", [1, 2])
def test_a_lying_charge_of_either_team_is_seen_like_a_grenade_with_no_age(owner: int) -> None:
    env = _charge_env()
    spot = np.asarray(next(h for h in env.batch.hooks if isinstance(h, JaxExplosives))._centers)[0]
    _charge(env, owner, spot, 0)
    _facing(env, 0, spot, area=0)
    obs = _look(env)
    assert np.asarray(obs.grenade_known)[:, 0].tolist() == [[True] + [False] * 7] * 2
    np.testing.assert_allclose(np.asarray(obs.grenade_position)[:, 0, 0], [[100.0, 0.0, 0.0]] * 2, atol=1e-3)
    assert np.asarray(obs.grenade_kind)[0, 0].tolist() == [C4] + [-1] * 7
    assert np.asarray(obs.grenade_first_ago)[:, 0, 0].tolist() == [0.0, 0.0]
    env.batch.tick += 1
    _stand(env, 0, _offset(spot, -100.0), 180.0, 0)
    assert not np.asarray(_look(env).grenade_in_view)[:, 0].any(), "it lies behind the bot"


def test_a_teammate_calls_out_a_lying_charge() -> None:
    env = _env(low_light=None)  # in the dark a bot can miss the charge
    # The learners shoot its owner, whose death would take the charge away.
    env.batch.state["health"] = np.full_like(np.asarray(env.batch.state["health"]), 1e6)
    spot = np.asarray(next(h for h in env.batch.hooks if isinstance(h, JaxExplosives))._centers)[3]
    _charge(env, 2, spot, 3)  # in front of both learners
    assert any(heard for _, heard in _callouts(env, 12))


def _in_light(light: float, miss: float = 1.0) -> Level1Env:
    """Two rounds in areas of this light, where a target in total darkness is missed with the chance `miss`."""
    areas = tuple(replace(a, light=light) for a in _region_map().areas)
    config = _charge_env().config
    config = replace(config, low_light=Darkness(miss_dark=miss))
    sim_map = replace(_region_map(), areas=areas)
    env = Level1Env(sim_map, config, 3, explosive_tables=_tables(), episode=_no_habits(config, 3))
    env.batch.state["low_light_strength"] = np.ones_like(np.asarray(env.batch.state["low_light_strength"]))
    return env


def _chance_with_flashlight(yaw: float) -> float:
    """The chance that a bot with a lit flashlight makes out a thing 160 units ahead of it when it looks to `yaw`."""
    env = _in_light(1e-3)
    spot = np.asarray(next(h for h in env.batch.hooks if isinstance(h, JaxExplosives))._centers)[0]
    # Nearer, the thing on the floor is below the cone of a level lamp.
    _stand(env, 0, _offset(spot, -160.0), yaw, 0)
    if "view" in env.batch.state:
        _set_state(env, "view", {0: (yaw, 0.0)})
    _set_state(env, "siderail_on", {0: True})
    _set_state(env, "siderail_kind", {0: FLASHLIGHT})
    dark = env.batch.low_light
    assert dark is not None
    where = np.broadcast_to(spot, (2, 1, 3)).astype(np.float32)
    chance = level1sight.chance_in_the_dark(env._onlookers(), where, np.full((2, 1), 1e-3, np.float32), dark)
    return float(chance[0, 0, 0])


@pytest.mark.parametrize("thing", ["grenade", "charge"])
def test_a_thing_that_lies_in_the_dark_is_missed_unless_a_flashlight_or_night_vision_shows_it(thing: str) -> None:
    def seen(light: float, **state: Any) -> bool:
        env = _in_light(light)
        spot = np.asarray(next(h for h in env.batch.hooks if isinstance(h, JaxExplosives))._centers)[0]
        if thing == "grenade":
            _throw(env, thrower=2, target=0)
        else:
            _charge(env, 2, spot, 0)
        _facing(env, 0, spot, area=0)
        for key, value in state.items():
            _set_state(env, key, {0: value})
        known = np.asarray(_look(env).grenade_known)[:, 0].any(axis=-1)
        assert known.all() == known.any()
        return bool(known.all())

    # Hardly any light: a map where no area has light plays no darkness.
    dark = 1e-3
    assert seen(300.0)
    assert not seen(dark)
    assert seen(dark, night_vision_order=True, night_vision_gear=True)
    # The own flashlight gives most of the full light there.
    assert _chance_with_flashlight(0.0) == pytest.approx(CONE_FULL / np.hypot(160.0, EYE_HEIGHT), abs=0.01)
    assert _chance_with_flashlight(120.0) < 0.01, "the lamp shines the other way"


def test_a_round_in_flight_is_as_easy_to_see_in_the_dark() -> None:
    env = _in_light(1e-3)
    where, area = np.zeros((2, 1, 3), np.float32), np.zeros((2, 1), np.int32)
    world = {"where": where, "target": area, "live": np.ones((2, 1), bool)}
    _facing(env, 0, where[0, 0], area=0)

    def seen(stream: int) -> Any:
        return level1hearing.seen_in(
            env._hearing_rules,
            env._hearing_tables(),
            world,
            core=env._core_heard(),
            who=env._onlookers(),
            stream=stream,
            tick=int(env.batch.tick),
        )

    assert np.asarray(seen(LAUNCHER_LOOK_STREAM))[:, 0].all()
    assert not np.asarray(seen(GRENADE_LOOK_STREAM))[:, 0].any()
