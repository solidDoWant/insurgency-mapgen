"""The learner's gun in the level-0 environment: fire cycle, magazines, reloads and the bot's own round count."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.guns import Gun
from mapgen.sim.jaxguns import NONE
from mapgen.sim.level0env import Level0Config, Level0EnvError, reset, scripted_policy, step
from mapgen.sim.trainer import FEATURES, features

NO_ERROR = {
    "reaction_time": (0.0, 0.0),
    "aim_spread": (0.0, 0.0),
    "tracking_lag": (0.0, 0.0),
    "decision_noise": (0.0, 0.0),
}
# One round a step, five to a magazine and one spare; a reload takes one second.
FIVE = Gun(cycle=0.1, magazine=5, spares=1, chamber=False, tactical=1.0, empty=1.0)
STEPS = 80


def _config(guns: str, gun: Gun | None = FIVE, **extra: Any) -> Level0Config:
    return Level0Config(
        batch=8, episode_seconds=STEPS / 10, knob_ranges=NO_ERROR, guns=guns, gun=gun, map_seeds=1, **extra
    )


def _fire_every_step(obs: Any, key: Any) -> Any:
    # The scripted reference waits for its aim punch to settle; these tests need a round every step. With no order
    # nothing reloads by itself, so it asks for a reload once its own count says the gun is empty.
    action = scripted_policy(obs, key)
    empty = jnp.zeros_like(action.reload)
    if obs.ammo_estimate is not None:
        empty = (obs.ammo_estimate < 0.5) & ~jnp.asarray(obs.reloading, jnp.bool_)
    return action._replace(fire=jnp.ones_like(action.fire), reload=empty)


def _play(config: Level0Config, policy: Any = _fire_every_step) -> list[Any]:
    """The state before each step and the result of each step."""
    state, obs = reset(jax.random.key(3), config)
    played = []
    for k in range(STEPS):
        action = policy(obs, jax.random.key(k))
        result = step(state, action)
        played.append((state, result))
        state, obs = result.state, result.observation
    return played


def _clips(played: list[Any]) -> np.ndarray[Any, Any]:
    return np.stack([np.asarray(before.gun["clip"])[:, 0] for before, _ in played])


def _hits(played: list[Any]) -> np.ndarray[Any, Any]:
    return np.stack([np.asarray(result.info.hit) for _, result in played])


def test_a_stage_with_no_gun_carries_nothing_of_it() -> None:
    state, obs = reset(jax.random.key(0), Level0Config(batch=2, episode_seconds=1.0))
    assert state.gun is None
    assert obs.ammo_estimate is None
    assert obs.reloading is None
    assert obs.magazines is None


def test_a_gun_that_runs_dry_stops_hitting_until_it_is_reloaded() -> None:
    played = _play(_config("full"))
    clips, hits = _clips(played), _hits(played)
    busy = np.stack([np.asarray(before.gun["kind"])[:, 0] != NONE for before, _ in played])
    unable = (clips == 0) | busy
    assert unable.any()
    assert not (hits & unable).any()
    # The gun hits again once the reload has ended.
    after_dry = np.cumsum(unable, axis=0) > 0
    assert (hits & after_dry & ~unable).any()
    assert hits.any()


def test_the_bot_sees_its_own_count_and_never_the_true_one() -> None:
    played = _play(_config("full"))
    result = played[0][1]
    assert not hasattr(result.observation, "clip")
    for _, after in played:
        np.testing.assert_array_equal(
            np.asarray(after.observation.ammo_estimate), np.asarray(after.state.gun["estimate"])[:, 0]
        )
    # Five rounds in the gun and one shot a step: after two steps of fire the count is near three.
    first = np.asarray(played[1][1].observation.ammo_estimate)
    assert np.all(np.abs(first - 3.0) < 1.0)
    assert np.asarray(result.observation.magazines).tolist() == [1] * 8


def test_a_reload_the_bot_asks_for_fills_the_gun_after_the_reload_time() -> None:
    config = _config("full")
    state, obs = reset(jax.random.key(3), config)
    kinds, clips = [], []
    for k in range(25):
        base = _fire_every_step(obs, jax.random.key(k))
        firing = k < 2
        action = base._replace(fire=base.fire & firing, reload=base.reload | (k >= 2))
        result = step(state, action)
        state, obs = result.state, result.observation
        kinds.append(int(state.gun["kind"][0, 0]))
        clips.append(int(state.gun["clip"][0, 0]))
    assert clips[1] == 3
    assert kinds[2] != NONE
    assert clips[2] == 3
    # The tactical reload takes one second: ten steps later the magazine is in.
    assert kinds[11] != NONE
    assert kinds[13] == NONE
    assert clips[13] == 5


def test_aim_mode_follows_the_fire_cycle_with_unlimited_rounds() -> None:
    slow = Gun(cycle=0.2, magazine=5, spares=0, chamber=False, tactical=1.0, empty=1.0)
    played = _play(_config("aim", slow))
    shots = np.stack([np.asarray(result.state.gun["shots"])[:, 0] for _, result in played])
    assert shots.sum(axis=0).max() <= STEPS // 2 + 1
    assert shots.sum(axis=0).min() >= STEPS // 2 - 1
    assert shots.sum(axis=0).min() > 5
    assert (np.stack([np.asarray(r.observation.reloading) for _, r in played]) == 0).all()
    hits = _hits(played)
    assert hits.any()
    assert not (hits & (shots == 0)).any()


def test_a_gun_run_twice_gives_the_same_bytes() -> None:
    def digest() -> bytes:
        played = _play(_config("full"))
        return b"".join(np.asarray(x).tobytes() for _, r in played for x in jax.tree.leaves(r.state.gun))

    assert digest() == digest()


@pytest.mark.parametrize(
    "kwargs", [{"guns": "burst"}, {"guns": "aim", "dt": 0.05}, {"guns": "aim", "weapon": "weapon_nothing"}]
)
def test_a_gun_configuration_the_environment_cannot_play_is_refused(kwargs: dict[str, Any]) -> None:
    with pytest.raises(Level0EnvError):
        Level0Config(batch=2, gun=None, **kwargs)


def test_the_shot_wait_reads_zero_when_ready_and_the_reload_time_while_reloading() -> None:
    played = _play(_config("full"))
    waits = np.stack([np.asarray(r.observation.shot_wait) for _, r in played])
    reloading = np.stack([np.asarray(r.observation.reloading) for _, r in played])
    assert (waits >= 0.0).all()
    assert reloading.any()
    # A one-second reload never leaves more than a second to wait; a gun that is ready and idle waits 0.
    assert waits.max() <= 1.0 + 1e-4
    assert (waits[reloading] > 0.0).all()
    assert (waits == 0.0).any()


def test_a_gun_stage_feeds_its_state_to_the_network_input_and_no_gun_feeds_zeros() -> None:
    played = _play(_config("full"))
    obs = played[-1][1].observation
    wide, narrow = features(obs, True), features(obs)
    assert np.array_equal(np.asarray(wide[..., : narrow.shape[-1]]), np.asarray(narrow))
    gun = np.asarray(wide[..., FEATURES + 7 :])
    assert gun.shape[-1] == 5
    assert np.allclose(gun[..., 0], np.asarray(obs.ammo_estimate) / 30.0)
    assert np.array_equal(gun[..., 1], np.asarray(obs.reloading).astype(np.float32))
    assert np.array_equal(gun[..., 4], np.asarray(obs.recoil_settled).astype(np.float32))
    bare = reset(jax.random.key(0), Level0Config(batch=2, episode_seconds=1.0))[1]
    assert (np.asarray(features(bare, True)[..., FEATURES + 7 :]) == jnp.zeros(5)).all()
