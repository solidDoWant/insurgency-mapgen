"""The level-0 target's health: the learner's hits take damage, and a kill ends the target's part of the episode."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from mapgen.sim import bullet_damage, level0env
from mapgen.sim.guns import Gun
from mapgen.sim.level0env import Level0Config, reset, scripted_policy, step

NO_ERROR = {
    "reaction_time": (0.0, 0.0),
    "aim_spread": (0.0, 0.0),
    "tracking_lag": (0.0, 0.0),
    "decision_noise": (0.0, 0.0),
}
# One round a step and a deep magazine, so that the clip never runs dry before a kill.
GUN = Gun(cycle=0.1, magazine=30, spares=2, chamber=False, tactical=1.0, empty=1.0)
STEPS = 80


def _config(health: bool, gun: Gun = GUN, **extra: Any) -> Level0Config:
    return Level0Config(
        batch=8,
        episode_seconds=STEPS / 10,
        knob_ranges=NO_ERROR,
        guns="full",
        gun=gun,
        map_seeds=1,
        target_health=health,
        **extra,
    )


def _play(config: Level0Config) -> list[Any]:
    state, obs = reset(jax.random.key(3), config)
    played = []
    for k in range(STEPS):
        result = step(state, scripted_policy(obs, jax.random.key(k)))
        played.append((state, result))
        state, obs = result.state, result.observation
    return played


def test_a_stage_with_the_switch_off_carries_no_health() -> None:
    state, obs = reset(jax.random.key(0), _config(False))
    assert state.target_health is None
    assert state.hit_model is None
    assert not hasattr(obs, "target_health")


def test_a_target_starts_with_a_players_health_and_loses_the_damage_of_each_hit() -> None:
    state, _ = reset(jax.random.key(3), _config(True))
    assert np.asarray(state.target_health).tolist() == [bullet_damage.FULL_HEALTH] * 8
    played = _play(_config(True))
    health = np.stack([np.asarray(r.state.target_health) for _, r in played])
    hits = np.stack([np.asarray(r.info.hit) for _, r in played])
    assert hits.any()
    assert (np.diff(health, axis=0) <= 0).all()
    drop = np.diff(np.vstack([np.full((1, 8), bullet_damage.FULL_HEALTH), health]), axis=0) < 0
    # Health falls only on the steps of a hit, and it falls on some of them.
    assert drop.any()
    assert not (drop & ~hits).any()


def test_a_kill_ends_the_targets_part_of_the_episode() -> None:
    played = _play(_config(True))
    health = np.stack([np.asarray(r.state.target_health) for _, r in played])
    dead = np.cumsum(health <= 0.0, axis=0) > 0
    assert dead.any()
    hits = np.stack([np.asarray(r.info.hit) for _, r in played])
    in_sight = np.stack([np.asarray(r.info.in_sight) for _, r in played])
    has_target = np.stack([np.asarray(r.state.has_target) for _, r in played])
    after = np.vstack([np.zeros((1, 8), bool), dead[:-1]])
    assert not (hits & after).any()
    assert not (in_sight & after).any()
    assert not (has_target & dead).any()
    assert has_target[~dead].all()


def test_a_perfect_shooter_stops_firing_after_the_kill_so_it_reloads_in_sight_less() -> None:
    # One spare: the gun runs dry for good after ten rounds, and a dry gun with the target in sight is bad timing.
    # A dead target is no longer in sight, so the shooter with health on spends less time dry in sight.
    def late_bad_reloads(health: bool) -> float:
        played = _play(_config(health, Gun(cycle=0.1, magazine=5, spares=1, chamber=False, tactical=1.0, empty=1.0)))
        bad = np.stack([np.asarray(r.info.bad_reload) for _, r in played])
        return float(bad[40:].sum())

    assert late_bad_reloads(False) > 0
    assert late_bad_reloads(True) < late_bad_reloads(False)


def test_a_config_with_another_gun_override_gets_its_own_compiled_reset() -> None:
    # The first reset compiles for the deep magazine; the second config differs only in a one-round magazine.
    deep, shallow = (
        _config(False),
        _config(False, Gun(cycle=0.1, magazine=1, spares=0, chamber=False, tactical=1.0, empty=1.0)),
    )
    reset(jax.random.key(3), deep)
    reset(jax.random.key(3), shallow)
    assert level0env.program_key(deep) != level0env.program_key(shallow)
