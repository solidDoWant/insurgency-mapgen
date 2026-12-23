"""A share of level-0 episodes play a launcher in place of the rifle, and the exam reports launcher diagnostics."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam, level0guns, ranges, shootexam
from mapgen.sim.launchers import load_table
from mapgen.sim.level0env import (
    Level0Config,
    Level0EnvError,
    launcher_rates,
    launcher_scores,
    reset,
    rollout,
    scripted_policy,
    step,
)

NO_ERROR = {
    "reaction_time": (0.0, 0.0),
    "aim_spread": (0.0, 0.0),
    "tracking_lag": (0.0, 0.0),
    "decision_noise": (0.0, 0.0),
}
ROWS = ("weapon_m203_he+underbarrel_m203_he", "weapon_rpg7")
BATCH = 64
STEPS = 60


def _config(share: float = 0.25, **extra: Any) -> Level0Config:
    return Level0Config(
        batch=BATCH,
        episode_seconds=STEPS / 10,
        knob_ranges=NO_ERROR,
        guns="full",
        launcher_mix=ROWS,
        launcher_share=share,
        map_seeds=1,
        **extra,
    )


DRAWS = 4096


def _off_the_share(pick: np.ndarray, share: float) -> list[int]:
    """The catalogue indices (0: the rifle) whose part of the draws is over 4 standard errors from what `share` of
    launcher episodes, drawn evenly over the rows, gives."""
    wanted = [1 - share] + [share / len(ROWS)] * len(ROWS)
    return [i for i, p in enumerate(wanted) if abs((pick == i).mean() - p) > 4 * (p * (1 - p) / len(pick)) ** 0.5]


def test_the_share_of_launcher_episodes_follows_the_config() -> None:
    config = _config(0.25)
    rifle = level0guns.learner_gun(config.weapon, config.gun)

    def drawn(share: float) -> np.ndarray:
        return np.asarray(level0guns.mixed(rifle, ROWS, share, jax.random.key(1), DRAWS)[2])

    assert _off_the_share(drawn(config.launcher_share), 0.25) == []
    assert _off_the_share(drawn(0.15), 0.25)  # a wrong share shows
    # The config's share reaches the episodes: both rows are played, and none without a share.
    state, _ = reset(jax.random.key(1), config)
    kind = np.asarray(state.launcher_kind)
    assert set(kind[kind > 0]) == {1, 2}
    none, _ = reset(jax.random.key(1), _config(0.0))
    assert not (np.asarray(none.launcher_kind) > 0).any()
    every, _ = reset(jax.random.key(1), _config(1.0))
    assert (np.asarray(every.launcher_kind) > 0).all()


def test_a_launcher_episode_plays_the_launcher_and_a_rifle_episode_the_rifle() -> None:
    config = _config(0.5)
    state, obs = reset(jax.random.key(2), config)
    kind = np.asarray(state.launcher_kind)
    magazine = np.asarray(state.drawn_gun_table.magazine)[:, 0]
    rifle = level0guns.learner_gun(config.weapon, None)
    assert (magazine[kind == 0] == rifle.magazine).all()
    assert (magazine[kind > 0] == 1).all()
    # The bot reads the launcher inputs: out on a launcher episode, zeros on a rifle episode.
    assert np.asarray(obs.launcher_out)[kind > 0].all()
    assert not np.asarray(obs.launcher_out)[kind == 0].any()
    # The launcher waits its draw time before the first round; the rifle has no wait.
    switch = level0guns.take_out_seconds(ROWS[0], rifle)
    wait = np.asarray(state.gun["wait"])[:, 0]
    assert wait[kind == 1] == pytest.approx(switch)
    assert (wait[kind == 0] == 0).all()


def test_only_a_launcher_episode_can_put_its_weapon_away() -> None:
    config = _config(0.5)
    state, obs = reset(jax.random.key(3), config)
    kind = np.asarray(state.launcher_kind)
    for k in range(STEPS):
        action = scripted_policy(obs, jax.random.key(k))
        result = step(state, action._replace(fire=jnp.ones_like(action.fire), switch=jnp.zeros_like(action.fire)))
        state, obs = result.state, result.observation
    out = np.asarray(state.gun["out"])[:, 0]
    assert out[kind == 0].all()
    assert not out[kind > 0].any()


def test_a_mix_needs_rows_and_refuses_a_whole_run_launcher() -> None:
    with pytest.raises(Level0EnvError, match="launcher_mix"):
        Level0Config(guns="full", launcher_share=0.5)
    with pytest.raises(Level0EnvError, match="exclusive"):
        Level0Config(guns="full", launcher="weapon_rpg7", launcher_mix=ROWS)
    with pytest.raises(Level0EnvError, match="share"):
        Level0Config(guns="full", launcher_mix=ROWS, launcher_share=1.5)


def test_a_stage_with_no_gun_reads_zero_launcher_inputs() -> None:
    config = Level0Config(batch=4, episode_seconds=1.0, guns="off", launcher_mix=ROWS, map_seeds=1)
    _, obs = reset(jax.random.key(1), config)
    assert np.asarray(obs.launcher_out).shape == (4,)
    assert not np.asarray(obs.launcher_out).any()


def test_the_launcher_diagnostics_count_rounds_by_range_and_inside_arming() -> None:
    config = _config(1.0, rays=0)
    played = rollout(jax.random.key(4), config, scripted_policy)
    found = launcher_scores(played, config)
    kind = np.asarray(played.info.launcher_kind)
    fired = np.asarray(played.info.fired) > 0
    rounds = fired & (kind > 0)
    assert rounds.any()
    buckets = sum(found[f"launcher_rounds_{n}"] or 0.0 for n in ("close", "mid", "long"))
    distance = np.asarray(played.info.launcher_range)
    assert buckets == (rounds & (distance < ranges.RANGE_BUCKETS[-1][2])).sum()
    arming = load_table()[ROWS[0]]["arming"]["distance"]["value"]
    expected = (rounds & (kind == 1) & (distance < arming)).sum()
    assert found["launcher_rounds_inside_arming"] == expected
    for name in ("close", "mid", "long"):
        rate = found[f"launcher_hit_rate_{name}"]
        assert rate is None or 0.0 <= rate <= 1.0
    plain = Level0Config(batch=4, episode_seconds=1.0, guns="full", map_seeds=1)
    assert launcher_scores(rollout(jax.random.key(4), plain, scripted_policy), plain) == {}


def test_the_same_seed_gives_the_same_launcher_results() -> None:
    config = _config(0.5)
    first = launcher_scores(rollout(jax.random.key(5), config, scripted_policy), config)
    second = launcher_scores(rollout(jax.random.key(5), config, scripted_policy), config)
    assert first == second


def _expected_launcher_counts(played: Any) -> dict[str, tuple[int, int]]:
    """Per range bucket (rounds, hits) of the launcher rounds of a rollout, counted one round at a time."""
    kind = np.asarray(played.info.launcher_kind)
    fired = np.asarray(played.info.fired) > 0
    hit = np.asarray(played.info.hit)
    distance = np.asarray(played.info.launcher_range)
    out = dict.fromkeys(ranges.RANGE_NAMES, (0, 0))
    for index in np.argwhere(fired & (kind > 0)):
        t, i = tuple(index)
        name = ranges.bucket_of(float(distance[t, i]))
        if name is not None:
            rounds, hits = out[name]
            out[name] = (rounds + 1, hits + int(hit[t, i]))
    return out


def _assert_exam_keys(found: dict[str, Any], expected: dict[str, tuple[int, int]]) -> None:
    for name, (rounds, hits) in expected.items():
        assert found[f"launcher_rounds_{name}"] == rounds
        assert found[f"launcher_hits_{name}"] == hits
        rate = found[f"launcher_hit_rate_{name}"]
        assert rate == (round(hits / rounds, 4) if rounds else None)


def test_the_shoot_exam_reports_the_launcher_diagnostics_only_with_a_mix() -> None:
    config = _config(1.0, rays=0)
    found = shootexam.play_scores(scripted_policy, config, 4)
    expected = _expected_launcher_counts(rollout(jax.random.key(4), config, scripted_policy))
    assert sum(r for r, _ in expected.values()) > 0
    _assert_exam_keys(found, expected)
    assert "launcher_rounds_inside_arming" in found
    plain = Level0Config(batch=4, episode_seconds=1.0, guns="full", map_seeds=1)
    assert not [k for k in shootexam.play_scores(scripted_policy, plain, 4) if k.startswith("launcher_")]


def test_the_aim_exam_reports_the_launcher_diagnostics_only_with_a_mix() -> None:
    config = aimexam.aim_config(_config(1.0, rays=0))
    kind = aimexam.KINDS[0]
    found = aimexam.kind_scores(scripted_policy, config, 4, kind)
    kinds = jnp.full(config.batch, aimexam.KINDS.index(kind), jnp.int32)
    expected = _expected_launcher_counts(aimexam.rollout(jax.random.key(4), config, scripted_policy, kinds))
    assert sum(r for r, _ in expected.values()) > 0
    _assert_exam_keys(found, expected)
    plain = aimexam.aim_config(Level0Config(batch=4, episode_seconds=1.0, guns="full", map_seeds=1))
    assert not [k for k in aimexam.kind_scores(scripted_policy, plain, 4, kind) if k.startswith("launcher_")]


def test_a_range_bucket_with_no_launcher_round_has_no_hit_rate() -> None:
    counts = {
        "launcher_rounds_close": 4.0,
        "launcher_hits_close": 1.0,
        "launcher_rounds_mid": 0.0,
        "launcher_hits_mid": 0.0,
        "launcher_rounds_long": 3.0,
        "launcher_hits_long": 3.0,
    }
    assert launcher_rates(counts) == {
        "launcher_hit_rate_close": 0.25,
        "launcher_hit_rate_mid": None,
        "launcher_hit_rate_long": 1.0,
    }
    assert launcher_rates({}) == {}
