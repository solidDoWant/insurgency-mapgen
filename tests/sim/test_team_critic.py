"""The training-only team critic: the value head reads the true team state, no policy head does."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from mapgen.sim import fingerprint
from mapgen.sim.areafeatures import FEATURES
from mapgen.sim.level1areanet import AreaNet
from mapgen.sim.level1env import TEAM_TRUTH_COLUMNS, Level1Config
from mapgen.sim.level1learned import LearnedLevel1Policy, critic_input, flat_input
from mapgen.sim.level1trainer import load_params, policy_factory, train
from tests.sim.test_alive_counts import _kill
from tests.sim.test_level1env import _env
from tests.sim.test_level1trainer import CONFIG, LEVEL1, _sim, _tables

ROWS, FLAT, WIDTH = 6, 5, 4


def _inputs(seed: int = 0, critic_seed: int = 1) -> tuple[Any, Any, Any, Any]:
    rng = np.random.default_rng(seed)
    areas = rng.normal(size=(2, 3, ROWS, len(FEATURES))).astype(np.float32)
    mask = np.ones((2, 3, ROWS), bool)
    flat = rng.normal(size=(2, 3, FLAT)).astype(np.float32)
    critic = np.random.default_rng(critic_seed).normal(size=(2, 3, WIDTH)).astype(np.float32)
    return jnp.asarray(areas), jnp.asarray(mask), jnp.asarray(flat), jnp.asarray(critic)


def test_the_policy_scores_and_heads_ignore_the_critic_input() -> None:
    areas, mask, flat, critic = _inputs()
    net = AreaNet(critic_width=WIDTH, urgency=True)
    params = net.init(jax.random.PRNGKey(0), areas, mask, flat, critic)
    scores, value, urgency = net.apply(params, areas, mask, flat, critic)  # type: ignore[misc]
    other_scores, other_value, other_urgency = net.apply(  # type: ignore[misc]
        params, areas, mask, flat, critic * -3.0 + 1.0
    )
    np.testing.assert_array_equal(np.asarray(scores), np.asarray(other_scores))
    np.testing.assert_array_equal(np.asarray(urgency), np.asarray(other_urgency))
    assert not np.allclose(np.asarray(value), np.asarray(other_value))


def test_a_net_without_the_critic_keeps_the_old_value_head_shape() -> None:
    areas, mask, flat, critic = _inputs()
    plain = AreaNet().init(jax.random.PRNGKey(0), areas, mask, flat)
    with_critic = AreaNet(critic_width=WIDTH).init(jax.random.PRNGKey(0), areas, mask, flat, critic)
    plain_rows = plain["params"]["value"]["kernel"].shape[0]
    assert with_critic["params"]["value"]["kernel"].shape[0] == plain_rows + WIDTH


def test_a_saved_actor_plays_without_the_critic_input() -> None:
    env = _env(1, team_critic=True, area_rows=6)
    obs = env.observation()
    net = AreaNet(critic_width=env.config.critic_width())
    params = net.init(jax.random.PRNGKey(0), obs.area_features, obs.area_mask, flat_input(obs), critic_input(obs))
    with_truth = LearnedLevel1Policy(params, net)(obs)
    without_truth = LearnedLevel1Policy(params, net)(obs._replace(team_truth=None))
    np.testing.assert_array_equal(np.asarray(with_truth.area), np.asarray(without_truth.area))
    np.testing.assert_array_equal(np.asarray(with_truth.kind), np.asarray(without_truth.kind))


def test_the_truth_is_off_by_default_and_adds_no_policy_input() -> None:
    off, on = _env(1), _env(1, team_critic=True)
    assert off.observation().team_truth is None
    assert critic_input(off.observation()) is None
    assert flat_input(on.observation()).shape == flat_input(off.observation()).shape
    np.testing.assert_array_equal(np.asarray(flat_input(on.observation())), np.asarray(flat_input(off.observation())))


def test_the_truth_shows_an_enemy_death_at_once_and_the_width_follows_the_teams() -> None:
    env = _env(1, team_critic=True, team_counts=True, combat=False)
    env.step(None)
    before = critic_input(env.observation())
    assert before.shape[-1] == env.config.critic_width() == TEAM_TRUTH_COLUMNS * 4
    _kill(env, 3)
    after = critic_input(env.observation())
    # The enemy alive flag is the fourth entry of the alive block (two learners, then two enemies).
    assert float(np.asarray(before)[0, 0, 3]) == 1.0
    assert float(np.asarray(after)[0, 0, 3]) == 0.0
    assert float(np.asarray(after)[0, 0, 2]) == 1.0


def _noise_batch(seed: int, rounds: int = 256) -> tuple[Any, Any, Any, Any, Any]:
    """Area rows and flat input that say nothing of the return, and a team state that sets it."""
    rng = np.random.default_rng(seed)
    areas = jnp.asarray(rng.normal(size=(rounds, 3, ROWS, len(FEATURES))).astype(np.float32))
    mask = jnp.ones((rounds, 3, ROWS), bool)
    flat = jnp.asarray(rng.normal(size=(rounds, 3, FLAT)).astype(np.float32))
    critic = rng.normal(size=(rounds, 3, WIDTH)).astype(np.float32)
    target = jnp.asarray(critic[..., 0] * 2.0 - critic[..., 1])
    return areas, mask, flat, jnp.asarray(critic), target


def test_the_critic_cuts_the_value_error_on_a_fixed_batch() -> None:
    """A return that follows the true team state: fitted on one batch and read on a fresh one, the value with the
    critic input has the smaller error. The two errors are printed for the report."""
    fit, fresh = _noise_batch(0), _noise_batch(1)

    def errors(width: int) -> tuple[float, float]:
        net = AreaNet(critic_width=width)
        seen = (lambda batch: batch[3]) if width else (lambda batch: None)
        params = net.init(jax.random.PRNGKey(0), *fit[:3], seen(fit))
        optimizer = optax.adam(1e-2)
        state = optimizer.init(params)

        def loss(p: Any, batch: Any) -> Any:
            return ((net.apply(p, *batch[:3], seen(batch))[1] - batch[4]) ** 2).mean()

        for _ in range(100):
            grads = jax.grad(loss)(params, fit)
            updates, state = optimizer.update(grads, state)
            params = optax.apply_updates(params, updates)
        return float(loss(params, fit)), float(loss(params, fresh))

    with_input, without = errors(WIDTH), errors(0)
    print(f"value MSE (fit, fresh): with critic input {with_input}, without {without}")
    assert with_input[1] < 0.5 * without[1]


def test_the_checkpoint_fingerprint_reads_the_critic_and_the_value_shape() -> None:
    level1 = Level1Config(stage=LEVEL1.stage, rounds=2, episode_seconds=1.0, area_rows=6)
    on = replace(level1, team_critic=True)
    verdict = fingerprint.compare(fingerprint.level1_fingerprint(level1), fingerprint.level1_fingerprint(on))
    assert verdict == fingerprint.Verdict("retrain", ("observation",))
    areas, mask, flat, critic = _inputs()
    plain = AreaNet().init(jax.random.PRNGKey(0), areas, mask, flat)
    wide = AreaNet(critic_width=WIDTH).init(jax.random.PRNGKey(0), areas, mask, flat, critic)
    assert fingerprint.level1_input_widths(wide)["value"] == fingerprint.level1_input_widths(plain)["value"] + WIDTH


def test_a_run_with_the_critic_trains_resumes_and_plays_without_it(tmp_path: Path) -> None:
    level1 = replace(LEVEL1, team_critic=True)
    train([_sim()], level1, CONFIG, tmp_path, tables_for=lambda _m: _tables())
    params = load_params(tmp_path / "checkpoints" / "level1-00002.msgpack")
    assert params["params"]["value"]["kernel"].shape[0] == 128 + level1.critic_width()
    with pytest.raises(Exception, match="team_critic"):
        train([_sim()], LEVEL1, CONFIG, tmp_path, tables_for=lambda _m: _tables(), resume=True)
    env = _env(0)
    play = policy_factory(params, AreaNet(critic_width=level1.critic_width()))
    assert play is not None
    assert env.observation().team_truth is None
