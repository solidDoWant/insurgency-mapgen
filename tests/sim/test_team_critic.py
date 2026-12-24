"""What only the value head reads in training: the end of the round, and with a switch the true team state."""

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
from mapgen.sim.level1areanet import HIDDEN, AreaNet, critic_width_of
from mapgen.sim.level1env import CUT_COLUMNS, TEAM_TRUTH_COLUMNS, Action, Level1Config, Level1Episode
from mapgen.sim.level1exam import Task, skill_knobs
from mapgen.sim.level1learned import CUT_HORIZON, LearnedLevel1Policy, critic_input, flat_input
from mapgen.sim.level1policy import ScriptedLevel1Policy
from mapgen.sim.level1trainer import (
    Batch,
    Level1TrainConfig,
    Rewards,
    _ppo_loss,
    load_params,
    play_recorded,
    policy_factory,
    train,
)
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.level1_learners import Demonstrator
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
    scores, value, urgency = net.apply(params, areas, mask, flat, critic)  # ty: ignore[invalid-assignment]
    other_scores, other_value, other_urgency = net.apply(  # ty: ignore[invalid-assignment]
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
    # The hidden layer a second time, times what the end of the round counts now.
    assert with_critic["params"]["value"]["kernel"].shape[0] == 2 * plain_rows + WIDTH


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
    assert critic_input(off.observation()).shape[-1] == CUT_COLUMNS
    assert flat_input(on.observation()).shape == flat_input(off.observation()).shape
    np.testing.assert_array_equal(np.asarray(flat_input(on.observation())), np.asarray(flat_input(off.observation())))


def test_the_truth_shows_an_enemy_death_at_once_and_the_width_follows_the_teams() -> None:
    env = _env(1, team_critic=True, team_counts=True, combat=False)
    env.step(None)
    before = critic_input(env.observation())
    assert before.shape[-1] == env.config.critic_width() == TEAM_TRUTH_COLUMNS * 4 + CUT_COLUMNS
    _kill(env, 3)
    after = critic_input(env.observation())
    # The enemy alive flag is the fourth entry of the alive block (two learners, then two enemies).
    assert float(np.asarray(before)[0, 0, 3]) == 1.0
    assert float(np.asarray(after)[0, 0, 3]) == 0.0
    assert float(np.asarray(after)[0, 0, 2]) == 1.0


def test_only_the_value_head_reads_when_the_round_ends() -> None:
    env = _env(1, area_rows=6)
    early = env.observation()
    env.play(None, seconds=1.0)
    late = env.observation()
    assert np.allclose(np.asarray(early.round_left) - np.asarray(late.round_left), 1.0, atol=1e-3)
    # The same observation at two distances from the end of the round.
    near, far = early._replace(round_left=jnp.full(2, 0.5)), early._replace(round_left=jnp.full(2, 20.0))
    net = AreaNet(critic_width=env.config.critic_width())
    params = net.init(jax.random.PRNGKey(0), near.area_features, near.area_mask, flat_input(near), critic_input(near))
    flat, scores, value = _forward(net, params, near)
    other_flat, other_scores, other_value = _forward(net, params, far)
    np.testing.assert_array_equal(np.asarray(flat), np.asarray(other_flat))
    np.testing.assert_array_equal(np.asarray(scores), np.asarray(other_scores))
    assert not np.allclose(np.asarray(value), np.asarray(other_value))


def _forward(net: AreaNet, params: Any, obs: Any) -> tuple[Any, Any, Any]:
    """The network's input of `obs`, its scores and its value."""
    flat = flat_input(obs)
    scores, value, *_ = net.apply(params, obs.area_features, obs.area_mask, flat, critic_input(obs))
    return flat, scores, value


def _noise_batch(seed: int, rounds: int = 256) -> tuple[Any, Any, Any, Any, Any]:
    """Area rows and flat input that say nothing of the return, and a team state that sets it."""
    rng = np.random.default_rng(seed)
    areas = jnp.asarray(rng.normal(size=(rounds, 3, ROWS, len(FEATURES))).astype(np.float32))
    mask = jnp.ones((rounds, 3, ROWS), bool)
    flat = jnp.asarray(rng.normal(size=(rounds, 3, FLAT)).astype(np.float32))
    critic = rng.normal(size=(rounds, 3, WIDTH)).astype(np.float32)
    # The last column is what a reward at the end of the round counts now, in rounds of up to 30 s.
    critic[..., -1] = np.exp(-rng.uniform(0.0, 30.0, size=critic.shape[:-1]) / CUT_HORIZON)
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


def test_the_fingerprint_of_a_net_without_a_team_critic_is_unchanged() -> None:
    level1 = Level1Config(stage=LEVEL1.stage, rounds=2, episode_seconds=1.0, area_rows=6)
    areas, mask, flat, _critic = _inputs()
    plain = AreaNet().init(jax.random.PRNGKey(0), areas, mask, flat)
    layout = fingerprint.level1_fingerprint(level1, params=plain)["layout"]
    assert "team_critic" not in layout["observation"]
    assert "value" not in layout["input_widths"]


def test_the_checkpoint_fingerprint_reads_the_critic_and_the_value_shape() -> None:
    level1 = Level1Config(stage=LEVEL1.stage, rounds=2, episode_seconds=1.0, area_rows=6)
    on = replace(level1, team_critic=True)
    verdict = fingerprint.compare(fingerprint.level1_fingerprint(level1), fingerprint.level1_fingerprint(on))
    assert verdict == fingerprint.Verdict("retrain", ("observation",))
    areas, mask, flat, critic = _inputs()
    wide = AreaNet(critic_width=WIDTH).init(jax.random.PRNGKey(0), areas, mask, flat, critic)
    assert fingerprint.level1_input_widths(wide)["value"] == 2 * HIDDEN + WIDTH
    plain = AreaNet().init(jax.random.PRNGKey(0), areas, mask, flat)
    stored = fingerprint.level1_fingerprint(level1, params=plain)
    changed = fingerprint.level1_fingerprint(on, params=wide)
    assert fingerprint.compare(stored, changed).action == "retrain"


def _truth_env() -> Any:
    return _env(1, team_critic=True, area_rows=6)


def _truth_batch() -> tuple[Any, Any, Any, Any]:
    """A net with the critic, its parameters and a batch of two observations that differ only in the true state."""
    env = _truth_env()
    obs = env.observation()
    other = obs._replace(team_truth=obs.team_truth._replace(health=obs.team_truth.health * 0.0))
    net = AreaNet(critic_width=env.config.critic_width())
    params = net.init(jax.random.PRNGKey(0), obs.area_features, obs.area_mask, flat_input(obs), critic_input(obs))
    return net, params, obs, other


def test_rollout_values_follow_the_true_team_state_and_the_scores_do_not() -> None:
    net, params, obs, other = _truth_batch()
    _, scores, value = _forward(net, params, obs)
    _, other_scores, other_value = _forward(net, params, other)
    np.testing.assert_array_equal(np.asarray(scores), np.asarray(other_scores))
    assert not np.allclose(np.asarray(value), np.asarray(other_value))


def _batch_of(obs: Any, rows: int = 2) -> Batch:
    shape = np.asarray(obs.alive).shape
    scores_row = np.zeros(shape, np.int32)
    return Batch(
        np.asarray(obs.area_features),
        np.asarray(obs.area_mask),
        np.asarray(flat_input(obs)),
        scores_row,
        np.full(shape, -1.8, np.float32),
        np.ones(shape, np.float32),
        np.full(shape, 3.0, np.float32),
        np.ones(shape, np.bool_),
        None,
        None,
        np.asarray(critic_input(obs)),
    )


@pytest.mark.parametrize("loss", [_ppo_loss])
def test_the_training_losses_pass_the_critic_input_to_the_value_only(loss: Any) -> None:
    net, params, obs, other = _truth_batch()
    cfg = Level1TrainConfig()
    _, terms = loss(net, params, jax.tree.map(jnp.asarray, _batch_of(obs)), cfg)
    _, changed = loss(net, params, jax.tree.map(jnp.asarray, _batch_of(other)), cfg)
    assert float(terms["value_loss"]) != float(changed["value_loss"])
    for name in terms:
        if name != "value_loss":
            assert float(terms[name]) == float(changed[name]), name


def test_a_recorded_game_carries_the_critic_input_at_the_critic_width() -> None:
    level1 = replace(LEVEL1, team_critic=True)
    sim = _sim()
    area = min(a.id for a in sim.areas)
    tasks = (Task("take", area), Task("hold", area))
    episode = Level1Episode(skill_knobs("mid", 1, 0) + skill_knobs("mid", 1, 1), ROUND_SERVER)

    def other(env: Any, task: Task) -> Any:
        return ScriptedLevel1Policy(env, task.area)

    batch = play_recorded(sim, level1, Demonstrator, other, tasks, episode, 5, _tables(), Rewards()).batch
    assert batch.critic is not None
    assert batch.critic.shape[-1] == level1.critic_width()


def test_a_run_with_the_critic_trains_resumes_and_plays_without_it(tmp_path: Path) -> None:
    level1 = replace(LEVEL1, team_critic=True)
    train([_sim()], level1, CONFIG, tmp_path, tables_for=lambda _m: _tables())
    params = load_params(tmp_path / "checkpoints" / "level1-00002.msgpack")
    assert params["params"]["value"]["kernel"].shape[0] == 2 * HIDDEN + level1.critic_width()
    with pytest.raises(Exception, match="team_critic"):
        train([_sim()], LEVEL1, CONFIG, tmp_path, tables_for=lambda _m: _tables(), resume=True)
    env = _env(0, area_rows=6)
    obs = env.observation()
    assert obs.team_truth is None
    task = Task("take", min(a.id for a in env.sim_map.areas))
    for factory in (policy_factory(params), policy_factory(params, AreaNet(critic_width=level1.critic_width()))):
        play = factory(env, task)
        play(obs)  # The first call is the scripted opening; the second runs the trained network.
        action = play(env.observation())
        assert isinstance(action, Action)
        assert np.asarray(action.kind).shape == np.asarray(obs.alive).shape


def test_a_policy_built_from_saved_weights_finds_the_critic_width_itself() -> None:
    env = _truth_env()
    obs = env.observation()
    net = AreaNet(critic_width=env.config.critic_width())
    params = net.init(jax.random.PRNGKey(0), obs.area_features, obs.area_mask, flat_input(obs), critic_input(obs))
    assert critic_width_of(params) == env.config.critic_width()
    assert critic_width_of(AreaNet().init(jax.random.PRNGKey(0), *_inputs()[:3])) == 0
    action = LearnedLevel1Policy(params)(obs)
    assert isinstance(action, Action)
