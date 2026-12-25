"""Consolidated micro-tests: degenerate slow."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam, grenadeenv, learnability, level0env, level0io, level0skills
from mapgen.sim.grenade_reaction import REACTION_SECONDS
from mapgen.sim.grenadeenv import MAX_COOK, Action
from mapgen.sim.level0env import LEARNER, TARGET, Level0Config
from mapgen.sim.movement import RUN_SPEED
from mapgen.sim.trainer import features
from tests.sim import degenerate_shared as ds

# --- test_degenerate_aim ---


def test_firing_without_pause_in_the_aim_stage_spends_time_reloading_that_aimed_fire_does_not() -> None:
    config = ds.config_of("aim")
    stage = ds.STAGES["aim"]

    def reload_seconds(policy: ds.Policy) -> float:
        played = stage.play(jax.random.key(7), config, policy)
        return float(np.asarray(played.info.reload_running).sum()) * config.dt / ds.BATCH

    spray = reload_seconds(stage.degenerate["fire continuously"])
    aimed = reload_seconds(ds.with_fields(aimexam.stop_and_aim_policy, reload=False))
    assert spray > aimed + 1.0, (spray, aimed)


@pytest.mark.parametrize("name", ds.judged("aim"))
def test_the_scripted_policy_beats_a_degenerate_policy_at_the_starting_skill_degenerate_aim(name: str) -> None:
    ds.assert_scripted_beats("aim", name)


def test_a_vertical_aim_episode_never_puts_the_target_on_the_bot() -> None:
    """On a map without a height difference the above and below kinds play as static ones; a target at the bot's own
    position would be hit by any round whatever the aim error."""
    config = ds.config_of("aim")
    kinds = jnp.arange(ds.BATCH) % len(aimexam.KINDS)
    state, _ = aimexam.reset_kinds(jax.random.key(7), config, kinds)
    position = np.asarray(state.motors.position)
    gap = np.linalg.norm(position[:, 1] - position[:, 0], axis=1)
    assert gap.min() > 1.0, np.nonzero(gap <= 1.0)[0]


# --- test_degenerate_grenade ---


def _grenade_policies() -> dict[str, Callable[[Any, int], Action]]:

    def away(ep: Any, seed: int) -> Action:
        action = grenadeenv.scripted_policy(ep, seed)
        return action._replace(yaw=np.full_like(action.yaw, np.pi))

    def into_the_ground(ep: Any, seed: int) -> Action:
        action = grenadeenv.scripted_policy(ep, seed)
        return action._replace(pitch=np.full_like(action.pitch, -1.2))

    def held_to_the_end(ep: Any, seed: int) -> Action:
        action = grenadeenv.scripted_policy(ep, seed)
        return action._replace(cook=np.full_like(action.cook, MAX_COOK))

    def hesitating(ep: Any, seed: int) -> Action:
        """Cooks the grenade for half the longest cook, however far the target is."""
        action = grenadeenv.scripted_policy(ep, seed)
        return action._replace(cook=np.full_like(action.cook, MAX_COOK / 2))

    def wandering(ep: Any, seed: int) -> Action:
        """Throws in a direction that turns with the episode, on no target."""
        action = grenadeenv.scripted_policy(ep, seed)
        return action._replace(yaw=action.yaw + np.arange(action.yaw.shape[0]) * 0.7)

    return {
        "throw away from the target": away,
        "hesitate with the cook": hesitating,
        "wander": wandering,
        "throw into the ground": into_the_ground,
        "hold the grenade": held_to_the_end,
    }


@pytest.mark.parametrize("name", sorted(_grenade_policies()))
def test_the_scripted_thrower_beats_a_degenerate_thrower(name: str) -> None:
    episode, config = ds.throws()
    scripted = float(np.mean(grenadeenv.throw(episode, grenadeenv.scripted_policy(episode, 11), config).reward))
    got = float(np.mean(grenadeenv.throw(episode, _grenade_policies()[name](episode, 11), config).reward))
    assert scripted > got + ds.MARGIN


def test_a_target_runs_off_a_grenade_at_the_run_speed_once_the_reaction_time_has_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode, config = ds.throws()
    action = grenadeenv.aimed(episode, 11)
    with monkeypatch.context() as never:
        never.setattr(grenadeenv, "REACTION_SECONDS", 1000000000.0)
        blast = ds.blast_points(episode, action, config)
        still = grenadeenv.throw(episode, action, config)
    on_blast = episode._replace(target=blast)
    with monkeypatch.context() as never:
        never.setattr(grenadeenv, "REACTION_SECONDS", 1000000000.0)
        assert float(np.max(grenadeenv.throw(on_blast, action, config).error)) < 0.001
    ran = grenadeenv.throw(on_blast, action, config)
    lay = ran.dwell > REACTION_SECONDS
    assert np.any(lay)
    np.testing.assert_allclose(
        ran.error, RUN_SPEED * np.maximum(ran.dwell - REACTION_SECONDS, 0.0), rtol=1e-06, atol=0.001
    )
    moved = grenadeenv.throw(episode, action, config)
    assert np.all(moved.error[lay] >= still.error[lay] - 1e-09)
    np.testing.assert_allclose(
        moved.error - still.error, RUN_SPEED * np.maximum(moved.dwell - REACTION_SECONDS, 0.0), atol=1e-06
    )
    assert np.any(~ran.success)
    assert np.all(ran.success[~lay])


def test_a_grenade_that_lies_past_the_reaction_time_misses_a_target_that_ran_off() -> None:
    """A throw let go at once lands the same blast point as a cooked one, but the target has left it by then."""
    episode, config = ds.throws()
    scripted = grenadeenv.throw(episode, grenadeenv.scripted_policy(episode, 11), config)
    hurried = grenadeenv.throw(episode, grenadeenv.aimed(episode, 11), config)
    lay = hurried.dwell > REACTION_SECONDS
    assert np.any(lay)
    assert np.all(hurried.reward[lay] < scripted.reward[lay])
    assert np.all(scripted.dwell <= REACTION_SECONDS)


# --- test_degenerate_move_and_shoot ---


@pytest.mark.slow_bench
@pytest.mark.parametrize("name", ds.judged("move-and-shoot"))
def test_the_scripted_policy_beats_a_degenerate_policy_at_the_starting_skill_degenerate_move_and_shoot(
    name: str,
) -> None:
    ds.assert_scripted_beats("move-and-shoot", name)


@pytest.mark.slow_bench
def test_the_competent_policy_hits_about_as_often_as_a_learner_at_its_warm_start_degenerate_move_and_shoot() -> None:
    ds.assert_competent_policy_hits_like_a_learner("move-and-shoot")


# --- test_degenerate_positional ---


@pytest.mark.parametrize("name", ds.judged("positional"))
def test_the_scripted_policy_beats_a_degenerate_policy_at_the_starting_skill_degenerate_positional(name: str) -> None:
    ds.assert_scripted_beats("positional", name)


# --- test_degenerate_positional_guns ---


@pytest.mark.parametrize("name", ds.judged("positional with guns"))
def test_the_scripted_policy_beats_a_degenerate_policy_at_the_starting_skill_degenerate_positional_guns(
    name: str,
) -> None:
    ds.assert_scripted_beats("positional with guns", name)


def test_the_competent_policy_hits_about_as_often_as_a_learner_at_its_warm_start_degenerate_positional_guns() -> None:
    ds.assert_competent_policy_hits_like_a_learner("positional with guns")


# --- test_learnability_key_actions ---


@pytest.mark.parametrize("name", sorted(learnability.KEY_ACTIONS))
def test_the_key_action_is_the_way_to_the_ordered_point(name: str) -> None:
    skill = level0skills.SKILLS[name]
    env = skill.environment(Level0Config(batch=16, map_seeds=2, falling=True))
    state, obs = level0skills.draw(skill, jax.random.key(0), env, level0env.map_tables(env))
    order, at = (state.order, np.asarray(state.motors.position))
    ordered = np.asarray(order.move_point if name in learnability.BY_EPISODE else order.aim_point)
    point = at[:, TARGET] if name in {"static-fire", "track"} else ordered
    way = (point - at[:, LEARNER])[:, :2]
    action = np.zeros((len(way), level0io.GAUSSIAN), np.float32)
    if name in learnability.BY_EPISODE:
        action[:, :2] = way
        counts = np.linalg.norm(way, axis=1) > 1.0
    else:
        turn = np.degrees(np.arctan2(way[:, 1], way[:, 0])) - np.asarray(obs.yaw)
        action[:, level0io.MOVE] = (turn + 180.0) % 360.0 - 180.0
        counts = np.abs(action[:, level0io.MOVE]) > 20.0
    toward = learnability.KEY_ACTIONS[name](features(obs, senses=True), jnp.asarray(action), jnp.zeros_like(action))
    away = learnability.KEY_ACTIONS[name](features(obs, senses=True), -jnp.asarray(action), jnp.zeros_like(action))
    assert counts.sum() >= 4
    assert (
        np.asarray(toward)[counts].min() > 0.9
        if name in learnability.BY_EPISODE
        else np.asarray(toward)[counts].min() > 0
    )
    assert np.asarray(away)[counts].max() < 0.0


def test_a_new_network_that_walks_the_right_way_is_seen_to() -> None:
    skill = level0skills.SKILLS["walk"]
    result = learnability.probe(skill, iterations=0, seeds=1, blind_seeds=1, exam_episodes=8)
    assert result.correlation > learnability.SIGMAS / np.sqrt(result.samples), learnability.report(result)
