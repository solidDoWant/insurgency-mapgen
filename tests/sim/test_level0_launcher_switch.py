"""The launcher switch as the level-0 learner sees and asks for it: the observation, the intent column and the
conflict row that decides a switch in the step of a fire or a reload."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import fingerprint, level0env, level0order, trainer
from mapgen.sim.fingerprint import Verdict, compare
from mapgen.sim.level0env import Level0Config, reset, scripted_policy, step
from mapgen.sim.level0order import CHANGED, KEPT
from mapgen.sim.observation_sources import LEVEL0, Source
from mapgen.sim.trainer import TrainConfig
from tests.sim.test_level0_launcher import RPG, _config
from tests.sim.test_level0order import _ctx, _order

SWITCH_SECONDS = 1.0


def _act(obs: Any, k: int, out: bool) -> Any:
    action = scripted_policy(obs, jax.random.key(k))
    return action._replace(switch=jnp.full_like(action.fire, out))


def test_the_observation_shows_the_launcher_out_and_a_switch_under_way() -> None:
    config = _config(RPG)
    state, obs = reset(jax.random.key(3), config)
    # The launcher is drawn at the start: out, with its draw still running.
    assert bool(np.all(obs.launcher_out))
    assert bool(np.all(obs.launcher_switching))
    for k in range(40):
        result = step(state, _act(obs, k, True))
        state, obs = result.state, result.observation
    assert bool(np.all(obs.launcher_out))
    assert not bool(np.any(obs.launcher_switching))
    result = step(state, _act(obs, 41, False))
    state, obs = result.state, result.observation
    assert not bool(np.any(obs.launcher_out))
    assert bool(np.all(obs.launcher_switching))
    for k in range(42, 90):
        result = step(state, _act(obs, k, False))
        state, obs = result.state, result.observation
    assert not bool(np.any(obs.launcher_out))
    assert not bool(np.any(obs.launcher_switching))


def test_without_a_launcher_the_observation_has_no_launcher_fields() -> None:
    config = _config(None)
    _, obs = reset(jax.random.key(3), config)
    assert obs.launcher_out is None
    assert obs.launcher_switching is None
    assert trainer.features(obs, True).shape[-1] == trainer.feature_count(True) + obs.ray_dist.shape[-1] * 3


def test_the_launcher_inputs_widen_the_network_input_by_two() -> None:
    _, obs = reset(jax.random.key(3), _config(RPG))
    _, bare = reset(jax.random.key(3), _config(None))
    wide = trainer.features(obs, True).shape[-1]
    assert wide == trainer.features(bare, True).shape[-1] + trainer.LAUNCHER_FEATURES
    assert wide == trainer.feature_count(True, launcher=True) + obs.ray_dist.shape[-1] * 3


def test_the_launcher_observations_are_own_state() -> None:
    assert LEVEL0["launcher_out"] is Source.OWN_STATE
    assert LEVEL0["launcher_switching"] is Source.OWN_STATE


def test_the_switch_choice_follows_the_crouch_column() -> None:
    config = TrainConfig(launcher=RPG, guns="aim")
    assert trainer.extra_choices(config) == trainer.LEAN_CHOICES + trainer.CROUCH_CHOICES + trainer.SWITCH_CHOICES
    assert trainer.extra_choices(TrainConfig(crouch=True)) == trainer.LEAN_CHOICES + trainer.CROUCH_CHOICES
    _, obs = reset(jax.random.key(3), _config(RPG))
    batch = obs.time.shape[0]
    wide = trainer.ACTION + trainer.LEAN_CHOICES + trainer.CROUCH_CHOICES + trainer.SWITCH_CHOICES
    action = jnp.zeros((batch, wide)).at[0, wide - 1].set(1.0)
    intents = trainer.to_intent(obs, action)
    assert np.asarray(intents.switch).tolist() == [True] + [False] * (batch - 1)
    assert trainer.to_intent(obs, action[:, : wide - 1]).switch is None


def test_the_fingerprint_names_the_launcher_inputs_and_the_switch_head() -> None:
    bare = fingerprint.level0_fingerprint(TrainConfig(guns="aim"))
    played = fingerprint.level0_fingerprint(TrainConfig(guns="aim", launcher=RPG))
    assert played["layout"]["observation"]["launcher"] is True
    assert played["layout"]["action_heads"]["switch"] == trainer.SWITCH_CHOICES
    assert "launcher" not in bare["layout"]["observation"]
    assert "switch" not in bare["layout"]["action_heads"]
    assert compare(bare, played) == Verdict("retrain", ("action_heads",))


def test_the_level1_fingerprint_records_the_conflict_row_width() -> None:
    from mapgen.sim.level1env import Level1Config  # noqa: PLC0415

    document = fingerprint.level1_fingerprint(Level1Config(heads=True, level0_state=True))
    assert document["layout"]["observation"]["conflict_rows"] == level0order.ROW_WIDTH == 36


def test_a_switch_in_the_step_of_a_fire_or_a_reload_wins() -> None:
    for held in ("fire", "reload"):
        order, flag = level0order.row_30(_order(switch=False, **{held: True}), _ctx(launcher_out=True))
        assert int(flag) == CHANGED
        assert not bool(getattr(order, held))
    both, flag = level0order.row_30(_order(switch=True, fire=True, reload=True), _ctx(launcher_out=False))
    assert int(flag) == CHANGED
    assert not bool(both.fire)
    assert not bool(both.reload)


def test_no_switch_or_no_change_of_level_leaves_fire_and_reload() -> None:
    for switch, out in ((True, True), (False, False)):
        order, flag = level0order.row_30(_order(switch=switch, fire=True, reload=True), _ctx(launcher_out=out))
        assert int(flag) == KEPT
        assert bool(order.fire)
        assert bool(order.reload)
    plain = _order(fire=True, reload=True)
    assert plain.switch is None
    order, flag = level0order.row_30(plain, _ctx(launcher_out=True))
    assert int(flag) == KEPT
    assert bool(order.fire)
    assert bool(order.reload)
    assert level0order.resolve(plain, _ctx())[0].switch is None


def test_resolve_marks_row_thirty_when_a_switch_cancels_a_fire() -> None:
    _, flag, rows = level0order.resolve(_order(switch=False, fire=True), _ctx(launcher_out=True))
    assert int(flag) == CHANGED
    np.testing.assert_array_equal(np.asarray(rows), np.asarray(level0order.row_one_hot(30)))


def test_a_level0_config_without_a_launcher_plays_as_before() -> None:
    _, obs = reset(jax.random.key(3), Level0Config(batch=2, episode_seconds=1.0, guns="full", map_seeds=1))
    assert obs.launcher_out is None
    assert level0env.Level0Config().launcher is None


def test_the_teacher_label_keeps_the_launcher_out_while_the_teacher_keeps_it_out() -> None:
    config = _config(RPG)
    state, obs = reset(jax.random.key(3), config)
    intents = scripted_policy(obs, jax.random.key(0))
    assert intents.switch is None
    wide = trainer.ACTION + trainer.LEAN_CHOICES + trainer.CROUCH_CHOICES + trainer.SWITCH_CHOICES
    label = trainer.teacher_actions(state, obs, intents)
    assert label.shape[-1] == wide
    assert np.asarray(label[:, -1]).tolist() == [1.0] * label.shape[0]
    assert float(jnp.abs(label[:, trainer.ACTION : -1]).sum()) == 0.0
    away = trainer.teacher_actions(state, obs, intents._replace(switch=jnp.zeros_like(intents.fire)))
    assert float(away[:, -1].sum()) == 0.0


def test_a_launcher_without_the_crouch_switch_never_asks_the_motor_to_crouch() -> None:
    _, obs = reset(jax.random.key(3), _config(RPG))
    batch = obs.time.shape[0]
    wide = trainer.ACTION + trainer.LEAN_CHOICES + trainer.CROUCH_CHOICES + trainer.SWITCH_CHOICES
    action = jnp.ones((batch, wide), jnp.float32)
    assert not bool(trainer.to_intent(obs, action, crouch=False).crouch.any())
    assert bool(trainer.to_intent(obs, action, crouch=True).crouch.all())
