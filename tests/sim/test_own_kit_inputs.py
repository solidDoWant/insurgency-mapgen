"""Level 0 reads the armour class and the weight of its own bot, with the same values in its own training and under a
level above."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import kit_values, level0env, level0hook, level0io, level0loadout, level0weapons, trainer
from mapgen.sim.bullet_damage import HIT_GROUPS
from mapgen.sim.curriculum_run import environments
from mapgen.sim.kits import attacker_weapons
from mapgen.sim.level0env import Level0Config
from mapgen.sim.level0hook import Level0Switches, scripted_level0
from mapgen.sim.level1env import ARMOUR_FACTORS, LEARNER_TEAM, Level0Plug
from mapgen.sim.trainer import read_yaml_mapping
from mapgen.sim.weightmotion import curves_at
from tests.sim.test_level0hook import _env_of
from tests.sim.test_level1env import no_action_batch

GATE_CONFIG = Path(__file__).parents[2] / "trainer" / "config.yaml"
SHOTGUN = "weapon_m1014"  # the one gun of the theater whose kit weighs anything
WEIGHT = 0.5  # its 320 over the heaviest kit's 640
OWN_KIT = Level0Switches(own_armour=True, own_weight=True)


def _watch(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, Any]]:
    """The own armour and weight inputs of each round's learners at each tick, as the hook hands them to level 0. The
    rounds come in no order."""
    seen: list[tuple[Any, Any]] = []
    real = level0hook.learner_input

    def watched(*args: Any, **kwargs: Any) -> Any:
        own = real(*args, **kwargs)
        jax.debug.callback(lambda a, w: seen.append((np.asarray(a), np.asarray(w))), own.own_armour, own.own_weight)
        return own

    monkeypatch.setattr(level0hook, "learner_input", watched)
    return seen


def test_a_level_0_episode_has_the_weight_of_the_weapon_it_draws() -> None:
    config = Level0Config(
        batch=2,
        episode_seconds=6.0,
        map_seeds=1,
        guns="full",
        falling=True,
        target_health=True,
        target_fires=True,
        episode_loadout=True,
        weapon_draw=True,
        own_armour=True,
        own_weight=True,
    )
    rows = jnp.asarray([level0weapons.catalogue_index(w) for w in (SHOTGUN, "weapon_m4a1")])
    fields = level0env._weight_fields(config, 2, ((rows, None), None))
    np.testing.assert_allclose(fields["weight_input"], [WEIGHT, 0.0])
    np.testing.assert_allclose(fields["weight_motion"], [curves_at(320.0), curves_at(0.0)], rtol=1e-6)


def test_the_class_is_read_off_the_factors_that_scale_the_rounds() -> None:
    worn = [2, 0, 1]
    factors = np.asarray([ARMOUR_FACTORS[c] for c in worn], np.float32)
    assert factors.shape == (3, len(HIT_GROUPS))
    assert np.asarray(level0hook.armour_class_of(factors)).argmax(axis=-1).tolist() == worn
    assert len(level0loadout.ARMOUR_CLASSES) == level0io.OWN_ARMOUR_FEATURES


@pytest.mark.parametrize("armoured", [True, False])
def test_level_1_gives_each_bot_the_class_it_wears_and_the_weight_it_carries(
    monkeypatch: pytest.MonkeyPatch, armoured: bool
) -> None:
    seen = _watch(monkeypatch)
    # No learner of this stage has the shotgun, so its weight stands in for that of the first learner's gun.
    heavy = attacker_weapons(1)[0]
    real = kit_values.carried_weight
    monkeypatch.setattr(kit_values, "carried_weight", lambda kit, w: real(kit, SHOTGUN if w == heavy else w))
    env = _env_of(Level0Plug(scripted_level0, switches=OWN_KIT), armour_classes=armoured)
    env.step(no_action_batch(env))
    jax.effects_barrier()  # type: ignore[no-untyped-call]
    learners = np.flatnonzero(env.batch.team == LEARNER_TEAM)
    worn = np.zeros((env.config.rounds, len(learners)), int)
    if armoured:
        assert env.armour_class is not None
        worn = env.armour_class[:, learners]
        assert len(np.unique(worn)) > 1
        shown = np.asarray(env.observation().own_armour).argmax(axis=-1)
        np.testing.assert_array_equal(shown, worn)  # level 1's own reading of the same bots
    # Without armour every round has the same inputs, so the rounds share one call.
    now = seen[-env.config.rounds :] if armoured else seen[-1:]
    worn = worn[: len(now)]
    assert all((a.sum(axis=-1) == 1.0).all() for a, _ in now)
    assert sorted(a.argmax(axis=-1).tolist() for a, _ in now) == sorted(worn.tolist())
    weights = [WEIGHT if w == heavy else 0.0 for w in attacker_weapons(len(learners))]
    assert all(w[:, 0].tolist() == weights for _, w in now)
    # A drawn kit of this life goes before both.
    hook, agents = env._level0_hook, len(env.batch.team)
    assert hook is not None
    kits = {
        "kit_weight": jnp.full(agents, 320.0),
        "kit_armour": jnp.tile(jnp.asarray(ARMOUR_FACTORS[2], jnp.float32), (agents, 1)),
        "worn_armour": jnp.ones((agents, len(HIT_GROUPS)), jnp.float32),
    }
    assert np.asarray(hook._own_weight(kits)).tolist() == [[WEIGHT]] * len(learners)
    assert np.asarray(hook._own_armour(kits)).tolist() == [[0.0, 0.0, 1.0]] * len(learners)


def test_the_two_inputs_stand_in_the_order_input_after_the_other_inputs_of_the_kit() -> None:
    plain = trainer.feature_count(orders=True)
    both = trainer.feature_count(orders=True, own_armour=True, own_weight=True)
    assert both - plain == level0io.OWN_ARMOUR_FEATURES + level0io.OWN_WEIGHT_FEATURES
    assert level0io.feature_width(0, own_armour=True, own_weight=True) - level0io.feature_width(0) == both - plain


def test_every_level_0_stage_of_the_gate_run_reads_both_inputs_at_one_width(tmp_path: Path) -> None:
    gate = {**read_yaml_mapping(GATE_CONFIG), "own_armour": True, "own_weight": True}
    gate |= {"hidden": 8, "rollout_episodes": 2, "exam_episodes": 2}
    assert not gate.get("target_fires", False)  # the armour needs no stage whose target fires
    config = trainer.TrainConfig.model_validate(gate)
    widths: dict[str, int] = {}
    stages: dict[str, Any] = dict(environments(config, tmp_path))
    for name, stage in stages.items():
        env = replace(getattr(stage, "train_config", stage.trainer.env), batch=2)
        assert (env.own_armour, env.own_weight) == (True, True), name

        def width(key: Any, env: Level0Config = env) -> Any:
            return trainer.features(level0env.reset(key, env)[1])

        widths[name] = jax.eval_shape(width, jax.random.key(0)).shape[-1]
    assert len(widths) >= 6
    assert set(widths.values()) == {trainer.plain_width(config)}, widths
