"""Every noise and human-behaviour rule is a named skill knob whose default is what the rule plays."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import ledger, level0loadout
from mapgen.sim.concealment import cover_volumes, depth_through
from mapgen.sim.settings import DEFAULT_AMMO_NOISE, DEFAULT_KNOBS, SettingsError
from mapgen.sim.skillknobs import KNOB_BY_NAME, SKILL_KNOBS, SkillOverrides
from tests.sim.test_level0env_target_fire import CONFIG, _idle_play


def test_each_knob_has_one_name_and_a_sourced_ledger_row() -> None:
    names = [k.name for k in SKILL_KNOBS]
    assert len(set(names)) == len(names)
    rows = {r["id"]: r for r in ledger.load()}
    for knob in SKILL_KNOBS:
        assert rows[knob.ledger_id]["source"] in ledger.SOURCES
        assert rows[knob.ledger_id]["value"]
    for needed in (
        "w42.armour_misread",
        "aim.reaction_time",
        "aim.tracking_lag",
        "aim.spread",
        "w12.ammo_count_noise.shot",
        "damage.bot_scale",
    ):
        assert needed in KNOB_BY_NAME


def test_the_defaults_are_the_values_the_rules_play() -> None:
    assert KNOB_BY_NAME["aim.reaction_time"].default == DEFAULT_KNOBS.reaction_time == 0.3
    assert KNOB_BY_NAME["aim.tracking_lag"].default == 0.05
    assert KNOB_BY_NAME["w12.ammo_count_noise.under_fire"].default == DEFAULT_AMMO_NOISE.under_fire == 0.2
    assert KNOB_BY_NAME["w42.armour_misread"].default == 0.5
    assert KNOB_BY_NAME["damage.bot_scale"].default == 1.0
    assert SkillOverrides().bot_scale == 1.0
    assert SkillOverrides().armour_misread == 0.5


def test_bad_knob_values_are_refused() -> None:
    with pytest.raises(SettingsError):
        SkillOverrides(armour_misread=1.5)
    with pytest.raises(SettingsError):
        SkillOverrides(bot_scale=-1.0)


def _misread_rate(distance: float, most: float) -> float:
    keys = jax.random.split(jax.random.key(0), 4000)

    def read(key: jax.Array) -> jax.Array:
        return level0loadout.glance(key, jnp.int32(2), jnp.float32(distance), jnp.bool_(True), jnp.float32(most))  # type: ignore[no-any-return]

    return float(np.mean(np.asarray(jax.vmap(read)(keys)) != 2))


def test_the_armour_misread_knob_scales_the_chance_at_range() -> None:
    assert _misread_rate(2400.0, 0.0) == 0.0
    assert _misread_rate(2400.0, 1.0) == 1.0
    assert 0.4 < _misread_rate(2400.0, 0.5) < 0.6


def test_the_bot_damage_scale_scales_what_the_learner_takes() -> None:
    base = _idle_play(CONFIG)["taken"].sum()
    off = _idle_play(replace(CONFIG, skills=SkillOverrides(bot_scale=0.0)))["taken"].sum()
    small = _idle_play(replace(CONFIG, skills=SkillOverrides(bot_scale=0.01)))["taken"].sum()
    # The target walks its route while it looks at the learner, so it moves at the side and back speed fractions of
    # the motor. The total is 500 with the aim and turn limits of before, and 400 with the measured ones: a heavy tail
    # throws more rounds wide.
    assert base == 400.0
    assert off == 0.0
    assert 0.0 < small < base


def test_the_smoke_concealment_knob_scales_the_depth_through_a_cloud_that_has_grown() -> None:

    assert KNOB_BY_NAME["smoke.concealment"].default == 1.0
    until, centers = np.array([700]), np.zeros((1, 3))
    eyes, targets = np.array([[-500.0, 0.0, 0.0]]), np.array([[500.0, 0.0, 0.0]])

    def depth(tick: int, density: float) -> float:
        volumes = cover_volumes(
            np, (), smoke_center=centers, smoke_until=until, smoke_radius=270.0, tick=tick, smoke_density=density
        )
        return float(depth_through(np, eyes, targets, **volumes)[0, 0])

    assert depth(550, 1.0) == pytest.approx(540.0)  # full radius: a chord of 2 x 270
    assert depth(550, 0.25) == pytest.approx(135.0)
    assert depth(550, 0.0) == 0.0
    assert depth(449, 1.0) == pytest.approx(135.0)  # a new cloud, 25 s before its end: a chord of 2 x 67.5
    assert depth(700, 1.0) == 0.0  # the life is over
