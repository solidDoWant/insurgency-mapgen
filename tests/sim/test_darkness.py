"""A target in a dark area is seen less and less exactly than one in a lit area; at full light nothing changes."""

from __future__ import annotations

import dataclasses
from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level1env, level2env
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies, JaxTeam
from mapgen.sim.level1env import Level1Config
from mapgen.sim.level2env import Level2Config
from mapgen.sim.map import SimMap
from mapgen.sim.settings import EXAM_LOW_LIGHT, LOW_LIGHT, Darkness, Glare, PositionNoise, SettingsError
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_position_noise import SHOOTER, TARGET, _record


def _lit(light: float) -> SimMap:
    """The corridor lit to `light`, but for the first area, which nobody is in: it is in full light, so the map has
    light data."""
    base = corridor_map(sight=4)
    return replace(
        base, areas=(replace(base.areas[0], light=300.0), *(replace(a, light=light) for a in base.areas[1:]))
    )


def _play(sim_map: SimMap, dark: Darkness | None, glare: Glare | None = None, **batch_settings: Any) -> JaxBatch:
    noise = PositionNoise(near=0.0, per_range=0.0, fire_time=0.0, glare=glare)
    agents = [AgentSpec(ATTACK, ((TARGET,),)), AgentSpec(DEFEND, ((SHOOTER,),))]
    init = lambda players: jnp.zeros((2, 3), jnp.float32)  # noqa: E731
    teams = {ATTACK: JaxTeam(_record, init, jnp.float32(0)), DEFEND: JaxTeam(_record, init, jnp.float32(0))}
    settings: dict[str, Any] = {"seed": 5, "rounds": 64, "low_light_strength": 1.0, **batch_settings}
    batch = JaxBatch(
        sim_map,
        agents,
        low_light=dark,
        **settings,
        time_limit=30.0,
        hooks=(
            JaxEngagement(["rifle"] * 2, rate_scales=[0.0] * 2),
            JaxPolicies(sim_map, teams, [TARGET], fire_perception=True, position_noise=noise),
        ),
        ends_on_arrival=False,
    )
    for _ in range(5):
        batch.step()
    return batch


def _seen(
    dark: Darkness | None, light: float, glare: Glare | None = None, **batch_settings: Any
) -> np.ndarray[Any, Any]:
    """The positions the attackers recorded of the enemy they see, in a map lit to `light`."""
    state = _play(_lit(light), dark, glare, **batch_settings).hook_state[-1]
    key = next(k for k in state if k.startswith(f"state.{ATTACK}."))
    return np.asarray(state[key])


def test_a_target_in_the_dark_is_seen_in_fewer_rounds_than_one_in_the_light() -> None:
    dark = Darkness(full_light=100.0, per_dark=0.0, miss_dark=0.9)
    lit = _seen(dark, 100.0)
    dim = _seen(dark, 50.0)
    black = _seen(dark, 0.0)
    seen = [int(np.any(x != 0.0, axis=-1).sum()) for x in (lit, dim, black)]
    assert seen[0] == lit.shape[0]  # every round sees the target in full light
    assert seen[0] > seen[2] > 0
    assert seen[0] >= seen[1] >= seen[2]


def test_a_target_in_total_darkness_that_is_always_missed_is_never_seen() -> None:
    assert np.all(_seen(Darkness(full_light=100.0, miss_dark=1.0), 0.0) == 0.0)


def test_darkness_adds_error_to_the_position_of_a_seen_target() -> None:
    dark = Darkness(full_light=100.0, per_dark=10.0, miss_dark=0.0)
    exact = _seen(None, 0.0)
    dim = _seen(dark, 0.0)
    assert np.std(dim[:, 1] - exact[:, 1]) > 3.0


@pytest.mark.parametrize("light", [300.0, 1000.0])
def test_at_full_light_the_observation_is_the_same_as_without_the_effect(light: float) -> None:
    harsh = Darkness(full_light=300.0, per_dark=50.0, miss_dark=1.0)
    plain = _seen(None, light)
    assert np.array_equal(_seen(harsh, light), plain)


def test_darkness_values_that_are_not_numbers_are_refused() -> None:
    with pytest.raises(SettingsError):
        Darkness(per_dark=-1.0)
    with pytest.raises(SettingsError):
        Darkness(full_light=0.0)
    with pytest.raises(SettingsError):
        Darkness(miss_dark=1.5)


def test_a_lit_flashlight_makes_its_bearer_seen_in_more_rounds_in_the_dark() -> None:
    dark = Darkness(full_light=100.0, per_dark=0.0, miss_dark=0.9)
    off = int(np.any(_seen(dark, 0.0) != 0.0, axis=-1).sum())
    on = int(np.any(_seen(dark, 0.0, Glare(lit=(1,), flashlight_light=0.1)) != 0.0, axis=-1).sum())
    other = int(np.any(_seen(dark, 0.0, Glare(lit=(0,), flashlight_light=0.1)) != 0.0, axis=-1).sum())
    full = int(np.any(_seen(dark, 0.0, Glare(lit=(1,), flashlight_light=1.0)) != 0.0, axis=-1).sum())
    assert 0 < off < on < full
    assert other == off  # another player's light does not show the bearer
    assert full == 64  # a lit flashlight that gives full light removes the effect


def test_a_map_without_light_data_plays_the_same_bytes_as_before() -> None:
    unlit = corridor_map(sight=4)
    dark, off = (_play(unlit, d) for d in (Darkness(miss_dark=1.0), None))
    for name, value in off.state.items():
        assert np.array_equal(np.asarray(dark.state[name]), np.asarray(value), equal_nan=True), name
    assert dark.low_light is None


def test_training_draws_a_strength_for_each_round_and_an_exam_plays_one() -> None:
    drawn = np.asarray(_play(_lit(0.0), Darkness(), low_light_strength=None, rounds=256).state["low_light_strength"])
    assert drawn.min() < 0.02
    assert 0.98 < drawn.max() <= 1.0
    assert drawn.mean() == pytest.approx(0.5, abs=0.06)
    # A round keeps its strength in a batch of any size.
    later = _play(_lit(0.0), Darkness(), low_light_strength=None, rounds=8, first_round=8)
    assert np.array_equal(np.asarray(later.state["low_light_strength"]), drawn[8:16])
    exam = _play(_lit(0.0), Darkness(), low_light_strength=EXAM_LOW_LIGHT)
    assert np.all(np.asarray(exam.state["low_light_strength"]) == 0.5)


def test_the_strength_scales_how_often_a_target_in_the_dark_is_missed() -> None:
    always = Darkness(full_light=100.0, per_dark=0.0, miss_dark=1.0)
    seen = [
        np.any(_seen(always, 0.0, low_light_strength=k, rounds=400) != 0.0, axis=-1).sum() / 400
        for k in (0.0, 0.5, 1.0)
    ]
    assert seen[0] == 1.0
    assert seen[1] == pytest.approx(0.5, abs=0.1)
    assert seen[2] == 0.0


def test_levels_1_and_2_train_with_a_drawn_strength_and_sit_exams_with_half_of_it() -> None:
    one, two = Level1Config(), Level2Config()
    assert one.low_light == two.low_light == LOW_LIGHT
    assert level1env.sample_episode(one, 3, 6).low_light is None
    assert level2env.sample_episode(two, 3).low_light is None
    fields = [{f.name: f.default for f in dataclasses.fields(c)} for c in (level1env.Level1Episode, level2env.Episode)]
    assert [f["low_light"] for f in fields] == [EXAM_LOW_LIGHT, EXAM_LOW_LIGHT]
