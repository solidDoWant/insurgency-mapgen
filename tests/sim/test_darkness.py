"""A target in a dark area is seen less and less exactly than one in a lit area; at full light nothing changes."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies, JaxTeam
from mapgen.sim.settings import Darkness, Glare, PositionNoise, SettingsError
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_position_noise import SHOOTER, TARGET, _record


def _seen(noise: PositionNoise | None, light: float) -> np.ndarray[Any, Any]:
    """The positions the attackers recorded of the enemy they see, in a map lit to `light` everywhere."""
    base = corridor_map(sight=4)
    sim_map = replace(base, areas=tuple(replace(a, light=light) for a in base.areas))
    agents = [AgentSpec(ATTACK, ((TARGET,),)), AgentSpec(DEFEND, ((SHOOTER,),))]
    init = lambda players: jnp.zeros((2, 3), jnp.float32)  # noqa: E731
    teams = {ATTACK: JaxTeam(_record, init, jnp.float32(0)), DEFEND: JaxTeam(_record, init, jnp.float32(0))}
    batch = JaxBatch(
        sim_map,
        agents,
        seed=5,
        rounds=64,
        time_limit=30.0,
        hooks=(
            JaxEngagement(["rifle"] * 2, rate_scales=[0.0] * 2),
            JaxPolicies(sim_map, teams, [TARGET], fire_perception=True, position_noise=noise),
        ),
        ends_on_arrival=False,
    )
    for _ in range(5):
        batch.step()
    state = batch.hook_state[-1]
    key = next(k for k in state if k.startswith(f"state.{ATTACK}."))
    return np.asarray(state[key])


def _noise(darkness: Darkness | None, glare: Glare | None = None) -> PositionNoise:
    return PositionNoise(near=0.0, per_range=0.0, fire_time=0.0, darkness=darkness, glare=glare)


def test_a_target_in_the_dark_is_seen_in_fewer_rounds_than_one_in_the_light() -> None:
    dark = Darkness(full_light=100.0, per_dark=0.0, miss_dark=0.9)
    lit = _seen(_noise(dark), 100.0)
    dim = _seen(_noise(dark), 50.0)
    black = _seen(_noise(dark), 0.0)
    seen = [int(np.any(x != 0.0, axis=-1).sum()) for x in (lit, dim, black)]
    assert seen[0] == lit.shape[0]  # every round sees the target in full light
    assert seen[0] > seen[2] > 0
    assert seen[0] >= seen[1] >= seen[2]


def test_a_target_in_total_darkness_that_is_always_missed_is_never_seen() -> None:
    assert np.all(_seen(_noise(Darkness(full_light=100.0, miss_dark=1.0)), 0.0) == 0.0)


def test_darkness_adds_error_to_the_position_of_a_seen_target() -> None:
    dark = Darkness(full_light=100.0, per_dark=10.0, miss_dark=0.0)
    exact = _seen(_noise(None), 0.0)
    dim = _seen(_noise(dark), 0.0)
    assert np.std(dim[:, 1] - exact[:, 1]) > 3.0


@pytest.mark.parametrize("light", [300.0, 1000.0])
def test_at_full_light_the_observation_is_the_same_as_without_the_effect(light: float) -> None:
    harsh = Darkness(full_light=300.0, per_dark=50.0, miss_dark=1.0)
    plain = _seen(_noise(None), light)
    assert np.array_equal(_seen(_noise(harsh), light), plain)


def test_darkness_values_that_are_not_numbers_are_refused() -> None:
    with pytest.raises(SettingsError):
        Darkness(per_dark=-1.0)
    with pytest.raises(SettingsError):
        Darkness(full_light=0.0)
    with pytest.raises(SettingsError):
        Darkness(miss_dark=1.5)


def test_a_lit_flashlight_makes_its_bearer_seen_in_more_rounds_in_the_dark() -> None:
    dark = Darkness(full_light=100.0, per_dark=0.0, miss_dark=0.9)
    off = int(np.any(_seen(_noise(dark), 0.0) != 0.0, axis=-1).sum())
    on = int(np.any(_seen(_noise(dark, Glare(lit=(1,), flashlight_light=0.1)), 0.0) != 0.0, axis=-1).sum())
    other = int(np.any(_seen(_noise(dark, Glare(lit=(0,), flashlight_light=0.1)), 0.0) != 0.0, axis=-1).sum())
    full = int(np.any(_seen(_noise(dark, Glare(lit=(1,), flashlight_light=1.0)), 0.0) != 0.0, axis=-1).sum())
    assert 0 < off < on < full
    assert other == off  # another player's light does not show the bearer
    assert full == 64  # a lit flashlight that gives full light removes the effect
