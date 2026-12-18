"""Glare: a bright light aimed at a viewer hides what is near it; a lit flashlight shows its bearer."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mapgen.sim import glare as glare_module
from mapgen.sim.settings import Glare, SettingsError

VIEWER = np.zeros(3)
FACING_X = 0.0  # the viewer looks along +x


def _hidden(
    glare: Glare,
    *,
    light_at: float = 100.0,
    aimed: tuple[float, float, float] = (-1.0, 0.0, 0.0),
    target_y: float = 20.0,
    brightness: float = 1.0,
    own: bool = False,
    yaw: float = FACING_X,
) -> float:
    """The chance that a viewer at the origin misses a target `target_y` to the side of a light `light_at` ahead."""
    got = glare_module.miss_chance(
        glare,
        VIEWER,
        np.float64(yaw),
        target=np.array([light_at, target_y, 0.0]),
        source=np.array([[light_at, 0.0, 0.0]]),
        beam=np.array([aimed]),
        brightness=np.array([brightness]),
        own=np.array([own]),
    )
    return float(got)


def test_a_target_beside_a_light_aimed_at_the_viewer_at_short_range_is_hidden_and_not_when_aimed_away() -> None:
    glare = Glare()
    assert _hidden(glare, light_at=50.0, target_y=0.0) > 0.9  # close to blinding
    assert _hidden(glare, light_at=50.0, target_y=0.0, aimed=(1.0, 0.0, 0.0)) == 0.0  # aimed away
    assert _hidden(glare, light_at=50.0, target_y=0.0, aimed=(0.0, 1.0, 0.0)) == 0.0  # aimed across


def test_glare_weakens_with_distance_and_with_the_angle_of_the_beam() -> None:
    glare = Glare()
    chances = [_hidden(glare, light_at=d, target_y=0.0) for d in (50.0, 400.0, 2000.0)]
    assert chances[0] > chances[1] > chances[2] > 0.0
    near_axis = _hidden(glare, light_at=100.0, target_y=0.0, aimed=(-0.98, 0.199, 0.0))
    off_axis = _hidden(glare, light_at=100.0, target_y=0.0, aimed=(-0.6, 0.8, 0.0))
    assert _hidden(glare, light_at=100.0, target_y=0.0) > near_axis > off_axis > 0.0


def test_a_target_far_from_the_light_in_the_view_is_not_hidden() -> None:
    glare = Glare()
    assert _hidden(glare, target_y=10.0) > _hidden(glare, target_y=40.0) > 0.0
    assert _hidden(glare, target_y=100.0 * np.tan(np.radians(glare.hide_cone)) + 1.0) == 0.0


def test_a_light_behind_the_viewer_does_not_glare() -> None:
    assert _hidden(Glare(), yaw=180.0, target_y=0.0) == 0.0


def test_glare_scales_with_the_knob_and_the_light() -> None:
    assert _hidden(Glare(scale=0.0), light_at=50.0, target_y=0.0) == 0.0
    full = _hidden(Glare(), light_at=300.0, target_y=0.0)
    assert _hidden(Glare(scale=0.5), light_at=300.0, target_y=0.0) == pytest.approx(0.5 * full)
    assert _hidden(Glare(), light_at=300.0, target_y=0.0, brightness=0.25) == pytest.approx(0.25 * full)


def test_a_light_never_hides_its_own_bearer() -> None:
    assert _hidden(Glare(), light_at=50.0, target_y=0.0, own=True) == 0.0


def test_two_lights_combine_as_independent_chances() -> None:
    glare = Glare()
    one = _hidden(glare, light_at=300.0, target_y=0.0)
    both = glare_module.miss_chance(
        glare,
        VIEWER,
        np.float64(0.0),
        target=np.array([300.0, 0.0, 0.0]),
        source=np.array([[300.0, 0.0, 0.0], [300.0, 0.0, 0.0]]),
        beam=np.array([[-1.0, 0.0, 0.0]] * 2),
        brightness=np.array([1.0, 1.0]),
    )
    assert float(both) == pytest.approx(1.0 - (1.0 - one) ** 2)


def test_a_lit_flashlight_adds_its_share_of_full_light_to_its_bearer_only() -> None:
    glare = Glare(flashlight_light=0.5)
    level = np.array([0.0, 20.0, 100.0])
    assert np.array_equal(glare_module.lit_light(glare, level, False, 100.0), level)
    assert np.allclose(glare_module.lit_light(glare, level, True, 100.0), [50.0, 70.0, 150.0])


@pytest.mark.parametrize(
    "bad",
    [{"scale": -1.0}, {"range": 0.0}, {"hide_cone": 0.0}, {"beam_power": float("nan")}, {"flashlight_light": 1.5}],
)
def test_glare_values_that_are_not_usable_are_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(SettingsError):
        Glare(**bad)
