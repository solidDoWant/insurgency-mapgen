"""What a stock bot makes out by the light on a map with the key `nightlighting`, and the key as data of the map."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import mapkeys, silhouettes
from mapgen.sim.silhouettes import CLEAR, DARK, FUZZY, UNREAD
from tests.sim.test_jax_stock import _Bots, _hold_map

DIM, SHADE, BRIGHT = 0.2, 0.5, 0.9
NEAR, MIDDLE, FAR = 1000.0, 2000.0, 3500.0


# Where the bot stands, how far the enemy is, and the silhouette of an enemy in dim, half and bright light, first
# standing and then moving (`CINSBotVision::GetSilhouetteType`).
@pytest.mark.parametrize(
    ("own", "distance", "still", "moving"),
    [
        (DIM, NEAR, (FUZZY, CLEAR, CLEAR), (FUZZY, CLEAR, CLEAR)),
        (DIM, MIDDLE, (DARK, FUZZY, CLEAR), (CLEAR, CLEAR, CLEAR)),
        (DIM, FAR, (DARK, DARK, CLEAR), (DARK, FUZZY, CLEAR)),
        (SHADE, NEAR, (FUZZY, CLEAR, CLEAR), (CLEAR, CLEAR, CLEAR)),
        (SHADE, MIDDLE, (DARK, CLEAR, CLEAR), (CLEAR, CLEAR, CLEAR)),
        (SHADE, FAR, (DARK, FUZZY, CLEAR), (DARK, CLEAR, CLEAR)),
        (BRIGHT, NEAR, (DARK, FUZZY, CLEAR), (FUZZY, CLEAR, CLEAR)),
        (BRIGHT, MIDDLE, (DARK, FUZZY, CLEAR), (FUZZY, CLEAR, CLEAR)),
        (BRIGHT, FAR, (DARK, DARK, CLEAR), (DARK, FUZZY, CLEAR)),
    ],
)
def test_the_silhouette_goes_by_both_lights_the_distance_and_the_speed(
    own: float, distance: float, still: tuple[int, ...], moving: tuple[int, ...]
) -> None:
    light = jnp.asarray([DIM, SHADE, BRIGHT] * 2)
    moves = jnp.asarray([False] * 3 + [True] * 3)
    kinds = silhouettes.kinds(jnp.asarray([own]), light, jnp.full((1, 6), distance), moves)
    assert tuple(np.asarray(kinds)[0]) == (*still, *moving)


def test_a_vague_enemy_is_read_after_its_time_and_an_unscanned_one_never() -> None:
    kind = jnp.asarray([UNREAD, FUZZY, FUZZY, CLEAR, CLEAR])
    in_view = jnp.asarray([60.0, 1.1, 1.3, 0.0, 0.1])
    assert np.asarray(silhouettes.readable(kind, in_view)).tolist() == [False, False, True, False, True]


def test_the_light_of_a_place_blends_the_corners_of_its_area() -> None:
    corners = jnp.asarray([0.0, 1.0, 0.6, 0.2])  # north-west, north-east, south-east, south-west
    low, high = jnp.asarray([0.0, 0.0]), jnp.asarray([100.0, 100.0])
    places = jnp.asarray([[0, 0, 0], [100, 0, 0], [100, 100, 0], [0, 100, 0], [50, 50, 0], [-9, -9, 0]], jnp.float32)
    light = silhouettes.light_at(corners[None], low[None], high[None], places)
    np.testing.assert_allclose(light, [0.0, 1.0, 0.6, 0.2, 0.45, 0.0], atol=1e-6)


def _first_shot(*, night: bool, target_light: float) -> tuple[bool, float]:
    """Whether a bot in full light ever aims at an enemy in sight that stands still, and the time of its first shot."""
    bots = _Bots(mapkeys.with_night_lighting(_hold_map(), night))
    aims, first = False, np.inf
    # The enemy stands 500 units from the first bot: nearer than the far range, past which dim light shows nothing.
    for step in range(60):
        orders = bots.call(step / 10, attacker=7, seen_by=(0,), target_light=target_light)
        aims |= int(orders.aim_agent[0]) >= 0
        if bool(orders.fire[0]):
            first = min(first, step / 10)
    return aims, first


def test_a_stock_bot_does_not_see_a_dark_enemy_on_a_night_map_only() -> None:
    assert _first_shot(night=True, target_light=DIM) == (False, np.inf)
    aims, first = _first_shot(night=False, target_light=DIM)
    assert aims
    assert first < np.inf


def test_a_stock_bot_fires_later_at_a_vague_enemy_on_a_night_map() -> None:
    (_, night), (_, day) = (_first_shot(night=n, target_light=SHADE) for n in (True, False))
    assert day <= silhouettes.SETTINGS.read[FUZZY] < night < np.inf


def test_an_enemy_in_bright_light_is_fired_at_on_a_night_map_as_by_day() -> None:
    assert _first_shot(night=True, target_light=BRIGHT) == _first_shot(night=False, target_light=BRIGHT)


@pytest.mark.parametrize(
    ("text", "night"),
    [
        ('"night_coop"\n{\n"NightLighting" "1"\n"checkpoint"\n{\n}\n}\n', True),
        ('"night_coop"\n{\n"nightlighting" "0"\n}\n', False),
        ('"night_coop"\n{\n"checkpoint"\n{\n"nightlighting" "1"\n}\n}\n', False),
        (None, False),
    ],
)
def test_the_key_goes_from_the_text_file_through_the_export_to_the_map(
    tmp_path: Path, text: str | None, night: bool
) -> None:
    script, keys = tmp_path / "night_coop.txt", tmp_path / f"night_coop{mapkeys.SUFFIX}"
    if text is not None:
        script.write_text(text, encoding="utf-8")
    assert mapkeys.read_night_lighting(keys) is False
    sim = mapkeys.with_night_lighting(_hold_map(), mapkeys.script_night_lighting(script))
    mapkeys.write_keys(sim, keys)
    assert mapkeys.read_night_lighting(keys) is night
    # A copy of the map with other fields keeps the key.
    assert mapkeys.night_lighting(replace(sim, map_name="other")) is night
    assert not mapkeys.night_lighting(_hold_map())
