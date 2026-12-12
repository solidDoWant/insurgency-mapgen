"""Low cover on the exam maps: behind it a crouched bot is hidden and a standing one is exposed, and with the
switch off the tables are the maps' own."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import cast

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import lowcover, trainer
from mapgen.sim.jaxmotor import CROUCH_EYE_HEIGHT, STAND_EYE_HEIGHT
from mapgen.sim.level0env import Level0Config, sight_clear
from mapgen.sim.level0tables import map_tables
from mapgen.sim.regions import Region, RegionSource
from tests.sim.test_hull_clip import SIDE, SPACING, _box_mesh, _yard


def _flat_yard() -> RegionSource:
    """The yard of the hull-clip tests without its crates: flat ground under every area."""
    nav = _yard("yard_coop").sim
    ground = (-200.0, -200.0, -20.0, SIDE * SPACING + 100.0, SIDE * SPACING + 100.0, 0.0)
    return RegionSource(nav, _box_mesh([ground]))


def _config(low_cover: bool) -> Level0Config:
    return replace(
        Level0Config(batch=4, episode_seconds=2.0),
        region_sources={"yard_coop": _flat_yard()},
        region_count=1,
        held_out=(),
        low_cover=low_cover,
    )


def test_the_low_cover_switch_is_off_by_default() -> None:
    assert Level0Config().low_cover is False


def test_the_cover_is_between_a_crouched_and_a_standing_eye() -> None:
    assert CROUCH_EYE_HEIGHT < lowcover.COVER_HEIGHT < STAND_EYE_HEIGHT


def test_with_the_switch_off_the_hull_field_is_the_flat_yard() -> None:
    tables = map_tables(_config(False))
    assert bool(tables.has_hull[0])
    codes = np.asarray(tables.hull_heights)[0, ..., 0]
    floors = codes[codes > np.iinfo(np.int16).min]
    assert floors.max() == floors.min()


def test_with_the_switch_on_the_field_has_a_wall_of_the_cover_height() -> None:
    off, on = map_tables(_config(False)), map_tables(_config(True))
    rise = (np.asarray(on.hull_heights)[0, ..., 0].max() - np.asarray(off.hull_heights)[0, ..., 0].max()) * 0.25
    assert rise == pytest.approx(lowcover.COVER_HEIGHT, abs=2.0)
    # The walls stand beside the links: every route link of the yard stays.
    assert np.array_equal(np.asarray(on.routes), np.asarray(off.routes))


def _across(box: np.ndarray, height: float) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """A point on each side of the wall (across its thin side) at eye `height`, and one standing eye behind it."""
    x0, y0, z0, x1, y1, _ = box
    if (x1 - x0) >= (y1 - y0):
        mid = (x0 + x1) / 2
        a, b = [mid, y0 - 20.0], [mid, y1 + 20.0]
    else:
        mid = (y0 + y1) / 2
        a, b = [x0 - 20.0, mid], [x1 + 20.0, mid]
    low = jnp.asarray([*a, z0 + height], jnp.float32)
    other = jnp.asarray([*b, z0 + STAND_EYE_HEIGHT], jnp.float32)
    return low, other, other


@pytest.mark.parametrize(("height", "seen"), [(STAND_EYE_HEIGHT, True), (CROUCH_EYE_HEIGHT, False)])
def test_behind_the_cover_a_crouched_bot_is_hidden_from_a_standing_eye_and_a_standing_bot_is_seen(
    height: float, seen: bool
) -> None:
    config = _config(True)
    tables = map_tables(config)
    grid = (tables.hull_heights, None, tables.hull_origin[0], jnp.int32(0))
    region = cast(Region, config.maps()[0])
    box = lowcover.cover_boxes(region)[12]
    hidden, watcher, _ = _across(box, height)
    assert bool(sight_clear(grid, watcher, hidden)) is seen


def test_without_the_cover_a_crouched_bot_in_the_same_place_is_seen() -> None:
    config = _config(False)
    tables = map_tables(config)
    grid = (tables.hull_heights, None, tables.hull_origin[0], jnp.int32(0))
    box = lowcover.cover_boxes(cast(Region, config.maps()[0]))[12]
    hidden, watcher, _ = _across(box, CROUCH_EYE_HEIGHT)
    assert bool(sight_clear(grid, watcher, hidden))


def test_the_train_config_switch_reaches_the_level0_config_and_is_off_by_default(tmp_path: Path) -> None:
    assert trainer.TrainConfig().low_cover is False
    assert trainer.Trainer(tmp_path, trainer.TrainConfig(low_cover=True))._env(4).low_cover is True
