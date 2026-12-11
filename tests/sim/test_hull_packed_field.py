"""A packed hull field keeps heights as 16-bit counts of an eighth of a unit and moves hulls as the float field does.

The floors and free heights were most of the bytes a level-0 tick reads on the GPU; packed, a move reads half.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.hullfield import HEIGHT_STEP, STANCE_HEIGHTS, hull_moves, pack_fields
from mapgen.sim.level0env import reset
from tests.sim.test_level0_device_loops import CONFIG as REGION_CONFIG

BOTS = 64


def _unpacked(heights: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Floors and roofs (world units) of packed fields, read as the format says: each layer's floor and roof codes
    side by side, above each map's base."""
    base = corners[:, 2].astype(np.float64)[:, None, None, None]
    floor_codes, roof_codes = heights[..., 0], heights[..., 1]
    floors = np.where(floor_codes == np.iinfo(np.int16).min, -np.inf, base + floor_codes * HEIGHT_STEP)
    return floors, base + roof_codes * HEIGHT_STEP


def test_packed_heights_are_at_most_half_a_step_off_and_exact_on_the_steps_grid() -> None:
    rng = np.random.default_rng(3)
    floors = rng.uniform(-1300.0, 1100.0, (2, 9, 9, 4)).astype(np.float32)
    floors[0, :4] = np.round(floors[0, :4] * 8.0) / 8.0
    floors[:, :, :, 3] = -np.inf
    free = rng.uniform(0.0, 300.0, floors.shape).astype(np.float32)
    free[1, 0, 0, 0] = 1e4
    origins = rng.uniform(-500.0, 500.0, (2, 2)).astype(np.float32)
    heights, corners = pack_fields(floors, free, origins)
    assert heights.dtype == np.int16
    assert heights.shape == (*floors.shape, 2)
    assert np.array_equal(corners[:, :2], origins)
    got_floors, got_roofs = _unpacked(heights, corners)
    has = np.isfinite(floors)
    assert np.array_equal(np.isfinite(got_floors), has)
    assert np.max(np.abs(got_floors[has] - floors[has])) <= HEIGHT_STEP / 2
    assert np.array_equal(got_floors[0, :4][has[0, :4]], floors[0, :4][has[0, :4]])
    roofs = floors.astype(np.float64) + free
    tall = free >= 1e4
    assert np.max(np.abs(got_roofs[has & ~tall] - roofs[has & ~tall])) <= HEIGHT_STEP / 2
    # An open sky is read at the highest code, still far over every floor of the map.
    assert got_roofs[1, 0, 0, 0] >= np.max(floors[1][has[1]]) + 2 * STANCE_HEIGHTS[0]


@pytest.mark.parametrize(("span", "fits"), [(7890.0, True), (7892.0, False)])
def test_a_map_whose_floors_span_more_than_the_codes_hold_is_refused(span: float, fits: bool) -> None:
    floors = np.full((1, 2, 1, 4), -np.inf, np.float32)
    floors[0, :, 0, 0] = [100.0, 100.0 + span]
    free = np.full(floors.shape, 1e4, np.float32)
    origins = np.zeros((1, 2), np.float32)
    if fits:
        pack_fields(floors, free, origins)
    else:
        with pytest.raises(ValueError, match="span"):
            pack_fields(floors, free, origins)


def test_bots_walking_stairs_on_a_packed_field_end_where_the_float_field_puts_them() -> None:
    # Steps 7.3 high (off the eighth-unit grid) and 8 deep from x 20, under a ceiling 150 over each step and 60
    # over a strip too low for a standing hull: bots walking up and across them are blocked and split their moves.
    floors = np.full((1, 60, 60, 4), -np.inf, np.float32)
    free = np.zeros((1, 60, 60, 4), np.float32)
    x = np.arange(60) * 8.0
    floors[0, :, :, 0] = np.clip(np.floor((x[:, None] - 12.0) / 8.0), 0.0, 8.0) * 7.3 + 403.1
    free[0, :, :, 0] = 150.0
    free[0, :, 30:40, 0] = 60.0
    origins = np.zeros((1, 2), np.float32)
    packed = pack_fields(floors, free, origins)
    rng = np.random.default_rng(1)
    here = np.c_[rng.uniform(40.0, 400.0, (BOTS, 2)), np.zeros(BOTS)].astype(np.float32)
    here[:, 2] = floors[0, (here[:, 0] // 8).astype(int), (here[:, 1] // 8).astype(int), 0]
    heading = rng.uniform(0.0, 2 * np.pi, BOTS)
    step = np.c_[17.0 * np.cos(heading), 17.0 * np.sin(heading), np.zeros(BOTS)].astype(np.float32)
    maps = jnp.zeros(BOTS, jnp.int32)
    rest = (jnp.full(BOTS, STANCE_HEIGHTS[0], jnp.float32), jnp.ones(BOTS, jnp.bool_))
    as_floats = (jnp.asarray(floors), jnp.asarray(free), maps, jnp.zeros((BOTS, 2), jnp.float32))
    as_packed = (jnp.asarray(packed[0]), None, maps, jnp.repeat(jnp.asarray(packed[1]), BOTS, 0))
    new, old = jnp.asarray(here), jnp.asarray(here)
    blocked = 0
    for _ in range(20):
        new_end, old_end = new + step, old + step
        new = jax.jit(hull_moves)(*as_packed, new, new_end, *rest)
        old = jax.jit(hull_moves)(*as_floats, old, old_end, *rest)
        assert float(jnp.max(jnp.abs(new[:, :2] - old[:, :2]))) <= 0.01
        assert float(jnp.max(jnp.abs(new[:, 2] - old[:, 2]))) <= HEIGHT_STEP / 2
        new_blocked = jnp.linalg.norm(new[:, :2] - new_end[:, :2], axis=-1) > 1e-2
        old_blocked = jnp.linalg.norm(old[:, :2] - old_end[:, :2], axis=-1) > 1e-2
        assert bool(jnp.all(new_blocked == old_blocked))
        blocked += int(jnp.sum(new_blocked))
    # The stairs stopped bots in many ticks, so the split moves were compared too.
    assert blocked > BOTS


def test_the_level0_state_carries_its_hull_fields_packed() -> None:
    state, _ = reset(jax.random.key(0), REGION_CONFIG)
    assert bool(jnp.any(state.has_hull))
    assert state.hull_heights.dtype == jnp.int16
    assert state.hull_heights.shape[-1] == 2
    assert state.hull_origin.shape[-1] == 3
