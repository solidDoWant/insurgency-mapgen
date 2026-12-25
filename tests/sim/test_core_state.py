"""Unit tests for the unified GPU simulator state PyTree and bucketing helpers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mapgen.sim.core.state as state_mod
from mapgen.sim.core import (
    AgentState,
    BucketCaps,
    MotorSubState,
    ObjectiveState,
    PerceptionState,
    SimConfig,
    SimState,
    SimStaticTables,
    WeaponSubState,
    WorldDynamicState,
    bucket_caps_for,
    init_empty_state,
    pad_to_cap,
    state_nbytes,
    valid_mask,
)

ALLOWED_NUMERIC_DTYPES = {
    np.dtype("float32"),
    np.dtype("int32"),
    np.dtype("int16"),
    np.dtype("int8"),
    np.dtype("bool"),
}
FORBIDDEN_64BIT_DTYPES = {
    np.dtype("float64"),
    np.dtype("int64"),
    np.dtype("uint64"),
}


def _make_minimal_tables(caps: BucketCaps) -> SimStaticTables:
    """Build minimal read-only static tables matching ``caps``."""
    return SimStaticTables(
        area_centers=jnp.zeros((caps.areas, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((caps.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.full((caps.areas, caps.areas), -1, dtype=jnp.int32),
        walk_dist=jnp.full((caps.areas, caps.areas), jnp.inf, dtype=jnp.float32),
        num_areas=jnp.asarray(12, dtype=jnp.int32),
        num_edges=jnp.asarray(24, dtype=jnp.int32),
        num_doors=jnp.asarray(3, dtype=jnp.int32),
        num_breakables=jnp.asarray(2, dtype=jnp.int32),
    )


def test_module_has_no_import_time_jax_arrays() -> None:
    for name, value in vars(state_mod).items():
        assert not isinstance(value, jax.Array), f"unexpected module-level JAX array: {name}"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ((0, 0, 0, 0, 1, 0), (64, 256, 16, 16, 2, 0)),
        ((1, 1, 1, 1, 2, 1), (64, 256, 16, 16, 2, 16)),
        ((64, 256, 16, 16, 16, 16), (64, 256, 16, 16, 16, 16)),
        ((65, 257, 17, 17, 17, 17), (128, 512, 32, 32, 32, 32)),
        ((128, 512, 32, 64, 8, 32), (128, 512, 32, 64, 8, 32)),
        ((300, 900, 5, 33, 5, 33), (512, 1024, 16, 64, 8, 64)),
    ],
)
def test_bucket_caps_power_of_two_and_floors(
    raw: tuple[int, int, int, int, int, int],
    expected: tuple[int, int, int, int, int, int],
) -> None:
    areas, edges, doors, breakables, agents, rays = raw
    caps = bucket_caps_for(
        areas=areas,
        edges=edges,
        doors=doors,
        breakables=breakables,
        agents=agents,
        rays=rays,
    )
    assert (caps.areas, caps.edges, caps.doors, caps.breakables, caps.agents, caps.rays) == expected
    assert caps.feature_mask_dims() == (
        ("areas", caps.areas),
        ("edges", caps.edges),
        ("doors", caps.doors),
        ("breakables", caps.breakables),
        ("rays", caps.rays),
    )


def test_bucket_caps_validation() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        bucket_caps_for(areas=-1, edges=10)
    with pytest.raises(ValueError, match=">= 0"):
        bucket_caps_for(areas=10, edges=10, rays=-4)
    with pytest.raises(ValueError, match=">= 1"):
        BucketCaps(areas=0)


def test_pad_to_cap_numpy_and_jax_edge_cases() -> None:
    empty = np.zeros((0, 3), dtype=np.float32)
    padded_empty = pad_to_cap(empty, 4, axis=0, fill_value=-1.0)
    assert isinstance(padded_empty, np.ndarray)
    assert padded_empty.shape == (4, 3)
    assert padded_empty.dtype == np.float32
    assert np.all(padded_empty == -1.0)

    exact = np.arange(16, dtype=np.int32).reshape(4, 4)
    same = pad_to_cap(exact, 4, axis=1)
    assert same is exact

    non_pow2 = jnp.arange(6, dtype=jnp.int32).reshape(2, 3)
    padded_jax = pad_to_cap(non_pow2, 8, axis=-1, fill_value=9)
    assert isinstance(padded_jax, jax.Array)
    assert padded_jax.shape == (2, 8)
    assert padded_jax.dtype == jnp.int32
    assert np.array_equal(np.asarray(padded_jax[:, :3]), np.asarray(non_pow2))
    assert np.all(np.asarray(padded_jax[:, 3:]) == 9)

    with pytest.raises(ValueError, match="exceeds cap"):
        pad_to_cap(exact, 3, axis=0)
    with pytest.raises(ValueError, match="out of bounds"):
        pad_to_cap(exact, 8, axis=2)


def test_valid_mask_scalar_and_batched() -> None:
    assert np.array_equal(valid_mask(0, 4), np.array([False, False, False, False]))
    assert np.array_equal(valid_mask(4, 4), np.array([True, True, True, True]))
    assert np.array_equal(valid_mask(3, 5), np.array([True, True, True, False, False]))

    np_batched = valid_mask(np.array([0, 2, 4], dtype=np.int32), 4)
    assert np_batched.shape == (3, 4)
    assert np_batched.dtype == np.bool_
    assert np.array_equal(
        np_batched,
        np.array(
            [
                [False, False, False, False],
                [True, True, False, False],
                [True, True, True, True],
            ]
        ),
    )

    jax_scalar = valid_mask(jnp.asarray(2, dtype=jnp.int32), 4)
    assert jax_scalar.shape == (4,)
    assert np.array_equal(np.asarray(jax_scalar), np.array([True, True, False, False]))

    jax_batched = valid_mask(jnp.asarray([1, 3], dtype=jnp.int32), 4)
    assert jax_batched.shape == (2, 4)
    assert np.array_equal(
        np.asarray(jax_batched),
        np.array([[True, False, False, False], [True, True, True, False]]),
    )


def test_init_empty_state_shapes_and_dtypes() -> None:
    batch_size = 8
    caps = bucket_caps_for(areas=70, edges=300, agents=16, rays=32)
    state = init_empty_state(jax.random.PRNGKey(42), batch_size, caps)

    assert isinstance(state, SimState)
    assert isinstance(state.agents, AgentState)
    assert isinstance(state.agents.motor, MotorSubState)
    assert isinstance(state.agents.weapon, WeaponSubState)
    assert isinstance(state.perception, PerceptionState)
    assert isinstance(state.world, WorldDynamicState)
    assert isinstance(state.objectives, ObjectiveState)

    leaves = jax.tree_util.tree_leaves(state)
    assert len(leaves) > 0
    for leaf in leaves:
        assert leaf.shape[0] == batch_size, f"expected leading axis {batch_size}, got {leaf.shape}"
        if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            continue
        dt = np.dtype(leaf.dtype)
        assert dt not in FORBIDDEN_64BIT_DTYPES, f"unexpected 64-bit leaf dtype: {dt}"
        if leaf is state.rng_key:
            assert dt == np.dtype("uint32")
        else:
            assert dt in ALLOWED_NUMERIC_DTYPES, f"unexpected leaf dtype: {dt}"

    assert state.perception.ray_ring.shape == (batch_size, caps.agents, caps.rays, 3)


def test_init_empty_state_avoids_x64_leaves() -> None:
    caps = bucket_caps_for(areas=64, edges=256, agents=4, rays=0)
    with jax.enable_x64(True):
        state = init_empty_state(jax.random.key(7), 3, caps)
    assert state.perception.ray_ring.shape == (3, 4, 0, 3)
    for leaf in jax.tree_util.tree_leaves(state):
        if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            continue
        assert np.dtype(leaf.dtype) not in FORBIDDEN_64BIT_DTYPES


def test_jit_donate_argnums_in_place() -> None:
    caps = bucket_caps_for(areas=64, edges=256, agents=4, rays=16)
    state = init_empty_state(jax.random.PRNGKey(0), 4, caps)

    @jax.jit(donate_argnums=(0,))
    def advance(st: SimState) -> SimState:
        return st._replace(
            tick=st.tick + jnp.int32(1),
            episode_return=st.episode_return + jnp.float32(0.5),
            agents=st.agents._replace(
                pos=st.agents.pos + jnp.float32(1.0),
                weapon=st.agents.weapon._replace(
                    fire_cooldown=jnp.maximum(jnp.float32(0.0), st.agents.weapon.fire_cooldown - jnp.float32(0.1))
                ),
            ),
            world=st.world._replace(
                breakable_hp=st.world.breakable_hp + jnp.float32(10.0),
            ),
        )

    out = advance(state)
    assert np.all(np.asarray(out.tick) == 1)
    assert np.allclose(np.asarray(out.episode_return), 0.5)
    assert np.allclose(np.asarray(out.agents.pos), 1.0)
    assert np.allclose(np.asarray(out.world.breakable_hp), 10.0)


def test_vmap_over_sim_state_with_static_tables() -> None:
    caps = bucket_caps_for(areas=64, edges=256, agents=4, rays=16)
    state = init_empty_state(jax.random.PRNGKey(1), 6, caps)
    tables = _make_minimal_tables(caps)

    def one_lane(st: SimState, tbl: SimStaticTables) -> SimState:
        next_area = (st.agents.area_idx + jnp.int32(2)) % tbl.num_areas
        return st._replace(
            tick=st.tick + jnp.int32(1),
            agents=st.agents._replace(
                area_idx=next_area,
                pos=st.agents.pos + tbl.area_centers[0],
            ),
        )

    stepped = jax.vmap(one_lane, in_axes=(0, None))(state, tables)
    assert stepped.tick.shape == (6,)
    assert np.all(np.asarray(stepped.tick) == 1)
    assert np.all(np.asarray(stepped.agents.area_idx) == 1)


def test_tree_util_roundtrip_and_disable_jit() -> None:
    caps = bucket_caps_for(areas=64, edges=256, agents=2, rays=16)
    with jax.disable_jit():
        state = init_empty_state(jax.random.PRNGKey(99), 2, caps)
        leaves, treedef = jax.tree_util.tree_flatten(state)
        rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert isinstance(rebuilt, SimState)
    for orig, rec in zip(jax.tree_util.tree_leaves(state), jax.tree_util.tree_leaves(rebuilt), strict=True):
        assert orig.shape == rec.shape
        assert orig.dtype == rec.dtype
        assert np.array_equal(np.asarray(orig), np.asarray(rec), equal_nan=True)


def test_sim_config_is_frozen_hashable_and_validated() -> None:
    cfg_a = SimConfig(caps=bucket_caps_for(areas=64, edges=256, agents=4, rays=16))
    cfg_b = SimConfig(caps=bucket_caps_for(areas=64, edges=256, agents=4, rays=16))
    assert cfg_a == cfg_b
    assert hash(cfg_a) == hash(cfg_b)
    with pytest.raises(ValueError, match="> 0"):
        SimConfig(dt=0.0)
    with pytest.raises(ValueError, match=">= 1"):
        SimConfig(max_move_substeps=0)
    with pytest.raises(ValueError, match=">= 1"):
        SimConfig(max_bounce_substeps=0)


def test_state_memory_footprint_for_1024_lanes_16_agents() -> None:
    caps = bucket_caps_for(areas=128, edges=512, doors=16, breakables=16, agents=16, rays=32)
    # Use jax.eval_shape so the footprint check stays fast and allocates no large host buffer.
    abstract_state = jax.eval_shape(lambda k: init_empty_state(k, 1024, caps), jax.random.PRNGKey(0))
    nbytes = state_nbytes(abstract_state)
    # Sanity ceiling: 1024 x 16 state should stay tiny relative to a 24 GB RTX 4090 (well under 128 MB).
    assert 0 < nbytes < 128 * 1024 * 1024
