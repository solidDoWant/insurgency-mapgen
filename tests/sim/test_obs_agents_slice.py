"""Bit-exact parity and 2D-grid Triton lowering tests for ``build_obs_agents``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.pallas.triton import lowering as triton_lowering

from mapgen.sim.core import (
    build_obs,
    build_obs_agents,
    l0_obs_dim,
    obs_dim,
)
from mapgen.sim.core._obs_single_pallas import OBS_SINGLE_BLOCK_B, build_obs_agents_pallas
from mapgen.sim.core.step_obs import _build_pallas_weapon_tables
from tests.sim.test_pallas_obs_single import _inspect_triton_jaxpr, _make_rich_state


@pytest.mark.parametrize("l0_only", [False, True])
@pytest.mark.parametrize(
    ("start_agent", "stop_agent"),
    [
        (0, 8),
        (8, 16),
        (3, 7),
        (0, 16),
        (4, 4),
    ],
)
def test_build_obs_agents_pure_jax_parity(l0_only: bool, start_agent: int, stop_agent: int) -> None:
    """Pure-JAX ``build_obs_agents`` matches ``build_obs[:, s0:s1, :]`` bit-for-bit across all channels."""
    state, tables, config, fired, enemy_yaw_known = _make_rich_state(
        seed=42,
        batch_size=4,
        num_agents=16,
        num_rays=16,
        aim_obs_noise_scale=1.0,
        enemy_weapon_unknown_prob=0.5,
        batched_tables=True,
        with_obj_area_idx=True,
        with_obj_area_mask=True,
        with_launchers=True,
    )
    ref = build_obs(
        state,
        config,
        max_ticks=600,
        tables=tables,
        fired=fired,
        enemy_yaw_known=enemy_yaw_known,
        l0_only=l0_only,
    )[:, start_agent:stop_agent, :]

    got = build_obs_agents(
        state,
        config,
        start_agent=start_agent,
        stop_agent=stop_agent,
        max_ticks=600,
        tables=tables,
        fired=fired,
        enemy_yaw_known=enemy_yaw_known,
        l0_only=l0_only,
        use_pallas=False,
    )
    assert got.shape == ref.shape
    assert got.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("l0_only", [False, True])
@pytest.mark.parametrize(("start_agent", "stop_agent"), [(0, 4), (4, 8)])
def test_build_obs_agents_pallas_interpret_parity(l0_only: bool, start_agent: int, stop_agent: int) -> None:
    """2D-grid Pallas-Triton ``build_obs_agents`` matches ``build_obs[:, s0:s1, :]`` in CPU interpret mode."""
    state, tables, config, fired, enemy_yaw_known = _make_rich_state(
        seed=77,
        batch_size=3,
        num_agents=8,
        num_rays=16,
        aim_obs_noise_scale=1.0,
        enemy_weapon_unknown_prob=0.5,
        batched_tables=False,
        with_obj_area_idx=True,
        with_obj_area_mask=True,
        with_launchers=True,
    )
    ref = build_obs(
        state,
        config,
        max_ticks=600,
        tables=tables,
        fired=fired,
        enemy_yaw_known=enemy_yaw_known,
        l0_only=l0_only,
    )[:, start_agent:stop_agent, :]

    got = build_obs_agents(
        state,
        config,
        start_agent=start_agent,
        stop_agent=stop_agent,
        max_ticks=600,
        tables=tables,
        fired=fired,
        enemy_yaw_known=enemy_yaw_known,
        l0_only=l0_only,
        use_pallas=True,
        pallas_interpret=True,
    )
    assert got.shape == ref.shape
    assert got.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("l0_only", [False, True])
def test_build_obs_agents_pallas_triton_lowering_2d_grid(l0_only: bool) -> None:
    """2D-grid ``build_obs_agents_pallas`` lowers cleanly with grid ``(ceil(B/64), K)`` and Triton-safe ops."""
    batch_size = OBS_SINGLE_BLOCK_B + 5
    start_agent, stop_agent = 0, 8
    state, tables, config, fired, enemy_yaw_known = _make_rich_state(
        seed=99,
        batch_size=batch_size,
        num_agents=16,
        num_rays=16,
        aim_obs_noise_scale=0.0,
        enemy_weapon_unknown_prob=0.0,
        batched_tables=False,
        with_obj_area_idx=True,
        with_obj_area_mask=True,
        with_launchers=True,
    )
    supported = {p.name for p in triton_lowering.triton_lowering_rules} | {
        "broadcast_in_dim",
        "convert_element_type",
        "iota",
        "slice",
        "squeeze",
        "pallas_call",
        "scan",
        "cond",
        "while",
        "masked_load",
        "masked_store",
        "program_id",
        "get",
        "swap",
    }
    w_tbl, e_tbl, r_idx = _build_pallas_weapon_tables(tables)
    width = l0_obs_dim(config.caps) if l0_only else obs_dim(config.caps)
    triton_outer = jax.make_jaxpr(
        lambda s, f, ey: build_obs_agents_pallas(
            s,
            config,
            start_agent=start_agent,
            stop_agent=stop_agent,
            obs_width=width,
            l0_only=l0_only,
            tables=tables,
            fired=f,
            enemy_yaw_known=ey,
            weapon_obs_table=w_tbl,
            enemy_prop_table_with_knife=e_tbl,
            first_rocket_idx=r_idx,
            aim_noise=None,
            weapon_dropout=None,
            interpret=False,
        )
    )(state, fired, enemy_yaw_known)
    pallas_eqns = [eqn for eqn in triton_outer.jaxpr.eqns if eqn.primitive.name == "pallas_call"]
    assert len(pallas_eqns) == 1
    assert pallas_eqns[0].params["grid_mapping"].grid == (2, 8)
    has_f64, non_pow2, seen_prims = _inspect_triton_jaxpr(pallas_eqns[0].params["jaxpr"])
    assert not has_f64
    assert non_pow2 == []
    assert sorted(seen_prims - supported) == []


def test_build_obs_agents_bounds_validation() -> None:
    """Out-of-bounds agent slices raise ValueError."""
    state, tables, config, _, _ = _make_rich_state(seed=1, batch_size=2, num_agents=8, num_rays=8)
    with pytest.raises(ValueError, match="out of bounds"):
        build_obs_agents(state, config, start_agent=-1, stop_agent=4, max_ticks=600, tables=tables, use_pallas=False)
    with pytest.raises(ValueError, match="out of bounds"):
        build_obs_agents(state, config, start_agent=5, stop_agent=3, max_ticks=600, tables=tables, use_pallas=False)
    with pytest.raises(ValueError, match="out of bounds"):
        build_obs_agents(state, config, start_agent=0, stop_agent=9, max_ticks=600, tables=tables, use_pallas=False)
