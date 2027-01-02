"""Unit and GPU parity tests for the ``jax.ffi`` + NVRTC fused observation assembly kernel."""

from __future__ import annotations

import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim._cuda_nvrtc import compile_module, cuda_available
from mapgen.sim.core import (
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    build_obs,
    build_obs_agents,
    build_obs_single,
    l0_obs_dim,
    obs_dim,
    sim_reset,
)
from mapgen.sim.core._cuda_ffi import (
    cuda_ffi_available,
    detect_cxx_compiler,
    stable_kernel_id,
)
from mapgen.sim.core._cuda_obs import (
    CUDA_OBS_AGENTS_KERNEL_NAME,
    CUDA_OBS_AGENTS_SOURCE,
    CUDA_OBS_BLOCK_B,
    build_obs_agents_cuda,
    supports_cuda_obs,
)
from mapgen.sim.core.step_obs import _build_pallas_weapon_tables
from tests.sim.test_pallas_obs_single import _make_rich_state


def test_obs_kernel_source_valid() -> None:
    """Verify CUDA obs kernel source defines integer typedefs first and has expected entrypoint."""
    first_constexpr = CUDA_OBS_AGENTS_SOURCE.index("static constexpr")
    for td in (
        "typedef signed char int8_t;",
        "typedef unsigned char uint8_t;",
        "typedef short int16_t;",
        "typedef int int32_t;",
        "typedef long long int64_t;",
    ):
        pos = CUDA_OBS_AGENTS_SOURCE.index(td)
        assert pos < first_constexpr, f"{td!r} must appear before constants header"

    assert f"void {CUDA_OBS_AGENTS_KERNEL_NAME}(" in CUDA_OBS_AGENTS_SOURCE
    kid1 = stable_kernel_id(CUDA_OBS_AGENTS_SOURCE, CUDA_OBS_AGENTS_KERNEL_NAME)
    kid2 = stable_kernel_id(CUDA_OBS_AGENTS_SOURCE, CUDA_OBS_AGENTS_KERNEL_NAME)
    assert kid1 == kid2
    assert kid1 != 0

    if cuda_available():
        mod = compile_module(CUDA_OBS_AGENTS_SOURCE, (CUDA_OBS_AGENTS_KERNEL_NAME,))
        assert mod[CUDA_OBS_AGENTS_KERNEL_NAME].name == CUDA_OBS_AGENTS_KERNEL_NAME


@pytest.mark.skipif(detect_cxx_compiler() is None, reason="No C++ compiler available")
def test_obs_kernel_source_cxx_syntax_check(tmp_path: Path) -> None:
    """Syntax-check ``CUDA_OBS_AGENTS_SOURCE`` with the host C++ compiler using minimal CUDA stubs."""
    compiler = detect_cxx_compiler()
    assert compiler is not None
    if any("zig" in part for part in compiler):
        pytest.skip("zig c++ cache rename is incompatible with -fsyntax-only; NVRTC compiles on GPU hosts")
    stub = """
#define __device__
#define __global__
#define __forceinline__ inline
#define __restrict__
struct _Dim3 { unsigned int x, y, z; };
static _Dim3 blockIdx, blockDim, threadIdx;
extern "C" {
float fminf(float, float);
float fmaxf(float, float);
float floorf(float);
float sinf(float);
float cosf(float);
float sqrtf(float);
float powf(float, float);
float tanhf(float);
float atan2f(float, float);
}
static inline float __int_as_float(int x) { return static_cast<float>(x); }
"""
    src_file = tmp_path / "cuda_obs_check.cc"
    src_file.write_text(stub + CUDA_OBS_AGENTS_SOURCE, encoding="utf-8")
    res = subprocess.run(
        [*compiler, "-fsyntax-only", "-std=c++17", "-Wall", "-Wextra", "-Wno-unknown-pragmas", str(src_file)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert res.returncode == 0, f"CUDA C++ syntax check failed:\n{res.stderr}"


def test_supports_cuda_obs_eligibility() -> None:
    """Verify ``supports_cuda_obs`` accepts valid slices/configs and rejects invalid ones."""
    state, tables, config, _, _ = _make_rich_state(seed=5, batch_size=2, num_agents=8, num_rays=16)

    assert supports_cuda_obs(state, config, start_agent=0, stop_agent=1, tables=tables) is True
    assert supports_cuda_obs(state, config, start_agent=0, stop_agent=8, tables=tables) is True
    assert supports_cuda_obs(state, config, start_agent=2, stop_agent=None, tables=None) is True

    assert supports_cuda_obs(state, config, start_agent=-1, stop_agent=4, tables=tables) is False
    assert supports_cuda_obs(state, config, start_agent=5, stop_agent=3, tables=tables) is False
    assert supports_cuda_obs(state, config, start_agent=0, stop_agent=9, tables=tables) is False

    bad_tables = tables._replace(objective_zones=jnp.zeros((2, 2), dtype=jnp.float32))
    assert supports_cuda_obs(state, config, start_agent=0, stop_agent=4, tables=bad_tables) is False


def test_obs_cuda_ffi_launcher_args_and_2d_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``build_obs_agents_cuda`` configures the 2D grid, block size, and exact FFI param counts."""
    batch_size = CUDA_OBS_BLOCK_B + 5
    start_agent, stop_agent = 0, 8
    state, tables, config, fired, enemy_yaw_known = _make_rich_state(
        seed=11,
        batch_size=batch_size,
        num_agents=16,
        num_rays=16,
        with_obj_area_idx=True,
        with_obj_area_mask=True,
        with_launchers=True,
    )
    captured: dict[str, Any] = {}

    def _fake_make_cuda_ffi_call(
        source: str,
        kernel_name: str,
        result_shape_dtypes: Any,
        *,
        grid: int | tuple[int, int, int],
        block: int | tuple[int, int, int],
        i32_args: tuple[int, ...] = (),
        f32_args: tuple[float, ...] = (),
        **kwargs: Any,
    ) -> Any:
        captured["source"] = source
        captured["kernel_name"] = kernel_name
        captured["result_shape_dtypes"] = result_shape_dtypes
        captured["grid"] = grid
        captured["block"] = block
        captured["i32_args"] = i32_args
        captured["f32_args"] = f32_args
        captured["kwargs"] = kwargs

        def _invoke(*inputs: jax.Array) -> jax.Array:
            captured["num_inputs"] = len(inputs)
            return jnp.zeros(result_shape_dtypes.shape, dtype=result_shape_dtypes.dtype)

        return _invoke

    monkeypatch.setattr("mapgen.sim.core._cuda_obs.make_cuda_ffi_call", _fake_make_cuda_ffi_call)
    w_tbl, e_tbl, r_idx = _build_pallas_weapon_tables(tables)
    width = obs_dim(config.caps)

    out = build_obs_agents_cuda(
        state,
        config,
        start_agent=start_agent,
        stop_agent=stop_agent,
        obs_width=width,
        l0_only=False,
        tables=tables,
        fired=fired,
        enemy_yaw_known=enemy_yaw_known,
        weapon_obs_table=w_tbl,
        enemy_prop_table_with_knife=e_tbl,
        first_rocket_idx=r_idx,
        aim_noise=None,
        weapon_dropout=None,
    )
    assert out.shape == (batch_size, stop_agent - start_agent, width)
    assert captured["kernel_name"] == CUDA_OBS_AGENTS_KERNEL_NAME
    assert captured["grid"] == (2, 8, 1)
    assert captured["block"] == (CUDA_OBS_BLOCK_B, 1, 1)
    assert captured["num_inputs"] == 70
    assert len(captured["i32_args"]) == 34
    assert len(captured["f32_args"]) == 1
    assert captured["num_inputs"] + 1 <= 128
    assert captured["num_inputs"] + 1 + len(captured["i32_args"]) + len(captured["f32_args"]) <= 192


@pytest.mark.parametrize("l0_only", [False, True])
def test_build_obs_agents_cpu_fallback_and_env_opt_out(
    l0_only: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With ``MAPGEN_CUDA_FFI=0`` (or on CPU), ``build_obs_agents`` and ``build_obs_single`` match pure JAX."""
    state, tables, config, fired, enemy_yaw_known = _make_rich_state(
        seed=23,
        batch_size=3,
        num_agents=10,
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
    )

    monkeypatch.setenv("MAPGEN_CUDA_FFI", "0")
    assert cuda_ffi_available() is False

    got_slice = build_obs_agents(
        state,
        config,
        start_agent=0,
        stop_agent=6,
        max_ticks=600,
        tables=tables,
        fired=fired,
        enemy_yaw_known=enemy_yaw_known,
        l0_only=l0_only,
    )
    got_single = build_obs_single(
        state,
        config,
        agent_idx=2,
        max_ticks=600,
        tables=tables,
        fired=fired,
        enemy_yaw_known=enemy_yaw_known,
        l0_only=l0_only,
    )
    np.testing.assert_allclose(np.asarray(got_slice), np.asarray(ref[:, 0:6, :]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(got_single), np.asarray(ref[:, 2, :]), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI + GPU backend unavailable")
@pytest.mark.parametrize("l0_only", [False, True])
@pytest.mark.parametrize(("start_agent", "stop_agent"), [(0, 1), (0, 8), (3, 7)])
@pytest.mark.parametrize("batched_tables", [False, True])
def test_cuda_ffi_obs_agents_gpu_parity(
    l0_only: bool,
    start_agent: int,
    stop_agent: int,
    batched_tables: bool,
) -> None:
    """Fused CUDA FFI ``build_obs_agents`` matches pure-JAX reference across all observation sections on GPU."""
    state, tables, config, fired, enemy_yaw_known = _make_rich_state(
        seed=101 + start_agent * 7 + int(l0_only) * 13 + int(batched_tables) * 29,
        batch_size=8,
        num_agents=16,
        num_rays=16,
        aim_obs_noise_scale=1.0,
        enemy_weapon_unknown_prob=0.5,
        batched_tables=batched_tables,
        with_obj_area_idx=True,
        with_obj_area_mask=True,
        with_launchers=True,
    )

    @jax.jit
    def _run_ffi(s: SimState, f: jax.Array, ey: jax.Array) -> jax.Array:
        return build_obs_agents(
            s,
            config,
            start_agent=start_agent,
            stop_agent=stop_agent,
            max_ticks=600,
            tables=tables,
            fired=f,
            enemy_yaw_known=ey,
            l0_only=l0_only,
        )

    @jax.jit
    def _run_ref(s: SimState, f: jax.Array, ey: jax.Array) -> jax.Array:
        return build_obs_agents(
            s,
            config,
            start_agent=start_agent,
            stop_agent=stop_agent,
            max_ticks=600,
            tables=tables,
            fired=f,
            enemy_yaw_known=ey,
            l0_only=l0_only,
            use_pallas=False,
        )

    ffi_out = _run_ffi(state, fired, enemy_yaw_known)
    ref_out = _run_ref(state, fired, enemy_yaw_known)
    expected_width = l0_obs_dim(config.caps) if l0_only else obs_dim(config.caps)
    assert ffi_out.shape == (8, stop_agent - start_agent, expected_width)
    assert ffi_out.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(ffi_out), np.asarray(ref_out), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI + GPU backend unavailable")
@pytest.mark.parametrize("l0_only", [False, True])
def test_cuda_ffi_obs_agents_edge_cases_gpu_parity(l0_only: bool) -> None:
    """Verify CUDA FFI obs parity with minimal tables, no gear/pickups/rays/sound, and non-multiple-of-64 batch."""
    batch_size = CUDA_OBS_BLOCK_B + 5
    num_agents = 8
    caps = BucketCaps(
        areas=4,
        edges=8,
        doors=1,
        breakables=1,
        agents=num_agents,
        ordnance=1,
        smoke=1,
        fire=1,
        rays=0,
        pickups=0,
    )
    config = SimConfig(
        caps=caps,
        enable_rays=False,
        enable_sound_perception=False,
        enable_explosives=False,
        enable_gear_toggles=False,
        aim_obs_noise_scale=0.0,
        enemy_weapon_unknown_prob=0.0,
    )
    tables = SimStaticTables(
        area_centers=jnp.zeros((4, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((4, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((4, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((8,), dtype=jnp.int32),
        edge_dst=jnp.zeros((8,), dtype=jnp.int32),
        edge_flags=jnp.zeros((8,), dtype=jnp.int16),
        walk_next=jnp.zeros((4, 4), dtype=jnp.int32),
        walk_dist=jnp.zeros((4, 4), dtype=jnp.float32),
        num_areas=jnp.int32(4),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
    )
    state, _ = sim_reset(jax.random.key(77), tables, config, batch_size=batch_size)
    state = state._replace(gear=None, pickups=None)
    # Inject a NaN into health on one lane to verify in-kernel sanitization matches pure JAX.
    state = state._replace(
        agents=state.agents._replace(
            health=state.agents.health.at[0, 0].set(jnp.float32(jnp.nan)),
            active_mask=state.agents.active_mask.at[1, 0].set(False),
        )
    )

    @jax.jit
    def _run_ffi(s: SimState) -> jax.Array:
        return build_obs_agents(
            s,
            config,
            start_agent=0,
            stop_agent=num_agents,
            max_ticks=600,
            tables=None,
            l0_only=l0_only,
        )

    @jax.jit
    def _run_ref(s: SimState) -> jax.Array:
        return build_obs_agents(
            s,
            config,
            start_agent=0,
            stop_agent=num_agents,
            max_ticks=600,
            tables=None,
            l0_only=l0_only,
            use_pallas=False,
        )

    ffi_out = _run_ffi(state)
    ref_out = _run_ref(state)
    assert bool(jnp.all(jnp.isfinite(ffi_out)))
    np.testing.assert_allclose(np.asarray(ffi_out), np.asarray(ref_out), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI + GPU backend unavailable")
@pytest.mark.parametrize("l0_only", [False, True])
@pytest.mark.parametrize("agent_idx", [0, 3])
def test_cuda_ffi_obs_single_gpu_parity(l0_only: bool, agent_idx: int) -> None:
    """Fused CUDA FFI ``build_obs_single`` matches pure-JAX reference on GPU."""
    state, tables, config, fired, enemy_yaw_known = _make_rich_state(
        seed=202 + agent_idx,
        batch_size=6,
        num_agents=10,
        num_rays=16,
        aim_obs_noise_scale=1.0,
        enemy_weapon_unknown_prob=0.5,
        batched_tables=False,
        with_obj_area_idx=False,
        with_obj_area_mask=False,
        with_launchers=True,
    )
    cfg_no_sound = replace(config, enable_sound_perception=False)

    for cfg_cur in (config, cfg_no_sound):

        @jax.jit
        def _run_ffi(s: SimState, f: jax.Array, ey: jax.Array, _cfg: SimConfig = cfg_cur) -> jax.Array:
            return build_obs_single(
                s,
                _cfg,
                agent_idx=agent_idx,
                max_ticks=600,
                tables=tables,
                fired=f,
                enemy_yaw_known=ey,
                l0_only=l0_only,
            )

        @jax.jit
        def _run_ref(s: SimState, f: jax.Array, ey: jax.Array, _cfg: SimConfig = cfg_cur) -> jax.Array:
            return build_obs_single(
                s,
                _cfg,
                agent_idx=agent_idx,
                max_ticks=600,
                tables=tables,
                fired=f,
                enemy_yaw_known=ey,
                l0_only=l0_only,
                use_pallas=False,
            )

        ffi_out = _run_ffi(state, fired, enemy_yaw_known)
        ref_out = _run_ref(state, fired, enemy_yaw_known)
        np.testing.assert_allclose(np.asarray(ffi_out), np.asarray(ref_out), rtol=1e-4, atol=1e-4)
