"""Unit and CPU C++ execution parity tests for the multi-kernel CUDA FFI pipeline and post-step kernels."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core._cuda_ffi import (
    CUDA_FFI_PIPELINE_TARGET,
    CUDA_FFI_TARGET,
    CudaPipelineStage,
    build_ffi_library,
    load_ffi_library,
    lookup_ffi_kernel,
    register_ffi_kernel,
    stable_kernel_id,
)
from mapgen.sim.core._cuda_perception import (
    CUDA_PERCEPTION_GLUE_SOURCE,
    CUDA_PERCEPTION_LOS_SOURCE,
)
from mapgen.sim.core._cuda_sim_step import (
    CUDA_DOORS_BREAKABLES_KERNEL_NAME,
    CUDA_DOORS_BREAKABLES_SOURCE,
    CUDA_OBJECTIVES_CORE_KERNEL_NAME,
    CUDA_OBJECTIVES_CORE_SOURCE,
    CUDA_OUTCOME_REWARD_KERNEL_NAME,
    CUDA_OUTCOME_REWARD_SOURCE,
    CUDA_WAYPOINTS_STEP_KERNEL_NAME,
    CUDA_WAYPOINTS_STEP_SOURCE,
    CudaPipelineBuilder,
    cuda_doors_breakables_step,
    cuda_outcome_reward_step,
    cuda_post_step_pipeline,
)
from mapgen.sim.core.bvh import build_sight_bvh
from mapgen.sim.core.doors import step_doors_and_breakables
from mapgen.sim.core.objectives import ObjectiveRules, step_objectives
from mapgen.sim.core.sight import step_perception
from mapgen.sim.core.state import (
    BREAKABLE_CRATE,
    OUTCOME_ATTACK_WIN,
    OUTCOME_DEFEND_WIN,
    OUTCOME_ONGOING,
    OUTCOME_TIMEOUT,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_NONE,
    TEAM_SECURITY,
    WEAPON_SLOT_KNIFE,
    BucketCaps,
    GearToggleState,
    SimConfig,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.core.step import _outcome_reward
from mapgen.sim.core.step_waypoints import advance_waypoint_state


def _compile_cpu_kernel(
    tmp_path_factory: pytest.TempPathFactory,
    tag: str,
    cuda_src: str,
    kernel_name: str,
) -> tuple[ctypes.CDLL, Any, Any, Any]:
    """Compile a CUDA C++ kernel into a host-callable shared library for CPU parity testing."""
    gxx = shutil.which("g++")
    assert gxx is not None
    host_prefix = (
        "#include <math.h>\n"
        "struct dim3_stub { unsigned int x, y, z; };\n"
        "static dim3_stub blockIdx = {0, 0, 0};\n"
        "static dim3_stub blockDim = {1, 1, 1};\n"
        "static dim3_stub threadIdx = {0, 0, 0};\n"
        "static inline void __syncthreads() {}\n"
        "#define __global__\n"
        "#define __device__\n"
        "#define __forceinline__ inline\n"
        "#define __shared__\n"
        "#define __restrict__ __restrict\n"
    )
    host_wrapper = (
        '\nextern "C" void host_set_launch(unsigned int bx, unsigned int bdx, unsigned int tx) {\n'
        "  blockIdx.x = bx; blockDim.x = bdx; threadIdx.x = tx;\n"
        "}\n"
    )
    build_dir = tmp_path_factory.mktemp(tag)
    src_path = build_dir / f"{tag}.cpp"
    so_path = build_dir / f"{tag}.so"
    src_path.write_text(host_prefix + cuda_src + host_wrapper, encoding="utf-8")
    res = subprocess.run(
        [gxx, "-shared", "-fPIC", "-O2", "-std=c++17", "-Wno-unknown-pragmas", "-o", str(so_path), str(src_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Failed to compile CPU kernel harness {tag}:\n{res.stderr}"
    lib = ctypes.CDLL(str(so_path))
    set_launch = lib.host_set_launch
    set_launch.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]
    kernel_fn = getattr(lib, kernel_name)
    return lib, set_launch, kernel_fn, so_path


@pytest.fixture(scope="module")
def doors_cpu_harness(tmp_path_factory: pytest.TempPathFactory) -> tuple[ctypes.CDLL, Any, Any, Any]:
    return _compile_cpu_kernel(
        tmp_path_factory,
        "doors_brk_cpu",
        CUDA_DOORS_BREAKABLES_SOURCE,
        CUDA_DOORS_BREAKABLES_KERNEL_NAME,
    )


@pytest.fixture(scope="module")
def outcome_cpu_harness(tmp_path_factory: pytest.TempPathFactory) -> tuple[ctypes.CDLL, Any, Any, Any]:
    return _compile_cpu_kernel(
        tmp_path_factory,
        "outcome_rew_cpu",
        CUDA_OUTCOME_REWARD_SOURCE,
        CUDA_OUTCOME_REWARD_KERNEL_NAME,
    )


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ unavailable")
def test_ffi_trampoline_compiles_with_pipeline_symbol() -> None:
    """Verify the C++ XLA FFI trampoline builds cleanly and exports both single and pipeline handlers."""
    so_path = build_ffi_library()
    assert so_path.is_file()
    lib = load_ffi_library()
    assert hasattr(lib, "mapgen_cuda_ffi_launch")
    assert hasattr(lib, "mapgen_cuda_ffi_pipeline_launch")
    assert CUDA_FFI_TARGET != CUDA_FFI_PIPELINE_TARGET

    kid = stable_kernel_id('extern "C" __global__ void k() {}', "k")
    assert kid != 0
    register_ffi_kernel(kid, 0x12345678)
    assert lookup_ffi_kernel(kid) == 0x12345678


def test_cuda_pipeline_builder_buffer_and_alias_resolution() -> None:
    """Verify named buffer indexing, input-output aliasing, and error checks in CudaPipelineBuilder."""
    b = CudaPipelineBuilder()
    x = jnp.zeros((4,), dtype=jnp.float32)
    y = jnp.ones((4,), dtype=jnp.float32)
    b.add_input("x", x).add_input("y", y)
    b.add_output("x_next", jax.ShapeDtypeStruct((4,), jnp.float32), alias_of="x")
    b.add_output("tmp", jax.ShapeDtypeStruct((4,), jnp.float32))
    b.add_stage("src_a", "k_a", grid=1, block=32, buffers=("x", "y", "tmp"), i32_args=(4,))
    b.add_stage("src_b", "k_b", grid=1, block=32, buffers=("tmp", "x_next"), f32_args=(0.5,))

    stages, out_specs, aliases = b.resolve_buffer_indices()
    assert len(stages) == 2
    assert len(out_specs) == 2
    assert aliases == {0: 0}
    # Unified buffer order: inputs [0=x, 1=y], outputs [2=x_next, 3=tmp]
    assert stages[0].buf_indices == (0, 1, 3)
    assert stages[1].buf_indices == (3, 2)
    assert stages[0].i32_args == (4,)
    assert stages[1].f32_args == (0.5,)

    with pytest.raises(ValueError, match="Duplicate"):
        b.add_input("x", x)
    with pytest.raises(ValueError, match="not a registered input"):
        b.add_output("bad", jax.ShapeDtypeStruct((4,), jnp.float32), alias_of="missing")
    with pytest.raises(ValueError, match="already aliased"):
        b.add_output("dup_alias", jax.ShapeDtypeStruct((4,), jnp.float32), alias_of="x")

    b_bad = CudaPipelineBuilder().add_input("a", x)
    b_bad.add_stage("s", "k", grid=1, block=1, buffers=("a", "nope"))
    with pytest.raises(KeyError, match="Unknown pipeline buffer"):
        b_bad.resolve_buffer_indices()


def _make_fake_ffi_launcher(set_launch: Any, kernel_fn: Any) -> Any:
    """Return a drop-in mock for ``make_cuda_ffi_call`` that runs ``kernel_fn`` on CPU."""

    def _fake_make_cuda_ffi_call(
        _source: str,
        _kernel_name: str,
        result_shape_dtypes: Any,
        *,
        grid: int | tuple[int, int, int],
        block: int | tuple[int, int, int],
        shared_mem: int = 0,
        i32_args: Any = (),
        f32_args: Any = (),
        i64_args: Any = (),
        **_kwargs: Any,
    ) -> Any:
        del shared_mem
        gx = int(grid) if isinstance(grid, int) else int(grid[0])
        bx = int(block) if isinstance(block, int) else int(block[0])
        specs = result_shape_dtypes if isinstance(result_shape_dtypes, tuple) else (result_shape_dtypes,)

        def _invoke(*inputs: jax.Array) -> Any:
            in_np = [np.ascontiguousarray(np.asarray(arr)) for arr in inputs]
            out_np = [np.zeros(s.shape, dtype=np.dtype(s.dtype)) for s in specs]
            c_args: list[Any] = [ctypes.c_void_p(a.ctypes.data) for a in in_np]
            c_args.extend(ctypes.c_void_p(a.ctypes.data) for a in out_np)
            c_args.extend(ctypes.c_int32(int(v)) for v in i32_args)
            c_args.extend(ctypes.c_float(float(v)) for v in f32_args)
            c_args.extend(ctypes.c_int64(int(v)) for v in i64_args)
            for b_idx in range(gx):
                for t_idx in range(bx):
                    set_launch(b_idx, bx, t_idx)
                    kernel_fn(*c_args)
            out_jnp = tuple(jnp.asarray(a) for a in out_np)
            return out_jnp if isinstance(result_shape_dtypes, tuple) else out_jnp[0]

        return _invoke

    return _fake_make_cuda_ffi_call


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ unavailable")
@pytest.mark.parametrize("batched_doors", [False, True])
@pytest.mark.parametrize("with_openable_mask", [False, True])
@pytest.mark.parametrize("with_stage_adv", [False, True])
def test_cuda_doors_breakables_cpp_cpu_parity(
    doors_cpu_harness: tuple[ctypes.CDLL, Any, Any, Any],
    monkeypatch: pytest.MonkeyPatch,
    batched_doors: bool,
    with_openable_mask: bool,
    with_stage_adv: bool,
) -> None:
    """Verify bit-exact CPU C++ execution parity of ``cuda_doors_breakables_kernel`` vs pure JAX."""
    _lib, set_launch, kernel_fn, _so = doors_cpu_harness
    monkeypatch.setattr(
        "mapgen.sim.core._cuda_sim_step.make_cuda_ffi_call",
        _make_fake_ffi_launcher(set_launch, kernel_fn),
    )

    batch, num_agents, num_doors, num_brk = 4, 6, 5, 8
    caps = BucketCaps(agents=num_agents, doors=num_doors, breakables=num_brk)
    state = init_empty_state(jax.random.PRNGKey(7), batch, caps)

    rng = np.random.default_rng(123)
    pos = rng.uniform(-150.0, 150.0, size=(batch, num_agents, 3)).astype(np.float32)
    alive = rng.random((batch, num_agents)) > 0.25
    active = rng.random((batch, num_agents)) > 0.15
    # Place agent 0 of lane 0 right next to door 0
    pos[0, 0] = [10.0, 10.0, 0.0]
    alive[0, 0] = True
    active[0, 0] = True
    agents = state.agents._replace(
        pos=jnp.asarray(pos),
        alive=jnp.asarray(alive),
        active_mask=jnp.asarray(active),
    )

    # Include intentionally reversed min/max corners to verify fminf/fmaxf normalization
    raw_door_bounds = np.asarray(
        [
            [20.0, 20.0, 80.0, 0.0, 0.0, 0.0],
            [200.0, 200.0, 0.0, 220.0, 220.0, 90.0],
            [-120.0, -120.0, 0.0, -100.0, -100.0, 90.0],
            [50.0, -50.0, 0.0, 60.0, -40.0, 90.0],
            [500.0, 500.0, 0.0, 510.0, 510.0, 90.0],
        ],
        dtype=np.float32,
    )
    door_bounds = (
        jnp.broadcast_to(jnp.asarray(raw_door_bounds)[None, :, :], (batch, num_doors, 6))
        if batched_doors
        else jnp.asarray(raw_door_bounds)
    )
    door_valid = jnp.asarray([True, True, True, True, False], dtype=jnp.bool_)
    door_openable = jnp.asarray([True, False, True, True, True], dtype=jnp.bool_) if with_openable_mask else None

    brk_bounds = jnp.zeros((num_brk, 6), dtype=jnp.float32)
    brk_valid = jnp.asarray([True, True, True, True, True, True, False, False], dtype=jnp.bool_)
    world = state.world._replace(
        door_open=jnp.asarray(rng.random((batch, num_doors)) > 0.7, dtype=jnp.bool_),
        breakable_hp=jnp.asarray(rng.uniform(-5.0, 100.0, size=(batch, num_brk)), dtype=jnp.float32),
    )

    tables = SimStaticTables(
        area_centers=jnp.zeros((8, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((8, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((8, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((8,), dtype=jnp.int32),
        edge_dst=jnp.zeros((8,), dtype=jnp.int32),
        edge_flags=jnp.zeros((8,), dtype=jnp.int16),
        walk_next=jnp.zeros((8, 8), dtype=jnp.int32),
        walk_dist=jnp.zeros((8, 8), dtype=jnp.float32),
        num_areas=jnp.int32(8),
        num_edges=jnp.int32(8),
        num_doors=jnp.int32(4),
        num_breakables=jnp.int32(6),
        door_bounds=door_bounds,
        door_valid=door_valid,
        door_player_openable=door_openable,
        breakable_bounds=brk_bounds,
        breakable_valid=brk_valid,
    )

    stage_adv = jnp.asarray([False, True, False, True], dtype=jnp.bool_) if with_stage_adv else None
    bullet_dmg = jnp.asarray(rng.uniform(-2.0, 60.0, size=(batch, num_brk)), dtype=jnp.float32)
    blast_dmg = jnp.asarray(rng.uniform(-1.0, 50.0, size=(batch, num_brk)), dtype=jnp.float32)

    ref = step_doors_and_breakables(
        agents,
        world,
        tables,
        stage_advanced=stage_adv,
        bullet_breakable_damage=bullet_dmg,
        blast_breakable_damage=blast_dmg,
        use_cuda_ffi=False,
    )
    got = cuda_doors_breakables_step(
        agents,
        world,
        tables,
        stage_advanced=stage_adv,
        bullet_breakable_damage=bullet_dmg,
        blast_breakable_damage=blast_dmg,
    )
    np.testing.assert_array_equal(np.asarray(got.door_open), np.asarray(ref.door_open))
    np.testing.assert_allclose(np.asarray(got.breakable_hp), np.asarray(ref.breakable_hp), atol=1e-6, rtol=0.0)


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ unavailable")
@pytest.mark.parametrize("attacking_team", [TEAM_SECURITY, TEAM_INSURGENT])
def test_cuda_outcome_reward_cpp_cpu_parity(
    outcome_cpu_harness: tuple[ctypes.CDLL, Any, Any, Any],
    monkeypatch: pytest.MonkeyPatch,
    attacking_team: int,
) -> None:
    """Verify bit-exact CPU C++ execution parity of ``cuda_outcome_reward_kernel`` vs pure JAX."""
    _lib, set_launch, kernel_fn, _so = outcome_cpu_harness
    monkeypatch.setattr(
        "mapgen.sim.core._cuda_sim_step.make_cuda_ffi_call",
        _make_fake_ffi_launcher(set_launch, kernel_fn),
    )

    batch, num_agents, max_ticks = 8, 6, 100
    prev_tick = jnp.asarray([0, 50, 99, 99, 100, 12, 99, 40], dtype=jnp.int32)
    prev_outcome = jnp.asarray(
        [
            OUTCOME_ONGOING,
            OUTCOME_ONGOING,
            OUTCOME_ONGOING,
            OUTCOME_ONGOING,
            OUTCOME_ONGOING,
            OUTCOME_ATTACK_WIN,  # already terminal
            OUTCOME_DEFEND_WIN,  # already terminal at max_ticks-1
            OUTCOME_ONGOING,
        ],
        dtype=jnp.int8,
    )
    next_outcome = jnp.asarray(
        [
            OUTCOME_ONGOING,
            OUTCOME_ATTACK_WIN,
            OUTCOME_ONGOING,  # just truncated!
            OUTCOME_DEFEND_WIN,  # terminated at max_ticks-1
            OUTCOME_ONGOING,  # already >= max_ticks
            OUTCOME_DEFEND_WIN,  # should stay frozen
            OUTCOME_ONGOING,  # should stay frozen
            OUTCOME_TIMEOUT,  # timeout -> defender win
        ],
        dtype=jnp.int8,
    )
    rng = np.random.default_rng(99)
    prev_ep_ret = jnp.asarray(rng.uniform(-2.0, 2.0, size=(batch, num_agents)), dtype=jnp.float32)
    active_mask = jnp.asarray(rng.random((batch, num_agents)) > 0.2, dtype=jnp.bool_)
    team = jnp.asarray(
        rng.choice([TEAM_SECURITY, TEAM_INSURGENT, TEAM_NONE], size=(batch, num_agents)),
        dtype=jnp.int8,
    )

    # Pure-JAX reference matching sim_step
    was_terminal = prev_outcome != OUTCOME_ONGOING
    next_tick_raw = prev_tick + jnp.int32(1)
    just_truncated = (
        (~was_terminal)
        & (next_outcome == OUTCOME_ONGOING)
        & (prev_tick < jnp.int32(max_ticks))
        & (next_tick_raw >= jnp.int32(max_ticks))
    )
    ref_rew = _outcome_reward(
        was_terminal=was_terminal,
        next_outcome=next_outcome,
        just_truncated=just_truncated,
        active_mask=active_mask,
        team=team,
        attacking_team=attacking_team,
    )
    ref_ep_ret = jnp.where(was_terminal[:, None], prev_ep_ret, prev_ep_ret + ref_rew)
    ref_tick = jnp.where(was_terminal, prev_tick, next_tick_raw)
    final_outcome = jnp.where(was_terminal, prev_outcome, next_outcome)
    ref_term = final_outcome != OUTCOME_ONGOING
    ref_trunc = (~ref_term) & (ref_tick >= jnp.int32(max_ticks))

    for mt_arg in (max_ticks, jnp.int32(max_ticks), jnp.full((batch,), max_ticks, dtype=jnp.int32)):
        got_rew, got_ep_ret, got_tick, got_term, got_trunc = cuda_outcome_reward_step(
            prev_tick=prev_tick,
            prev_outcome=prev_outcome,
            next_outcome=next_outcome,
            prev_episode_return=prev_ep_ret,
            active_mask=active_mask,
            team=team,
            max_ticks=mt_arg,
            attacking_team=attacking_team,
        )
        np.testing.assert_array_equal(np.asarray(got_rew), np.asarray(ref_rew))
        np.testing.assert_allclose(np.asarray(got_ep_ret), np.asarray(ref_ep_ret), atol=1e-6, rtol=0.0)
        np.testing.assert_array_equal(np.asarray(got_tick), np.asarray(ref_tick))
        np.testing.assert_array_equal(np.asarray(got_term), np.asarray(ref_term))
        np.testing.assert_array_equal(np.asarray(got_trunc), np.asarray(ref_trunc))


@pytest.fixture(scope="module")
def perception_pipeline_cpu_harness(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[ctypes.CDLL, Any, dict[str, Any]]:
    """Compile all 4 perception pipeline CUDA C++ kernels into one host-callable CPU .so."""
    gxx = shutil.which("g++")
    assert gxx is not None
    host_prefix = (
        "#include <math.h>\n"
        "struct dim3_stub { unsigned int x, y, z; };\n"
        "static dim3_stub blockIdx = {0, 0, 0};\n"
        "static dim3_stub blockDim = {1, 1, 1};\n"
        "static dim3_stub threadIdx = {0, 0, 0};\n"
        "static inline void __syncthreads() {}\n"
        "#define __global__\n"
        "#define __device__\n"
        "#define __forceinline__ inline\n"
        "#define __shared__\n"
        "#define __restrict__ __restrict\n"
    )
    host_wrapper = (
        '\nextern "C" void host_set_launch(unsigned int bx, unsigned int bdx, unsigned int tx) {\n'
        "  blockIdx.x = bx; blockDim.x = bdx; threadIdx.x = tx;\n"
        "}\n"
    )
    # Strip duplicate typedefs from CUDA_PERCEPTION_LOS_SOURCE when combining into one TU.
    los_no_typedefs = "\n".join(
        line for line in CUDA_PERCEPTION_LOS_SOURCE.splitlines() if not line.startswith("typedef ")
    )
    build_dir = tmp_path_factory.mktemp("perc_pipeline_cpu")
    src_path = build_dir / "perc_pipeline_cpu.cpp"
    so_path = build_dir / "perc_pipeline_cpu.so"
    src_path.write_text(host_prefix + CUDA_PERCEPTION_GLUE_SOURCE + "\n" + los_no_typedefs + host_wrapper, "utf-8")
    res = subprocess.run(
        [gxx, "-shared", "-fPIC", "-O2", "-std=c++17", "-Wno-unknown-pragmas", "-o", str(so_path), str(src_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Failed to compile perception pipeline CPU harness:\n{res.stderr}"
    lib = ctypes.CDLL(str(so_path))
    set_launch = lib.host_set_launch
    set_launch.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]
    fns = {
        "cuda_perception_agent_pre_kernel": lib.cuda_perception_agent_pre_kernel,
        "cuda_perception_pair_pre_kernel": lib.cuda_perception_pair_pre_kernel,
        "cuda_perception_los_kernel": lib.cuda_perception_los_kernel,
        "cuda_perception_post_kernel": lib.cuda_perception_post_kernel,
    }
    return lib, set_launch, fns


def _make_fake_pipeline_launcher(set_launch: Any, fns: dict[str, Any]) -> Any:
    """Drop-in mock for ``make_cuda_ffi_pipeline`` executing every stage sequentially on CPU."""

    def _fake_make_cuda_ffi_pipeline(
        stages: tuple[CudaPipelineStage, ...] | list[CudaPipelineStage],
        result_shape_dtypes: Any,
        **_kwargs: Any,
    ) -> Any:
        specs = result_shape_dtypes if isinstance(result_shape_dtypes, tuple) else (result_shape_dtypes,)

        def _invoke(*inputs: jax.Array) -> Any:
            in_np = [np.ascontiguousarray(np.asarray(arr)) for arr in inputs]
            out_np = [np.zeros(s.shape, dtype=np.dtype(s.dtype)) for s in specs]
            all_bufs = in_np + out_np
            for st in stages:
                kfn = fns[st.kernel_name]
                gx = int(st.grid) if isinstance(st.grid, int) else int(st.grid[0])
                bx = int(st.block) if isinstance(st.block, int) else int(st.block[0])
                c_args: list[Any] = [ctypes.c_void_p(all_bufs[bi].ctypes.data) for bi in st.buf_indices]
                c_args.extend(ctypes.c_int32(int(v)) for v in st.i32_args)
                c_args.extend(ctypes.c_float(float(v)) for v in st.f32_args)
                c_args.extend(ctypes.c_int64(int(v)) for v in st.i64_args)
                for b_idx in range(gx):
                    for t_idx in range(bx):
                        set_launch(b_idx, bx, t_idx)
                        kfn(*c_args)
            out_jnp = tuple(jnp.asarray(a) for a in out_np)
            return out_jnp if isinstance(result_shape_dtypes, tuple) else out_jnp[0]

        return _invoke

    return _fake_make_cuda_ffi_pipeline


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ unavailable")
@pytest.mark.parametrize("sight_mode", ["none", "2d", "3d", "4d"])
@pytest.mark.parametrize("is_night", [False, True])
@pytest.mark.parametrize("enable_low_light", [False, True])
def test_cuda_perception_pipeline_cpp_cpu_parity(  # noqa: PLR0915
    perception_pipeline_cpu_harness: tuple[ctypes.CDLL, Any, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    sight_mode: str,
    is_night: bool,
    enable_low_light: bool,
) -> None:
    """Verify bit-exact CPU C++ execution parity of the 4-stage perception pipeline vs pure-JAX ``step_perception``."""
    _lib, set_launch, fns = perception_pipeline_cpu_harness
    monkeypatch.setattr(
        "mapgen.sim.core._cuda_perception.make_cuda_ffi_pipeline",
        _make_fake_pipeline_launcher(set_launch, fns),
    )

    batch, num_agents, area_cap = 3, 5, 6
    caps = BucketCaps(agents=num_agents, areas=area_cap, doors=2, breakables=2, rays=0)
    config = SimConfig(
        caps=caps,
        enable_rays=False,
        is_night_map=is_night,
        enable_low_light=enable_low_light,
    )
    state = init_empty_state(jax.random.PRNGKey(11), batch, caps)
    rng = np.random.default_rng(77)

    pos = rng.uniform(-300.0, 300.0, size=(batch, num_agents, 3)).astype(np.float32)
    pos[..., 2] = rng.uniform(0.0, 40.0, size=(batch, num_agents)).astype(np.float32)
    yaw = rng.uniform(-180.0, 180.0, size=(batch, num_agents)).astype(np.float32)
    pitch = rng.uniform(-45.0, 45.0, size=(batch, num_agents)).astype(np.float32)
    stance = rng.choice([STANCE_STAND, STANCE_CROUCH, STANCE_PRONE], size=(batch, num_agents)).astype(np.int8)
    alive = rng.random((batch, num_agents)) > 0.15
    active = rng.random((batch, num_agents)) > 0.1
    area_idx = rng.integers(-1, area_cap, size=(batch, num_agents), dtype=np.int32)
    eye_h = rng.choice([0.0, 44.0, 53.0, 64.0], size=(batch, num_agents)).astype(np.float32)
    lean_off = rng.uniform(-12.0, 12.0, size=(batch, num_agents, 3)).astype(np.float32)
    fire_cd = rng.choice([0.0, 0.08], size=(batch, num_agents)).astype(np.float32)
    supp_w = rng.random((batch, num_agents)) > 0.5
    slot = rng.choice([0, 1, WEAPON_SLOT_KNIFE], size=(batch, num_agents)).astype(np.int8)

    agents = state.agents._replace(
        pos=jnp.asarray(pos),
        yaw=jnp.asarray(yaw),
        pitch=jnp.asarray(pitch),
        stance=jnp.asarray(stance),
        alive=jnp.asarray(alive),
        active_mask=jnp.asarray(active),
        area_idx=jnp.asarray(area_idx),
        motor=state.agents.motor._replace(eye_height=jnp.asarray(eye_h), lean_offsets=jnp.asarray(lean_off)),
        weapon=state.agents.weapon._replace(
            fire_cooldown=jnp.asarray(fire_cd),
            suppressed_weapon=jnp.asarray(supp_w),
            slot=jnp.asarray(slot),
        ),
    )
    perc = state.perception._replace(
        held_look_ok=jnp.asarray(rng.random((batch, num_agents, num_agents)) > 0.5),
        held_look_ttl=jnp.asarray(rng.integers(0, 4, size=(batch, num_agents, num_agents), dtype=np.int16)),
        blind_ticks=jnp.asarray(rng.integers(0, 10, size=(batch, num_agents), dtype=np.int16)),
        deaf_ticks=jnp.asarray(rng.integers(0, 5, size=(batch, num_agents), dtype=np.int16)),
        suppression=jnp.asarray(rng.uniform(0.0, 1.0, size=(batch, num_agents)), dtype=jnp.float32),
        suppression_hold_timer=jnp.asarray(rng.uniform(0.0, 0.2, size=(batch, num_agents)), dtype=jnp.float32),
        deaf_hearing_scale=jnp.asarray(rng.uniform(0.2, 1.0, size=(batch, num_agents)), dtype=jnp.float32),
    )
    world = state.world._replace(
        smoke_pos=jnp.asarray(rng.uniform(-100.0, 100.0, size=state.world.smoke_pos.shape), dtype=jnp.float32),
        smoke_ttl=jnp.asarray(rng.integers(0, 100, size=state.world.smoke_ttl.shape), dtype=jnp.int16),
        smoke_active=jnp.asarray(rng.random(state.world.smoke_active.shape) > 0.7),
        fire_pos=jnp.asarray(rng.uniform(-100.0, 100.0, size=state.world.fire_pos.shape), dtype=jnp.float32),
        fire_active=jnp.asarray(rng.random(state.world.fire_active.shape) > 0.8),
        door_open=jnp.asarray([[False, True], [True, False], [False, False]], dtype=jnp.bool_),
        breakable_hp=jnp.asarray([[50.0, 0.0], [10.0, 20.0], [0.0, 0.0]], dtype=jnp.float32),
    )

    if sight_mode == "none":
        sight_tbl = None
    elif sight_mode == "2d":
        sight_tbl = jnp.asarray(rng.random((area_cap, area_cap)) > 0.25, dtype=jnp.bool_)
    elif sight_mode == "3d":
        sight_tbl = jnp.asarray(rng.random((batch, area_cap, area_cap)) > 0.25, dtype=jnp.bool_)
    else:
        sight_tbl = jnp.asarray(rng.random((area_cap, area_cap, 3, 3)) > 0.25, dtype=jnp.bool_)

    verts = np.asarray([[0.0, -50.0, 0.0], [0.0, 50.0, 0.0], [0.0, 50.0, 120.0], [0.0, -50.0, 120.0]], dtype=np.float64)
    faces = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    bvh = build_sight_bvh(verts, faces)
    area_rects = jnp.asarray([[-300.0, -300.0, 300.0, 300.0]] * area_cap, dtype=jnp.float32)
    tables = SimStaticTables(
        area_centers=jnp.zeros((area_cap, 3), dtype=jnp.float32),
        area_rects=area_rects,
        area_heights=jnp.zeros((area_cap, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((4,), dtype=jnp.int32),
        edge_dst=jnp.zeros((4,), dtype=jnp.int32),
        edge_flags=jnp.zeros((4,), dtype=jnp.int16),
        walk_next=jnp.zeros((area_cap, area_cap), dtype=jnp.int32),
        walk_dist=jnp.zeros((area_cap, area_cap), dtype=jnp.float32),
        num_areas=jnp.int32(area_cap),
        num_edges=jnp.int32(4),
        num_doors=jnp.int32(2),
        num_breakables=jnp.int32(2),
        sight_table=sight_tbl,
        sight_bvh=bvh,
        door_bounds=jnp.asarray([[-20.0, -20.0, 0.0, 20.0, 20.0, 90.0], [80.0, -20.0, 0.0, 100.0, 20.0, 90.0]]),
        door_valid=jnp.asarray([True, True], dtype=jnp.bool_),
        breakable_bounds=jnp.asarray([[-80.0, -10.0, 0.0, -60.0, 10.0, 80.0], [40.0, 40.0, 0.0, 60.0, 60.0, 80.0]]),
        breakable_kind=jnp.asarray([BREAKABLE_CRATE, BREAKABLE_CRATE], dtype=jnp.int8),
        breakable_valid=jnp.asarray([True, True], dtype=jnp.bool_),
        foliage_spheres=jnp.asarray([[15.0, 15.0, 40.0, 35.0], [-40.0, 30.0, 40.0, 25.0]], dtype=jnp.float32),
        area_light=jnp.asarray(rng.uniform(0.0, 1.0, size=(area_cap,)), dtype=jnp.float32),
    )

    key = jax.random.PRNGKey(42)
    cur_tick = jnp.asarray([5, 12, 99], dtype=jnp.int32)
    scripted_mask = jnp.asarray(rng.random((batch, num_agents)) > 0.5, dtype=jnp.bool_)

    ref = step_perception(
        key,
        agents,
        perc,
        world,
        tables,
        config,
        tick=cur_tick,
        scripted_viewer_mask=scripted_mask,
        use_pallas=False,
    )
    monkeypatch.setattr("mapgen.sim.core.sight.cuda_ffi_available", lambda: True)
    got = step_perception(
        key,
        agents,
        perc,
        world,
        tables,
        config,
        tick=cur_tick,
        scripted_viewer_mask=scripted_mask,
    )

    np.testing.assert_array_equal(np.asarray(got.sight_matrix), np.asarray(ref.sight_matrix))
    np.testing.assert_array_equal(np.asarray(got.held_look_ok), np.asarray(ref.held_look_ok))
    np.testing.assert_array_equal(np.asarray(got.held_look_ttl), np.asarray(ref.held_look_ttl))
    np.testing.assert_allclose(np.asarray(got.last_seen_pos), np.asarray(ref.last_seen_pos), atol=1e-5, rtol=0.0)
    np.testing.assert_array_equal(np.asarray(got.last_seen_tick), np.asarray(ref.last_seen_tick))
    np.testing.assert_array_equal(np.asarray(got.blind_ticks), np.asarray(ref.blind_ticks))
    np.testing.assert_array_equal(np.asarray(got.deaf_ticks), np.asarray(ref.deaf_ticks))
    np.testing.assert_allclose(np.asarray(got.suppression), np.asarray(ref.suppression), atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(
        np.asarray(got.suppression_hold_timer), np.asarray(ref.suppression_hold_timer), atol=1e-6, rtol=0.0
    )
    np.testing.assert_allclose(
        np.asarray(got.deaf_hearing_scale), np.asarray(ref.deaf_hearing_scale), atol=1e-6, rtol=0.0
    )


@pytest.fixture(scope="module")
def objectives_cpu_harness(tmp_path_factory: pytest.TempPathFactory) -> tuple[ctypes.CDLL, Any, Any, Any]:
    return _compile_cpu_kernel(
        tmp_path_factory,
        "objectives_core_cpu",
        CUDA_OBJECTIVES_CORE_SOURCE,
        CUDA_OBJECTIVES_CORE_KERNEL_NAME,
    )


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ unavailable")
@pytest.mark.parametrize("use_area_mask", [False, True])
@pytest.mark.parametrize("counterattack_disable", [True, False])
@pytest.mark.parametrize("batched_zones", [False, True])
def test_cuda_objectives_core_cpp_cpu_parity(  # noqa: PLR0915
    objectives_cpu_harness: tuple[ctypes.CDLL, Any, Any, Any],
    monkeypatch: pytest.MonkeyPatch,
    use_area_mask: bool,
    counterattack_disable: bool,
    batched_zones: bool,
) -> None:
    """Verify bit-exact CPU C++ execution parity of ``cuda_objectives_core_kernel`` vs pure-JAX ``step_objectives``."""
    _lib, set_launch, kernel_fn, _so = objectives_cpu_harness
    monkeypatch.setattr(
        "mapgen.sim.core._cuda_sim_step.make_cuda_ffi_call",
        _make_fake_ffi_launcher(set_launch, kernel_fn),
    )

    batch, num_agents, num_stages, area_cap = 6, 6, 3, 8
    caps = BucketCaps(agents=num_agents, areas=area_cap)
    config = SimConfig(caps=caps, dt=0.1)
    state = init_empty_state(jax.random.PRNGKey(23), batch, caps)
    rng = np.random.default_rng(321)

    pos = rng.uniform(-100.0, 100.0, size=(batch, num_agents, 3)).astype(np.float32)
    # Put attackers inside stage 0 zone (0,0,0) on lanes 0,1,2 and inside resupply on lane 5
    pos[0, 0] = [0.0, 0.0, 0.0]
    pos[1, 0] = [0.0, 0.0, 0.0]
    pos[1, 3] = [0.0, 0.0, 0.0]
    pos[5, 0] = [500.0, 0.0, 0.0]
    team = np.tile(
        np.asarray(
            [TEAM_SECURITY, TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT, TEAM_NONE], dtype=np.int8
        ),
        (batch, 1),
    )
    alive = np.ones((batch, num_agents), dtype=bool)
    alive[2, :3] = False  # attacker elimination on lane 2
    alive[0, 1] = False  # dead attacker eligible for capture respawn
    active = np.ones((batch, num_agents), dtype=bool)
    active[:, 5] = False
    area_idx = rng.integers(0, area_cap, size=(batch, num_agents), dtype=np.int32)
    area_idx[0, 0] = 0
    area_idx[1, 0] = 0
    area_idx[1, 3] = 0

    agents = state.agents._replace(
        pos=jnp.asarray(pos),
        team=jnp.asarray(team),
        alive=jnp.asarray(alive),
        active_mask=jnp.asarray(active),
        area_idx=jnp.asarray(area_idx),
        health=jnp.asarray(rng.uniform(20.0, 100.0, size=(batch, num_agents)), dtype=jnp.float32),
        life_age=jnp.asarray(rng.uniform(0.0, 80.0, size=(batch, num_agents)), dtype=jnp.float32),
        resupply_cooldown=jnp.asarray(rng.choice([0.0, 0.05, 5.0], size=(batch, num_agents)), dtype=jnp.float32),
        weapon=state.agents.weapon._replace(
            ammo_in_clip=jnp.asarray(rng.integers(0, 31, size=(batch, num_agents), dtype=np.int16)),
            ammo_reserve=jnp.asarray(rng.integers(0, 121, size=(batch, num_agents), dtype=np.int16)),
        ),
    )
    objectives = state.objectives._replace(
        stage=jnp.asarray([0, 0, 0, 1, 2, 0], dtype=jnp.int16),
        capture_progress=jnp.asarray([0.999, 0.5, 0.2, 0.0, 0.999, 0.1], dtype=jnp.float32),
        cache_health=jnp.asarray([200.0, 200.0, 200.0, 10.0, 200.0, 200.0], dtype=jnp.float32),
        counterattack=jnp.asarray([False, True, False, False, False, False], dtype=jnp.bool_),
        counter_ticks=jnp.asarray([100, 1, 100, 100, 100, 1], dtype=jnp.int32),
        outcome=jnp.asarray([OUTCOME_ONGOING] * batch, dtype=jnp.int8),
    )
    cache_damage = jnp.asarray([0.0, 0.0, 0.0, 25.0, 0.0, 0.0], dtype=jnp.float32)

    raw_zones = np.asarray(
        [
            [0.0, 0.0, 0.0, 160.0, 0.0],
            [200.0, 0.0, 0.0, 160.0, 1.0],
            [400.0, 0.0, 0.0, 160.0, 0.0],
        ],
        dtype=np.float32,
    )
    obj_zones = (
        jnp.broadcast_to(jnp.asarray(raw_zones)[None, :, :], (batch, num_stages, 5))
        if batched_zones
        else jnp.asarray(raw_zones)
    )
    raw_resupply = np.asarray([[500.0, 0.0, 0.0, 100.0], [-500.0, 0.0, 0.0, 100.0]], dtype=np.float32)
    resupply_zones = (
        jnp.broadcast_to(jnp.asarray(raw_resupply)[None, :, :], (batch, 2, 4))
        if batched_zones
        else jnp.asarray(raw_resupply)
    )
    area_mask = None
    if use_area_mask:
        am = np.zeros((num_stages, area_cap), dtype=bool)
        am[0, 0] = True
        am[2, 0] = True
        area_mask = (
            jnp.broadcast_to(jnp.asarray(am)[None, :, :], (batch, num_stages, area_cap))
            if batched_zones
            else jnp.asarray(am)
        )

    tables = SimStaticTables(
        area_centers=jnp.zeros((area_cap, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((area_cap, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((area_cap, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((4,), dtype=jnp.int32),
        edge_dst=jnp.zeros((4,), dtype=jnp.int32),
        edge_flags=jnp.zeros((4,), dtype=jnp.int16),
        walk_next=jnp.zeros((area_cap, area_cap), dtype=jnp.int32),
        walk_dist=jnp.zeros((area_cap, area_cap), dtype=jnp.float32),
        num_areas=jnp.int32(area_cap),
        num_edges=jnp.int32(4),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        objective_zones=obj_zones,
        objective_area_mask=area_mask,
        resupply_zones=resupply_zones,
        spawn_zones=jnp.zeros((num_stages, 2, 4), dtype=jnp.float32),
    )
    rules = ObjectiveRules(
        num_stages=num_stages,
        counterattack_disable=counterattack_disable,
        capture_time=10.0,
        empty_decay_rate=0.5,
    )
    key = jax.random.PRNGKey(55)
    ref = step_objectives(
        agents,
        objectives,
        cache_damage,
        tables,
        config,
        rules,
        key=key,
        perception=state.perception,
        use_cuda_ffi=False,
    )
    got = step_objectives(
        agents,
        objectives,
        cache_damage,
        tables,
        config,
        rules,
        key=key,
        perception=state.perception,
        use_cuda_ffi=True,
    )

    np.testing.assert_array_equal(np.asarray(got.objectives.stage), np.asarray(ref.objectives.stage))
    np.testing.assert_allclose(
        np.asarray(got.objectives.capture_progress), np.asarray(ref.objectives.capture_progress), atol=1e-6, rtol=0.0
    )
    np.testing.assert_allclose(
        np.asarray(got.objectives.cache_health), np.asarray(ref.objectives.cache_health), atol=1e-6, rtol=0.0
    )
    np.testing.assert_array_equal(np.asarray(got.objectives.counterattack), np.asarray(ref.objectives.counterattack))
    np.testing.assert_array_equal(np.asarray(got.objectives.counter_ticks), np.asarray(ref.objectives.counter_ticks))
    np.testing.assert_array_equal(np.asarray(got.objectives.outcome), np.asarray(ref.objectives.outcome))
    np.testing.assert_array_equal(np.asarray(got.stage_captured), np.asarray(ref.stage_captured))
    np.testing.assert_array_equal(np.asarray(got.round_over), np.asarray(ref.round_over))
    np.testing.assert_allclose(np.asarray(got.agents.health), np.asarray(ref.agents.health), atol=1e-6, rtol=0.0)
    np.testing.assert_array_equal(np.asarray(got.agents.alive), np.asarray(ref.agents.alive))
    np.testing.assert_allclose(np.asarray(got.agents.life_age), np.asarray(ref.agents.life_age), atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(
        np.asarray(got.agents.resupply_cooldown), np.asarray(ref.agents.resupply_cooldown), atol=1e-6, rtol=0.0
    )
    np.testing.assert_array_equal(np.asarray(got.agents.left_resupply_zone), np.asarray(ref.agents.left_resupply_zone))
    np.testing.assert_array_equal(
        np.asarray(got.agents.weapon.ammo_in_clip), np.asarray(ref.agents.weapon.ammo_in_clip)
    )
    np.testing.assert_array_equal(
        np.asarray(got.agents.weapon.ammo_reserve), np.asarray(ref.agents.weapon.ammo_reserve)
    )
    np.testing.assert_array_equal(np.asarray(got.agents.resupply_count), np.asarray(ref.agents.resupply_count))


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ unavailable")
@pytest.mark.parametrize("is_night", [False, True])
@pytest.mark.parametrize("enable_glare", [False, True])
def test_cuda_perception_pipeline_gear_and_active_lanes_parity(
    perception_pipeline_cpu_harness: tuple[ctypes.CDLL, Any, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    is_night: bool,
    enable_glare: bool,
) -> None:
    """Verify bit-exact parity of the 4-stage perception pipeline with ``gear`` and ``active_lanes``."""
    _lib, set_launch, fns = perception_pipeline_cpu_harness
    monkeypatch.setattr(
        "mapgen.sim.core._cuda_perception.make_cuda_ffi_pipeline",
        _make_fake_pipeline_launcher(set_launch, fns),
    )

    batch, num_agents, area_cap = 3, 5, 6
    caps = BucketCaps(agents=num_agents, areas=area_cap, rays=0)
    config = SimConfig(
        caps=caps,
        enable_rays=False,
        is_night_map=is_night,
        enable_low_light=True,
        enable_glare=enable_glare,
    )
    state = init_empty_state(jax.random.PRNGKey(31), batch, caps)
    rng = np.random.default_rng(88)
    pos = rng.uniform(-250.0, 250.0, size=(batch, num_agents, 3)).astype(np.float32)
    pos[..., 2] = 0.0
    agents = state.agents._replace(
        pos=jnp.asarray(pos),
        yaw=jnp.asarray(rng.uniform(-180.0, 180.0, size=(batch, num_agents)), dtype=jnp.float32),
        pitch=jnp.asarray(rng.uniform(-20.0, 20.0, size=(batch, num_agents)), dtype=jnp.float32),
        alive=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        active_mask=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        area_idx=jnp.asarray(rng.integers(0, area_cap, size=(batch, num_agents)), dtype=jnp.int32),
    )
    # Lane 0: lights/lasers/NVG active; Lane 1: all gear off (fast path); Lane 2: mixed
    light_on = np.zeros((batch, num_agents), dtype=bool)
    light_on[0, [0, 2]] = True
    light_on[2, 1] = True
    laser_on = np.zeros((batch, num_agents), dtype=bool)
    laser_on[0, 1] = True
    laser_on[2, 3] = True
    nvg_on = np.zeros((batch, num_agents), dtype=bool)
    nvg_on[0, 3] = True
    gear = GearToggleState(
        light_on=jnp.asarray(light_on),
        laser_on=jnp.asarray(laser_on),
        nvg_on=jnp.asarray(nvg_on),
        has_light=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        has_laser=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        has_nvg=jnp.ones((batch, num_agents), dtype=jnp.bool_),
    )
    tables = SimStaticTables(
        area_centers=jnp.zeros((area_cap, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((area_cap, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((area_cap, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((4,), dtype=jnp.int32),
        edge_dst=jnp.zeros((4,), dtype=jnp.int32),
        edge_flags=jnp.zeros((4,), dtype=jnp.int16),
        walk_next=jnp.zeros((area_cap, area_cap), dtype=jnp.int32),
        walk_dist=jnp.zeros((area_cap, area_cap), dtype=jnp.float32),
        num_areas=jnp.int32(area_cap),
        num_edges=jnp.int32(4),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        sight_table=jnp.ones((area_cap, area_cap), dtype=jnp.bool_),
        area_light=jnp.asarray(rng.uniform(0.0, 250.0, size=(area_cap,)), dtype=jnp.float32),
    )

    key = jax.random.PRNGKey(91)
    ref = step_perception(key, agents, state.perception, state.world, tables, config, gear=gear, use_pallas=False)
    monkeypatch.setattr("mapgen.sim.core.sight.cuda_ffi_available", lambda: True)
    got = step_perception(key, agents, state.perception, state.world, tables, config, gear=gear)
    np.testing.assert_array_equal(np.asarray(got.sight_matrix), np.asarray(ref.sight_matrix))
    np.testing.assert_array_equal(np.asarray(got.held_look_ok), np.asarray(ref.held_look_ok))
    np.testing.assert_array_equal(np.asarray(got.held_look_ttl), np.asarray(ref.held_look_ttl))

    # Verify active_lanes masking matches ref on active lanes (lanes 0 & 2) while skipping lane 1.
    active_lanes = jnp.asarray([True, False, True], dtype=jnp.bool_)
    got_masked = step_perception(
        key, agents, state.perception, state.world, tables, config, gear=gear, active_lanes=active_lanes
    )
    for b_idx in (0, 2):
        np.testing.assert_array_equal(np.asarray(got_masked.sight_matrix[b_idx]), np.asarray(ref.sight_matrix[b_idx]))
        np.testing.assert_array_equal(np.asarray(got_masked.held_look_ok[b_idx]), np.asarray(ref.held_look_ok[b_idx]))


@pytest.fixture(scope="module")
def waypoints_cpu_harness(tmp_path_factory: pytest.TempPathFactory) -> tuple[ctypes.CDLL, Any, Any, Any]:
    return _compile_cpu_kernel(
        tmp_path_factory,
        "waypoints_step_cpu",
        CUDA_WAYPOINTS_STEP_SOURCE,
        CUDA_WAYPOINTS_STEP_KERNEL_NAME,
    )


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ unavailable")
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("use_precomputed_goal", [False, True])
def test_cuda_waypoints_step_cpp_cpu_parity(
    waypoints_cpu_harness: tuple[ctypes.CDLL, Any, Any, Any],
    monkeypatch: pytest.MonkeyPatch,
    batched: bool,
    use_precomputed_goal: bool,
) -> None:
    """Verify bit-exact CPU C++ parity of ``cuda_waypoints_step_kernel`` vs pure-JAX ``advance_waypoint_state``."""
    _lib, set_launch, kernel_fn, _so = waypoints_cpu_harness
    monkeypatch.setattr(
        "mapgen.sim.core._cuda_sim_step.make_cuda_ffi_call",
        _make_fake_ffi_launcher(set_launch, kernel_fn),
    )

    batch, num_agents, area_cap = 4, 6, 8
    caps = BucketCaps(agents=num_agents, areas=area_cap)
    state = init_empty_state(jax.random.PRNGKey(41), batch, caps)
    rng = np.random.default_rng(404)

    centers_raw = rng.uniform(-300.0, 300.0, size=(area_cap, 3)).astype(np.float32)
    centers_raw[:, 2] = rng.choice([0.0, 120.0], size=(area_cap,)).astype(np.float32)
    walk_raw = rng.integers(0, area_cap, size=(area_cap, area_cap), dtype=np.int32)
    zones_raw = np.asarray(
        [[0.0, 0.0, 0.0, 120.0], [150.0, 0.0, 0.0, 120.0], [300.0, 0.0, 120.0, 120.0]],
        dtype=np.float32,
    )
    obj_area_raw = np.asarray([0, 3, 6], dtype=np.int32) if use_precomputed_goal else None

    def _maybe_b(arr: np.ndarray) -> jax.Array:
        j = jnp.asarray(arr)
        return jnp.broadcast_to(j[None, ...], (batch, *j.shape)) if batched else j

    tables = SimStaticTables(
        area_centers=_maybe_b(centers_raw),
        area_rects=jnp.zeros((area_cap, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((area_cap, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((4,), dtype=jnp.int32),
        edge_dst=jnp.zeros((4,), dtype=jnp.int32),
        edge_flags=jnp.zeros((4,), dtype=jnp.int16),
        walk_next=_maybe_b(walk_raw),
        walk_dist=jnp.zeros((area_cap, area_cap), dtype=jnp.float32),
        num_areas=jnp.full((batch,), area_cap, dtype=jnp.int32) if batched else jnp.int32(area_cap),
        num_edges=jnp.int32(4),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        objective_zones=_maybe_b(zones_raw),
        objective_area_idx=None if obj_area_raw is None else _maybe_b(obj_area_raw),
    )

    pos = rng.uniform(-250.0, 250.0, size=(batch, num_agents, 3)).astype(np.float32)
    prev_pos = pos - rng.uniform(-30.0, 30.0, size=(batch, num_agents, 3)).astype(np.float32)
    agents = state.agents._replace(
        pos=jnp.asarray(pos),
        alive=jnp.asarray(rng.random((batch, num_agents)) > 0.2),
        active_mask=jnp.asarray(rng.random((batch, num_agents)) > 0.1),
        area_idx=jnp.asarray(rng.integers(0, area_cap, size=(batch, num_agents), dtype=np.int32)),
        waypoint_area_idx=jnp.asarray(rng.integers(-1, area_cap, size=(batch, num_agents), dtype=np.int32)),
        waypoint_anchor_pos=jnp.asarray(pos + rng.uniform(-10.0, 10.0, size=(batch, num_agents, 3)), dtype=jnp.float32),
        waypoint_stuck_ticks=jnp.asarray(rng.choice([-1, 0, 10, 39], size=(batch, num_agents)), dtype=jnp.int32),
    )
    stage = jnp.asarray([0, 1, 2, 0], dtype=jnp.int16)
    reset_mask = jnp.asarray(rng.random((batch, num_agents)) > 0.8)
    moving_mask = jnp.asarray(rng.random((batch, num_agents)) > 0.3)

    ref = advance_waypoint_state(
        agents,
        tables,
        stage,
        reset_mask=reset_mask,
        prev_pos=jnp.asarray(prev_pos),
        moving_mask=moving_mask,
        use_pallas=False,
    )
    monkeypatch.setattr("mapgen.sim.core.step_waypoints.cuda_ffi_available", lambda: True)
    got = advance_waypoint_state(
        agents,
        tables,
        stage,
        reset_mask=reset_mask,
        prev_pos=jnp.asarray(prev_pos),
        moving_mask=moving_mask,
    )
    np.testing.assert_array_equal(np.asarray(got.waypoint_area_idx), np.asarray(ref.waypoint_area_idx))
    np.testing.assert_allclose(
        np.asarray(got.waypoint_anchor_pos), np.asarray(ref.waypoint_anchor_pos), atol=1e-6, rtol=0.0
    )
    np.testing.assert_array_equal(np.asarray(got.waypoint_stuck_ticks), np.asarray(ref.waypoint_stuck_ticks))


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ unavailable")
def test_cuda_post_step_pipeline_cpp_cpu_parity(  # noqa: PLR0915
    doors_cpu_harness: tuple[ctypes.CDLL, Any, Any, Any],
    waypoints_cpu_harness: tuple[ctypes.CDLL, Any, Any, Any],
    outcome_cpu_harness: tuple[ctypes.CDLL, Any, Any, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify bit-exact CPU C++ execution parity of chained ``doors -> waypoints -> outcome_reward`` pipeline."""
    _lib_d, set_d, fn_d, _ = doors_cpu_harness
    _lib_w, set_w, fn_w, _ = waypoints_cpu_harness
    _lib_o, set_o, fn_o, _ = outcome_cpu_harness
    setters = {
        CUDA_DOORS_BREAKABLES_KERNEL_NAME: set_d,
        CUDA_WAYPOINTS_STEP_KERNEL_NAME: set_w,
        CUDA_OUTCOME_REWARD_KERNEL_NAME: set_o,
    }
    fns = {
        CUDA_DOORS_BREAKABLES_KERNEL_NAME: fn_d,
        CUDA_WAYPOINTS_STEP_KERNEL_NAME: fn_w,
        CUDA_OUTCOME_REWARD_KERNEL_NAME: fn_o,
    }

    def _fake_pipeline(
        stages: tuple[CudaPipelineStage, ...] | list[CudaPipelineStage],
        result_shape_dtypes: Any,
        **_kwargs: Any,
    ) -> Any:
        specs = result_shape_dtypes if isinstance(result_shape_dtypes, tuple) else (result_shape_dtypes,)

        def _invoke(*inputs: jax.Array) -> Any:
            in_np = [np.ascontiguousarray(np.asarray(a)) for a in inputs]
            out_np = [np.zeros(s.shape, dtype=np.dtype(s.dtype)) for s in specs]
            all_bufs = in_np + out_np
            for st in stages:
                kfn = fns[st.kernel_name]
                set_fn = setters[st.kernel_name]
                gx = int(st.grid) if isinstance(st.grid, int) else int(st.grid[0])
                bx = int(st.block) if isinstance(st.block, int) else int(st.block[0])
                c_args: list[Any] = [ctypes.c_void_p(all_bufs[bi].ctypes.data) for bi in st.buf_indices]
                c_args.extend(ctypes.c_int32(int(v)) for v in st.i32_args)
                c_args.extend(ctypes.c_float(float(v)) for v in st.f32_args)
                c_args.extend(ctypes.c_int64(int(v)) for v in st.i64_args)
                for b_idx in range(gx):
                    for t_idx in range(bx):
                        set_fn(b_idx, bx, t_idx)
                        kfn(*c_args)
            return tuple(jnp.asarray(a) for a in out_np)

        return _invoke

    monkeypatch.setattr("mapgen.sim.core._cuda_sim_step.make_cuda_ffi_pipeline", _fake_pipeline)

    batch, num_agents, area_cap = 4, 4, 6
    caps = BucketCaps(agents=num_agents, areas=area_cap, doors=2, breakables=3)
    state = init_empty_state(jax.random.PRNGKey(61), batch, caps)
    rng = np.random.default_rng(61)
    pos = rng.uniform(-100.0, 100.0, size=(batch, num_agents, 3)).astype(np.float32)
    prev_agents = state.agents._replace(
        pos=jnp.asarray(pos),
        alive=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        active_mask=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        team=jnp.broadcast_to(
            jnp.asarray([TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT], dtype=jnp.int8)[None, :],
            (batch, num_agents),
        ),
        area_idx=jnp.asarray(rng.integers(0, area_cap, size=(batch, num_agents), dtype=jnp.int32)),
    )
    work_agents = prev_agents._replace(pos=jnp.asarray(pos + 5.0))
    world = state.world._replace(breakable_hp=jnp.full((batch, 3), 50.0, dtype=jnp.float32))
    tables = SimStaticTables(
        area_centers=jnp.asarray(rng.uniform(-200.0, 200.0, size=(area_cap, 3)), dtype=jnp.float32),
        area_rects=jnp.zeros((area_cap, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((area_cap, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((4,), dtype=jnp.int32),
        edge_dst=jnp.zeros((4,), dtype=jnp.int32),
        edge_flags=jnp.zeros((4,), dtype=jnp.int16),
        walk_next=jnp.asarray(rng.integers(0, area_cap, size=(area_cap, area_cap), dtype=np.int32)),
        walk_dist=jnp.zeros((area_cap, area_cap), dtype=jnp.float32),
        num_areas=jnp.int32(area_cap),
        num_edges=jnp.int32(4),
        num_doors=jnp.int32(2),
        num_breakables=jnp.int32(3),
        door_bounds=jnp.asarray([[0.0, 0.0, 0.0, 20.0, 20.0, 90.0], [200.0, 200.0, 0.0, 220.0, 220.0, 90.0]]),
        door_valid=jnp.asarray([True, True], dtype=jnp.bool_),
        breakable_bounds=jnp.zeros((3, 6), dtype=jnp.float32),
        breakable_valid=jnp.asarray([True, True, False], dtype=jnp.bool_),
        objective_zones=jnp.asarray([[0.0, 0.0, 0.0, 120.0], [100.0, 0.0, 0.0, 120.0]], dtype=jnp.float32),
    )

    prev_tick = jnp.asarray([0, 99, 10, 5], dtype=jnp.int32)
    prev_outcome = jnp.asarray([OUTCOME_ONGOING, OUTCOME_ONGOING, OUTCOME_ATTACK_WIN, OUTCOME_ONGOING], dtype=jnp.int8)
    next_outcome = jnp.asarray(
        [OUTCOME_ONGOING, OUTCOME_ONGOING, OUTCOME_DEFEND_WIN, OUTCOME_ATTACK_WIN], dtype=jnp.int8
    )
    prev_stage = jnp.asarray([0, 0, 0, 0], dtype=jnp.int16)
    next_stage = jnp.asarray([0, 1, 0, 0], dtype=jnp.int16)
    stage_cap = jnp.asarray([False, True, False, True], dtype=jnp.bool_)
    bullet_dmg = jnp.full((batch, 3), 20.0, dtype=jnp.float32)
    move_xy = jnp.ones((batch, num_agents, 2), dtype=jnp.float32)

    got_w, got_wp_a, got_wp_p, got_wp_s, got_rew, got_ep, got_t, got_term, got_trunc = cuda_post_step_pipeline(
        prev_agents,
        work_agents,
        world,
        tables,
        prev_tick=prev_tick,
        prev_outcome=prev_outcome,
        next_outcome=next_outcome,
        prev_stage=prev_stage,
        next_stage=next_stage,
        prev_episode_return=state.episode_return,
        stage_captured=stage_cap,
        bullet_breakable_damage=bullet_dmg,
        blast_breakable_damage=None,
        move_xy=move_xy,
        enable_doors=True,
        max_ticks=jnp.int32(100),
        attacking_team=TEAM_SECURITY,
    )
    ref_w = step_doors_and_breakables(
        work_agents, world, tables, stage_advanced=stage_cap, bullet_breakable_damage=bullet_dmg, use_cuda_ffi=False
    )
    wp_reset = (next_stage != prev_stage)[:, None] | (~work_agents.alive) | (work_agents.alive & (~prev_agents.alive))
    ref_wp = advance_waypoint_state(
        work_agents,
        tables,
        next_stage,
        reset_mask=wp_reset,
        prev_pos=prev_agents.pos,
        moving_mask=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        use_pallas=False,
    )
    np.testing.assert_array_equal(np.asarray(got_w.door_open), np.asarray(ref_w.door_open))
    np.testing.assert_allclose(np.asarray(got_w.breakable_hp), np.asarray(ref_w.breakable_hp), atol=1e-6, rtol=0.0)
    np.testing.assert_array_equal(np.asarray(got_wp_a), np.asarray(ref_wp.waypoint_area_idx))
    np.testing.assert_allclose(np.asarray(got_wp_p), np.asarray(ref_wp.waypoint_anchor_pos), atol=1e-6, rtol=0.0)
    np.testing.assert_array_equal(np.asarray(got_wp_s), np.asarray(ref_wp.waypoint_stuck_ticks))
    assert list(np.asarray(got_t)) == [1, 100, 10, 6]
    assert list(np.asarray(got_term)) == [False, False, True, True]
    assert list(np.asarray(got_trunc)) == [False, True, False, False]
    assert float(got_rew[3, 0]) == 1.0
    assert float(got_rew[3, 2]) == -1.0
    assert float(got_ep[3, 0]) == 1.0
    assert float(got_ep[2, 0]) == 0.0


def test_cuda_ffi_pipeline_stablehlo_is_byte_identical_across_subprocesses(tmp_path: Path) -> None:
    """Lowered StableHLO and canonical IR for perception + post-step pipelines must be identical across processes."""
    script = """
import hashlib, os, sys
from pathlib import Path
from unittest import mock
import jax, jax.numpy as jnp
from jax._src import cache_key
from mapgen.sim.core import _cuda_ffi
from mapgen.sim.core._cuda_perception import cuda_perception_step_pipeline
from mapgen.sim.core._cuda_sim_step import cuda_post_step_pipeline
from mapgen.sim.core.state import (
    BucketCaps, GearToggleState, OUTCOME_ONGOING, SimConfig, SimStaticTables, TEAM_SECURITY, init_empty_state,
)

fake_ptr_base = 0x20000000 + os.getpid() * 0x1000
counter = [0]
class _FakeFn:
    def __init__(self, name):
        self.name = name
        counter[0] += 1
        self._handle = type("_H", (), {"value": fake_ptr_base + counter[0] * 16})()
class _FakeMod:
    def __getitem__(self, name):
        return _FakeFn(name)

with (
    mock.patch.object(_cuda_ffi, "ensure_ffi_registered", return_value=_cuda_ffi.CUDA_FFI_TARGET),
    mock.patch.object(_cuda_ffi, "compile_module", side_effect=lambda src, names, options=(): _FakeMod()),
    mock.patch.object(_cuda_ffi, "register_ffi_kernel"),
):
    batch, num_agents, area_cap = 4, 4, 4
    caps = BucketCaps(areas=area_cap, edges=4, agents=num_agents, rays=4, doors=2, breakables=2, pickups=2)
    cfg = SimConfig(enable_low_light=True, enable_glare=True)
    state = init_empty_state(jax.random.key(0), batch, caps)
    gear = GearToggleState(
        has_light=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        has_laser=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        has_nvg=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        light_on=jnp.zeros((batch, num_agents), dtype=jnp.bool_),
        laser_on=jnp.zeros((batch, num_agents), dtype=jnp.bool_),
        nvg_on=jnp.zeros((batch, num_agents), dtype=jnp.bool_),
    )
    tables = SimStaticTables(
        area_centers=jnp.zeros((area_cap, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((area_cap, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((area_cap, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((4,), dtype=jnp.int32),
        edge_dst=jnp.zeros((4,), dtype=jnp.int32),
        edge_flags=jnp.zeros((4,), dtype=jnp.int16),
        walk_next=jnp.zeros((area_cap, area_cap), dtype=jnp.int32),
        walk_dist=jnp.zeros((area_cap, area_cap), dtype=jnp.float32),
        num_areas=jnp.int32(area_cap),
        num_edges=jnp.int32(4),
        num_doors=jnp.int32(2),
        num_breakables=jnp.int32(2),
        door_bounds=jnp.zeros((2, 6), dtype=jnp.float32),
        door_valid=jnp.ones((2,), dtype=jnp.bool_),
        breakable_bounds=jnp.zeros((2, 6), dtype=jnp.float32),
        breakable_valid=jnp.ones((2,), dtype=jnp.bool_),
        objective_zones=jnp.zeros((2, 4), dtype=jnp.float32),
    )

    @jax.jit
    def _perc(k, ag, pe, wo, ge, mask):
        return cuda_perception_step_pipeline(
            k, ag, pe, wo, tables, cfg,
            cur_tick=jnp.zeros((batch,), dtype=jnp.int32),
            sight_range=1200.0, fov_deg=110.0,
            smoke_radii=jnp.zeros_like(wo.smoke_ttl, dtype=jnp.float32),
            fire_radius=120.0, flash_full_ticks=40,
            full_light=1.0, dark_miss_max=0.6, low_light_strength=1.0,
            gear=ge, active_lanes=mask,
        )

    @jax.jit
    def _post(ag, wo):
        return cuda_post_step_pipeline(
            ag, ag, wo, tables,
            prev_tick=jnp.zeros((batch,), dtype=jnp.int32),
            prev_outcome=jnp.full((batch,), OUTCOME_ONGOING, dtype=jnp.int8),
            next_outcome=jnp.full((batch,), OUTCOME_ONGOING, dtype=jnp.int8),
            prev_stage=jnp.zeros((batch,), dtype=jnp.int16),
            next_stage=jnp.zeros((batch,), dtype=jnp.int16),
            prev_episode_return=jnp.zeros((batch, num_agents), dtype=jnp.float32),
            stage_captured=jnp.zeros((batch,), dtype=jnp.bool_),
            bullet_breakable_damage=None, blast_breakable_damage=None,
            move_xy=jnp.zeros((batch, num_agents, 2), dtype=jnp.float32),
            enable_doors=True, max_ticks=100, attacking_team=TEAM_SECURITY,
        )

    mask = jnp.ones((batch,), dtype=jnp.bool_)
    lo_p = _perc.lower(jax.random.key(1), state.agents, state.perception, state.world, gear, mask)
    lo_s = _post.lower(state.agents, state.world)
    hlo_p = lo_p.as_text("stablehlo")
    hlo_s = lo_s.as_text("stablehlo")
    ir_p = hashlib.sha256(cache_key._canonicalize_ir(lo_p._lowering.stablehlo(), False)).hexdigest()
    ir_s = hashlib.sha256(cache_key._canonicalize_ir(lo_s._lowering.stablehlo(), False)).hexdigest()
    Path(sys.argv[1]).write_text(hlo_p, encoding="utf-8")
    Path(sys.argv[2]).write_text(hlo_s, encoding="utf-8")
    print(ir_p, ir_s)
"""
    p1, s1 = tmp_path / "p1.mlir", tmp_path / "s1.mlir"
    p2, s2 = tmp_path / "p2.mlir", tmp_path / "s2.mlir"
    repo_root = Path(__file__).resolve().parents[2]
    out1 = subprocess.check_output(
        [sys.executable, "-c", script, str(p1), str(s1)],
        env={**os.environ, "PYTHONHASHSEED": "0"},
        cwd=repo_root,
        text=True,
        timeout=120,
    ).strip()
    out2 = subprocess.check_output(
        [sys.executable, "-c", script, str(p2), str(s2)],
        env={**os.environ, "PYTHONHASHSEED": "42"},
        cwd=repo_root,
        text=True,
        timeout=120,
    ).strip()
    assert out1 == out2
    hlo_p1, hlo_p2 = p1.read_text(encoding="utf-8"), p2.read_text(encoding="utf-8")
    hlo_s1, hlo_s2 = s1.read_text(encoding="utf-8"), s2.read_text(encoding="utf-8")
    assert hlo_p1 == hlo_p2
    assert hlo_s1 == hlo_s2
    assert "@mapgen_cuda_nvrtc_pipeline" in hlo_p1
    assert "@mapgen_cuda_nvrtc_pipeline" in hlo_s1
    assert "output_operand_aliases" not in hlo_p1
    assert "output_operand_aliases" not in hlo_s1


def test_cuda_ffi_pipeline_hits_persistent_compilation_cache_across_subprocesses(tmp_path: Path) -> None:
    """Two separate processes compiling a ``mapgen_cuda_nvrtc_pipeline`` call must hit JAX's disk cache."""
    script = """
import ctypes
import jax, jax.numpy as jnp, numpy as np
from mapgen.sim import jaxcache
from mapgen.sim.core import _cuda_ffi

jaxcache.configure()
jaxcache.count_cache_events()

lib = _cuda_ffi.load_ffi_library()
addr = ctypes.cast(lib.mapgen_cuda_ffi_pipeline_launch, ctypes.c_void_p).value
jax.ffi.register_ffi_target(
    "mapgen_cuda_nvrtc_pipeline_cache_test",
    jax.ffi.pycapsule(addr),
    platform="cpu",
    api_version=1,
)
call = jax.ffi.ffi_call(
    "mapgen_cuda_nvrtc_pipeline_cache_test",
    (jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((4,), jnp.float32)),
    vmap_method="sequential",
)
attrs = {
    "stage_kernel_ids": np.asarray([101, 202], dtype=np.int64),
    "stage_grid": np.asarray([1, 1, 1, 1, 1, 1], dtype=np.int32),
    "stage_block": np.asarray([32, 1, 1, 32, 1, 1], dtype=np.int32),
    "stage_smem": np.asarray([0, 0], dtype=np.int32),
    "stage_buf_counts": np.asarray([2, 2], dtype=np.int32),
    "stage_buf_indices": np.asarray([0, 1, 0, 1], dtype=np.int32),
    "stage_i32_counts": np.asarray([1, 0], dtype=np.int32),
    "stage_f32_counts": np.asarray([1, 0], dtype=np.int32),
    "stage_i64_counts": np.asarray([0, 0], dtype=np.int32),
    "i32_args": np.asarray([7], dtype=np.int32),
    "f32_args": np.asarray([0.25], dtype=np.float32),
}

@jax.jit
def _f(x):
    return call(x, x, **attrs)

_f.lower(jnp.zeros((4,), dtype=jnp.float32)).compile()
print(jaxcache._counts["hits"], jaxcache._counts["misses"])
"""
    cache_dir = tmp_path / "jax_cache"
    env = {k: v for k, v in os.environ.items() if not k.startswith("JAX_COMPILATION_CACHE")}
    env.update(
        {
            "MAPGEN_JAX_CACHE": str(cache_dir),
            "MAPGEN_JAX_CACHE_S3_DISABLE": "1",
            "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
            "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "0",
            "PYTHONHASHSEED": "0",
        }
    )
    repo_root = Path(__file__).resolve().parents[2]
    r1 = subprocess.check_output([sys.executable, "-c", script], env=env, cwd=repo_root, text=True, timeout=120)
    r2 = subprocess.check_output([sys.executable, "-c", script], env=env, cwd=repo_root, text=True, timeout=120)
    hits1, misses1 = (int(x) for x in r1.strip().split())
    hits2, misses2 = (int(x) for x in r2.strip().split())
    assert (hits1, misses1 > 0) == (0, True)
    assert (hits2 > 0, misses2) == (True, 0)
