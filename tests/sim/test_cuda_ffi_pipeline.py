"""Unit and CPU C++ execution parity tests for the multi-kernel CUDA FFI pipeline and post-step kernels."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core._cuda_ffi import (
    CUDA_FFI_PIPELINE_TARGET,
    CUDA_FFI_TARGET,
    build_ffi_library,
    load_ffi_library,
    lookup_ffi_kernel,
    register_ffi_kernel,
    stable_kernel_id,
)
from mapgen.sim.core._cuda_sim_step import (
    CUDA_DOORS_BREAKABLES_KERNEL_NAME,
    CUDA_DOORS_BREAKABLES_SOURCE,
    CUDA_OUTCOME_REWARD_KERNEL_NAME,
    CUDA_OUTCOME_REWARD_SOURCE,
    CudaPipelineBuilder,
    cuda_doors_breakables_step,
    cuda_outcome_reward_step,
)
from mapgen.sim.core.doors import step_doors_and_breakables
from mapgen.sim.core.state import (
    OUTCOME_ATTACK_WIN,
    OUTCOME_DEFEND_WIN,
    OUTCOME_ONGOING,
    OUTCOME_TIMEOUT,
    TEAM_INSURGENT,
    TEAM_NONE,
    TEAM_SECURITY,
    BucketCaps,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.core.step import _outcome_reward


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

    got_rew, got_ep_ret, got_tick, got_term, got_trunc = cuda_outcome_reward_step(
        prev_tick=prev_tick,
        prev_outcome=prev_outcome,
        next_outcome=next_outcome,
        prev_episode_return=prev_ep_ret,
        active_mask=active_mask,
        team=team,
        max_ticks=max_ticks,
        attacking_team=attacking_team,
    )
    np.testing.assert_array_equal(np.asarray(got_rew), np.asarray(ref_rew))
    np.testing.assert_allclose(np.asarray(got_ep_ret), np.asarray(ref_ep_ret), atol=1e-6, rtol=0.0)
    np.testing.assert_array_equal(np.asarray(got_tick), np.asarray(ref_tick))
    np.testing.assert_array_equal(np.asarray(got_term), np.asarray(ref_term))
    np.testing.assert_array_equal(np.asarray(got_trunc), np.asarray(ref_trunc))
