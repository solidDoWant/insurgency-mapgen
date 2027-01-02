"""Unit and GPU parity tests for the ``jax.ffi`` + NVRTC fused perception/LOS kernel."""

from __future__ import annotations

import ctypes
import importlib.util
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim._cuda_nvrtc import compile_module, cuda_available
from mapgen.sim.core._cuda_ffi import (
    CUDA_FFI_TARGET,
    build_ffi_library,
    cuda_ffi_available,
    detect_cxx_compiler,
    load_ffi_library,
    lookup_ffi_kernel,
    make_cuda_ffi_call,
    register_ffi_kernel,
    stable_kernel_id,
)
from mapgen.sim.core._cuda_perception import (
    CUDA_PERCEPTION_LOS_KERNEL_NAME,
    CUDA_PERCEPTION_LOS_SOURCE,
)
from mapgen.sim.core.ballistics import default_ballistics_tables
from mapgen.sim.core.bvh import SightBVH, build_sight_bvh
from mapgen.sim.core.sight import step_perception
from mapgen.sim.core.state import (
    BREAKABLE_CRATE,
    BREAKABLE_WINDOW,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    WEAPON_SLOT_PRIMARY,
    AgentState,
    BucketCaps,
    GearToggleState,
    PerceptionState,
    SimConfig,
    SimStaticTables,
    WorldDynamicState,
    init_empty_state,
    init_gear_state,
)


def _box_mesh(bounds: tuple[float, float, float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0, x1, y1, z1 = bounds
    verts = np.asarray(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _build_test_bvh(*, empty: bool = False) -> SightBVH:
    if empty:
        return build_sight_bvh(np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64))
    v1, f1 = _box_mesh((60.0, -50.0, 0.0, 80.0, 50.0, 120.0))
    v2, f2 = _box_mesh((-110.0, -80.0, 0.0, -90.0, 80.0, 120.0))
    verts = np.concatenate([v1, v2], axis=0)
    faces = np.concatenate([f1, f2 + len(v1)], axis=0)
    return build_sight_bvh(verts, faces)


@dataclass(frozen=True)
class _ScenarioCfg:
    seed: int
    batch: int
    num_agents: int
    batched_tables: bool
    with_bvh: bool
    with_solids: bool
    with_foliage: bool
    with_obscurants: bool
    with_lighting: bool
    with_scripted_mask: bool


def _build_solids_and_foliage(
    rng: np.random.Generator,
    cfg: _ScenarioCfg,
) -> tuple[jax.Array | None, jax.Array | None, jax.Array | None, jax.Array | None]:
    door_bounds: jax.Array | None = None
    brk_bounds: jax.Array | None = None
    brk_kind: jax.Array | None = None
    if cfg.with_solids:
        base_doors = np.asarray(
            [
                [-20.0, -30.0, 0.0, 20.0, 30.0, 100.0],
                [30.0, -90.0, 0.0, 50.0, 90.0, 110.0],
                [-80.0, 10.0, 0.0, -60.0, 120.0, 100.0],
                [110.0, -120.0, 0.0, 130.0, 120.0, 110.0],
            ],
            dtype=np.float32,
        )
        base_brks = np.asarray(
            [
                [-30.0, -110.0, 0.0, 30.0, -60.0, 90.0],
                [80.0, 60.0, 0.0, 130.0, 110.0, 90.0],
                [0.0, -10.0, 0.0, 10.0, 10.0, 90.0],
                [90.0, -50.0, 0.0, 125.0, 50.0, 100.0],
            ],
            dtype=np.float32,
        )
        kind_arr = np.asarray([BREAKABLE_CRATE, BREAKABLE_CRATE, BREAKABLE_WINDOW, BREAKABLE_CRATE], dtype=np.int8)
        door_bounds = (
            jnp.broadcast_to(jnp.asarray(base_doors)[None, :, :], (cfg.batch, 4, 6))
            if cfg.batched_tables
            else jnp.asarray(base_doors)
        )
        brk_bounds = (
            jnp.broadcast_to(jnp.asarray(base_brks)[None, :, :], (cfg.batch, 4, 6))
            if cfg.batched_tables
            else jnp.asarray(base_brks)
        )
        brk_kind = jnp.asarray(kind_arr)

    foliage_spheres: jax.Array | None = None
    if cfg.with_foliage:
        num_fol = 20
        fol_xyz = rng.uniform([-160.0, -160.0, 20.0], [160.0, 160.0, 80.0], size=(num_fol, 3)).astype(np.float32)
        fol_r = rng.uniform(25.0, 60.0, size=(num_fol, 1)).astype(np.float32)
        fol_r[-2:] = 0.0
        base_fol = np.concatenate([fol_xyz, fol_r], axis=-1)
        foliage_spheres = (
            jnp.broadcast_to(jnp.asarray(base_fol)[None, :, :], (cfg.batch, num_fol, 4))
            if cfg.batched_tables
            else jnp.asarray(base_fol)
        )
    return door_bounds, brk_bounds, brk_kind, foliage_spheres


def _build_scenario(
    cfg: _ScenarioCfg,
) -> tuple[
    AgentState,
    PerceptionState,
    WorldDynamicState,
    SimStaticTables,
    SimConfig,
    GearToggleState | None,
    jax.Array | None,
]:
    rng = np.random.default_rng(cfg.seed)
    area_cap = 8
    smoke_cap = 3 if cfg.with_obscurants else 0
    fire_cap = 2 if cfg.with_obscurants else 0
    door_cap = 4 if cfg.with_solids else 0
    brk_cap = 4 if cfg.with_solids else 0
    caps = BucketCaps(
        areas=area_cap,
        agents=cfg.num_agents,
        rays=0,
        smoke=max(1, smoke_cap),
        fire=max(1, fire_cap),
        doors=max(1, door_cap),
        breakables=max(1, brk_cap),
    )
    state = init_empty_state(jax.random.PRNGKey(cfg.seed), cfg.batch, caps)
    b, a = cfg.batch, cfg.num_agents

    agents = state.agents._replace(
        pos=jnp.asarray(rng.uniform([-180.0, -180.0, 0.0], [180.0, 180.0, 20.0], size=(b, a, 3)).astype(np.float32)),
        yaw=jnp.asarray(rng.uniform(-180.0, 180.0, size=(b, a)).astype(np.float32)),
        pitch=jnp.asarray(rng.uniform(-15.0, 15.0, size=(b, a)).astype(np.float32)),
        alive=jnp.asarray(rng.random((b, a)) > 0.15),
        active_mask=jnp.asarray(rng.random((b, a)) > 0.1),
        stance=jnp.asarray(rng.choice([STANCE_STAND, STANCE_CROUCH, STANCE_PRONE], size=(b, a)).astype(np.int8)),
        team=jnp.asarray(
            np.tile(np.where(np.arange(a) < max(1, a // 2), TEAM_SECURITY, TEAM_INSURGENT), (b, 1)).astype(np.int8)
        ),
        area_idx=jnp.asarray(rng.integers(0, area_cap, size=(b, a), dtype=np.int32)),
        weapon=state.agents.weapon._replace(slot=jnp.full((b, a), WEAPON_SLOT_PRIMARY, dtype=jnp.int8)),
    )

    world = state.world
    if cfg.with_obscurants:
        smoke_act = rng.random((b, smoke_cap)) > 0.4
        fire_act = rng.random((b, fire_cap)) > 0.4
        world = world._replace(
            smoke_pos=jnp.asarray(
                rng.uniform([-120.0, -120.0, 10.0], [120.0, 120.0, 70.0], size=(b, smoke_cap, 3)).astype(np.float32)
            ),
            smoke_active=jnp.asarray(smoke_act),
            smoke_ttl=jnp.asarray(np.where(smoke_act, rng.integers(1, 200, size=(b, smoke_cap)), 0).astype(np.int16)),
            fire_pos=jnp.asarray(
                rng.uniform([-120.0, -120.0, 0.0], [120.0, 120.0, 10.0], size=(b, fire_cap, 3)).astype(np.float32)
            ),
            fire_active=jnp.asarray(fire_act),
            fire_ttl=jnp.asarray(np.where(fire_act, rng.integers(1, 200, size=(b, fire_cap)), 0).astype(np.int16)),
        )
    if cfg.with_solids:
        world = world._replace(
            door_open=jnp.asarray(rng.random((b, door_cap)) > 0.6),
            breakable_hp=jnp.asarray(np.where(rng.random((b, brk_cap)) > 0.3, 100.0, 0.0), dtype=jnp.float32),
        )

    door_bounds, brk_bounds, brk_kind, foliage_spheres = _build_solids_and_foliage(rng, cfg)
    area_rects = np.zeros((area_cap, 4), dtype=np.float32)
    area_rects[:, 2:] = 200.0
    tables = SimStaticTables(
        area_centers=jnp.zeros((area_cap, 3), dtype=jnp.float32),
        area_rects=jnp.asarray(area_rects),
        area_heights=jnp.zeros((area_cap, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((64,), dtype=jnp.int32),
        edge_dst=jnp.zeros((64,), dtype=jnp.int32),
        edge_flags=jnp.zeros((64,), dtype=jnp.int16),
        walk_next=jnp.zeros((area_cap, area_cap), dtype=jnp.int32),
        walk_dist=jnp.zeros((area_cap, area_cap), dtype=jnp.float32),
        num_areas=jnp.int32(area_cap),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(door_cap),
        num_breakables=jnp.int32(brk_cap),
        sight_table=jnp.asarray(rng.random((area_cap, area_cap)) > 0.2),
        weapon_tables=default_ballistics_tables(),
        sight_bvh=_build_test_bvh(empty=not cfg.with_bvh),
        door_bounds=door_bounds,
        breakable_bounds=brk_bounds,
        breakable_kind=brk_kind,
        foliage_spheres=foliage_spheres,
        area_light=jnp.asarray(rng.uniform(40.0, 320.0, size=(area_cap,)), dtype=jnp.float32)
        if cfg.with_lighting
        else None,
    )

    config = SimConfig(
        is_night_map=cfg.with_lighting,
        enable_low_light=cfg.with_lighting,
        enable_glare=cfg.with_lighting,
    )
    gear: GearToggleState | None = None
    if cfg.with_lighting:
        gear = init_gear_state(b, caps)._replace(
            light_on=jnp.asarray(rng.random((b, a)) > 0.5),
            laser_on=jnp.asarray(rng.random((b, a)) > 0.7),
            nvg_on=jnp.asarray(rng.random((b, a)) > 0.7),
        )
    scripted_mask = jnp.asarray(rng.random((b, a)) > 0.5) if cfg.with_scripted_mask else None
    return agents, state.perception, world, tables, config, gear, scripted_mask


def _assert_perception_parity(actual: PerceptionState, ref: PerceptionState, *, atol: float = 1e-5) -> None:
    np.testing.assert_array_equal(np.asarray(actual.sight_matrix), np.asarray(ref.sight_matrix))
    np.testing.assert_array_equal(np.asarray(actual.held_look_ok), np.asarray(ref.held_look_ok))
    np.testing.assert_array_equal(np.asarray(actual.held_look_ttl), np.asarray(ref.held_look_ttl))
    np.testing.assert_allclose(np.asarray(actual.last_seen_pos), np.asarray(ref.last_seen_pos), atol=atol)
    np.testing.assert_array_equal(np.asarray(actual.last_seen_tick), np.asarray(ref.last_seen_tick))
    np.testing.assert_array_equal(np.asarray(actual.blind_ticks), np.asarray(ref.blind_ticks))
    np.testing.assert_array_equal(np.asarray(actual.deaf_ticks), np.asarray(ref.deaf_ticks))
    np.testing.assert_allclose(np.asarray(actual.suppression), np.asarray(ref.suppression), atol=atol)


def test_cuda_ffi_env_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """``MAPGEN_CUDA_FFI=0`` cleanly disables CUDA FFI dispatch."""
    monkeypatch.setenv("MAPGEN_CUDA_FFI", "0")
    assert cuda_ffi_available() is False
    monkeypatch.setenv("MAPGEN_CUDA_FFI", "false")
    assert cuda_ffi_available() is False


def test_detect_cxx_compiler_fallback_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compiler auto-detection follows g++ -> clang++ -> zig c++ -> python -m ziglang c++ -> None."""
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}" if name == "g++" else None)
    assert detect_cxx_compiler() == ("/usr/bin/g++",)

    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}" if name == "clang++" else None)
    assert detect_cxx_compiler() == ("/usr/bin/clang++",)

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/zig" if name == "zig" else None)
    assert detect_cxx_compiler() == ("/usr/bin/zig", "c++")

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "ziglang" else None)
    assert detect_cxx_compiler() == (sys.executable, "-m", "ziglang", "c++")

    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    assert detect_cxx_compiler() is None


@pytest.mark.skipif(detect_cxx_compiler() is None, reason="No C++ compiler available")
def test_ffi_trampoline_compiles_and_answers_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compile the real C++ FFI trampoline via ``g++`` and verify the XLA FFI metadata handshake."""
    monkeypatch.setenv("MAPGEN_CUDA_FFI_CACHE_DIR", str(tmp_path))
    so_path = build_ffi_library()
    assert so_path.is_file()
    lib = load_ffi_library()
    fn = lib.mapgen_cuda_ffi_launch
    fn.argtypes = [ctypes.c_void_p]
    fn.restype = ctypes.c_void_p

    # Minimal C structs matching xla/ffi/api/c_api.h for the metadata query path.
    class _InternalExt(ctypes.Structure):
        _fields_ = [
            ("struct_size", ctypes.c_size_t),
            ("type", ctypes.c_int),
            ("next", ctypes.c_void_p),
        ]

    class _ApiVersion(ctypes.Structure):
        _fields_ = [
            ("struct_size", ctypes.c_size_t),
            ("extension_start", ctypes.c_void_p),
            ("major_version", ctypes.c_int),
            ("minor_version", ctypes.c_int),
        ]

    class _TypeId(ctypes.Structure):
        _fields_ = [("type_id", ctypes.c_int64)]

    class _Metadata(ctypes.Structure):
        _fields_ = [
            ("struct_size", ctypes.c_size_t),
            ("api_version", _ApiVersion),
            ("traits", ctypes.c_uint32),
            ("state_type_id", _TypeId),
        ]

    class _MetadataExt(ctypes.Structure):
        _fields_ = [
            ("extension_base", _InternalExt),
            ("metadata", ctypes.POINTER(_Metadata)),
        ]

    class _CallFramePrefix(ctypes.Structure):
        _fields_ = [
            ("struct_size", ctypes.c_size_t),
            ("extension_start", ctypes.c_void_p),
        ]

    meta = _Metadata(struct_size=ctypes.sizeof(_Metadata))
    ext = _MetadataExt(
        extension_base=_InternalExt(struct_size=ctypes.sizeof(_MetadataExt), type=1, next=None),
        metadata=ctypes.pointer(meta),
    )
    cf = _CallFramePrefix(struct_size=256, extension_start=ctypes.addressof(ext))
    err = fn(ctypes.byref(cf))
    assert err is None
    assert meta.api_version.major_version == 0
    assert meta.api_version.minor_version >= 1
    assert meta.traits == 1  # XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE


def test_stable_kernel_id_deterministic_and_distinct() -> None:
    """``stable_kernel_id`` is deterministic, non-zero int64, and sensitive to name/source/options."""
    src_a = 'extern "C" __global__ void k(float* x) { x[0] = 1.0f; }'
    src_b = 'extern "C" __global__ void k(float* x) { x[0] = 2.0f; }'
    id_a1 = stable_kernel_id(src_a, "k")
    id_a2 = stable_kernel_id(src_a, "k")
    assert id_a1 == id_a2
    assert id_a1 != 0
    assert -(2**63) <= id_a1 <= 2**63 - 1
    assert int(np.int64(id_a1)) == id_a1

    assert stable_kernel_id(src_b, "k") != id_a1
    assert stable_kernel_id(src_a, "k_other") != id_a1
    assert stable_kernel_id(src_a, "k", ("--use_fast_math",)) != id_a1


@pytest.mark.skipif(detect_cxx_compiler() is None, reason="No C++ compiler available")
def test_ffi_kernel_registry_roundtrip_and_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """C++ kernel registry stores, looks up, and updates process-local ``CUfunction`` pointers by ``kernel_id``."""
    monkeypatch.setenv("MAPGEN_CUDA_FFI_CACHE_DIR", str(tmp_path))
    kid = stable_kernel_id("__global__ void reg_test() {}", "reg_test")
    missing_kid = stable_kernel_id("__global__ void reg_missing() {}", "reg_missing")

    assert lookup_ffi_kernel(missing_kid) == 0
    register_ffi_kernel(kid, 0x112233445566)
    assert lookup_ffi_kernel(kid) == 0x112233445566

    # Re-registering the same stable kernel_id updates the pointer cleanly.
    register_ffi_kernel(kid, 0xAABBCCDDEEFF)
    assert lookup_ffi_kernel(kid) == 0xAABBCCDDEEFF

    with pytest.raises(ValueError, match="non-zero"):
        register_ffi_kernel(0, 0x1234)
    with pytest.raises(ValueError, match="non-null"):
        register_ffi_kernel(kid, 0)


@pytest.mark.skipif(detect_cxx_compiler() is None, reason="No C++ compiler available")
def test_make_cuda_ffi_call_uses_stable_kernel_id_independent_of_fn_ptr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``make_cuda_ffi_call`` emits identical XLA FFI attributes regardless of process-local ``fn_ptr``."""
    monkeypatch.setenv("MAPGEN_CUDA_FFI_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("mapgen.sim.core._cuda_ffi.ensure_ffi_registered", lambda: CUDA_FFI_TARGET)

    captured_attrs: list[dict[str, Any]] = []

    def _fake_ffi_call(
        _target: str,
        _result_shape_dtypes: object,
        *,
        vmap_method: str | None = None,
    ) -> Callable[..., object]:
        del vmap_method

        def _call(*_inputs: object, **kwargs: Any) -> object:
            captured_attrs.append(dict(kwargs))
            return None

        return _call

    monkeypatch.setattr(jax.ffi, "ffi_call", _fake_ffi_call)

    class _FakeFn:
        def __init__(self, name: str, addr: int) -> None:
            self.name = name
            self._handle = ctypes.c_void_p(addr)

    current_ptr = [0x100000010000]

    def _fake_compile(_source: str, names: tuple[str, ...], *, options: tuple[str, ...] = ()) -> dict[str, _FakeFn]:
        del options
        return {name: _FakeFn(name, current_ptr[0]) for name in names}

    monkeypatch.setattr("mapgen.sim.core._cuda_ffi.compile_module", _fake_compile)

    src_1 = 'extern "C" __global__ void k_cache(float* out) { out[0] = 1.0f; }'
    src_2 = 'extern "C" __global__ void k_cache(float* out) { out[0] = 2.0f; }'
    out_spec = jax.ShapeDtypeStruct((1,), jnp.float32)

    # Simulate Process 1 with fn_ptr = 0x100000010000
    launcher_1 = make_cuda_ffi_call(src_1, "k_cache", out_spec, grid=4, block=64)
    launcher_1()
    attrs_1 = captured_attrs[-1]
    assert "fn_ptr" not in attrs_1
    raw_kid_1 = attrs_1["kernel_id"]
    assert isinstance(raw_kid_1, np.int64)
    kid_1 = int(raw_kid_1)
    assert lookup_ffi_kernel(kid_1) == 0x100000010000

    # Simulate Process 2 with a completely different fn_ptr = 0x7F0000090000
    current_ptr[0] = 0x7F0000090000
    launcher_2 = make_cuda_ffi_call(src_1, "k_cache", out_spec, grid=4, block=64)
    launcher_2()
    attrs_2 = captured_attrs[-1]
    assert "fn_ptr" not in attrs_2
    assert attrs_1 == attrs_2
    assert lookup_ffi_kernel(kid_1) == 0x7F0000090000

    # Different kernel source must produce a distinct kernel_id
    launcher_3 = make_cuda_ffi_call(src_2, "k_cache", out_spec, grid=4, block=64)
    launcher_3()
    attrs_3 = captured_attrs[-1]
    raw_kid_3 = attrs_3["kernel_id"]
    assert isinstance(raw_kid_3, np.int64)
    assert int(raw_kid_3) != kid_1


def test_perception_kernel_source_valid() -> None:
    """Verify CUDA perception kernel source contains expected entrypoint (and compiles if NVRTC is present)."""
    assert f"void {CUDA_PERCEPTION_LOS_KERNEL_NAME}(" in CUDA_PERCEPTION_LOS_SOURCE
    assert "aabb_segment_hit" in CUDA_PERCEPTION_LOS_SOURCE
    if cuda_available():
        mod = compile_module(CUDA_PERCEPTION_LOS_SOURCE, (CUDA_PERCEPTION_LOS_KERNEL_NAME,))
        assert mod[CUDA_PERCEPTION_LOS_KERNEL_NAME].name == CUDA_PERCEPTION_LOS_KERNEL_NAME


def test_step_perception_cpu_fallback_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """With ``MAPGEN_CUDA_FFI=0`` (or on CPU), ``step_perception`` matches the pure-JAX reference."""
    cfg = _ScenarioCfg(
        seed=7,
        batch=2,
        num_agents=4,
        batched_tables=False,
        with_bvh=True,
        with_solids=True,
        with_foliage=True,
        with_obscurants=True,
        with_lighting=True,
        with_scripted_mask=True,
    )
    agents, perception, world, tables, config, gear, scripted_mask = _build_scenario(cfg)
    key = jax.random.PRNGKey(123)
    ref = step_perception(
        key,
        agents,
        perception,
        world,
        tables,
        config,
        gear=gear,
        scripted_viewer_mask=scripted_mask,
        use_pallas=False,
    )
    monkeypatch.setenv("MAPGEN_CUDA_FFI", "0")
    out = step_perception(
        key,
        agents,
        perception,
        world,
        tables,
        config,
        gear=gear,
        scripted_viewer_mask=scripted_mask,
    )
    _assert_perception_parity(out, ref)


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI + GPU backend unavailable")
@pytest.mark.parametrize(
    "cfg",
    [
        _ScenarioCfg(1, 4, 8, False, True, True, True, True, False, False),
        _ScenarioCfg(2, 4, 8, True, True, True, True, True, True, True),
        _ScenarioCfg(3, 2, 2, False, True, True, True, True, False, True),
        _ScenarioCfg(4, 2, 16, False, True, True, True, True, False, False),
        _ScenarioCfg(5, 4, 8, False, False, False, False, False, False, False),
    ],
)
def test_cuda_ffi_perception_gpu_parity(cfg: _ScenarioCfg) -> None:
    """Fused CUDA FFI ``step_perception`` matches pure-JAX reference across all perception features."""
    agents, perception, world, tables, config, gear, scripted_mask = _build_scenario(cfg)
    key = jax.random.PRNGKey(1000 + cfg.seed)

    @jax.jit
    def _run_ffi(k: jax.Array, a: AgentState, p: PerceptionState, w: WorldDynamicState) -> PerceptionState:
        return step_perception(
            k,
            a,
            p,
            w,
            tables,
            config,
            gear=gear,
            scripted_viewer_mask=scripted_mask,
        )

    @jax.jit
    def _run_ref(k: jax.Array, a: AgentState, p: PerceptionState, w: WorldDynamicState) -> PerceptionState:
        return step_perception(
            k,
            a,
            p,
            w,
            tables,
            config,
            gear=gear,
            scripted_viewer_mask=scripted_mask,
            use_pallas=False,
        )

    ffi_out = _run_ffi(key, agents, perception, world)
    ref_out = _run_ref(key, agents, perception, world)
    _assert_perception_parity(ffi_out, ref_out)
