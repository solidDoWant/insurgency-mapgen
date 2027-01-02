"""Unit and GPU parity tests for the ``jax.ffi`` + NVRTC fused movement kernel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim._cuda_nvrtc import compile_module, cuda_available
from mapgen.sim.core._cuda_ffi import cuda_ffi_available
from mapgen.sim.core._cuda_movement import (
    CUDA_MOVEMENT_STEP_KERNEL_NAME,
    CUDA_MOVEMENT_STEP_SOURCE,
    MAX_CUDA_MOVEMENT_AGENTS,
    supports_cuda_movement,
)
from mapgen.sim.core.map_bridge_nav import build_area_spatial_grid
from mapgen.sim.core.movement import MoveAction, idle_move_action, step_movement
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    AgentState,
    BucketCaps,
    SimConfig,
    SimStaticTables,
    WorldDynamicState,
    init_empty_state,
)
from mapgen.sim.hullfield import CELL, HULL_HALF_WIDTH
from mapgen.sim.stamina import stamina_max


def _build_arena_grids() -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Build 2-storey multi-floor grids with step-up slope, ledge, walls, low ceiling, and nav areas."""
    grid_w, grid_h = 48, 48
    floor = np.full((2, grid_w, grid_h), np.nan, dtype=np.float32)
    free = np.full((2, grid_w, grid_h), np.nan, dtype=np.float32)

    floor[0, 2:46, 2:46] = 0.0
    free[0, 2:46, 2:46] = 120.0
    # Gradual slope / step-up ramp (<= STEP_HEIGHT per step).
    floor[0, 12:15, 4:20] = 8.0
    free[0, 12:15, 4:20] = 112.0
    floor[0, 15:18, 4:20] = 16.0
    free[0, 15:18, 4:20] = 104.0
    # High ledge (> STEP_HEIGHT).
    floor[0, 18:24, 4:20] = 44.0
    free[0, 18:24, 4:20] = 96.0
    # Vertical and horizontal walls for wall-slide and lean wall-blocking.
    floor[0, 28:30, 10:35] = np.nan
    free[0, 28:30, 10:35] = np.nan
    floor[0, 6:28, 34:36] = np.nan
    free[0, 6:28, 34:36] = np.nan
    # Low crouch-only ceiling for headroom fallback & airborne ceiling cap.
    free[0, 4:12, 22:32] = 60.0
    # Second storey for multi-floor & fall damage.
    floor[1, 4:26, 4:26] = 180.0
    free[1, 4:26, 4:26] = 100.0

    area_cap = 64
    centers = np.zeros((area_cap, 3), dtype=np.float32)
    idx = 0
    for gx in range(4, 44, 8):
        for gy in range(4, 44, 8):
            if idx < 25:
                centers[idx] = [gx * CELL, gy * CELL, 0.0]
                idx += 1
    for gx in range(6, 24, 8):
        for gy in range(6, 24, 8):
            if idx < 34:
                centers[idx] = [gx * CELL, gy * CELL, 180.0]
                idx += 1
    return floor, free, centers, idx


def _build_tables(*, batched_batch: int | None = None, with_obstacles: bool = True) -> SimStaticTables:
    floor, free, centers, num_areas = _build_arena_grids()
    area_cap = int(centers.shape[0])
    area_grid_np, area_meta_np = build_area_spatial_grid(centers, num_areas)

    def _maybe_batch(arr: np.ndarray, dtype: Any) -> jax.Array:
        j = jnp.asarray(arr, dtype=dtype)
        return j if batched_batch is None else jnp.broadcast_to(j[None, ...], (batched_batch, *j.shape))

    door_bounds: jax.Array | None = None
    door_valid: jax.Array | None = None
    brk_bounds: jax.Array | None = None
    brk_valid: jax.Array | None = None
    brk_kind: jax.Array | None = None
    if with_obstacles:
        door_bounds_np = np.asarray(
            [
                [10.0 * CELL, 10.0 * CELL, 0.0, 11.5 * CELL, 14.0 * CELL, 80.0],
                [34.0 * CELL, 10.0 * CELL, 0.0, 35.5 * CELL, 14.0 * CELL, 80.0],
            ],
            dtype=np.float32,
        )
        brk_bounds_np = np.asarray(
            [
                [10.0 * CELL, 20.0 * CELL, 0.0, 11.5 * CELL, 24.0 * CELL, 80.0],
                [34.0 * CELL, 20.0 * CELL, 0.0, 35.5 * CELL, 24.0 * CELL, 80.0],
            ],
            dtype=np.float32,
        )
        door_bounds = _maybe_batch(door_bounds_np, jnp.float32)
        door_valid = _maybe_batch(np.ones((2,), dtype=bool), jnp.bool_)
        brk_bounds = _maybe_batch(brk_bounds_np, jnp.float32)
        brk_valid = _maybe_batch(np.ones((2,), dtype=bool), jnp.bool_)
        brk_kind = _maybe_batch(np.zeros((2,), dtype=np.int8), jnp.int8)

    num_areas_arr = jnp.int32(num_areas) if batched_batch is None else jnp.full((batched_batch,), num_areas, jnp.int32)
    return SimStaticTables(
        area_centers=_maybe_batch(centers, jnp.float32),
        area_rects=jnp.zeros((area_cap, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((area_cap, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((16,), dtype=jnp.int32),
        edge_dst=jnp.zeros((16,), dtype=jnp.int32),
        edge_flags=jnp.zeros((16,), dtype=jnp.int16),
        walk_next=jnp.zeros((area_cap, area_cap), dtype=jnp.int32),
        walk_dist=jnp.zeros((area_cap, area_cap), dtype=jnp.float32),
        num_areas=num_areas_arr,
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(2 if with_obstacles else 0),
        num_breakables=jnp.int32(2 if with_obstacles else 0),
        hull_grid=_maybe_batch(floor, jnp.float32),
        hull_free=_maybe_batch(free, jnp.float32),
        door_bounds=door_bounds,
        door_valid=door_valid,
        breakable_bounds=brk_bounds,
        breakable_valid=brk_valid,
        breakable_kind=brk_kind,
        area_grid=_maybe_batch(area_grid_np, jnp.int32),
        area_grid_meta=_maybe_batch(area_meta_np, jnp.float32),
    )


@dataclass(frozen=True)
class _MoveScenarioCfg:
    seed: int
    batch: int
    num_agents: int
    batched_tables: bool
    with_obstacles: bool
    with_weight_factor: bool
    with_ladder_and_firing: bool


def _set_role_low(role: int, bi: int, ai: int, j: float, arrays: dict[str, np.ndarray]) -> None:
    pos, vel, yaw, stance = arrays["pos"], arrays["vel"], arrays["yaw"], arrays["stance"]
    sprint_time, move, want_stance = arrays["sprint_time"], arrays["move"], arrays["want_stance"]
    want_sprint, want_jump, want_slide, want_lean = (
        arrays["want_sprint"],
        arrays["want_jump"],
        arrays["want_slide"],
        arrays["want_lean"],
    )
    if role == 0:
        pos[bi, ai] = [28.0 * CELL - HULL_HALF_WIDTH - 2.0, 18.0 * CELL + j, 0.0]
        move[bi, ai], yaw[bi, ai], want_lean[bi, ai] = [0.7, 0.7], 45.0, -1
    elif role == 1:
        pos[bi, ai] = [28.0 * CELL - HULL_HALF_WIDTH - 2.0, 18.0 * CELL + j + 10.0, 0.0]
        move[bi, ai], yaw[bi, ai], want_lean[bi, ai] = [0.6, -0.4], 0.0, 1
    elif role == 2:
        pos[bi, ai] = [12.0 * CELL - HULL_HALF_WIDTH - 2.0, 8.0 * CELL + j, 0.0]
        move[bi, ai], yaw[bi, ai], want_sprint[bi, ai] = [1.0, 0.0], 0.0, True
    elif role == 3:
        pos[bi, ai] = [20.0 * CELL, 26.0 * CELL + j, 0.0]
        move[bi, ai], yaw[bi, ai], sprint_time[bi, ai], want_slide[bi, ai] = [1.0, 0.0], 0.0, 1.5, True
    elif role == 4:
        pos[bi, ai], vel[bi, ai] = [14.0 * CELL + j, 14.0 * CELL, 180.0], [120.0, 0.0, 0.0]
        move[bi, ai], want_jump[bi, ai] = [1.0, 0.0], True
    else:
        pos[bi, ai] = [8.0 * CELL, 26.0 * CELL, 0.0]
        stance[bi, ai], want_stance[bi, ai], move[bi, ai] = STANCE_PRONE, STANCE_STAND, [0.5, 0.2]


def _set_role_high(role: int, bi: int, ai: int, arrays: dict[str, np.ndarray]) -> None:
    pos, vel, stance = arrays["pos"], arrays["vel"], arrays["stance"]
    alive, active, og, area = arrays["alive"], arrays["active"], arrays["og"], arrays["area"]
    sights_up, move, want_stance = arrays["sights_up"], arrays["move"], arrays["want_stance"]
    ladder_mask, firing = arrays["ladder_mask"], arrays["firing"]
    if role == 6:
        pos[bi, ai], move[bi, ai] = [10.0 * CELL - HULL_HALF_WIDTH - 2.0, 12.0 * CELL, 0.0], [1.0, 0.0]
    elif role == 7:
        pos[bi, ai], move[bi, ai] = [10.0 * CELL - HULL_HALF_WIDTH - 2.0, 22.0 * CELL, 0.0], [1.0, 0.0]
        stance[bi, ai], want_stance[bi, ai], sights_up[bi, ai] = STANCE_CROUCH, STANCE_CROUCH, 1.0
    elif role == 8:
        pos[bi, ai], move[bi, ai], ladder_mask[bi, ai] = [36.0 * CELL, 26.0 * CELL, 10.0], [0.8, 0.0], True
    elif role == 9:
        pos[bi, ai], vel[bi, ai] = [36.0 * CELL, 30.0 * CELL, 0.0], [20.0, 10.0, 0.0]
        stance[bi, ai], want_stance[bi, ai], move[bi, ai] = STANCE_PRONE, STANCE_PRONE, [1.0, 0.0]
        firing[bi, ai] = True
    elif role == 10:
        pos[bi, ai], alive[bi, ai] = [27.0 * CELL, 18.0 * CELL, 0.0], False
        move[bi, ai], area[bi, ai] = [1.0, 0.0], 5
    else:
        pos[bi, ai], alive[bi, ai], active[bi, ai] = [-500.0, 5000.0, 0.0], False, False
        og[bi, ai], area[bi, ai] = False, NO_INDEX


def _populate_agent_roles(b: int, a: int, arrays: dict[str, np.ndarray]) -> None:
    """Populate diverse per-agent roles covering wall-slide, separation, slope, slide, jump, prone, doors, ladders."""
    for bi in range(b):
        j = float(bi) * 1.5
        for ai in range(a):
            role = ai % 12
            if role < 6:
                _set_role_low(role, bi, ai, j, arrays)
            else:
                _set_role_high(role, bi, ai, arrays)


def _build_scenario(
    cfg: _MoveScenarioCfg,
) -> tuple[
    AgentState,
    MoveAction,
    WorldDynamicState | None,
    SimStaticTables,
    SimConfig,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
]:
    rng = np.random.default_rng(cfg.seed)
    b, a = cfg.batch, cfg.num_agents
    caps = BucketCaps(agents=a, doors=2, breakables=2)
    config = SimConfig(caps=caps, max_move_substeps=2)
    state = init_empty_state(jax.random.PRNGKey(cfg.seed), b, caps)
    tables = _build_tables(
        batched_batch=b if cfg.batched_tables else None,
        with_obstacles=cfg.with_obstacles,
    )

    arrays: dict[str, np.ndarray] = {
        "pos": np.zeros((b, a, 3), dtype=np.float32),
        "vel": np.zeros((b, a, 3), dtype=np.float32),
        "yaw": rng.uniform(-180.0, 180.0, size=(b, a)).astype(np.float32),
        "stance": np.full((b, a), STANCE_STAND, dtype=np.int8),
        "alive": np.ones((b, a), dtype=bool),
        "active": np.ones((b, a), dtype=bool),
        "og": np.ones((b, a), dtype=bool),
        "area": np.zeros((b, a), dtype=np.int32),
        "sprint_time": np.zeros((b, a), dtype=np.float32),
        "sights_up": np.zeros((b, a), dtype=np.float32),
        "move": np.zeros((b, a, 2), dtype=np.float32),
        "want_stance": np.full((b, a), STANCE_STAND, dtype=np.int8),
        "want_sprint": np.zeros((b, a), dtype=bool),
        "want_jump": np.zeros((b, a), dtype=bool),
        "want_slide": np.zeros((b, a), dtype=bool),
        "want_lean": np.zeros((b, a), dtype=np.int8),
        "ladder_mask": np.zeros((b, a), dtype=bool),
        "firing": np.zeros((b, a), dtype=bool),
    }
    _populate_agent_roles(b, a, arrays)

    team = np.tile(np.where(np.arange(a) < max(1, a // 2), TEAM_SECURITY, TEAM_INSURGENT), (b, 1)).astype(np.int8)
    heading = np.tile(np.asarray([1.0, 0.0], dtype=np.float32), (b, a, 1))
    agents = state.agents._replace(
        pos=jnp.asarray(arrays["pos"]),
        vel=jnp.asarray(arrays["vel"]),
        yaw=jnp.asarray(arrays["yaw"]),
        pitch=jnp.asarray(rng.uniform(-20.0, 20.0, size=(b, a)).astype(np.float32)),
        stance=jnp.asarray(arrays["stance"]),
        alive=jnp.asarray(arrays["alive"]),
        active_mask=jnp.asarray(arrays["active"]),
        on_ground=jnp.asarray(arrays["og"]),
        team=jnp.asarray(team),
        area_idx=jnp.asarray(arrays["area"]),
        stamina=jnp.full((b, a), float(stamina_max(60.0)), dtype=jnp.float32),
        motor=state.agents.motor._replace(
            sprint_time=jnp.asarray(arrays["sprint_time"]),
            heading=jnp.asarray(heading),
        ),
        weapon=state.agents.weapon._replace(sights_up=jnp.asarray(arrays["sights_up"])),
    )
    action = idle_move_action(b, a)._replace(
        move_xy=jnp.asarray(arrays["move"]),
        yaw_delta=jnp.asarray(rng.uniform(-30.0, 30.0, size=(b, a)).astype(np.float32)),
        pitch_delta=jnp.asarray(rng.uniform(-10.0, 10.0, size=(b, a)).astype(np.float32)),
        want_stance=jnp.asarray(arrays["want_stance"]),
        want_sprint=jnp.asarray(arrays["want_sprint"]),
        want_jump=jnp.asarray(arrays["want_jump"]),
        want_slide=jnp.asarray(arrays["want_slide"]),
        want_lean=jnp.asarray(arrays["want_lean"]),
    )
    world: WorldDynamicState | None = None
    if cfg.with_obstacles:
        world = state.world._replace(
            door_open=jnp.broadcast_to(jnp.asarray([False, True], dtype=jnp.bool_)[None, :], (b, 2)),
            breakable_hp=jnp.broadcast_to(jnp.asarray([50.0, 0.0], dtype=jnp.float32)[None, :], (b, 2)),
        )
    wf = jnp.asarray(rng.uniform(0.8, 1.0, size=(b, a)).astype(np.float32)) if cfg.with_weight_factor else None
    lad = jnp.asarray(arrays["ladder_mask"]) if cfg.with_ladder_and_firing else None
    fir = jnp.asarray(arrays["firing"]) if cfg.with_ladder_and_firing else None
    return agents, action, world, tables, config, wf, lad, fir


def _assert_movement_parity(got: AgentState, ref: AgentState, *, atol: float = 1e-4) -> None:
    """Assert float32 parity within ``atol`` and exact int/bool parity across all movement fields."""
    float_pairs = [
        ("pos", got.pos, ref.pos),
        ("vel", got.vel, ref.vel),
        ("yaw", got.yaw, ref.yaw),
        ("pitch", got.pitch, ref.pitch),
        ("health", got.health, ref.health),
        ("stamina", got.stamina, ref.stamina),
        ("lean", got.motor.lean, ref.motor.lean),
        ("lean_offsets", got.motor.lean_offsets, ref.motor.lean_offsets),
        ("eye_height", got.motor.eye_height, ref.motor.eye_height),
        ("crouch_frac", got.motor.crouch_frac, ref.motor.crouch_frac),
        ("stance_timer", got.motor.stance_timer, ref.motor.stance_timer),
        ("prone_cooldown", got.motor.prone_cooldown, ref.motor.prone_cooldown),
        ("prone_yaw", got.motor.prone_yaw, ref.motor.prone_yaw),
        ("crawl_time", got.motor.crawl_time, ref.motor.crawl_time),
        ("sprint_time", got.motor.sprint_time, ref.motor.sprint_time),
        ("stamina_max", got.motor.stamina_max, ref.motor.stamina_max),
        ("jump_cooldown", got.motor.jump_cooldown, ref.motor.jump_cooldown),
        ("fall_start_z", got.motor.fall_start_z, ref.motor.fall_start_z),
        ("heading", got.motor.heading, ref.motor.heading),
        ("weapon_ready_timer", got.motor.weapon_ready_timer, ref.motor.weapon_ready_timer),
    ]
    for name, a_val, b_val in float_pairs:
        np.testing.assert_allclose(
            np.asarray(a_val),
            np.asarray(b_val),
            atol=atol,
            rtol=atol,
            equal_nan=True,
            err_msg=f"float mismatch in {name}",
        )

    exact_pairs = [
        ("stance", got.stance, ref.stance),
        ("alive", got.alive, ref.alive),
        ("on_ground", got.on_ground, ref.on_ground),
        ("on_ladder", got.on_ladder, ref.on_ladder),
        ("area_idx", got.area_idx, ref.area_idx),
        ("stance_from", got.motor.stance_from, ref.motor.stance_from),
        ("slide_ticks", got.motor.slide_ticks, ref.motor.slide_ticks),
        ("jump_held", got.motor.jump_held, ref.motor.jump_held),
        ("airborne_jump", got.motor.airborne_jump, ref.motor.airborne_jump),
    ]
    for name, a_val, b_val in exact_pairs:
        np.testing.assert_array_equal(np.asarray(a_val), np.asarray(b_val), err_msg=f"exact mismatch in {name}")


def test_movement_kernel_source_valid() -> None:
    """Verify CUDA movement kernel source contains expected entrypoint (and compiles if NVRTC is present)."""
    assert f"void {CUDA_MOVEMENT_STEP_KERNEL_NAME}(" in CUDA_MOVEMENT_STEP_SOURCE
    assert "sample_hullfield_floor" in CUDA_MOVEMENT_STEP_SOURCE
    assert "wall_slide_step" in CUDA_MOVEMENT_STEP_SOURCE
    assert "check_lean_wall_blocked" in CUDA_MOVEMENT_STEP_SOURCE
    assert "__syncthreads();" in CUDA_MOVEMENT_STEP_SOURCE
    if cuda_available():
        mod = compile_module(CUDA_MOVEMENT_STEP_SOURCE, (CUDA_MOVEMENT_STEP_KERNEL_NAME,))
        assert mod[CUDA_MOVEMENT_STEP_KERNEL_NAME].name == CUDA_MOVEMENT_STEP_KERNEL_NAME


def test_supports_cuda_movement_eligibility() -> None:
    """Check agent count and table requirements for fused CUDA movement eligibility."""
    tables = _build_tables()
    assert supports_cuda_movement(tables, 2) is True
    assert supports_cuda_movement(tables, 16) is True
    assert supports_cuda_movement(tables, MAX_CUDA_MOVEMENT_AGENTS) is True
    assert supports_cuda_movement(tables, 0) is False
    assert supports_cuda_movement(tables, MAX_CUDA_MOVEMENT_AGENTS + 1) is False
    assert supports_cuda_movement(tables._replace(hull_free=None), 8) is False
    assert supports_cuda_movement(tables._replace(area_grid=None), 8) is False


def test_step_movement_cpu_fallback_and_opt_out_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """With ``MAPGEN_CUDA_FFI=0`` (or on CPU), ``step_movement`` matches pure-JAX reference."""
    cfg = _MoveScenarioCfg(
        seed=11,
        batch=2,
        num_agents=12,
        batched_tables=False,
        with_obstacles=True,
        with_weight_factor=True,
        with_ladder_and_firing=True,
    )
    agents, action, world, tables, config, wf, lad, fir = _build_scenario(cfg)
    ref = step_movement(
        agents,
        action,
        tables,
        config,
        world=world,
        weight_factor=wf,
        ladder_mask=lad,
        firing=fir,
        use_pallas=False,
    )
    monkeypatch.setenv("MAPGEN_CUDA_FFI", "0")
    assert cuda_ffi_available() is False
    out = step_movement(
        agents,
        action,
        tables,
        config,
        world=world,
        weight_factor=wf,
        ladder_mask=lad,
        firing=fir,
    )
    _assert_movement_parity(out, ref, atol=1e-5)


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI + GPU backend unavailable")
@pytest.mark.parametrize(
    "cfg",
    [
        _MoveScenarioCfg(1, 4, 2, False, True, False, False),
        _MoveScenarioCfg(2, 4, 8, False, True, True, True),
        _MoveScenarioCfg(3, 4, 16, False, True, True, True),
        _MoveScenarioCfg(4, 3, 16, True, True, True, True),
        _MoveScenarioCfg(5, 4, 8, False, False, False, False),
    ],
)
def test_cuda_ffi_movement_gpu_parity(cfg: _MoveScenarioCfg) -> None:
    """Fused CUDA FFI ``step_movement`` matches pure-JAX reference across multi-tick rollouts."""
    agents, action, world, tables, config, wf, lad, fir = _build_scenario(cfg)

    @jax.jit
    def _run_ffi(ag: AgentState, act: MoveAction, w: WorldDynamicState | None) -> AgentState:
        return step_movement(
            ag,
            act,
            tables,
            config,
            world=w,
            weight_factor=wf,
            ladder_mask=lad,
            firing=fir,
        )

    @jax.jit
    def _run_ref(ag: AgentState, act: MoveAction, w: WorldDynamicState | None) -> AgentState:
        return step_movement(
            ag,
            act,
            tables,
            config,
            world=w,
            weight_factor=wf,
            ladder_mask=lad,
            firing=fir,
            use_pallas=False,
        )

    cur_ffi, cur_ref = agents, agents
    no_jump = jnp.zeros((cfg.batch, cfg.num_agents), dtype=jnp.bool_)
    for tick in range(6):
        tick_act = action if tick == 0 else action._replace(want_jump=no_jump)
        cur_ffi = _run_ffi(cur_ffi, tick_act, world)
        cur_ref = _run_ref(cur_ref, tick_act, world)
        _assert_movement_parity(cur_ffi, cur_ref, atol=1e-4)


@pytest.mark.skipif(not cuda_ffi_available(), reason="CUDA FFI + GPU backend unavailable")
def test_cuda_ffi_movement_teammate_push_mask_parity() -> None:
    """Fused CUDA FFI ``step_movement`` matches pure-JAX reference with mixed ``teammate_push_mask``."""
    cfg = _MoveScenarioCfg(17, 4, 8, False, True, True, True)
    agents, action, world, tables, config, wf, lad, fir = _build_scenario(cfg)
    push_mask = jnp.broadcast_to(
        (jnp.arange(cfg.num_agents, dtype=jnp.int32) >= jnp.int32(cfg.num_agents // 2))[None, :],
        (cfg.batch, cfg.num_agents),
    )

    out_ffi = jax.jit(
        lambda ag: step_movement(
            ag,
            action,
            tables,
            config,
            world=world,
            weight_factor=wf,
            ladder_mask=lad,
            firing=fir,
            teammate_push_mask=push_mask,
        )
    )(agents)
    out_ref = jax.jit(
        lambda ag: step_movement(
            ag,
            action,
            tables,
            config,
            world=world,
            weight_factor=wf,
            ladder_mask=lad,
            firing=fir,
            teammate_push_mask=push_mask,
            use_pallas=False,
        )
    )(agents)
    _assert_movement_parity(out_ffi, out_ref, atol=1e-4)
