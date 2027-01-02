"""Unified C++/CUDA FFI multi-kernel ``sim_step`` pipeline driver and fused post-step kernels.

Provides:
- :class:`CudaPipelineBuilder`: Ergonomic buffer-registry builder over
  :func:`mapgen.sim.core._cuda_ffi.make_cuda_ffi_pipeline` that chains multiple
  registered NVRTC kernels back-to-back on XLA's active ``CUstream`` inside a
  single command-buffer-compatible ``jax.ffi.ffi_call`` node (with optional
  ``input_output_aliases`` for zero-copy in-place ``SimState`` mutation).
- :func:`cuda_doors_breakables_step`: Fused SIMT CUDA C++ kernel replacing the
  pure-JAX ``step_doors_and_breakables`` pass.
- :func:`cuda_outcome_reward_step`: Fused SIMT CUDA C++ kernel replacing
  ``_outcome_reward``, tick advancement, truncation/termination flags, and
  terminal-lane freezing of ``tick`` / ``episode_return``.

This module performs no JAX array allocation at import time and keeps imports
strictly acyclic (depending only on ``_cuda_ffi`` and ``state``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim.core._cuda_ffi import (
    CudaPipelineStage,
    make_cuda_ffi_call,
    make_cuda_ffi_pipeline,
)
from mapgen.sim.core.state import (
    DOOR_INTERACT_RANGE,
    OUTCOME_ATTACK_WIN,
    OUTCOME_DEFEND_WIN,
    OUTCOME_ONGOING,
    OUTCOME_TIMEOUT,
    TEAM_NONE,
    AgentState,
    SimStaticTables,
    WorldDynamicState,
    valid_mask,
)

CUDA_DOORS_BREAKABLES_KERNEL_NAME: Final[str] = "cuda_doors_breakables_kernel"
CUDA_OUTCOME_REWARD_KERNEL_NAME: Final[str] = "cuda_outcome_reward_kernel"

_INTERACT_HEIGHT: Final[float] = 36.0
_MAX_BLOCK_THREADS: Final[int] = 256

_CUDA_TYPEDEFS: Final[str] = """typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
"""


def _f32_lit(val: float) -> str:
    return f"{float(val)!r}f"


_CUDA_DOORS_BREAKABLES_CONSTANTS: Final[str] = (
    "\n".join(
        [
            f"static constexpr float K_INTERACT_HEIGHT = {_f32_lit(_INTERACT_HEIGHT)};",
        ]
    )
    + "\n"
)

_CUDA_DOORS_BREAKABLES_BODY: Final[str] = r"""
extern "C" __global__ void cuda_doors_breakables_kernel(
    // Inputs (12)
    const float* __restrict__ agent_pos,        // [B * A, 3]
    const uint8_t* __restrict__ agent_live,     // [B * A]
    const float* __restrict__ door_bounds,      // [D, 6] or [B * D, 6]
    const uint8_t* __restrict__ door_can_open,  // [B * D]
    const uint8_t* __restrict__ door_open_in,   // [B * D]
    const uint8_t* __restrict__ stage_adv,      // [B]
    const float* __restrict__ brk_hp_in,        // [B * K]
    const uint8_t* __restrict__ brk_valid,      // [B * K]
    const float* __restrict__ bullet_brk_dmg,   // [B * K]
    const float* __restrict__ blast_brk_dmg,    // [B * K]
    // Outputs (2)
    uint8_t* __restrict__ door_open_out,        // [B * D]
    float* __restrict__ brk_hp_out,             // [B * K]
    // i32_args (7)
    int32_t batch_size,
    int32_t num_agents,
    int32_t num_doors,
    int32_t doors_batched,
    int32_t num_breakables,
    int32_t has_bullet_dmg,
    int32_t has_blast_dmg,
    // f32_args (1)
    float interact_range_sq
) {
    int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch_size) return;

    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t stride = static_cast<int32_t>(blockDim.x);

    // 1. Dynamic door proximity & stage-advance opening.
    if (num_doors > 0) {
        bool lane_stage_adv = (stage_adv[b] != 0u);
        int32_t a_base = b * num_agents;
        int32_t d_lane_base = b * num_doors;
        for (int32_t d = tid; d < num_doors; d += stride) {
            int32_t d_flat = d_lane_base + d;
            uint8_t prev_open = door_open_in[d_flat] != 0u ? 1u : 0u;
            if (door_can_open[d_flat] == 0u || prev_open != 0u) {
                door_open_out[d_flat] = prev_open;
                continue;
            }
            if (lane_stage_adv) {
                door_open_out[d_flat] = 1u;
                continue;
            }
            int32_t b_idx = (doors_batched != 0) ? d_flat : d;
            const float* bb = door_bounds + b_idx * 6;
            float lox = fminf(bb[0], bb[3]);
            float loy = fminf(bb[1], bb[4]);
            float loz = fminf(bb[2], bb[5]);
            float hix = fmaxf(bb[0], bb[3]);
            float hiy = fmaxf(bb[1], bb[4]);
            float hiz = fmaxf(bb[2], bb[5]);

            bool opened = false;
            for (int32_t a = 0; a < num_agents; ++a) {
                int32_t af = a_base + a;
                if (agent_live[af] == 0u) continue;
                float px = agent_pos[af * 3 + 0];
                float py = agent_pos[af * 3 + 1];
                float pz = agent_pos[af * 3 + 2] + K_INTERACT_HEIGHT;
                float cx = fminf(fmaxf(px, lox), hix);
                float cy = fminf(fmaxf(py, loy), hiy);
                float cz = fminf(fmaxf(pz, loz), hiz);
                float dx = px - cx;
                float dy = py - cy;
                float dz = pz - cz;
                if (dx * dx + dy * dy + dz * dz <= interact_range_sq) {
                    opened = true;
                    break;
                }
            }
            door_open_out[d_flat] = opened ? 1u : 0u;
        }
    }

    // 2. Breakable window/crate HP damage clamping.
    if (num_breakables > 0) {
        int32_t k_lane_base = b * num_breakables;
        for (int32_t k = tid; k < num_breakables; k += stride) {
            int32_t k_flat = k_lane_base + k;
            float cur_hp = brk_hp_in[k_flat];
            bool valid = (brk_valid[k_flat] != 0u);
            if (!valid) {
                brk_hp_out[k_flat] = cur_hp;
                continue;
            }
            if (cur_hp <= 0.0f) {
                brk_hp_out[k_flat] = 0.0f;
                continue;
            }
            float dmg = 0.0f;
            if (has_bullet_dmg != 0) {
                dmg += fmaxf(bullet_brk_dmg[k_flat], 0.0f);
            }
            if (has_blast_dmg != 0) {
                dmg += fmaxf(blast_brk_dmg[k_flat], 0.0f);
            }
            brk_hp_out[k_flat] = fmaxf(cur_hp - dmg, 0.0f);
        }
    }
}
"""

CUDA_DOORS_BREAKABLES_SOURCE: Final[str] = (
    _CUDA_TYPEDEFS + _CUDA_DOORS_BREAKABLES_CONSTANTS + _CUDA_DOORS_BREAKABLES_BODY
)

_CUDA_OUTCOME_REWARD_CONSTANTS: Final[str] = (
    "\n".join(
        [
            f"static constexpr int8_t K_OUTCOME_ONGOING = {int(OUTCOME_ONGOING)};",
            f"static constexpr int8_t K_OUTCOME_ATTACK_WIN = {int(OUTCOME_ATTACK_WIN)};",
            f"static constexpr int8_t K_OUTCOME_DEFEND_WIN = {int(OUTCOME_DEFEND_WIN)};",
            f"static constexpr int8_t K_OUTCOME_TIMEOUT = {int(OUTCOME_TIMEOUT)};",
            f"static constexpr int8_t K_TEAM_NONE = {int(TEAM_NONE)};",
        ]
    )
    + "\n"
)

_CUDA_OUTCOME_REWARD_BODY: Final[str] = r"""
extern "C" __global__ void cuda_outcome_reward_kernel(
    // Inputs (6)
    const int32_t* __restrict__ prev_tick,       // [B]
    const int8_t* __restrict__ prev_outcome,     // [B]
    const int8_t* __restrict__ next_outcome,     // [B]
    const float* __restrict__ prev_ep_return,    // [B * A]
    const uint8_t* __restrict__ active_mask,     // [B * A]
    const int8_t* __restrict__ team,             // [B * A]
    // Outputs (5)
    float* __restrict__ out_reward,              // [B * A]
    float* __restrict__ out_ep_return,           // [B * A]
    int32_t* __restrict__ out_tick,              // [B]
    uint8_t* __restrict__ out_terminated,        // [B]
    uint8_t* __restrict__ out_truncated,         // [B]
    // i32_args (4)
    int32_t batch_size,
    int32_t num_agents,
    int32_t max_ticks,
    int32_t attacking_team
) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= batch_size) return;

    int32_t pt = prev_tick[b];
    int8_t po = prev_outcome[b];
    int8_t no = next_outcome[b];
    bool was_terminal = (po != K_OUTCOME_ONGOING);

    int32_t nt_raw = pt + 1;
    bool just_truncated = (!was_terminal) && (no == K_OUTCOME_ONGOING) && (pt < max_ticks) && (nt_raw >= max_ticks);
    bool just_terminated = (!was_terminal) && (no != K_OUTCOME_ONGOING);

    bool att_won = just_terminated && (no == K_OUTCOME_ATTACK_WIN);
    bool def_won = (just_terminated && ((no == K_OUTCOME_DEFEND_WIN) || (no == K_OUTCOME_TIMEOUT))) || just_truncated;

    int8_t att_t = static_cast<int8_t>(attacking_team);
    int32_t base = b * num_agents;
    for (int32_t a = 0; a < num_agents; ++a) {
        int32_t idx = base + a;
        bool act = (active_mask[idx] != 0u);
        int8_t t = team[idx];
        bool is_att = act && (t == att_t);
        bool is_def = act && (t != att_t) && (t != K_TEAM_NONE);
        float att_rew = is_att ? 1.0f : (is_def ? -1.0f : 0.0f);
        float def_rew = is_def ? 1.0f : (is_att ? -1.0f : 0.0f);
        float rew = (att_won ? att_rew : 0.0f) + (def_won ? def_rew : 0.0f);
        out_reward[idx] = rew;
        float prev_ret = prev_ep_return[idx];
        out_ep_return[idx] = was_terminal ? prev_ret : (prev_ret + rew);
    }

    int32_t final_tick = was_terminal ? pt : nt_raw;
    int8_t final_outcome = was_terminal ? po : no;
    bool terminated = (final_outcome != K_OUTCOME_ONGOING);
    bool truncated = (!terminated) && (final_tick >= max_ticks);

    out_tick[b] = final_tick;
    out_terminated[b] = terminated ? 1u : 0u;
    out_truncated[b] = truncated ? 1u : 0u;
}
"""

CUDA_OUTCOME_REWARD_SOURCE: Final[str] = _CUDA_TYPEDEFS + _CUDA_OUTCOME_REWARD_CONSTANTS + _CUDA_OUTCOME_REWARD_BODY


@dataclass(frozen=True)
class _PendingStage:
    source: str
    kernel_name: str
    grid: int | tuple[int, int, int]
    block: int | tuple[int, int, int]
    buffers: tuple[str, ...]
    shared_mem: int
    i32_args: tuple[int, ...]
    f32_args: tuple[float, ...]
    i64_args: tuple[int, ...]
    nvrtc_options: tuple[str, ...]


class CudaPipelineBuilder:
    """Ergonomic builder for chaining NVRTC kernels in one ``mapgen_cuda_nvrtc_pipeline`` FFI node.

    Buffers are registered by string name as inputs or outputs (with optional in-place
    ``alias_of=<input_name>`` so XLA aliases the input and output device buffers with
    zero copy). Stages reference buffers by name, so stage ``s+1`` can consume outputs
    written by stage ``s`` directly on the same ``CUstream``.
    """

    def __init__(self) -> None:
        self._input_names: list[str] = []
        self._input_arrays: list[jax.Array] = []
        self._output_names: list[str] = []
        self._output_specs: list[jax.ShapeDtypeStruct] = []
        self._aliases: dict[int, int] = {}
        self._stages: list[_PendingStage] = []

    def add_input(self, name: str, arr: jax.Array) -> CudaPipelineBuilder:
        if name in self._input_names or name in self._output_names:
            raise ValueError(f"Duplicate pipeline buffer name: {name!r}")
        self._input_names.append(name)
        self._input_arrays.append(arr)
        return self

    def add_output(
        self,
        name: str,
        spec: jax.ShapeDtypeStruct,
        *,
        alias_of: str | None = None,
    ) -> CudaPipelineBuilder:
        if name in self._input_names or name in self._output_names:
            raise ValueError(f"Duplicate pipeline buffer name: {name!r}")
        out_idx = len(self._output_names)
        if alias_of is not None:
            if alias_of not in self._input_names:
                raise ValueError(f"alias_of={alias_of!r} is not a registered input buffer")
            in_idx = self._input_names.index(alias_of)
            if in_idx in self._aliases:
                raise ValueError(f"Input buffer {alias_of!r} is already aliased")
            self._aliases[in_idx] = out_idx
        self._output_names.append(name)
        self._output_specs.append(spec)
        return self

    def add_stage(
        self,
        source: str,
        kernel_name: str,
        *,
        grid: int | tuple[int, int, int],
        block: int | tuple[int, int, int],
        buffers: Sequence[str],
        shared_mem: int = 0,
        i32_args: Sequence[int] = (),
        f32_args: Sequence[float] = (),
        i64_args: Sequence[int] = (),
        nvrtc_options: Sequence[str] = (),
    ) -> CudaPipelineBuilder:
        self._stages.append(
            _PendingStage(
                source=source,
                kernel_name=kernel_name,
                grid=grid,
                block=block,
                buffers=tuple(buffers),
                shared_mem=int(shared_mem),
                i32_args=tuple(int(x) for x in i32_args),
                f32_args=tuple(float(x) for x in f32_args),
                i64_args=tuple(int(x) for x in i64_args),
                nvrtc_options=tuple(nvrtc_options),
            )
        )
        return self

    def resolve_buffer_indices(
        self,
    ) -> tuple[list[CudaPipelineStage], tuple[jax.ShapeDtypeStruct, ...], dict[int, int]]:
        """Resolve named buffers into concrete :class:`CudaPipelineStage` descriptors."""
        num_inputs = len(self._input_names)
        name_to_idx: dict[str, int] = {n: i for i, n in enumerate(self._input_names)}
        for j, n in enumerate(self._output_names):
            name_to_idx[n] = num_inputs + j

        stages: list[CudaPipelineStage] = []
        for st in self._stages:
            indices: list[int] = []
            for bname in st.buffers:
                if bname not in name_to_idx:
                    raise KeyError(f"Unknown pipeline buffer {bname!r} in stage {st.kernel_name!r}")
                indices.append(name_to_idx[bname])
            stages.append(
                CudaPipelineStage(
                    source=st.source,
                    kernel_name=st.kernel_name,
                    grid=st.grid,
                    block=st.block,
                    buf_indices=tuple(indices),
                    shared_mem=st.shared_mem,
                    i32_args=st.i32_args,
                    f32_args=st.f32_args,
                    i64_args=st.i64_args,
                    nvrtc_options=st.nvrtc_options,
                )
            )
        return stages, tuple(self._output_specs), dict(self._aliases)

    def build_launcher(self, *, vmap_method: str | None = "sequential") -> Callable[..., Any]:
        """Compile all stages and return a callable taking the registered input arrays."""
        stages, out_specs, aliases = self.resolve_buffer_indices()
        return make_cuda_ffi_pipeline(
            stages,
            out_specs,
            vmap_method=vmap_method,
            input_output_aliases=aliases or None,
        )

    def run(self, *, vmap_method: str | None = "sequential") -> dict[str, jax.Array]:
        """Compile and invoke the pipeline on the registered input arrays, returning outputs by name."""
        launcher = self.build_launcher(vmap_method=vmap_method)
        outs = launcher(*self._input_arrays)
        if len(self._output_names) == 1:
            return {self._output_names[0]: outs[0] if isinstance(outs, tuple) else outs}
        return dict(zip(self._output_names, outs, strict=True))


def _broadcast_flag_u8(
    raw: jax.Array | None,
    count: jax.Array,
    batch_size: int,
    cap: int,
) -> jax.Array:
    if raw is not None:
        arr = raw.astype(jnp.bool_)
        if arr.ndim == 1:
            return jnp.broadcast_to(arr[None, :], (batch_size, cap)).astype(jnp.uint8)
        return arr.astype(jnp.uint8)
    mask = jnp.asarray(valid_mask(count.astype(jnp.int32), cap), dtype=jnp.bool_)
    if mask.ndim == 1:
        return jnp.broadcast_to(mask[None, :], (batch_size, cap)).astype(jnp.uint8)
    return mask.astype(jnp.uint8)


def _prepare_door_buffers(
    world: WorldDynamicState,
    tables: SimStaticTables,
    batch_size: int,
    stage_advanced: jax.Array | None,
) -> tuple[int, bool, jax.Array, jax.Array, jax.Array, jax.Array, jax.ShapeDtypeStruct]:
    dummy_f32 = jnp.zeros((1,), dtype=jnp.float32)
    dummy_u8 = jnp.zeros((1,), dtype=jnp.uint8)
    if tables.door_bounds is None:
        return (
            0,
            False,
            dummy_f32,
            dummy_u8,
            dummy_u8,
            jnp.zeros((max(batch_size, 1),), dtype=jnp.uint8),
            jax.ShapeDtypeStruct((1,), jnp.uint8),
        )
    num_doors = int(tables.door_bounds.shape[-2])
    doors_batched = tables.door_bounds.ndim == 3
    if int(world.door_open.shape[1]) != num_doors:
        raise ValueError(f"door_open width {world.door_open.shape[1]} does not match door_bounds width {num_doors}")
    door_bounds_flat = tables.door_bounds.astype(jnp.float32).reshape(-1)
    door_valid_u8 = _broadcast_flag_u8(tables.door_valid, tables.num_doors, batch_size, num_doors)
    if tables.door_player_openable is not None:
        openable = tables.door_player_openable.astype(jnp.bool_)
        if openable.ndim == 1:
            openable = jnp.broadcast_to(openable[None, :], (batch_size, num_doors))
        door_can_open_u8 = ((door_valid_u8 != jnp.uint8(0)) & openable).astype(jnp.uint8)
    else:
        door_can_open_u8 = door_valid_u8
    door_open_in_u8 = world.door_open.astype(jnp.uint8).reshape(batch_size * num_doors)
    door_can_open_flat = door_can_open_u8.reshape(batch_size * num_doors)
    stage_adv_u8 = (
        jnp.zeros((batch_size,), dtype=jnp.uint8)
        if stage_advanced is None
        else jnp.asarray(stage_advanced, dtype=jnp.bool_).astype(jnp.uint8).reshape(batch_size)
    )
    return (
        num_doors,
        doors_batched,
        door_bounds_flat,
        door_can_open_flat,
        door_open_in_u8,
        stage_adv_u8,
        jax.ShapeDtypeStruct((batch_size * num_doors,), jnp.uint8),
    )


def _prepare_breakable_buffers(
    world: WorldDynamicState,
    tables: SimStaticTables,
    batch_size: int,
    bullet_breakable_damage: jax.Array | None,
    blast_breakable_damage: jax.Array | None,
) -> tuple[int, jax.Array, jax.Array, bool, jax.Array, bool, jax.Array, jax.ShapeDtypeStruct]:
    dummy_f32 = jnp.zeros((1,), dtype=jnp.float32)
    dummy_u8 = jnp.zeros((1,), dtype=jnp.uint8)
    if tables.breakable_bounds is None:
        return (
            0,
            dummy_u8,
            dummy_f32,
            False,
            dummy_f32,
            False,
            dummy_f32,
            jax.ShapeDtypeStruct((1,), jnp.float32),
        )
    num_breakables = int(tables.breakable_bounds.shape[-2])
    if int(world.breakable_hp.shape[1]) != num_breakables:
        msg = f"breakable_hp width {world.breakable_hp.shape[1]} != breakable_bounds width {num_breakables}"
        raise ValueError(msg)
    brk_valid_flat = _broadcast_flag_u8(
        tables.breakable_valid, tables.num_breakables, batch_size, num_breakables
    ).reshape(batch_size * num_breakables)
    brk_hp_in_flat = world.breakable_hp.astype(jnp.float32).reshape(batch_size * num_breakables)
    has_bullet = bullet_breakable_damage is not None
    bullet_flat = (
        bullet_breakable_damage.astype(jnp.float32).reshape(batch_size * num_breakables)
        if bullet_breakable_damage is not None
        else dummy_f32
    )
    has_blast = blast_breakable_damage is not None
    blast_flat = (
        blast_breakable_damage.astype(jnp.float32).reshape(batch_size * num_breakables)
        if blast_breakable_damage is not None
        else dummy_f32
    )
    return (
        num_breakables,
        brk_valid_flat,
        brk_hp_in_flat,
        has_bullet,
        bullet_flat,
        has_blast,
        blast_flat,
        jax.ShapeDtypeStruct((batch_size * num_breakables,), jnp.float32),
    )


def cuda_doors_breakables_step(
    agents: AgentState,
    world: WorldDynamicState,
    tables: SimStaticTables,
    *,
    stage_advanced: jax.Array | None = None,
    bullet_breakable_damage: jax.Array | None = None,
    blast_breakable_damage: jax.Array | None = None,
    door_interact_range: float = DOOR_INTERACT_RANGE,
) -> WorldDynamicState:
    """Run ``step_doors_and_breakables`` in a single fused CUDA C++ FFI kernel."""
    if tables.door_bounds is None and tables.breakable_bounds is None:
        return world

    batch_size, num_agents = int(agents.alive.shape[0]), int(agents.alive.shape[1])
    total_agents = batch_size * num_agents
    (
        num_doors,
        doors_batched,
        door_bounds_flat,
        door_can_open_flat,
        door_open_in_u8,
        stage_adv_u8,
        door_out_spec,
    ) = _prepare_door_buffers(world, tables, batch_size, stage_advanced)
    (
        num_breakables,
        brk_valid_flat,
        brk_hp_in_flat,
        has_bullet,
        bullet_flat,
        has_blast,
        blast_flat,
        brk_out_spec,
    ) = _prepare_breakable_buffers(world, tables, batch_size, bullet_breakable_damage, blast_breakable_damage)

    agent_pos_flat = (
        agents.pos.astype(jnp.float32).reshape(total_agents, 3) if total_agents > 0 else jnp.zeros((1, 3), jnp.float32)
    )
    agent_live_flat = (
        (agents.active_mask & agents.alive).astype(jnp.uint8).reshape(total_agents)
        if total_agents > 0
        else jnp.zeros((1,), dtype=jnp.uint8)
    )

    block_threads = min(_MAX_BLOCK_THREADS, max(1, num_doors, num_breakables))
    launcher = make_cuda_ffi_call(
        CUDA_DOORS_BREAKABLES_SOURCE,
        CUDA_DOORS_BREAKABLES_KERNEL_NAME,
        (door_out_spec, brk_out_spec),
        grid=batch_size,
        block=block_threads,
        i32_args=(
            batch_size,
            num_agents,
            num_doors,
            1 if doors_batched else 0,
            num_breakables,
            1 if has_bullet else 0,
            1 if has_blast else 0,
        ),
        f32_args=(float(door_interact_range * door_interact_range),),
    )
    out_door_u8, out_brk_hp = launcher(
        agent_pos_flat,
        agent_live_flat,
        door_bounds_flat,
        door_can_open_flat,
        door_open_in_u8,
        stage_adv_u8,
        brk_hp_in_flat,
        brk_valid_flat,
        bullet_flat,
        blast_flat,
    )
    next_door_open = (out_door_u8 != jnp.uint8(0)).reshape(batch_size, num_doors) if num_doors > 0 else world.door_open
    next_brk_hp = out_brk_hp.reshape(batch_size, num_breakables) if num_breakables > 0 else world.breakable_hp
    return world._replace(door_open=next_door_open, breakable_hp=next_brk_hp)


def cuda_outcome_reward_step(
    *,
    prev_tick: jax.Array,
    prev_outcome: jax.Array,
    next_outcome: jax.Array,
    prev_episode_return: jax.Array,
    active_mask: jax.Array,
    team: jax.Array,
    max_ticks: int,
    attacking_team: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute ``(reward, next_episode_return, next_tick, terminated, truncated)`` in one CUDA FFI kernel."""
    batch_size, num_agents = int(active_mask.shape[0]), int(active_mask.shape[1])
    total_agents = batch_size * num_agents
    block = 64
    grid = (batch_size + block - 1) // block
    launcher = make_cuda_ffi_call(
        CUDA_OUTCOME_REWARD_SOURCE,
        CUDA_OUTCOME_REWARD_KERNEL_NAME,
        (
            jax.ShapeDtypeStruct((total_agents,), jnp.float32),
            jax.ShapeDtypeStruct((total_agents,), jnp.float32),
            jax.ShapeDtypeStruct((batch_size,), jnp.int32),
            jax.ShapeDtypeStruct((batch_size,), jnp.uint8),
            jax.ShapeDtypeStruct((batch_size,), jnp.uint8),
        ),
        grid=grid,
        block=block,
        i32_args=(batch_size, num_agents, int(max_ticks), int(attacking_team)),
    )
    rew, ep_ret, tick, term_u8, trunc_u8 = launcher(
        prev_tick.astype(jnp.int32).reshape(batch_size),
        prev_outcome.astype(jnp.int8).reshape(batch_size),
        next_outcome.astype(jnp.int8).reshape(batch_size),
        prev_episode_return.astype(jnp.float32).reshape(total_agents),
        active_mask.astype(jnp.uint8).reshape(total_agents),
        team.astype(jnp.int8).reshape(total_agents),
    )
    return (
        rew.reshape(batch_size, num_agents),
        ep_ret.reshape(batch_size, num_agents),
        tick.reshape(batch_size),
        (term_u8 != jnp.uint8(0)).reshape(batch_size),
        (trunc_u8 != jnp.uint8(0)).reshape(batch_size),
    )


__all__ = [
    "CUDA_DOORS_BREAKABLES_KERNEL_NAME",
    "CUDA_DOORS_BREAKABLES_SOURCE",
    "CUDA_OUTCOME_REWARD_KERNEL_NAME",
    "CUDA_OUTCOME_REWARD_SOURCE",
    "CudaPipelineBuilder",
    "cuda_doors_breakables_step",
    "cuda_outcome_reward_step",
]
