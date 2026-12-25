"""Standalone CPU/GPU throughput and per-subsystem profiling benchmark for the JAX core."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core import (
    FLAT_ACTION_DIM,
    BucketCaps,
    ObjectiveRules,
    SimConfig,
    SimStaticTables,
    idle_sim_action,
    make_level1_env,
    sim_reset,
    sim_step,
    state_nbytes,
    step_ballistics,
    step_explosives,
    step_movement,
    step_objectives,
    step_perception,
)
from mapgen.sim.core.sight import bake_clearance_sdf
from mapgen.sim.env_contract import PRNGKey, RolloutCarry, make_jitted_rollout


def _make_bench_tables(caps: BucketCaps, *, with_sdf: bool) -> SimStaticTables:
    """Build synthetic static map tables with optional 2D SDF grid for ray tracing."""
    centers = jnp.zeros((caps.areas, 3), dtype=jnp.float32)
    centers = centers.at[0].set(jnp.asarray([-200.0, 0.0, 0.0], dtype=jnp.float32))
    centers = centers.at[1].set(jnp.asarray([200.0, 0.0, 0.0], dtype=jnp.float32))
    sdf_stand: jax.Array | None = None
    if with_sdf:
        grid = np.ones((64, 64), dtype=np.bool_)
        grid[[0, -1], :] = False
        grid[:, [0, -1]] = False
        grid[28:36, 20:44] = False
        sdf_stand = jnp.asarray(bake_clearance_sdf(grid), dtype=jnp.float32)
    return SimStaticTables(
        area_centers=centers,
        area_rects=jnp.zeros((caps.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.full((caps.areas, caps.areas), -1, dtype=jnp.int32),
        walk_dist=jnp.full((caps.areas, caps.areas), jnp.inf, dtype=jnp.float32),
        num_areas=jnp.asarray(2, dtype=jnp.int32),
        num_edges=jnp.asarray(2, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        hull_sdf_stand=sdf_stand,
    )


def _peak_gpu_vram_mb() -> float | None:
    """Query peak GPU memory in MiB via JAX memory_stats() or nvidia-smi fallback."""
    if jax.default_backend() == "cpu":
        return None
    try:
        stats = jax.devices()[0].memory_stats()
        if stats and "peak_bytes_in_use" in stats:
            return float(stats["peak_bytes_in_use"]) / (1024.0 * 1024.0)
    except Exception:
        pass
    if shutil.which("nvidia-smi") is not None:
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                check=True,
                capture_output=True,
                text=True,
            )
            return float(proc.stdout.strip().splitlines()[0].strip())
        except Exception:
            return None
    return None


def _time_callable(fn: Callable[[], Any], *, warmup: int, repeats: int) -> tuple[float, float]:
    """Return ``(compile_plus_first_s, steady_mean_s)`` with ``block_until_ready``."""
    t0 = time.perf_counter()
    jax.block_until_ready(fn())
    compile_s = time.perf_counter() - t0
    for _ in range(max(0, warmup - 1)):
        jax.block_until_ready(fn())
    t1 = time.perf_counter()
    for _ in range(repeats):
        jax.block_until_ready(fn())
    return compile_s, (time.perf_counter() - t1) / max(repeats, 1)


def _print_row(name: str, compile_s: float, wall_s: float, ticks: int, batch: int) -> None:
    tps = ticks / max(wall_s, 1e-12)
    ms_per_tick = (wall_s * 1000.0) / max(ticks, 1)
    print(
        f"{name:22s} | compile={compile_s:6.3f}s | wall={wall_s * 1000.0:7.3f}ms | "
        f"ms/tick={ms_per_tick:7.4f} | ticks/s={tps:9.1f} | lane-ticks/s={tps * batch:11.1f}"
    )


def _profile_subsystems(
    tables: SimStaticTables, config: SimConfig, rules: ObjectiveRules, *, batch: int, warmup: int, repeats: int
) -> None:
    state, _ = sim_reset(jax.random.PRNGKey(101), tables, config, batch_size=batch, rules=rules)
    action = idle_sim_action(batch, config.caps.agents)
    key, zero_dmg = jax.random.PRNGKey(102), jnp.zeros((batch,), dtype=jnp.float32)
    j_mov = jax.jit(step_movement, static_argnums=(3,))
    j_per = jax.jit(step_perception, static_argnums=(5,))
    j_bal = jax.jit(step_ballistics, static_argnums=(5,))
    j_exp = jax.jit(step_explosives, static_argnums=(6,))
    j_obj = jax.jit(step_objectives, static_argnums=(4, 5))
    subsystems: list[tuple[str, Callable[[], Any]]] = [
        ("movement", lambda: j_mov(state.agents, action.move, tables, config)),
        (
            "perception",
            lambda: j_per(key, state.agents, state.perception, state.world, tables, config, tick=state.tick),
        ),
        ("ballistics", lambda: j_bal(key, state.agents, state.perception, action.combat, tables, config)),
        (
            "explosives",
            lambda: j_exp(key, state.agents, state.perception, state.world, action.ordnance, tables, config),
        ),
        ("objectives", lambda: j_obj(state.agents, state.objectives, zero_dmg, tables, config, rules)),
    ]
    print("\n--- Subsystem Breakdown ---")
    timings = [(name, *_time_callable(call, warmup=warmup, repeats=repeats)) for name, call in subsystems]
    total_w = sum(w for _, _, w in timings)
    for name, c_s, w_s in timings:
        pct = 100.0 * w_s / max(total_w, 1e-12)
        flag = "  [>15%]" if name == "perception" and pct > 15.0 else ""
        print(f"{name:22s} | compile={c_s:6.3f}s | wall={w_s * 1000.0:7.4f}ms | share={pct:5.1f}%{flag}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=64, help="Parallel env lanes (B)")
    parser.add_argument("--agents", type=int, default=4, help="Agent slots per lane (A)")
    parser.add_argument("--rays", type=int, default=16, help="Ray ring count (0 disables rays)")
    parser.add_argument("--horizon", type=int, default=32, help="Rollout horizon in decision steps")
    parser.add_argument("--stride", type=int, default=6, help="Ticks per L1 decision step")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup iterations")
    parser.add_argument("--repeats", type=int, default=5, help="Timed steady-state iterations")
    parser.add_argument("--skip-subsystems", action="store_true", help="Skip per-subsystem timing breakdown")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    caps = BucketCaps(agents=args.agents, rays=args.rays)
    config = SimConfig(dt=1.0 / 60.0, caps=caps, enable_rays=(args.rays > 0))
    rules = ObjectiveRules(num_stages=1, round_time_ticks=9000)
    tables = _make_bench_tables(caps, with_sdf=(args.rays > 0))
    state0, _ = sim_reset(jax.random.PRNGKey(0), tables, config, batch_size=args.batch, rules=rules)
    print(
        f"backend={jax.default_backend()} | batch={args.batch} | agents={args.agents} | rays={args.rays} | "
        f"horizon={args.horizon} | stride={args.stride} | state_nbytes={state_nbytes(state0)}"
    )

    action = idle_sim_action(args.batch, args.agents)
    jitted_step = jax.jit(sim_step, static_argnums=(4,), donate_argnums=(1,))
    step_state = state0

    def _run_step() -> Any:
        nonlocal step_state
        step_state, out = jitted_step(jax.random.PRNGKey(1), step_state, action, tables, config)
        return out.reward

    c_step, w_step = _time_callable(_run_step, warmup=args.warmup, repeats=args.repeats)
    _print_row("sim_step (donated)", c_step, w_step, ticks=1, batch=args.batch)

    _, reset_fn, l1_step_fn = make_level1_env(
        tables, config, decision_stride=args.stride, batch_size=args.batch, rules=rules, max_ticks=9000, auto_reset=True
    )
    zero_flat = jnp.zeros((args.batch, FLAT_ACTION_DIM), dtype=jnp.float32)

    def _idle_policy(
        key: PRNGKey, policy_params: jax.Array, policy_state: jax.Array, obs: jax.Array
    ) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
        del key, policy_params, obs
        return zero_flat, policy_state, {}

    rollout_fn = make_jitted_rollout(l1_step_fn, _idle_policy, horizon=args.horizon, donate_carry=True)
    r_state0, r_obs0 = reset_fn(jax.random.PRNGKey(2), tables)
    carry = RolloutCarry(env_state=r_state0, obs=r_obs0, policy_state=jnp.zeros((args.batch,), dtype=jnp.int32))
    dummy_params = jnp.zeros((1,), dtype=jnp.float32)

    def _run_rollout() -> Any:
        nonlocal carry
        carry, traj = rollout_fn(jax.random.PRNGKey(3), carry, dummy_params, tables)
        return traj.reward

    c_roll, w_roll = _time_callable(_run_rollout, warmup=args.warmup, repeats=args.repeats)
    _print_row("L1 rollout (donated)", c_roll, w_roll, ticks=args.horizon * args.stride, batch=args.batch)

    if not args.skip_subsystems:
        _profile_subsystems(tables, config, rules, batch=args.batch, warmup=args.warmup, repeats=args.repeats)

    vram_mb = _peak_gpu_vram_mb()
    print(f"\npeak_gpu_vram_mb={vram_mb:.2f}" if vram_mb is not None else "\npeak_gpu_vram_mb=N/A (cpu backend)")


if __name__ == "__main__":
    main()
