"""The inference benchmark: what one team's decisions cost on 2 CPU threads.

One team of 16 bots, batched in one call per level, on the scripted policies of the JAX layered
stack: level 2 is the team commander, level 1 the skills of the bots and level 0 the motor. Each
level is one jitted call timed after a warm-up. A 64 Hz tick runs level 0 every tick, level 1 about 10
times a second and level 2 about once a second, so the cost of one tick is the amortised sum.
The report also times the learned networks at their design sizes with random weights, their input building
and the three loops run together (`mapgen.sim.inferlearned`).
The timings differ from machine to machine; every other field of the report does not.

`pin_cpu` sets the XLA flags before JAX starts its backend, so it must run before the first
computation in the process.
"""

from __future__ import annotations

import functools
import os
import time
from typing import Any, Final

import jax
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.stats import quantile

SCHEMA_NAME: Final = "sim_infer_bench"
SCHEMA_VERSION: Final = 4
# Wall time of the loop run: 1,280 level-0 ticks at 64 Hz.
DEFAULT_LOOP_SECONDS: Final = 20.0
LEVELS: Final = ("L0", "L1", "L2")
TEAM_SIZE: Final = 16  # the default team of the budget
MAX_TEAM_SIZE: Final = 25  # the bot count of the owner's servers
THREADS: Final = 2
TICK_RATE: Final = 64.0
LEVEL_RATES: Final = {"L0": 64.0, "L1": 10.0, "L2": 1.0}
DEFAULT_BUDGET_MS: Final = 2.0
DEFAULT_REPETITIONS: Final = 200
WARMUP: Final = 5
_XLA_THREADS: Final = (
    f"--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads={THREADS} --xla_force_host_platform_device_count=1"
)


class InferBenchError(ValueError):
    """The benchmark cannot run as asked."""


def pin_cpu() -> None:
    """Make JAX use the CPU with 2 threads. Call before JAX starts its backend."""
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(
            ("--xla_cpu_multi_thread_eigen", "intra_op_parallelism_threads", "--xla_force_host_platform_device_count")
        )
    ]
    os.environ["XLA_FLAGS"] = " ".join([*flags, _XLA_THREADS])
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OMP_NUM_THREADS"] = str(THREADS)
    import jax  # noqa: PLC0415

    jax.config.update("jax_platforms", "cpu")


def _percentile(samples: list[float], q: float) -> float:
    result = quantile(samples, q / 100.0)
    assert result is not None
    return result


def _time(call: Any, repetitions: int) -> list[float]:
    """Milliseconds of each of `repetitions` calls after the warm-up; each call is finished before the clock stops."""
    import jax  # noqa: PLC0415

    for _ in range(WARMUP):
        jax.block_until_ready(call())
    samples = []
    for _ in range(repetitions):
        start = time.perf_counter()
        jax.block_until_ready(call())
        samples.append((time.perf_counter() - start) * 1000.0)
    return samples


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_commander(  # noqa: PLR0917 - positional, so `jax.jit` can mark the function static
    commander_fn: Any, tables: Any, obs: Any, state: Any, params: Any, key: Any
) -> Any:
    return commander_fn(tables, obs, state, params, key)


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_level1(  # noqa: PLR0917 - positional, so `jax.jit` can mark the function static
    skills_fn: Any, obs: Any, goals: Any, state: Any, params: Any, key: Any
) -> Any:
    return skills_fn(obs, goals, state, params, key)


@functools.partial(jax.jit, static_argnums=(0, 7))
def _jit_level0(  # noqa: PLR0917 - positional, so `jax.jit` can mark static arguments
    motor_fn: Any,
    motors: Any,
    intents: Any,
    walk: Any,
    keys: Any,
    agent_positions: Any,
    present: Any,
    tick_dt: float,
) -> Any:
    return jax.vmap(lambda m, i, w, k: motor_fn(m, i, 1.0, tick_dt, agent_positions, present, w, True, k))(
        motors, intents, walk, keys
    )


def _team_calls(sim_map: Any, team_size: int = TEAM_SIZE) -> dict[str, Any]:
    """One zero-argument jitted call per level for a team of `team_size` bots on `sim_map`."""
    import jax.numpy as jnp  # noqa: PLC0415

    from mapgen.sim.jaxmotor import idle_intents, motor_state, motor_step  # noqa: PLC0415
    from mapgen.sim.jaxscripted import attack_commander, attack_state, attack_tables, jax_params  # noqa: PLC0415
    from mapgen.sim.jaxskills import FOLLOW_ROUTE, jax_skill_params, no_goals, skill_state, skills  # noqa: PLC0415
    from mapgen.sim.policy import TeamStep, team_observations  # noqa: PLC0415
    from mapgen.sim.routes import DEFAULT_PARAMS, RouteBook  # noqa: PLC0415
    from mapgen.sim.skill_params import SkillParams  # noqa: PLC0415

    area = sim_map.areas[0].id
    players, agents = team_size, 2 * team_size
    positions = np.zeros((1, agents, 3))
    positions[0, :, 0] = np.arange(agents) * 10.0
    enemies = np.zeros((1, players, agents), dtype=np.bool_)
    enemies[0, :, players] = True
    step = TeamStep(
        time=1.0,
        players=tuple(range(players)),
        active=np.ones(1, dtype=np.bool_),
        alive=np.ones((1, players), dtype=np.bool_),
        positions=positions,
        nav_area=np.full((1, players), area, dtype=np.int64),
        enemies=enemies,
        objective_index=np.zeros(1, dtype=np.int64),
        objective_position=np.zeros((1, 3)),
        captured_fraction=np.zeros(1),
        contested=np.zeros(1, dtype=np.bool_),
        counterattack=np.zeros(1, dtype=np.bool_),
    )
    obs = jax.tree_util.tree_map(lambda leaf: jnp.asarray(leaf[0]), team_observations(step))
    tables = attack_tables(sim_map, RouteBook(DEFAULT_PARAMS))
    width = tables.waypoints.shape[2]
    key = jax.random.key(0)
    commander_state = attack_state(players, len(sim_map.stages))
    commander_params = jax_params(DEFAULT_PARAMS)
    goals = no_goals(players, width)._replace(kind=jnp.full(players, FOLLOW_ROUTE, jnp.int32))
    skill = skill_state(players, agents, width)
    skill_params = jax_skill_params(SkillParams())
    motors = jax.vmap(motor_state)(jnp.asarray(positions[0, :players], jnp.float32))
    intents = idle_intents(players)
    agent_positions = jnp.asarray(positions[0], jnp.float32)
    present = jnp.ones(agents, jnp.bool_)
    walk = jnp.asarray(positions[0, :players], jnp.float32)
    keys = jax.random.split(key, players)
    tick_dt = 1 / TICK_RATE
    return {
        "L0": lambda: _jit_level0(motor_step, motors, intents, walk, keys, agent_positions, present, tick_dt),
        "L1": lambda: _jit_level1(skills, obs, goals, skill, skill_params, key),
        "L2": lambda: _jit_commander(attack_commander, tables, obs, commander_state, commander_params, key),
    }


def run(
    sim_map: Any,
    *,
    repetitions: int = DEFAULT_REPETITIONS,
    budget_ms: float = DEFAULT_BUDGET_MS,
    team_size: int = TEAM_SIZE,
    loop_seconds: float = DEFAULT_LOOP_SECONDS,
) -> dict[str, Any]:
    """Time the three levels; the report holds p50 and p99 in milliseconds per level and per tick."""
    if repetitions < 1:
        raise InferBenchError("--repetitions must be at least 1")
    if loop_seconds <= 0:
        raise InferBenchError("--loop-seconds must be above 0")
    if not 1 <= team_size <= MAX_TEAM_SIZE:
        raise InferBenchError(f"--team-size must be from 1 to {MAX_TEAM_SIZE}")
    calls = _team_calls(sim_map, team_size)
    levels = {}
    for name in LEVELS:
        samples = _time(calls[name], repetitions)
        levels[name] = {"p50_ms": _percentile(samples, 50), "p99_ms": _percentile(samples, 99)}
    from mapgen.sim import inferlearned  # noqa: PLC0415

    learned = inferlearned.run_learned(sim_map, team_size, repetitions, WARMUP, budget_ms, loop_seconds=loop_seconds)
    loops_ok = inferlearned.loops_within_budget(learned)
    tick = {key: sum(levels[n][key] * LEVEL_RATES[n] / TICK_RATE for n in LEVELS) for key in ("p50_ms", "p99_ms")}
    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "policy": "scripted",
        "learned": learned,
        "team_size": team_size,
        "threads": THREADS,
        "device": "cpu",
        "tick_rate_hz": TICK_RATE,
        "level_rates_hz": dict(LEVEL_RATES),
        "repetitions": repetitions,
        "levels": levels,
        "tick": tick,
        "budget_ms": budget_ms,
        "within_budget": loops_ok,
    }


def report_bytes(report: dict[str, Any]) -> bytes:
    return dumps(report)


def summary_lines(report: dict[str, Any]) -> list[str]:
    lines = [
        f"{n}: p50 {report['levels'][n]['p50_ms']:.3f} ms, p99 {report['levels'][n]['p99_ms']:.3f} ms" for n in LEVELS
    ]
    t = report["tick"]
    lines.append(
        f"scripted tick (64 Hz, rate-weighted, informational): p50 {t['p50_ms']:.3f} ms, p99 {t['p99_ms']:.3f} ms"
    )
    learned = report["learned"]
    for name, level in learned["levels"].items():
        lines.append(
            f"learned {name} ({level['parameters']} parameters): network p99 {level['network']['p99_ms']:.3f} ms, "
            f"inputs p99 {level['inputs']['p99_ms']:.3f} ms"
        )
    base = learned["baseline_all_in_one_tick"]["worst_tick"]
    lines.append(f"baseline, all levels in one tick: p99 {base['p99_ms']:.3f} ms, max {base['max_ms']:.3f} ms")
    loops = learned["loops"]
    zero = loops["level0"]
    lines.append(
        f"loop level 0: tick p99 {zero['tick']['p99_ms']:.3f} ms of {zero['budget_ms']} ms, "
        f"{zero['missed_ticks']} of {zero['ticks']} ticks missed ({zero['miss_rate']:.1%}); "
        f"{zero['engine_traces_per_refresh']} engine traces per ray refresh "
        f"({zero['engine_traces_per_second']:.0f} a second); "
        f"simulator ray cast p99 {zero['simulator_ray_cast']['p99_ms']:.3f} ms"
    )
    for name in ("level1", "level2"):
        loop = loops[name]
        verdict = "within" if loop["within_budget"] else "OVER"
        lines.append(
            f"loop {name}: cycle p99 {loop['cycle']['p99_ms']:.3f} ms, {verdict} {loop['budget_ms']:.0f} ms; "
            f"orders arrive {loop['order_delay_ticks']} ticks ({loop['order_delay_ms']:.1f} ms) later"
        )
    return lines
