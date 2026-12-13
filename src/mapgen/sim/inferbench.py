"""The inference benchmark: what one team's decisions cost on 2 CPU threads.

One team of 16 bots, batched in one call per level, on the scripted policies of the JAX layered
stack: level 2 is the team commander, level 1 the skills of the bots and level 0 the motor. Each
level is one jitted call timed after a warm-up. A 64 Hz tick runs level 0 every tick, level 1 about 10
times a second and level 2 about once a second, so the cost of one tick is the amortised sum.
The report also times the learned networks at their design sizes with random weights, their input building
and the worst tick of each schedule (`mapgen.sim.inferlearned`).
The timings differ from machine to machine; every other field of the report does not.

`pin_cpu` sets the XLA flags before JAX starts its backend, so it must run before the first
computation in the process.
"""

from __future__ import annotations

import os
import time
from typing import Any, Final

import numpy as np

from mapgen.analyze.output import dumps

SCHEMA_NAME: Final = "sim_infer_bench"
SCHEMA_VERSION: Final = 2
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

    jax.config.update("jax_platforms", "cpu")  # type: ignore[no-untyped-call]


def _percentile(samples: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(samples), q))


def _time(call: Any, repetitions: int) -> list[float]:
    """Milliseconds of each of `repetitions` calls after the warm-up; each call is finished before the clock stops."""
    import jax  # noqa: PLC0415

    for _ in range(WARMUP):
        jax.block_until_ready(call())  # type: ignore[no-untyped-call]
    samples = []
    for _ in range(repetitions):
        start = time.perf_counter()
        jax.block_until_ready(call())  # type: ignore[no-untyped-call]
        samples.append((time.perf_counter() - start) * 1000.0)
    return samples


def _team_calls(sim_map: Any, team_size: int = TEAM_SIZE) -> dict[str, Any]:
    """One zero-argument jitted call per level for a team of `team_size` bots on `sim_map`."""
    import jax  # noqa: PLC0415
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
    commander = jax.jit(lambda o, s, k: attack_commander(tables, o, s, commander_params, k))
    goals = no_goals(players, width)._replace(kind=jnp.full(players, FOLLOW_ROUTE, jnp.int32))
    skill = skill_state(players, agents, width)
    skill_params = jax_skill_params(SkillParams())
    level1 = jax.jit(lambda o, g, s, k: skills(o, g, s, skill_params, k))
    motors = jax.vmap(motor_state)(jnp.asarray(positions[0, :players], jnp.float32))
    intents = idle_intents(players)
    agent_positions = jnp.asarray(positions[0], jnp.float32)
    present = jnp.ones(agents, jnp.bool_)
    walk = jnp.asarray(positions[0, :players], jnp.float32)
    keys = jax.random.split(key, players)
    level0 = jax.jit(
        jax.vmap(lambda m, i, w, k: motor_step(m, i, 1.0, 1 / TICK_RATE, agent_positions, present, w, True, k))
    )
    return {
        "L0": lambda: level0(motors, intents, walk, keys),
        "L1": lambda: level1(obs, goals, skill, key),
        "L2": lambda: commander(obs, commander_state, key),
    }


def run(
    sim_map: Any,
    *,
    repetitions: int = DEFAULT_REPETITIONS,
    budget_ms: float = DEFAULT_BUDGET_MS,
    team_size: int = TEAM_SIZE,
) -> dict[str, Any]:
    """Time the three levels; the report holds p50 and p99 in milliseconds per level and per tick."""
    if repetitions < 1:
        raise InferBenchError("--repetitions must be at least 1")
    if not 1 <= team_size <= MAX_TEAM_SIZE:
        raise InferBenchError(f"--team-size must be from 1 to {MAX_TEAM_SIZE}")
    calls = _team_calls(sim_map, team_size)
    levels = {}
    for name in LEVELS:
        samples = _time(calls[name], repetitions)
        levels[name] = {"p50_ms": _percentile(samples, 50), "p99_ms": _percentile(samples, 99)}
    from mapgen.sim import inferlearned  # noqa: PLC0415

    learned = inferlearned.run_learned(sim_map, team_size, repetitions, WARMUP)
    best = inferlearned.best_worst_tick_p99(learned)
    tick = {key: sum(levels[n][key] * LEVEL_RATES[n] / TICK_RATE for n in LEVELS) for key in ("p50_ms", "p99_ms")}
    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "policy": "scripted",
        "learned": learned,
        "best_schedule_worst_tick_p99_ms": best,
        "team_size": team_size,
        "threads": THREADS,
        "device": "cpu",
        "tick_rate_hz": TICK_RATE,
        "level_rates_hz": dict(LEVEL_RATES),
        "repetitions": repetitions,
        "levels": levels,
        "tick": tick,
        "budget_ms": budget_ms,
        "within_budget": bool(tick["p99_ms"] <= budget_ms and best <= budget_ms),
    }


def report_bytes(report: dict[str, Any]) -> bytes:
    return dumps(report)


def summary_lines(report: dict[str, Any]) -> list[str]:
    lines = [
        f"{n}: p50 {report['levels'][n]['p50_ms']:.3f} ms, p99 {report['levels'][n]['p99_ms']:.3f} ms" for n in LEVELS
    ]
    t = report["tick"]
    verdict = "within" if report["within_budget"] else "OVER"
    budget = report["budget_ms"]
    lines.append(f"tick (64 Hz, amortised): p50 {t['p50_ms']:.3f} ms, p99 {t['p99_ms']:.3f} ms, {verdict} {budget} ms")
    learned = report["learned"]
    for name, level in learned["levels"].items():
        lines.append(
            f"learned {name} ({level['parameters']} parameters): network p99 {level['network']['p99_ms']:.3f} ms, "
            f"inputs p99 {level['inputs']['p99_ms']:.3f} ms"
        )
    for name, schedule in learned["schedules"].items():
        key = "worst_tick" if "worst_tick" in schedule else "game_thread_tick"
        lines.append(f"schedule {name}: p99 {schedule[key]['p99_ms']:.3f} ms, max {schedule[key]['max_ms']:.3f} ms")
        if "order_delay_ticks" in schedule:
            lines.append(
                f"  orders arrive {schedule['order_delay_ticks']} ticks ({schedule['order_delay_ms']:.1f} ms) later"
            )
    lines.append(f"best schedule: worst tick p99 {report['best_schedule_worst_tick_p99_ms']:.3f} ms")
    return lines
