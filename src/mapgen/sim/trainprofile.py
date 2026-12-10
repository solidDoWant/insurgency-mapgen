"""Time the parts of a PPO step of the level-0 trainer, and sweep the batch size, on the device JAX picks.

For each `rollout_episodes` value it reports, in seconds per PPO iteration: the reset of the episodes, the
rollout, the advantages and updates (the full iteration less the rollout), copying the logged numbers to
the host, and writing a checkpoint's bytes. It then runs `steps` iterations in one call (the way the trainer
runs them) and `steps` iterations one host call each (the way it ran them before), and reports the steps
per second, the samples (environment steps) per second and the device's peak memory of each.

Every part is timed after a first call that compiles it, and waits for the device to finish. The numbers
depend on the machine, so they go to standard output only and never into a run folder.
"""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax

from mapgen.sim import level0env
from mapgen.sim.trainer import TrainConfig, Trainer, device_usage


def _seconds(run: Callable[[], Any], repeat: int) -> float:
    """The mean wall time of `run` over `repeat` calls, after one call that compiles it."""
    jax.block_until_ready(run())  # type: ignore[no-untyped-call]
    began = time.perf_counter()
    for _ in range(repeat):
        jax.block_until_ready(run())  # type: ignore[no-untyped-call]
    return (time.perf_counter() - began) / repeat


def profile(config: TrainConfig, steps: int) -> dict[str, Any]:
    """The per-part times of one PPO iteration and the rates of `steps` iterations, for `config`."""
    with tempfile.TemporaryDirectory() as folder:
        trainer = Trainer(Path(folder), config.model_copy(update={"bc_steps": 1}))
    base = jax.random.key(config.seed + 1)
    state, _, _ = trainer.train_steps(trainer._initial(), base, 2)  # the warm-start step and one iteration
    params, opt_state = state.params, state.opt_state
    key = jax.random.key(config.seed + 2)
    k_reset, k_play = jax.random.split(key)
    env_state, obs = level0env.reset(k_reset, trainer.env)
    reset = jax.jit(lambda k: level0env.reset(k, trainer.env))
    collect = jax.jit(trainer._collect)
    _, _, logged = trainer._ppo_step(params, opt_state, env_state, obs, k_play)

    parts = {
        "reset": _seconds(lambda: reset(k_reset), steps),
        "rollout": _seconds(lambda: collect(params, env_state, obs, k_play), steps),
        "iteration": _seconds(lambda: trainer._ppo_step(params, opt_state, env_state, obs, k_play), steps),
        "log_pull": _seconds(lambda: {k: float(v) for k, v in logged.items()}, steps),
        "checkpoint_bytes": _seconds(lambda: trainer.state_bytes(state), max(1, steps // 10)),
    }
    parts["advantages_and_updates"] = max(parts.pop("iteration") - parts["rollout"], 0.0)

    def eager() -> Any:
        s = state
        for _ in range(steps):
            k_r, k_p = jax.random.split(jax.random.fold_in(base, s.step))
            e, o = level0env.reset(k_r, trainer.env)
            p, os, _ = trainer._ppo_step(s.params, s.opt_state, e, o, k_p)
            s = type(s)(p, os, s.step + 1)
        return s.params

    fused = _seconds(lambda: trainer.train_steps(state, base, steps)[0].params, 1)
    single = _seconds(eager, 1)
    samples = config.rollout_episodes * trainer.env.steps
    return {
        "rollout_episodes": config.rollout_episodes,
        "seconds_per_part": {name: round(value, 6) for name, value in sorted(parts.items())},
        "steps_per_second": round(steps / fused, 3),
        "samples_per_second": round(steps * samples / fused, 1),
        "one_call_per_step_steps_per_second": round(steps / single, 3),
        "device": f"{jax.devices()[0].platform}: {jax.devices()[0].device_kind}",
        **device_usage(),
    }


# The most rollout episodes a traced run may have: a device trace of a full batch filled the host's memory and
# took the machine down, so a trace looks at a small batch.
TRACE_MAX_EPISODES = 256


def trace_fused(config: TrainConfig, steps: int, folder: Path) -> dict[str, Any]:
    """Write a device trace of `steps` PPO iterations run in one call (`Trainer.train_steps`, the way the
    trainer runs them) to `folder`, and nothing else: the warm-up that compiles the call runs before the trace
    starts, and no other part of `profile` runs. The Python tracer is off (it fills the host's memory)."""
    if config.rollout_episodes > TRACE_MAX_EPISODES:
        msg = f"a traced run takes at most {TRACE_MAX_EPISODES} rollout episodes, not {config.rollout_episodes}"
        raise ValueError(msg)
    with tempfile.TemporaryDirectory() as run_folder:
        trainer = Trainer(Path(run_folder), config.model_copy(update={"bc_steps": 1}))
    base = jax.random.key(config.seed + 1)
    state, _, _ = trainer.train_steps(trainer._initial(), base, 2)  # the warm-start step and one iteration
    state, _, _ = trainer.train_steps(state, base, steps)  # compiles the call the trace times
    jax.block_until_ready(state.params)  # type: ignore[no-untyped-call]
    options = jax.profiler.ProfileOptions()
    options.python_tracer_level = 0
    options.host_tracer_level = 1
    began = time.perf_counter()
    with jax.profiler.trace(str(folder), create_perfetto_trace=True, profiler_options=options):
        state, _, _ = trainer.train_steps(state, base, steps)
        jax.block_until_ready(state.params)  # type: ignore[no-untyped-call]
    seconds = time.perf_counter() - began
    return {
        "rollout_episodes": config.rollout_episodes,
        "traced_steps": steps,
        "traced_seconds": round(seconds, 6),
        "trace_folder": str(folder),
        "device": f"{jax.devices()[0].platform}: {jax.devices()[0].device_kind}",
    }
