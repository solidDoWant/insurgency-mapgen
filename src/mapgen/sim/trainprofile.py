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

import contextlib
import functools
import gc
import sys
import tempfile
import time
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

import jax

from mapgen.sim import level0env
from mapgen.sim.trainer import TrainConfig, Trainer, device_usage


@contextlib.contextmanager
def _phase(name: str) -> Generator[None]:
    """Log the start and the seconds of one setup or timing phase to standard error."""
    print(f"train-profile: {name} ...", file=sys.stderr, flush=True)
    began = time.perf_counter()
    try:
        yield
    finally:
        print(f"train-profile: {name} done in {time.perf_counter() - began:.1f} s", file=sys.stderr, flush=True)
        gc.collect()  # frees the phase's batches and results before the next phase allocates


class _EnvArg:
    """Hashable static wrapper around a `Level0Config` for module-level `jax.jit` reset."""

    __slots__ = ("config", "key")

    def __init__(self, config: level0env.Level0Config) -> None:
        self.config = config
        self.key = level0env.draw_program_key(config)

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _EnvArg) and self.key == other.key


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_reset(cfg: _EnvArg, k: jax.Array) -> tuple[Any, Any]:
    return level0env.reset(k, cfg.config)


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_collect(
    trainer: Trainer,
    params: Any,
    env_state: Any,
    obs: Any,
    key: jax.Array,
) -> tuple[Any, ...]:
    return trainer._collect(params, env_state, obs, key)


def _seconds(run: Callable[[], Any], repeat: int) -> float:
    """The mean wall time of `run` over `repeat` calls, after one call that compiles it."""
    jax.block_until_ready(run())
    began = time.perf_counter()
    for _ in range(repeat):
        jax.block_until_ready(run())
    return (time.perf_counter() - began) / repeat


def region_cache_for(config: TrainConfig, config_file: Path, given: Path | None) -> Path | None:
    """The folder of saved regions the profile's setup reads: the one asked for, the config's, or the
    `regions/` folder next to the config file's run folder (shared by the runs), or inside it, when it exists."""
    if given is not None:
        return given
    if config.region_cache is not None:
        return Path(config.region_cache)
    run_dir = config_file.resolve().parent
    for folder in (run_dir.parent / "regions", run_dir / "regions"):
        if folder.is_dir():
            return folder
    return None


def _build(config: TrainConfig) -> Trainer:
    """A trainer for `config`; its regions come from `config.region_cache` when set, as in a run."""
    with tempfile.TemporaryDirectory() as folder:
        return Trainer(Path(folder), config)


SKIPPED = "skipped"
OUT_OF_MEMORY = "out_of_memory"


def _free_device_bytes() -> int | None:
    """The bytes the default device has free, or None when it does not report them (the CPU)."""
    device = jax.devices()[0]
    stats = device.memory_stats() if hasattr(device, "memory_stats") else None
    if not stats or not isinstance(stats.get("bytes_limit"), int):
        return None
    return int(stats["bytes_limit"]) - int(stats.get("bytes_in_use", 0))


def _step_fits(trainer: Trainer, state: Any, key: Any) -> bool:
    """Whether one `_ppo_step` call fits in the free device memory, by the compiler's own account of its
    arguments, temporaries and results. It makes no batch, so a step that does not fit is known at once and
    the allocator never retries for minutes. A device that reports no memory always fits."""
    free = _free_device_bytes()
    if free is None:
        return True
    env_state, obs = jax.eval_shape(lambda k: level0env.reset(k, trainer.env), key)
    analysis = trainer._ppo_step.lower(state.params, state.opt_state, env_state, obs, key).compile().memory_analysis()
    if analysis is None:
        return True
    need = analysis.argument_size_in_bytes + analysis.temp_size_in_bytes + analysis.output_size_in_bytes
    return bool(need <= free)


def profile(config: TrainConfig, steps: int, *, one_call_per_step: bool = False) -> dict[str, Any]:
    """The per-part times of one PPO iteration and the rates of `steps` iterations, for `config`.

    Only one batch of episodes is alive at a time: the whole-run rates come first (the shape the trainer
    runs, one fused call), then each part runs on a batch made for it that is dropped before the next part.
    The device's peak is then the trainer's, not the sum of every part's buffers.
    """
    with _phase("trainer build (regions, nav, region cache read)"):
        trainer = _build(config)
    base = jax.random.key(config.seed + 1)
    with _phase("compile step"):
        state, _, _ = trainer.train_steps(trainer._initial(), base, 2)  # two iterations: the first compiles the call
        jax.block_until_ready(state.params)

    def eager() -> Any:
        s = state
        for _ in range(steps):
            k_r, k_p = jax.random.split(jax.random.fold_in(base, s.step))
            e, o = level0env.reset(k_r, trainer.env)
            p, os, _ = trainer._ppo_step(s.params, s.opt_state, e, o, k_p)
            s = type(s)(p, os, s.step + 1)
            del e, o  # the next reset must not allocate while this batch is alive
        return s.params

    with _phase("timing: steps in one call"):
        fused = _seconds(lambda: trainer.train_steps(state, base, steps)[0].params, 1)
    single: float | str = SKIPPED  # off unless asked for: it needs a second executable and its memory
    if one_call_per_step:
        with _phase("timing: one call per step"):
            if not _step_fits(trainer, state, jax.random.key(0)):
                print("train-profile: one call per step does not fit in device memory; skipped", file=sys.stderr)
                single = OUT_OF_MEMORY
            else:
                try:
                    single = steps / _seconds(eager, 1)
                except jax.errors.JaxRuntimeError as error:
                    if "RESOURCE_EXHAUSTED" not in str(error):
                        raise
                    print("train-profile: one call per step ran out of device memory", file=sys.stderr)
                    single = OUT_OF_MEMORY

    key = jax.random.key(config.seed + 2)
    k_reset, k_play = jax.random.split(key)
    params, opt_state = state.params, state.opt_state
    reset = functools.partial(_jit_reset, _EnvArg(trainer.env))
    with _phase("timing: reset"):
        parts = {"reset": _seconds(lambda: reset(k_reset), steps)}
    held = [reset(k_reset)]  # a list, so the batch can be dropped while the timed lambdas stay valid
    collect = functools.partial(_jit_collect, trainer)
    with _phase("timing: rollout"):
        parts["rollout"] = _seconds(lambda: collect(params, *held[0], k_play), steps)
    with _phase("timing: iteration"):
        parts["iteration"] = _seconds(lambda: trainer._ppo_step(params, opt_state, *held[0], k_play), steps)
        _, _, logged = trainer._ppo_step(params, opt_state, *held[0], k_play)
    held.clear()  # the batch is not needed by the parts that follow
    with _phase("timing: log pull"):
        parts["log_pull"] = _seconds(lambda: {k: float(v) for k, v in logged.items()}, steps)
    with _phase("timing: checkpoint bytes"):
        parts["checkpoint_bytes"] = _seconds(lambda: trainer.state_bytes(state), max(1, steps // 10))
    parts["advantages_and_updates"] = max(parts.pop("iteration") - parts["rollout"], 0.0)
    samples = int(logged["samples"])  # the steps inside each episode's own limit, not the padded ones
    return {
        "rollout_episodes": config.rollout_episodes,
        "seconds_per_part": {name: round(value, 6) for name, value in sorted(parts.items())},
        "steps_per_second": round(steps / fused, 3),
        "samples_per_second": round(steps * samples / fused, 1),
        "one_call_per_step_steps_per_second": single if isinstance(single, str) else round(single, 3),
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
        trainer = Trainer(Path(run_folder), config)
    base = jax.random.key(config.seed + 1)
    state, _, _ = trainer.train_steps(trainer._initial(), base, 2)  # two iterations: the first compiles the call
    state, _, _ = trainer.train_steps(state, base, steps)  # compiles the call the trace times
    jax.block_until_ready(state.params)
    options = jax.profiler.ProfileOptions()
    options.python_tracer_level = 0
    options.host_tracer_level = 1
    began = time.perf_counter()
    with jax.profiler.trace(str(folder), create_perfetto_trace=True, profiler_options=options):
        state, _, _ = trainer.train_steps(state, base, steps)
        jax.block_until_ready(state.params)
    seconds = time.perf_counter() - began
    return {
        "rollout_episodes": config.rollout_episodes,
        "traced_steps": steps,
        "traced_seconds": round(seconds, 6),
        "trace_folder": str(folder),
        "device": f"{jax.devices()[0].platform}: {jax.devices()[0].device_kind}",
    }
