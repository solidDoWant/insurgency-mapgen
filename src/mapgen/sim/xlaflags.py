"""XLA flags the calibration fit sets: parallel code generation, and command buffers on a GPU.

XLA compiles a program on one thread unless told to split the work. The flags are read when the JAX backend
starts, so they are set before the first JAX call. Flags the user already set stay, and the core count comes
from the process's CPU allowance, never from a fixed number.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping
from pathlib import Path

from mapgen.build.calibrate_job import available_cores

GPU_FLAG = "--xla_gpu_force_compilation_parallelism"
CPU_FLAG = "--xla_cpu_parallel_codegen_split_count"
COMMAND_BUFFER_FLAG = "--xla_gpu_enable_command_buffer"
COMMAND_BUFFER_KINDS = "FUSION,CUBLAS,CUSTOM_CALL,WHILE,CONDITIONAL"
NVIDIA_DEVICE = Path("/dev/nvidiactl")


def parallel_codegen_flags(existing: str, cores: int) -> str:
    """`existing` XLA flags plus the parallel code generation flags for `cores` threads.

    A parallelism flag the user already set is kept as it is.
    """
    flags = existing.split()
    for flag in (GPU_FLAG, CPU_FLAG):
        if not any(f == flag or f.startswith(flag + "=") for f in flags):
            flags.append(f"{flag}={cores}")
    return " ".join(flags)


def set_parallel_codegen(environ: MutableMapping[str, str] | None = None, cores: int | None = None) -> str:
    """Put the parallel code generation flags in `XLA_FLAGS` (default: the process environment); return them."""
    env = os.environ if environ is None else environ
    value = parallel_codegen_flags(env.get("XLA_FLAGS", ""), available_cores() if cores is None else cores)
    env["XLA_FLAGS"] = value
    return value


def gpu_backend(environ: Mapping[str, str], device: Path = NVIDIA_DEVICE) -> bool:
    """Whether JAX will start on a GPU, judged before the backend starts.

    ``JAX_PLATFORMS`` (or ``JAX_PLATFORM_NAME``) decides when set. Otherwise JAX picks a GPU when the NVIDIA
    driver's control device exists. Asking JAX itself would start the backend, and XLA reads its flags then.
    """
    named = environ.get("JAX_PLATFORMS") or environ.get("JAX_PLATFORM_NAME")
    if named:
        return any(p.strip().lower() in ("cuda", "gpu") for p in named.split(","))
    return device.exists()


def command_buffer_flags(existing: str, gpu: bool) -> str:
    """`existing` XLA flags plus command buffers (CUDA graphs) when `gpu` is true.

    Command buffers replay the many small kernels of a loop as one launch, which cut a smoke fit's first
    evaluation from 808 s to 140 s with the same losses. A value the user already set, an empty one included,
    is kept, so a person can turn them off with ``--xla_gpu_enable_command_buffer=``.
    """
    flags = existing.split()
    if gpu and not any(f == COMMAND_BUFFER_FLAG or f.startswith(COMMAND_BUFFER_FLAG + "=") for f in flags):
        flags.append(f"{COMMAND_BUFFER_FLAG}={COMMAND_BUFFER_KINDS}")
    return " ".join(flags)


def set_command_buffers(environ: MutableMapping[str, str] | None = None, gpu: bool | None = None) -> str:
    """Put the command buffer flag in `XLA_FLAGS` on a GPU (default: judged from the environment)."""
    env = os.environ if environ is None else environ
    value = command_buffer_flags(env.get("XLA_FLAGS", ""), gpu_backend(env) if gpu is None else gpu)
    if value or "XLA_FLAGS" in env:
        env["XLA_FLAGS"] = value
    return value
