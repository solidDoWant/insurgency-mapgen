"""XLA flags the calibration fit sets: parallel code generation, and command buffers on a GPU.

XLA compiles a program on one thread unless told to split the work. The flags are read when the JAX backend
starts, so they are set before the first JAX call. Flags the user already set stay, and the core count comes
from the process's CPU allowance, never from a fixed number.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping
from pathlib import Path

CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")
GPU_FLAG = "--xla_gpu_force_compilation_parallelism"
CPU_FLAG = "--xla_cpu_parallel_codegen_split_count"
COMMAND_BUFFER_FLAG = "--xla_gpu_enable_command_buffer"
COMMAND_BUFFER_KINDS = "FUSION,CUBLAS,CUSTOM_CALL,WHILE,CONDITIONAL"
AUTOTUNE_LEVEL_FLAG = "--xla_gpu_autotune_level"
EXPORT_AUTOTUNE_FLAG = f"{AUTOTUNE_LEVEL_FLAG}=0"
# The NVIDIA driver's control device on Linux, and the GPU device that WSL2 gives instead (it has no
# /dev/nvidia*; its libcuda lives in /usr/lib/wsl/lib). A device check works on both and needs no JAX call.
GPU_DEVICES = (Path("/dev/nvidiactl"), Path("/dev/dxg"))


def available_cores(affinity: int | None = None, cgroup: Path = CGROUP_CPU_MAX, count: int | None = None) -> int:
    """The cores this process may use: the CPU count, capped by the cgroup quota (``max`` means no cap)."""
    cores = affinity if affinity is not None else len(os.sched_getaffinity(0))
    if count is not None:
        cores = min(cores, count)
    try:
        quota, period = cgroup.read_text(encoding="utf-8").split()[:2]
        if quota != "max":
            cores = min(cores, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return max(1, cores)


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


def gpu_backend(environ: Mapping[str, str], devices: tuple[Path, ...] = GPU_DEVICES) -> bool:
    """Whether JAX will start on a GPU, judged before the backend starts.

    ``JAX_PLATFORMS`` (or ``JAX_PLATFORM_NAME``) decides when set. Otherwise JAX picks a GPU when one of
    `devices` exists. Asking JAX itself would start the backend, and XLA reads its flags then.
    """
    named = environ.get("JAX_PLATFORMS") or environ.get("JAX_PLATFORM_NAME")
    if named:
        return any(p.strip().lower() in ("cuda", "gpu") for p in named.split(","))
    return any(d.exists() for d in devices)


def command_buffer_line(environ: Mapping[str, str], devices: tuple[Path, ...] = GPU_DEVICES) -> str:
    """One line that says whether the run turns command buffers on, and why."""
    if any(
        f == COMMAND_BUFFER_FLAG or f.startswith(COMMAND_BUFFER_FLAG + "=")
        for f in environ.get("XLA_FLAGS", "").split()
    ):
        return f"command buffers off: XLA_FLAGS sets {COMMAND_BUFFER_FLAG}"
    named = environ.get("JAX_PLATFORMS") or environ.get("JAX_PLATFORM_NAME")
    if named:
        if gpu_backend(environ, devices):
            return f"command buffers on: GPU (platform {named})"
        return f"command buffers off: CPU backend (platform {named})"
    for device in devices:
        if device.exists():
            return f"command buffers on: GPU ({device})"
    return "command buffers off: CPU backend (no GPU device)"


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


def ensure_xla_flag(existing: str, flag: str) -> str:
    """`existing` XLA flags plus `flag` when that flag name is not already set."""
    name = flag.split("=", 1)[0]
    flags = existing.split()
    if not any(f == name or f.startswith(name + "=") for f in flags):
        flags.append(flag)
    return " ".join(flags)


def default_export_xla_flags(environ: MutableMapping[str, str] | None = None) -> str:
    """Default ``--xla_gpu_autotune_level=0`` in ``XLA_FLAGS`` for map exports without overriding an explicit setting.

    Hot export kernels are hand-tuned Pallas-Triton kernels; skipping XLA's per-fusion GPU autotuner avoids
    cold-cache compile overhead without touching RL training runs.
    """
    env = os.environ if environ is None else environ
    value = ensure_xla_flag(env.get("XLA_FLAGS", ""), EXPORT_AUTOTUNE_FLAG)
    env["XLA_FLAGS"] = value
    return value
