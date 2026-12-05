"""XLA's parallel code generation for the calibration fit's compile.

XLA compiles a program on one thread unless told to split the work. The flags are read when the JAX backend
starts, so they are set before the first JAX call. Flags the user already set stay, and the core count comes
from the process's CPU allowance, never from a fixed number.
"""

from __future__ import annotations

import os
from collections.abc import MutableMapping

from mapgen.build.calibrate_job import available_cores

GPU_FLAG = "--xla_gpu_force_compilation_parallelism"
CPU_FLAG = "--xla_cpu_parallel_codegen_split_count"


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
