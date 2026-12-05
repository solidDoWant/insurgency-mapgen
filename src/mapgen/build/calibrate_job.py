"""The calibrate activity's helpers: the engine folder it fits on, the command line and the CPU-node JAX settings.

The job runs ``mapgen sim calibrate`` as a child process on a pod with many CPU cores and no GPU. The
baselines are finished baseline builds on the artifacts volume; the engine folder the command reads is a set of
links to their build folders, so nothing is copied.
"""

from __future__ import annotations

import os
import re
import signal
from collections.abc import Mapping
from pathlib import Path

from mapgen.build.models import CalibrateInput

CALIBRATE_REPORT = "calibration.json"
# The fit as saved when it ends (``mapgen sim calibrate`` writes it beside the report); a later build can reuse it.
CALIBRATE_FIT = "calibration.fit.json"
# The child's progress lines, written to the build folder while the fit runs.
CALIBRATE_LOG = "calibrate.log"
BUILD_ID = re.compile(r"build-[0-9A-Z]{26}")
NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")
# The ``mapgen sim calibrate`` flags a request may set, all whole numbers.
OPTION_FLAGS = {
    "seed": "--seed",
    "split_seed": "--split-seed",
    "held_out": "--held-out",
    "rounds": "--rounds",
    "fit_rounds": "--fit-rounds",
    "max_iterations": "--max-iterations",
    "population": "--population",
    "fit_maps_at_once": "--fit-maps-at-once",
}
# Options with a lowest allowed value; ``mapgen sim calibrate`` refuses a fit that scores fewer than one map at a time.
OPTION_MINIMUMS = {"fit_maps_at_once": 1}
CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")


class CalibrateError(ValueError):
    """The request cannot run: a bad name, an unknown option or a baseline that is not on the volume."""


def check_request(request: CalibrateInput) -> None:
    """Raise ``CalibrateError`` unless the request names only known options and well-formed baselines."""
    if not request.baselines:
        raise CalibrateError("the request has no baselines")
    if request.neutral and request.fit_from is not None:
        raise CalibrateError("neutral and fit_from cannot be used together")
    if request.fit_from is not None and not BUILD_ID.fullmatch(request.fit_from):
        raise CalibrateError(f"bad fit_from build id {request.fit_from!r}")
    for name in request.options:
        if name not in OPTION_FLAGS:
            raise CalibrateError(f"unknown option {name!r}; the options are {sorted(OPTION_FLAGS)}")
        minimum = OPTION_MINIMUMS.get(name)
        if minimum is not None and int(request.options[name]) < minimum:
            raise CalibrateError(f"option {name!r} must be at least {minimum}, not {request.options[name]}")
    for map_name, runs in request.baselines.items():
        if not NAME.fullmatch(map_name) or not runs:
            raise CalibrateError(f"bad baseline map name {map_name!r}")
        for run, build_id in runs.items():
            if not NAME.fullmatch(run) or not BUILD_ID.fullmatch(build_id):
                raise CalibrateError(f"bad baseline {map_name}/{run}: {build_id!r}")


def stage_engine_dir(request: CalibrateInput, artifacts_root: Path, destination: Path) -> None:
    """Link ``destination/<map>/<run>`` to each baseline's build folder; raise when one has no summary."""
    check_request(request)
    for map_name, runs in sorted(request.baselines.items()):
        (destination / map_name).mkdir(parents=True)
        for run, build_id in sorted(runs.items()):
            source = artifacts_root / build_id
            if not (source / "summary.json").is_file():
                raise CalibrateError(f"baseline {build_id} ({map_name}/{run}) has no summary.json on the volume")
            (destination / map_name / run).symlink_to(source.resolve(), target_is_directory=True)


def fit_file(artifacts_root: Path, build_id: str) -> Path:
    """The fit file of an earlier calibration build; raise ``CalibrateError`` for a bad id or a build without one.

    The id is untrusted: it must be a build id, and the file must be a plain file inside that build's folder.
    """
    if not BUILD_ID.fullmatch(build_id):
        raise CalibrateError(f"bad fit_from build id {build_id!r}")
    path = artifacts_root / build_id / CALIBRATE_FIT
    if path.is_symlink() or not path.is_file():
        raise CalibrateError(f"build {build_id} has no {CALIBRATE_FIT} on the volume")
    return path


def arguments(
    request: CalibrateInput, engine_dir: Path, out: Path, corpus: Path | None, fit_from: Path | None = None
) -> list[str]:
    """The ``sim calibrate`` arguments, in a fixed order."""
    command = ["sim", "calibrate", str(engine_dir), "--out", str(out)]
    if fit_from is not None:
        command += ["--fit-from", str(fit_from)]
    if request.neutral:
        command.append("--neutral")
    if corpus is not None:
        command += ["--corpus", str(corpus)]
    for name in sorted(request.options):
        command += [OPTION_FLAGS[name], str(int(request.options[name]))]
    return command


def exit_reason(returncode: int | None) -> str:
    """Why the fit ended: its exit status, or the signal that killed it (SIGKILL is usually the memory limit)."""
    if returncode is not None and returncode < 0:
        try:
            name = signal.Signals(-returncode).name
        except ValueError:
            name = f"signal {-returncode}"
        hint = "; likely out of memory" if returncode == -signal.SIGKILL else ""
        return f"sim calibrate was killed by {name}{hint}"
    return f"sim calibrate exited {returncode}"


def available_cores(affinity: int | None = None, cgroup: Path = CGROUP_CPU_MAX, count: int | None = None) -> int:
    """The cores this pod may use: the CPU count, capped by the cgroup quota (``max`` means no cap)."""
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


def jax_environment(cores: int, base: Mapping[str, str]) -> dict[str, str]:
    """The environment for a JAX fit on CPU nodes with ``cores`` threads and no GPU."""
    flags = [
        f
        for f in base.get("XLA_FLAGS", "").split()
        if not f.startswith(("--xla_cpu_multi_thread_eigen", "intra_op_parallelism_threads"))
    ]
    flags += ["--xla_cpu_multi_thread_eigen=true", f"intra_op_parallelism_threads={cores}"]
    return {
        **base,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": " ".join(flags),
        "OMP_NUM_THREADS": str(cores),
    }
