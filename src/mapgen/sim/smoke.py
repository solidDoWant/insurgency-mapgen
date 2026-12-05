"""A small end-to-end run of `mapgen sim calibrate`, with a time budget and a memory budget.

A full calibration fails late: an out-of-memory kill, a missing cache or a slow table build shows only after
many minutes. The smoke run plays the real command on this project's own small fixture maps (two fitted, one
held out; population 1, 1 generation, 2 rounds), then a smaller run (two maps) on the same fresh simulator cache,
which must read the maps and walk tables the first one wrote. It checks the whole run against a wall-time budget and a
peak-memory budget, and says which budget failed and what was measured.

It mocks nothing. It runs inside the calling process, so call it from a fresh process (`mapgen sim smoke`) for
a peak that is the run's own.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import resource
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from mapgen.sim.map import SIM_CACHE_ENV

WALL_ENV: Final = "MAPGEN_SMOKE_WALL_SECONDS"
MEMORY_ENV: Final = "MAPGEN_SMOKE_PEAK_MIB"
# Measured on the agents' VM under load (121 s, 1.2 GiB peak), and given a margin: the budgets catch a failure of
# the kind that costs minutes, not a slow machine. docs/admin/calibration-smoke.md says how to set them.
DEFAULT_WALL_SECONDS: Final = 240.0
DEFAULT_PEAK_MIB: Final = 2048.0

# The only checkpoint fixture map of `tests/fixtures`, copied under these map names, so that the run has
# under three map names, so that the run has two maps to fit and one to hold out.
FIXTURES: Final = (
    ("smoke_a", "fixture_checkpoint"),
    ("smoke_b", "fixture_checkpoint"),
    ("smoke_c", "fixture_checkpoint"),
)
HELD_OUT: Final = 1
ROUNDS: Final = 2
FIT_ROUNDS: Final = 2
GENERATIONS: Final = 1
POPULATION: Final = 1
# The second run only has to read what the first wrote: two maps (the command needs two), the smallest fit.
MIB: Final = 1024 * 1024


class SmokeError(Exception):
    """The smoke run could not start (the fixtures are missing)."""


@dataclass
class SmokeResult:
    """What the run measured and which checks failed."""

    wall_seconds: float
    peak_mib: float
    device_peak_mib: float | None
    setup_seconds: float | None = None
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures


_STAMP = re.compile(r"^\[\s*([0-9.]+)s\] calibrate: (.*)$")


def setup_gap(err: str) -> float | None:
    """Seconds between the `baselines loaded` line and the first `compiling` line of a run's progress log."""
    loaded: float | None = None
    for line in err.splitlines():
        found = _STAMP.match(line)
        if not found:
            continue
        if found.group(2).startswith("baselines loaded"):
            loaded = float(found.group(1))
        elif found.group(2).startswith("compiling") and loaded is not None:
            return float(found.group(1)) - loaded
    return None


def default_fixtures() -> Path:
    """`tests/fixtures` of the source tree this package was installed from (an editable install or a checkout)."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "tests" / "fixtures").is_dir():
            return parent / "tests" / "fixtures"
    return Path("tests/fixtures")


def _write_run(engine: Path, name: str, run: int, rounds: int) -> None:
    """One baseline run folder in the shape the engine run leaves: a summary, telemetry and a kill log per round."""
    folder = engine / name / f"run-{run}"
    folder.mkdir(parents=True)
    kill = '"a<1><[U:1:1]><#Team_Security>" killed "b<2><BOT><#Team_Insurgent>" with "m4a1" at (%d, 100, 0)'
    for index in range(1, rounds + 1):
        lines = []
        for uid, team, x0 in ((1, 2, 50.0), (2, 2, 60.0), (3, 3, 450.0), (4, 3, 440.0)):
            for k in range(12):
                x = x0 + (25.0 * k if team == 2 else 0.0)
                lines.append({"area": None, "t": 5.0 * k, "team": team, "uid": uid, "x": round(x), "y": 100, "z": 0})
        (folder / f"telemetry-{index}.jsonl").write_text("\n".join(json.dumps(r) for r in lines) + "\n")
        (folder / ("server-logs.log" if index == 1 else f"server-logs-{index}.log")).write_text(
            f"L 12/02/2026 - 10:00:{index:02d}: {kill % (300 + index)}\n"
        )
    entries = [{"minutes": 1.0, "captures": []} for _ in range(rounds)]
    (folder / "summary.json").write_text(json.dumps({"rounds": entries}))


def prepare_inputs(fixtures: Path, root: Path) -> tuple[Path, Path]:
    """Build `(engine_dir, corpus_dir)` under `root` from the fixture maps."""
    engine, corpus = root / "engine", root / "corpus"
    for name, source in FIXTURES:
        folder = corpus / name
        folder.mkdir(parents=True)
        for suffix in (".bsp", ".nav", ".txt"):
            path = fixtures / source / f"{source}{suffix}"
            if not path.is_file():
                raise SmokeError(f"{path}: missing; pass the folder that holds {source}/ with --fixtures")
            shutil.copy(path, folder / f"{name}{suffix}")
        # The fit needs two usable runs on every fit map.
        for run in (1, 2):
            _write_run(engine, name, run, 2)
    return engine, corpus


def _device_peak_mib() -> float | None:
    """The peak bytes in use of the JAX device when it reports them (a GPU does, the CPU backend does not)."""
    import jax  # noqa: PLC0415

    stats = jax.devices()[0].memory_stats()
    if not stats or "peak_bytes_in_use" not in stats:
        return None
    return int(stats["peak_bytes_in_use"]) / MIB


def _calibrate(engine: Path, corpus: Path, out: Path, generations: int, population: int) -> tuple[int, str]:
    from mapgen.cli import main  # noqa: PLC0415

    argv = [
        "sim",
        "calibrate",
        str(engine),
        "--corpus",
        str(corpus),
        "--out",
        str(out),
        "--held-out",
        str(HELD_OUT),
        "--rounds",
        str(ROUNDS),
        "--fit-rounds",
        str(FIT_ROUNDS),
        "--max-iterations",
        str(generations),
        "--population",
        str(population),
    ]
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        code = main(argv)
    return code, err.getvalue()


def budget_failures(
    wall: float, peak: float, device: float | None, wall_budget: float, peak_budget: float
) -> list[str]:
    """One message for each measured value above its budget; a value equal to the budget passes."""
    failures = []
    if wall > wall_budget:
        failures.append(f"wall time budget {wall_budget:.0f} s ({WALL_ENV}) exceeded: measured {wall:.1f} s")
    if peak > peak_budget:
        failures.append(f"peak memory budget {peak_budget:.0f} MiB ({MEMORY_ENV}) exceeded: measured {peak:.0f} MiB")
    if device is not None and device > peak_budget:
        failures.append(
            f"device memory budget {peak_budget:.0f} MiB ({MEMORY_ENV}) exceeded: measured {device:.0f} MiB"
        )
    return failures


def run_smoke(
    fixtures: Path,
    wall_seconds: float = DEFAULT_WALL_SECONDS,
    peak_mib: float = DEFAULT_PEAK_MIB,
) -> SmokeResult:
    """Calibrate the fixture maps twice on a fresh cache and check the budgets."""
    began = time.monotonic()
    failures: list[str] = []
    first_gap: float | None = None
    saved = os.environ.get(SIM_CACHE_ENV)
    with tempfile.TemporaryDirectory(prefix="mapgen-smoke-") as tmp:
        root = Path(tmp)
        engine, corpus = prepare_inputs(fixtures, root)
        os.environ[SIM_CACHE_ENV] = str(root / "cache")
        try:
            first_code, first_err = _calibrate(engine, corpus, root / "first.json", GENERATIONS, POPULATION)
            one = root / "engine-one"
            for name, _ in FIXTURES[:2]:
                shutil.copytree(engine / name, one / name)
            second_code, second_err = _calibrate(one, corpus, root / "second.json", 1, 1)
        finally:
            if saved is None:
                os.environ.pop(SIM_CACHE_ENV, None)
            else:
                os.environ[SIM_CACHE_ENV] = saved
        first_gap = setup_gap(first_err)
        for label, code, err in (("first", first_code, first_err), ("second", second_code, second_err)):
            if code != 0:
                failures.append(f"the {label} calibrate run exited {code}:\n{err[-2000:]}")
        if not failures:
            if "built in" not in first_err or "read from the cache" in first_err:
                failures.append("the first run did not build the simulator maps on a fresh cache")
            for text in ("read from the cache", "read from cache"):
                if text not in second_err:
                    failures.append(f"the second run did not read from the sim-cache (no '{text}' line)")
            if json.loads((root / "first.json").read_text())["schema"]["name"] != "sim-calibration":
                failures.append("the report is not a sim-calibration document")
    wall = time.monotonic() - began
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    device = _device_peak_mib()
    failures += budget_failures(wall, peak, device, wall_seconds, peak_mib)
    return SmokeResult(wall, peak, device, setup_seconds=first_gap, failures=failures)
