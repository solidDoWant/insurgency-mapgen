"""The parallel code generation flags the calibration fit sets for XLA."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from mapgen.sim.xlaflags import CPU_FLAG, GPU_FLAG, parallel_codegen_flags, set_parallel_codegen

ROOT = Path(__file__).resolve().parents[2]

LOSSES = """
import json, sys
from pathlib import Path
import numpy as np
from mapgen.sim.calibrate import PARAMETERS, fit_loss
from mapgen.sim.xlaflags import set_parallel_codegen
from tests.sim.test_calibrate import build
if sys.argv[2] == "on":
    set_parallel_codegen(cores=2)
maps = build(Path(sys.argv[1]))[1:3]
spreads = {m.name: {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0} for m in maps}
pop = np.array([[lo + (hi - lo) * s for _, lo, hi in PARAMETERS] for s in (0.1, 0.5)]).T
print(json.dumps([float(v) for v in fit_loss(maps, spreads, rounds=2, seed=2)(pop)]))
"""


def test_the_flags_keep_the_users_flags_and_add_the_parallelism_flags() -> None:
    environ = {"XLA_FLAGS": "--xla_dump_to=/tmp/x --xla_foo=1"}
    value = set_parallel_codegen(environ, cores=6)
    assert environ["XLA_FLAGS"] == value
    assert value.split() == ["--xla_dump_to=/tmp/x", "--xla_foo=1", f"{GPU_FLAG}=6", f"{CPU_FLAG}=6"]


def test_without_user_flags_only_the_parallelism_flags_are_set() -> None:
    environ: dict[str, str] = {}
    assert set_parallel_codegen(environ, cores=3).split() == [f"{GPU_FLAG}=3", f"{CPU_FLAG}=3"]


@pytest.mark.parametrize("cores", [1, 4, 64])
def test_the_flag_value_is_the_core_count(cores: int) -> None:
    flags = parallel_codegen_flags("", cores).split()
    assert flags == [f"{GPU_FLAG}={cores}", f"{CPU_FLAG}={cores}"]


def test_a_parallelism_flag_the_user_set_is_kept() -> None:
    assert parallel_codegen_flags(f"{GPU_FLAG}=2", 8).split() == [f"{GPU_FLAG}=2", f"{CPU_FLAG}=8"]


def test_the_default_core_count_is_the_process_allowance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mapgen.sim.xlaflags.available_cores", lambda: 5)
    assert set_parallel_codegen({}).split() == [f"{GPU_FLAG}=5", f"{CPU_FLAG}=5"]


def test_the_fit_losses_are_identical_with_and_without_the_flags(tmp_path: Path) -> None:
    def run(mode: str) -> str:
        env = {k: v for k, v in os.environ.items() if k != "XLA_FLAGS"}
        env["JAX_PLATFORMS"] = "cpu"
        out = subprocess.run(
            [sys.executable, "-c", LOSSES, str(tmp_path / mode), mode],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
            check=True,
        )
        return out.stdout.strip().splitlines()[-1]

    assert run("off") == run("on")
