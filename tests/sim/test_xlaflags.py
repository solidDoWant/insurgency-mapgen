"""The parallel code generation flags the calibration fit sets for XLA."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from mapgen.sim.xlaflags import (
    COMMAND_BUFFER_FLAG,
    CPU_FLAG,
    GPU_FLAG,
    available_cores,
    command_buffer_flags,
    command_buffer_line,
    gpu_backend,
    parallel_codegen_flags,
    set_command_buffers,
    set_parallel_codegen,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("quota", "cpus", "expected"),
    [("1600000 100000", 64, 16), ("max 100000", 8, 8), ("150000 100000", 64, 1), ("garbage", 8, 8)],
)
def test_the_core_count_follows_the_cgroup_quota(tmp_path: Path, quota: str, cpus: int, expected: int) -> None:
    cgroup = tmp_path / "cpu.max"
    cgroup.write_text(quota)
    assert available_cores(affinity=cpus, cgroup=cgroup) == expected
    assert available_cores(affinity=cpus, cgroup=tmp_path / "missing") == cpus


LOSSES = """
import json, sys
from pathlib import Path
import numpy as np
from mapgen.sim.calibrate import PARAMETERS, fit_loss
from mapgen.sim.xlaflags import set_parallel_codegen
from tests.sim.test_calibrate import build
if sys.argv[2] == "on":
    set_parallel_codegen(cores=2)
maps = build(Path(sys.argv[1]))[1:2]
spread = {"occupancy": 2.0, "kills": 3.0, "lifetimes": 5.0, "objective_times": 7.0, "objective_counts": 11.0}
spreads = {m.name: spread for m in maps}
pop = np.array([[lo + (hi - lo) * s for _, lo, hi in PARAMETERS] for s in (0.5,)]).T
print(json.dumps([float(v) for v in fit_loss(maps, spreads, rounds=1, seed=2)(pop)]))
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


WANTED = f"{COMMAND_BUFFER_FLAG}=FUSION,CUBLAS,CUSTOM_CALL,WHILE,CONDITIONAL"


def test_command_buffers_are_added_on_a_gpu() -> None:
    environ = {"XLA_FLAGS": "--xla_foo=1"}
    assert set_command_buffers(environ, gpu=True).split() == ["--xla_foo=1", WANTED]
    assert environ["XLA_FLAGS"].split() == ["--xla_foo=1", WANTED]


def test_command_buffers_are_not_added_on_a_cpu() -> None:
    environ = {"XLA_FLAGS": "--xla_foo=1"}
    assert set_command_buffers(environ, gpu=False) == "--xla_foo=1"
    bare: dict[str, str] = {}
    assert set_command_buffers(bare, gpu=False) == ""
    assert bare == {}


@pytest.mark.parametrize("value", ["", "=", "=NONE", "=FUSION"])
def test_a_command_buffer_value_the_user_set_is_kept(value: str) -> None:
    existing = f"--xla_foo=1 {COMMAND_BUFFER_FLAG}{value}"
    assert command_buffer_flags(existing, gpu=True) == existing


def test_the_backend_is_judged_from_the_platform_variable_then_the_devices(tmp_path: Path) -> None:
    linux, wsl = tmp_path / "nvidiactl", tmp_path / "dxg"
    devices = (linux, wsl)
    assert not gpu_backend({}, devices)
    linux.touch()
    assert gpu_backend({}, devices)
    assert not gpu_backend({"JAX_PLATFORMS": "cpu"}, devices)
    assert gpu_backend({"JAX_PLATFORMS": "cuda,cpu"}, (tmp_path / "none",))


def test_a_wsl2_host_with_only_the_dxg_device_counts_as_a_gpu_host(tmp_path: Path) -> None:
    wsl = tmp_path / "dxg"
    wsl.touch()
    devices = (tmp_path / "nvidiactl", wsl)
    assert gpu_backend({}, devices)
    assert command_buffer_line({}, devices) == f"command buffers on: GPU ({wsl})"


def test_the_log_line_says_why_command_buffers_are_off(tmp_path: Path) -> None:
    devices = (tmp_path / "nvidiactl", tmp_path / "dxg")
    assert command_buffer_line({}, devices).startswith("command buffers off: CPU backend")
    assert command_buffer_line({"JAX_PLATFORMS": "cpu"}, devices).startswith("command buffers off: CPU backend")
    kept = command_buffer_line({"XLA_FLAGS": f"{COMMAND_BUFFER_FLAG}="}, devices)
    assert kept == f"command buffers off: XLA_FLAGS sets {COMMAND_BUFFER_FLAG}"
