"""The calibration smoke run: the real command on fixture maps, and the budget checks."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from mapgen.sim.smoke import budget_failures, setup_gap

FIXTURES = Path(__file__).parent.parent / "fixtures"
SMOKE = [sys.executable, "-c", "import sys; from mapgen.cli import main; sys.exit(main(sys.argv[1:]))", "sim", "smoke"]


def test_a_value_at_its_budget_passes_and_one_above_it_names_budget_and_measurement() -> None:
    assert budget_failures(100.0, 2048.0, 2048.0, 100.0, 2048.0) == []
    messages = budget_failures(100.5, 2049.0, 2050.0, 100.0, 2048.0)
    assert len(messages) == 3
    assert "budget 100 s" in messages[0]
    assert "measured 100.5 s" in messages[0]
    assert "budget 2048 MiB" in messages[1]
    assert "measured 2049 MiB" in messages[1]
    assert "device" in messages[2]
    assert "measured 2050 MiB" in messages[2]


def test_a_device_that_reports_no_peak_adds_no_device_check() -> None:
    assert budget_failures(1.0, 1.0, None, 100.0, 100.0) == []


def test_the_smoke_command_refuses_a_folder_without_the_fixture_map(tmp_path: Path) -> None:
    done = subprocess.run(
        [*SMOKE, "--fixtures", str(tmp_path)], capture_output=True, text=True, timeout=120, check=False
    )
    assert done.returncode == 2
    assert "fixture_checkpoint" in done.stderr


@pytest.mark.timeout(600)
def test_the_smoke_command_calibrates_the_fixture_maps_within_its_budgets(tmp_path: Path) -> None:
    done = subprocess.run(
        [*SMOKE, "--fixtures", str(FIXTURES)],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
        env={**os.environ, "MAPGEN_SIM_CACHE": str(tmp_path / "unused")},
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.startswith("smoke passed: ")


def test_the_setup_gap_is_the_time_from_baselines_loaded_to_the_first_compile() -> None:
    log = (
        "[     0.6s] calibrate: baselines loaded: 3 maps\n"
        "[    10.1s] calibrate: compiling smoke_b\n"
        "[    12.0s] calibrate: compiling smoke_c\n"
    )
    assert setup_gap(log) == pytest.approx(9.5)
    assert setup_gap("[     1.0s] calibrate: baselines loaded: 3 maps\n") is None
