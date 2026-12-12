"""The memory gate lets a smaller stage start beside the running ones, unless a bigger stage has waited past
its patience: then the smaller one waits behind it, so the bigger one is not held back until the run ends."""

import os
import subprocess
import time
from pathlib import Path

GATE = Path(__file__).resolve().parents[2] / "scripts" / "ci" / "memory-gate.sh"


def _small_stage_starts(gate_dir: Path, waited_seconds: int) -> bool:
    """Whether a 500 MiB stage starts within 3 s beside a running 8000 MiB stage while a 4000 MiB stage
    (which does not fit) has waited `waited_seconds`."""
    gate_dir.mkdir()
    (gate_dir / "run.big").write_text("8000\n")
    (gate_dir / "wait.bigger").write_text(f"4000 {int(time.time()) - waited_seconds}\n")
    env = {
        **os.environ,
        "MEMORY_GATE_DIR": str(gate_dir),
        "MEMORY_GATE_SETTLE": "0",
        "MEMORY_GATE_PATIENCE": "600",
        "MEMORY_POD_LIMIT_MIB": "12288",
        "MEMORY_CGROUP_DIR": str(gate_dir / "no-cgroup"),
        "MEMORY_EXPECTED_MIB": "500",
    }
    try:
        subprocess.run(["bash", str(GATE), "small", "true"], env=env, timeout=3, check=True)
    except subprocess.TimeoutExpired:
        return False
    return True


def test_a_small_stage_starts_beside_a_bigger_waiting_stage_that_does_not_fit(tmp_path: Path) -> None:
    assert _small_stage_starts(tmp_path / "gate", waited_seconds=599)


def test_a_small_stage_waits_behind_a_bigger_stage_that_waited_past_its_patience(tmp_path: Path) -> None:
    assert not _small_stage_starts(tmp_path / "gate", waited_seconds=600)
