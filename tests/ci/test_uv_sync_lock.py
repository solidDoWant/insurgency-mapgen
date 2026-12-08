"""scripts/ci/uv-sync.sh fills the shared uv cache once; stages behind it do not queue."""

import os
import stat
import subprocess
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ci" / "uv-sync.sh"

# The fake `uv` fails an --offline package install until an online one has filled
# its "cache" (a marker file), as the real uv fails on a missing package.
FAKE_UV = """#!/usr/bin/env bash
if [ "$1" = cache ]; then echo "$FAKE_CACHE"; exit 0; fi
case "$*" in
  *--no-install-workspace*--offline*|*--offline*--no-install-workspace*)
    [ -e "$FAKE_CACHE/filled" ] || exit 1
    echo "offline" >> "$FAKE_LOG"
    exit 0;;
  *--no-install-workspace*)
    echo "start" >> "$FAKE_LOG"; sleep 0.5; touch "$FAKE_CACHE/filled"; echo "end" >> "$FAKE_LOG"
    exit 0;;
esac
echo "project" >> "$FAKE_LOG"
"""


def _run_stages(tmp_path: Path, count: int) -> list[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    uv = bin_dir / "uv"
    uv.write_text(FAKE_UV)
    uv.chmod(uv.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "log"
    log.write_text("")
    (tmp_path / "cache").mkdir(exist_ok=True)
    procs = []
    for i in range(count):
        env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "FAKE_CACHE": str(tmp_path / "cache"),
            "FAKE_LOG": str(log),
            "UV_PROJECT_ENVIRONMENT": str(tmp_path / f"venv{i}"),
        }
        procs.append(subprocess.Popen([str(SCRIPT)], env=env, stderr=subprocess.DEVNULL))
    deadline = time.monotonic() + 30
    for p in procs:
        assert p.wait(timeout=max(1, deadline - time.monotonic())) == 0
    return log.read_text().splitlines()


def test_cache_fills_run_one_at_a_time(tmp_path: Path) -> None:
    lines = _run_stages(tmp_path, 4)
    fill = [x for x in lines if x in ("start", "end")]
    assert fill
    assert fill == ["start", "end"] * (len(fill) // 2)
    assert lines.count("project") == 4


def test_stages_with_a_full_cache_take_no_lock(tmp_path: Path) -> None:
    _run_stages(tmp_path, 1)
    lines = _run_stages(tmp_path, 4)
    assert "start" not in lines
    assert lines.count("offline") == 4
    assert lines.count("project") == 4
