"""scripts/ci/uv-sync.sh runs the package installs of parallel stages one at a time."""

import os
import stat
import subprocess
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ci" / "uv-sync.sh"


def _fake_uv(bin_dir: Path, log: Path) -> None:
    uv = bin_dir / "uv"
    uv.write_text(
        "#!/usr/bin/env bash\n"
        'if [ "$1" = cache ]; then echo "$FAKE_CACHE"; exit 0; fi\n'
        'case "$*" in *--no-install-workspace*) kind=packages;; *) kind=project;; esac\n'
        f'echo "start $kind" >> {log}\n'
        "sleep 0.5\n"
        f'echo "end $kind" >> {log}\n'
    )
    uv.chmod(uv.stat().st_mode | stat.S_IEXEC)


def test_parallel_syncs_do_not_overlap(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "log"
    _fake_uv(bin_dir, log)
    procs = []
    for i in range(4):
        env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "FAKE_CACHE": str(tmp_path / "cache"),
            "UV_PROJECT_ENVIRONMENT": str(tmp_path / f"venv{i}"),
        }
        procs.append(subprocess.Popen([str(SCRIPT)], env=env))
    deadline = time.monotonic() + 30
    for p in procs:
        assert p.wait(timeout=max(1, deadline - time.monotonic())) == 0
    lines = log.read_text().splitlines()
    packages = [x.split()[0] for x in lines if x.endswith("packages")]
    assert packages == ["start", "end"] * 4
    assert sum(x == "start project" for x in lines) == 4
