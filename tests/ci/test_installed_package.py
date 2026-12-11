"""The installed package must import without the source checkout's tests/ directory."""

import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_wheel_carries_the_golden_file_and_imports_without_tests(tmp_path: Path) -> None:
    out = tmp_path / "dist"
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(out), str(ROOT)], check=True, capture_output=True, timeout=600
    )
    (wheel,) = out.glob("mapgen-*.whl")
    with zipfile.ZipFile(wheel) as zf:
        assert "mapgen/sim/engine_golden.json" in zf.namelist()
        site = tmp_path / "site"
        zf.extractall(site)
    # Only the wheel's files and the locked dependencies are reachable; the checkout's tests/ is not.
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import mapgen.sim.jaxmotor as m, mapgen.sim.flash as f;"
        "assert f.GOLDEN_FILE.parent == __import__('pathlib').Path(sys.argv[1]) / 'mapgen' / 'sim', f.GOLDEN_FILE;"
        "assert m.LEAN_TICKS > 0"
    )
    run = subprocess.run(
        [sys.executable, "-I", "-c", code, str(site)],
        check=False,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=300,
    )
    assert run.returncode == 0, run.stderr
