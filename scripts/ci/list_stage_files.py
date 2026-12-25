#!/usr/bin/env python3
"""Emit explicit pytest file lists for collapsed CI stages.

Prevents pytest from importing hundreds of ``slow_bench`` test files only to
deselect them by marker during collection.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JIT_SMOKE_LIST = Path("tests/ci/jit_smoke_files.txt")
SLOW_BENCH_LIST = Path("tests/ci/slow_bench_files.txt")
PAUSED_LIST = Path("tests/paused_model_tests.txt")
SIM_TEST_DIR = Path("tests/sim")


def _read_path_list(path: Path) -> set[str]:
    """Read repository-relative POSIX file paths from a comment-supporting text file."""
    if not path.is_file():
        return set()
    entries: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        item = raw_line.split("#", 1)[0].strip()
        if item:
            entries.add(Path(item).as_posix())
    return entries


def list_jit_smoke_files(root: Path = ROOT) -> list[str]:
    """Return sorted existing ``jit-smoke`` test files, excluding ``slow_bench`` and paused lists."""
    excluded = _read_path_list(root / SLOW_BENCH_LIST) | _read_path_list(root / PAUSED_LIST)
    candidates = _read_path_list(root / JIT_SMOKE_LIST)
    return sorted(rel for rel in candidates if rel not in excluded and (root / rel).is_file())


def list_sim_unit_files(root: Path = ROOT, extras: Iterable[str] = ()) -> list[str]:
    """Return sorted existing ``sim-unit`` test files plus ``extras``.

    Excludes files listed in ``slow_bench_files.txt``, ``jit_smoke_files.txt``,
    and ``paused_model_tests.txt``.
    """
    excluded = (
        _read_path_list(root / SLOW_BENCH_LIST)
        | _read_path_list(root / JIT_SMOKE_LIST)
        | _read_path_list(root / PAUSED_LIST)
    )
    sim_dir = root / SIM_TEST_DIR
    candidates: set[str] = (
        {p.relative_to(root).as_posix() for p in sim_dir.glob("test_*.py")} if sim_dir.is_dir() else set()
    )
    for extra in extras:
        cleaned = extra.strip()
        if cleaned:
            candidates.add(Path(cleaned).as_posix())
    return sorted(rel for rel in candidates if rel not in excluded and (root / rel).is_file())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("jit-smoke", "sim-unit"), help="CI stage whose file list to emit.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root directory.")
    parser.add_argument(
        "--extra",
        nargs="*",
        default=(),
        help="Additional repository-relative test files to include (sim-unit only).",
    )
    args = parser.parse_args(argv)

    files = list_jit_smoke_files(args.root) if args.stage == "jit-smoke" else list_sim_unit_files(args.root, args.extra)
    for rel in files:
        print(rel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
