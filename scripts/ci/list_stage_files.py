#!/usr/bin/env python3
"""Emit explicit pytest file lists for collapsed CI stages.

Prevents pytest from importing hundreds of ``slow_bench`` test files only to
deselect them by marker during collection.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JIT_SMOKE_LIST = Path("tests/ci/jit_smoke_files.txt")
SLOW_BENCH_LIST = Path("tests/ci/slow_bench_files.txt")
PAUSED_LIST = Path("tests/paused_model_tests.txt")
FILE_SECONDS_PATH = Path("tests/ci/file_seconds.json")
SIM_TEST_DIR = Path("tests/sim")
DEFAULT_FILE_SECONDS = 1.0
PR_BASE_ENV = "MAPGEN_CI_PR_BASE"
_FULL_SUITE_TRIGGERS = (
    "ci.yaml",
    "Makefile",
    "pyproject.toml",
    "uv.lock",
    "flake.lock",
    "flake.nix",
    "tests/conftest.py",
    "tests/sim/conftest.py",
)
_FULL_SUITE_PREFIXES = ("scripts/ci/", "packages/")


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


def _read_file_seconds(path: Path) -> dict[str, float]:
    """Read measured per-file durations in seconds from JSON, ignoring malformed entries."""
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    result: dict[str, float] = {}
    for key, value in raw.items():
        if (
            isinstance(key, str)
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0
        ):
            result[Path(key).as_posix()] = float(value)
    return result


def parse_shard(spec: str) -> tuple[int, int]:
    """Parse a ``INDEX/COUNT`` shard specification (0-indexed)."""
    parts = spec.split("/")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"invalid shard {spec!r}: expected INDEX/COUNT (e.g. 0/2)")
    try:
        index = int(parts[0])
        count = int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid shard {spec!r}: INDEX and COUNT must be integers") from exc
    if count < 1 or not (0 <= index < count):
        raise argparse.ArgumentTypeError(f"invalid shard {spec!r}: require COUNT >= 1 and 0 <= INDEX < COUNT")
    return index, count


def shard_files(
    files: Iterable[str],
    shard_index: int,
    shard_count: int,
    *,
    root: Path = ROOT,
    file_seconds: Mapping[str, float] | None = None,
) -> list[str]:
    """Partition ``files`` into ``shard_count`` balanced shards via greedy LPT bin-packing.

    Files are ordered longest-first using measured durations from
    ``tests/ci/file_seconds.json`` (breaking ties by POSIX path) and assigned to
    the currently least-loaded shard (breaking ties by shard length, then shard
    index). The returned list for ``shard_index`` is sorted by path.
    """
    if shard_count < 1 or not (0 <= shard_index < shard_count):
        raise ValueError(f"invalid shard {shard_index}/{shard_count}")
    unique = sorted({Path(rel).as_posix() for rel in files})
    if shard_count == 1:
        return unique

    timings = _read_file_seconds(root / FILE_SECONDS_PATH) if file_seconds is None else file_seconds

    def _weight(rel: str) -> float:
        raw = timings.get(rel, DEFAULT_FILE_SECONDS)
        return float(raw) if math.isfinite(raw) and raw >= 0 else DEFAULT_FILE_SECONDS

    ordered = sorted(unique, key=lambda rel: (-_weight(rel), rel))
    loads = [0.0] * shard_count
    buckets: list[list[str]] = [[] for _ in range(shard_count)]
    for rel in ordered:
        weight = _weight(rel)
        target = min(range(shard_count), key=lambda i: (loads[i], len(buckets[i]), i))
        buckets[target].append(rel)
        loads[target] += weight
    return sorted(buckets[shard_index])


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


def _git_changed_files(root: Path, base: str) -> set[str] | None:
    """Return repository-relative POSIX paths changed between ``base`` and ``HEAD``, or ``None`` on git failure."""
    try:
        proc = subprocess.run(
            ["git", "diff", "--name-only", f"{base}...HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return {Path(line.strip()).as_posix() for line in proc.stdout.splitlines() if line.strip()}


def _build_reverse_import_graph(root: Path) -> dict[str, set[str]]:
    """Build a direct module reverse-import graph without ``__init__.py`` sibling fanout."""
    mod_to_file: dict[str, str] = {}
    file_to_mod: dict[str, str] = {}
    src_dir = root / "src" / "mapgen"
    tests_dir = root / "tests"
    py_files: list[Path] = []
    if src_dir.is_dir():
        py_files.extend(src_dir.rglob("*.py"))
    if tests_dir.is_dir():
        py_files.extend(tests_dir.rglob("*.py"))
    for path in py_files:
        rel = path.relative_to(root).as_posix()
        if rel.startswith("src/"):
            mod = rel[4:-3].replace("/", ".")
            if mod.endswith(".__init__"):
                mod = mod[:-9]
        else:
            mod = rel[:-3].replace("/", ".")
        mod_to_file[mod] = rel
        file_to_mod[rel] = mod

    rev: dict[str, set[str]] = {}
    for rel in file_to_mod:
        if rel.endswith("/__init__.py"):
            continue
        try:
            tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
                for alias in node.names:
                    imports.add(f"{node.module}.{alias.name}")
        for imp in imports:
            target = mod_to_file.get(imp)
            if target is not None and not target.endswith("/__init__.py"):
                rev.setdefault(target, set()).add(rel)
    return rev


def filter_pr_affected_files(
    files: Iterable[str],
    *,
    root: Path = ROOT,
    base: str,
    changed: Iterable[str] | None = None,
) -> list[str]:
    """Keep only stage test files changed directly or transitively importing a changed module.

    Falls back to the full ``files`` list if git diff fails, no changed files are detected,
    or any global CI/conftest/package file changed.
    """
    all_files = sorted({Path(rel).as_posix() for rel in files})
    changed_set = _git_changed_files(root, base) if changed is None else {Path(c).as_posix() for c in changed}
    if not changed_set:
        return all_files
    if any(c in _FULL_SUITE_TRIGGERS or c.startswith(_FULL_SUITE_PREFIXES) for c in changed_set):
        return all_files
    # If any non-Python data file under src/mapgen/sim/ changed (e.g. weapon_stats.json), run full sim suite.
    if any(c.startswith("src/mapgen/sim/") and not c.endswith(".py") for c in changed_set):
        return all_files

    rev = _build_reverse_import_graph(root)
    affected = set(changed_set)
    stack = list(changed_set)
    while stack:
        cur = stack.pop()
        for dep in rev.get(cur, ()):
            if dep not in affected:
                affected.add(dep)
                stack.append(dep)
    return [rel for rel in all_files if rel in affected]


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
    parser.add_argument(
        "--shard",
        type=parse_shard,
        default=None,
        help="Emit only shard INDEX/COUNT (0-indexed) using balanced LPT bin-packing.",
    )
    parser.add_argument(
        "--pr-base",
        default=os.environ.get(PR_BASE_ENV, ""),
        help=f"Git base ref for PR-scoped affected test filtering (default: ${PR_BASE_ENV}).",
    )
    args = parser.parse_args(argv)

    files = list_jit_smoke_files(args.root) if args.stage == "jit-smoke" else list_sim_unit_files(args.root, args.extra)
    if args.pr_base:
        files = filter_pr_affected_files(files, root=args.root, base=args.pr_base)
    if args.shard is not None:
        shard_index, shard_count = args.shard
        files = shard_files(files, shard_index, shard_count, root=args.root)
    for rel in files:
        print(rel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
