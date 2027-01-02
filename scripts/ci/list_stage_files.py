#!/usr/bin/env python3
"""Emit explicit pytest file lists for collapsed CI stages.

Prevents pytest from importing hundreds of ``slow_bench`` test files only to
deselect them by marker during collection.
"""

from __future__ import annotations

import argparse
import ast
import functools
import json
import math
import os
import subprocess
from collections import deque
from collections.abc import Iterable, Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JIT_SMOKE_LIST = Path("tests/ci/jit_smoke_files.txt")
SLOW_BENCH_LIST = Path("tests/ci/slow_bench_files.txt")
PAUSED_LIST = Path("tests/paused_model_tests.txt")
FILE_SECONDS_PATH = Path("tests/ci/file_seconds.json")
SIM_TEST_DIR = Path("tests/sim")
DEFAULT_FILE_SECONDS = 1.0
UNMEASURED_SECONDS_PER_TEST = 2.0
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
# High-fanout hub and top-level orchestrator modules across which PR reverse-import
# scoping stops transitive expansion when reached indirectly. Direct edits to these
# modules still run all of their direct test importers.
_FANOUT_BARRIER_MODULES: frozenset[str] = frozenset(
    {
        "src/mapgen/build/core_players.py",
        "src/mapgen/build/core_policy.py",
        "src/mapgen/cli.py",
        "src/mapgen/sim/core/adapters.py",
        "src/mapgen/sim/core/calibrator.py",
        "src/mapgen/sim/core/checkpoint.py",
        "src/mapgen/sim/core/exams.py",
        "src/mapgen/sim/core/hierarchy.py",
        "src/mapgen/sim/core/map_bridge.py",
        "src/mapgen/sim/core/scripted_policy.py",
        "src/mapgen/sim/core/state.py",
        "src/mapgen/sim/core/step.py",
        "src/mapgen/sim/core/train_runner.py",
        "src/mapgen/sim/core_replays.py",
        "src/mapgen/sim/livematch.py",
        "src/mapgen/sim/rl_trainer_core.py",
    }
)
# Any source module with at least this many direct reverse importers also acts as a
# transitive fanout barrier on PRs, preventing future hubs from pulling in the full suite.
_FANOUT_BARRIER_DEGREE = 10
# Maximum reverse-import traversal depth for PR scoping (depth 1 = direct importers,
# depth 2 = importers of non-barrier helper modules).
_MAX_TRANSITIVE_DEPTH = 2
# Fast core smoke tests always included when any module under src/mapgen/sim/core/ changes.
_CORE_SMOKE_FILES: tuple[str, ...] = (
    "tests/sim/test_core_players.py",
    "tests/sim/test_core_policy_load.py",
    "tests/sim/test_core_state.py",
    "tests/sim/test_core_step.py",
)
# Source-scanning tests that inspect src/mapgen/sim/ as text rather than importing every module.
_SIM_TEXT_SCAN_FILES: tuple[str, ...] = ("tests/sim/test_ray_words.py",)
# CI guard tests passed via --extra in sim-unit that must run whenever core sim modules or
# sim tests change so movement-fanout and sharding regressions are caught on PRs.
_SIM_CI_GUARD_FILES: tuple[str, ...] = ("tests/ci/test_sim_groups.py",)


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


def _estimate_unmeasured_seconds(root: Path, rel: str) -> float:
    """Estimate duration for a test file absent from ``file_seconds.json`` from its test count."""
    path = root / rel
    if not path.is_file():
        return DEFAULT_FILE_SECONDS
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return DEFAULT_FILE_SECONDS
    test_count = sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
    )
    if test_count <= 0:
        return DEFAULT_FILE_SECONDS
    return max(DEFAULT_FILE_SECONDS, test_count * UNMEASURED_SECONDS_PER_TEST)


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
    ``tests/ci/file_seconds.json`` (falling back to a test-count estimate for
    unmeasured files, breaking ties by POSIX path) and assigned to the currently
    least-loaded shard (breaking ties by shard length, then shard index). The
    returned list for ``shard_index`` is sorted by path.
    """
    if shard_count < 1 or not (0 <= shard_index < shard_count):
        raise ValueError(f"invalid shard {shard_index}/{shard_count}")
    unique = sorted({Path(rel).as_posix() for rel in files})
    if shard_count == 1:
        return unique

    timings = _read_file_seconds(root / FILE_SECONDS_PATH) if file_seconds is None else file_seconds

    measured: list[tuple[str, float]] = []
    unmeasured: list[tuple[str, float]] = []
    for rel in unique:
        raw = timings.get(rel)
        if raw is not None and math.isfinite(raw) and raw >= 0:
            measured.append((rel, float(raw)))
        else:
            unmeasured.append((rel, _estimate_unmeasured_seconds(root, rel)))

    ordered = [
        *sorted(measured, key=lambda item: (-item[1], item[0])),
        *sorted(unmeasured, key=lambda item: (-item[1], item[0])),
    ]
    loads = [0.0] * shard_count
    buckets: list[list[str]] = [[] for _ in range(shard_count)]
    for rel, weight in ordered:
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


def _resolve_import_from_module(pkg_mod: str, node: ast.ImportFrom, *, is_package: bool) -> str:
    """Resolve an ``ast.ImportFrom`` module name, including relative imports."""
    if node.level == 0:
        return node.module or ""
    parts = pkg_mod.split(".")
    if not is_package:
        parts = parts[:-1]
    if node.level > 1:
        parts = parts[: -(node.level - 1)]
    if node.module:
        parts.append(node.module)
    return ".".join(p for p in parts if p)


@functools.lru_cache(maxsize=4)
def _build_reverse_import_graph_cached(root: Path) -> dict[str, frozenset[str]]:
    """Build and cache the direct module reverse-import graph for resolved ``root``."""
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

    reexports: dict[tuple[str, str], str] = {}
    for rel, pkg_mod in file_to_mod.items():
        if not rel.endswith("/__init__.py"):
            continue
        try:
            tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            mod_name = _resolve_import_from_module(pkg_mod, node, is_package=True)
            target = mod_to_file.get(mod_name)
            if target is not None and not target.endswith("/__init__.py"):
                for alias in node.names:
                    if alias.name != "*":
                        reexports[(pkg_mod, alias.asname or alias.name)] = target

    rev: dict[str, set[str]] = {}
    for rel, cur_mod in file_to_mod.items():
        if rel.endswith("/__init__.py"):
            continue
        try:
            tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        targets: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = mod_to_file.get(alias.name)
                    if target is not None and not target.endswith("/__init__.py"):
                        targets.add(target)
            elif isinstance(node, ast.ImportFrom):
                mod_name = _resolve_import_from_module(cur_mod, node, is_package=False)
                if not mod_name:
                    continue
                target = mod_to_file.get(mod_name)
                if target is not None and not target.endswith("/__init__.py"):
                    targets.add(target)
                for alias in node.names:
                    sub_target = mod_to_file.get(f"{mod_name}.{alias.name}")
                    if sub_target is not None and not sub_target.endswith("/__init__.py"):
                        targets.add(sub_target)
                    reexported = reexports.get((mod_name, alias.name))
                    if reexported is not None:
                        targets.add(reexported)
        for target in targets:
            rev.setdefault(target, set()).add(rel)
    return {k: frozenset(v) for k, v in rev.items()}


def _build_reverse_import_graph(root: Path) -> dict[str, set[str]]:
    """Build a direct module reverse-import graph without ``__init__.py`` sibling fanout.

    Resolves symbol-level re-exports declared in ``__init__.py`` files directly to
    their defining submodule so ``from mapgen.sim.core import scripted_sim_action``
    links straight to ``scripted_policy.py`` without pulling in unrelated siblings.
    """
    return {k: set(v) for k, v in _build_reverse_import_graph_cached(root.resolve()).items()}


def filter_pr_affected_files(
    files: Iterable[str],
    *,
    root: Path = ROOT,
    base: str,
    changed: Iterable[str] | None = None,
) -> list[str]:
    """Keep stage test files changed directly or importing a changed module, bounded by hubs.

    Traverses the reverse-import graph up to ``_MAX_TRANSITIVE_DEPTH`` hops, stopping
    transitive expansion across high-fanout hub/orchestrator modules
    (``_FANOUT_BARRIER_MODULES`` or modules with ``>= _FANOUT_BARRIER_DEGREE`` direct
    reverse importers). Directly edited hub modules still run all of their direct
    test importers, and any change under ``src/mapgen/sim/core/`` always includes the
    fast core smoke tests.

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
    visited = set(changed_set)
    queue: deque[tuple[str, int]] = deque((c, 0) for c in changed_set)
    while queue:
        cur, depth = queue.popleft()
        for dep in rev.get(cur, ()):
            affected.add(dep)
            if dep in visited or not dep.startswith("src/"):
                continue
            if depth + 1 >= _MAX_TRANSITIVE_DEPTH:
                continue
            if dep in _FANOUT_BARRIER_MODULES or len(rev.get(dep, ())) >= _FANOUT_BARRIER_DEGREE:
                continue
            visited.add(dep)
            queue.append((dep, depth + 1))

    if any(c.startswith("src/mapgen/sim/core/") for c in changed_set):
        affected.update(_CORE_SMOKE_FILES)
    if any(c.startswith(("src/mapgen/sim/core/", "tests/sim/")) for c in changed_set):
        affected.update(_SIM_CI_GUARD_FILES)
    if any(c.startswith("src/mapgen/sim/") for c in changed_set):
        affected.update(_SIM_TEXT_SCAN_FILES)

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
