"""The import graph of the tests: which files a test pulls in, directly or not."""

import ast
import functools
import re
from pathlib import Path

from tests.ci import sim_groups

ROOT = Path(__file__).resolve().parents[2]

# Files that change what every stage installs or runs, besides imports.
ENVIRONMENT_FILES = ("pyproject.toml", "uv.lock", "flake.nix", "flake.lock", "ci.yaml", "Makefile")
# The pipeline definitions under this folder are CI config too: a change to one can alter any stage.
CONFIG_DIR = ".tekton"
# Where each first-party package's modules live; any other module is a path from the repository root.
PACKAGE_ROOTS = {"mapgen": "src", "mapgen_trace": "packages/mapgen-trace/src"}


@functools.cache
def _shards() -> tuple[tuple[str, ...], ...]:
    """The sim shards, worked out once: the selector asks for them once per test file and stage."""
    return tuple(tuple(files) for files in sim_groups.shard(ROOT))


def makefile_tests(variable: str) -> list[str]:
    """The test paths a Makefile variable such as SIM_TESTS lists; a sharded `SIM_<n>_TESTS` comes from `sim_groups`."""
    sharded = re.fullmatch(r"SIM_(\d+)_TESTS", variable)
    if sharded:
        number = int(sharded.group(1))
        if not 1 <= number <= sim_groups.GROUPS:
            raise ValueError(f"sim group {number} is not between 1 and {sim_groups.GROUPS}")
        return list(_shards()[number - 1])
    return list(_makefile_list(ROOT, variable))


@functools.cache
def _makefile_list(root: Path, variable: str) -> tuple[str, ...]:
    matches = re.findall(rf"^{variable} (?::=|\+=)[ \t]*(.*)$", (root / "Makefile").read_text(), re.MULTILINE)
    assert matches, variable
    return tuple(path for line in matches for path in line.split())


def _module_file(module: str) -> Path | None:
    return _module_file_in(ROOT, module)


# The selector asks for the same modules and files thousands of times per run, so their answers are kept
# per checkout (ROOT) and, for a file's imports, per version of the file (its mtime and size).
@functools.cache
def _module_file_in(checkout: Path, module: str) -> Path | None:
    parts = module.split(".")
    root = PACKAGE_ROOTS.get(parts[0])
    base = checkout.joinpath(root, *parts) if root else checkout.joinpath(*parts)
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _imports(path: Path) -> frozenset[str]:
    stat = path.stat()
    return _parsed_imports(ROOT, path, stat.st_mtime_ns, stat.st_size)


@functools.cache
def _parsed_imports(checkout: Path, path: Path, mtime_ns: int, size: int) -> frozenset[str]:
    relative = path.relative_to(checkout)
    roots = [Path(root).parts for root in PACKAGE_ROOTS.values()]
    skip = next((len(root) for root in roots if relative.parts[: len(root)] == root), 0)
    package = relative.parts[skip:-1]
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = list(package[: len(package) - node.level + 1])
                name = ".".join(base + ([node.module] if node.module else []))
            else:
                name = node.module or ""
            found.add(name)
            found.update(f"{name}.{alias.name}" for alias in node.names)
    return frozenset(found)


def closure(test_paths: list[str]) -> set[str]:
    """Repository-relative files the given tests import, directly or not, plus the tests and their conftest files."""
    todo: list[Path] = []
    for entry in test_paths:
        target = ROOT / entry
        todo.extend(sorted(target.rglob("*.py")) if target.is_dir() else [target])
    todo.append(ROOT / "tests" / "conftest.py")
    seen: set[Path] = set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        todo.extend(dependencies(path))
    return {str(path.relative_to(ROOT)) for path in seen}


def dependencies(path: Path) -> list[Path]:
    """The files one file pulls in directly: its imports, their parent packages and its conftest files."""
    found: list[Path] = []
    for module in _imports(path):
        parts = module.split(".")
        # Importing a module also runs the __init__ of each parent package.
        for end in range(1, len(parts) + 1):
            file = _module_file(".".join(parts[:end]))
            if file:
                found.append(file)
    for parent in path.parents:
        if parent == ROOT:
            break
        conftest = parent / "conftest.py"
        if conftest.is_file():
            found.append(conftest)
    return found
