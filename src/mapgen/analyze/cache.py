"""The analyzer output cache.

An analyzer's output can only change when its input files, its code, its schema
version or its used analyzers' outputs change, so each document is stored under
a key made from exactly those. A changed input gives a new key; nothing is ever
overwritten, so a hit is never stale. Entries live outside the repository
(default `~/.cache/mapgen`, `MAPGEN_CACHE_DIR` overrides).

The code part of a key hashes the analyzer's module and every `mapgen` module it
imports, directly or not (including the packages' `__init__` files). Imports made
inside the `registered` function are skipped: it imports every analyzer and
would tie each key to all of them.
"""

import ast
import functools
import hashlib
import json
import os
from collections.abc import Iterator, Mapping
from pathlib import Path

import mapgen
from mapgen.atomic import write_bytes_atomic
from mapgen.hashing import file_sha256

CACHE_DIR_ENV = "MAPGEN_CACHE_DIR"
NO_CACHE_ENV = "MAPGEN_NO_CACHE"

_PACKAGE_ROOT = Path(mapgen.__file__).resolve().parent
_REGISTRATION_FUNCTION = "registered"

# Parsed imports per source file, valid while its size and mtime are unchanged.
_imports_seen: dict[Path, tuple[tuple[int, int], tuple[str, ...]]] = {}


def default_cache_dir() -> Path:
    """The cache directory: `MAPGEN_CACHE_DIR`, else `$XDG_CACHE_HOME/mapgen`, else `~/.cache/mapgen`."""
    explicit = os.environ.get(CACHE_DIR_ENV)
    if explicit:
        return Path(explicit)
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "mapgen"


def cache_from_environment(no_cache: bool) -> Path | None:
    """The cache directory to use, or None when `--no-cache` or `MAPGEN_NO_CACHE=1` turns it off."""
    if no_cache or os.environ.get(NO_CACHE_ENV, "") not in ("", "0"):
        return None
    return default_cache_dir()


def _entry(cache: Path, key: str) -> Path:
    return cache / key[:2] / f"{key}.json"


def load(cache: Path, key: str) -> bytes | None:
    """The stored document for this key, or None."""
    try:
        return _entry(cache, key).read_bytes()
    except OSError:
        return None


def store(cache: Path, key: str, data: bytes) -> None:
    """Stores a document. The write is atomic, so parallel workers never see half a file."""
    target = _entry(cache, key)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        write_bytes_atomic(target, data)
    except OSError:
        # A cache that can't be written only costs time on the next run.
        return


class _ImportCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name != _REGISTRATION_FUNCTION:
            self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        self.names.update(alias.name for alias in node.names if alias.name.split(".")[0] == "mapgen")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level or node.module is None or node.module.split(".")[0] != "mapgen":
            return
        self.names.add(node.module)
        self.names.update(f"{node.module}.{alias.name}" for alias in node.names)


def _module_file(name: str) -> Path | None:
    return _module_file_under(_PACKAGE_ROOT, name)


# Kept for the process: every key walks the same few hundred modules, and looking each one up on disk
# again made one key cost about a second.
@functools.cache
def _module_file_under(package_root: Path, name: str) -> Path | None:
    parts = name.split(".")[1:]
    if not parts:
        return package_root / "__init__.py"
    relative = Path(*parts)
    for candidate in (package_root / relative.with_suffix(".py"), package_root / relative / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _imports(path: Path) -> tuple[str, ...]:
    status = path.stat()
    stamp = (status.st_size, status.st_mtime_ns)
    seen = _imports_seen.get(path)
    if seen is not None and seen[0] == stamp:
        return seen[1]
    collector = _ImportCollector()
    collector.visit(ast.parse(path.read_bytes()))
    names = tuple(sorted(collector.names))
    _imports_seen[path] = (stamp, names)
    return names


def _with_parents(name: str) -> Iterator[str]:
    parts = name.split(".")
    for end in range(1, len(parts) + 1):
        yield ".".join(parts[:end])


def code_hash(module_file: Path) -> str:
    """Hash of a module's source and of every `mapgen` module it imports, transitively."""
    sources: dict[str, Path] = {str(module_file): module_file}
    pending = [module_file]
    while pending:
        current = pending.pop()
        for imported in _imports(current):
            for name in _with_parents(imported):
                path = _module_file(name)
                if path is not None and str(path) not in sources:
                    sources[str(path)] = path
                    pending.append(path)
    digest = hashlib.sha256()
    for path in sorted(sources.values(), key=_label):
        digest.update(_label(path).encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(file_sha256(path)))
    return digest.hexdigest()


def _label(path: Path) -> str:
    try:
        return path.relative_to(_PACKAGE_ROOT).as_posix()
    except ValueError:
        return f"external/{path.name}"


def make_key(parts: Mapping[str, object]) -> str:
    """The sha256 of the key parts, serialized with sorted keys."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
