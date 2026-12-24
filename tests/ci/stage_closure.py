"""The graph of the tests: which Python files a test pulls in, directly or not.

A test pulls in what it imports. It can also load a file by its path, start one as a program, or run code it holds as
text, so a string in a file under tests/ counts too when it names a Python file or a module of the repository, or
holds an import. (Docstrings don't count.) That can name a file the test never runs, which only makes it run more often.
"""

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
def _shards_in(checkout: Path) -> tuple[tuple[str, ...], ...]:
    """The sim shards, worked out once: the selector asks for them once per test file and stage."""
    return tuple(tuple(files) for files in sim_groups.shard(checkout))


def makefile_tests(variable: str) -> list[str]:
    """The test paths a Makefile variable such as SIM_TESTS lists; a sharded `SIM_<n>_TESTS` comes from `sim_groups`."""
    sharded = re.fullmatch(r"SIM_(\d+)_TESTS", variable)
    if sharded:
        number = int(sharded.group(1))
        if not 1 <= number <= sim_groups.GROUPS:
            raise ValueError(f"sim group {number} is not between 1 and {sim_groups.GROUPS}")
        return list(_shards_in(ROOT)[number - 1])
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


# A Python file, a module of the repository, and an import statement, inside a string of a test.
_FILE_IN_TEXT = re.compile(r"[\w./-]*\w\.py\b")
_MODULE_IN_TEXT = re.compile(r"\b(?:mapgen|mapgen_trace|tests|scripts)(?:\.\w+)+")
_IMPORT_IN_TEXT = re.compile(r"\bfrom\s+([\w.]+)\s+import\s+\(?([\w ,]+)")
# Every folder can have these, so the bare name says nothing.
_COMMON_NAMES = ("__init__.py", "conftest.py")


@functools.cache
def _python_files(checkout: Path) -> dict[str, tuple[Path, ...]]:
    """The Python files a test may name, by file name: all but the tests."""
    found: dict[str, list[Path]] = {}
    for folder in ("src", "packages", "scripts", "tests", ".tekton", "images"):
        for path in sorted((checkout / folder).rglob("*.py")):
            if "__pycache__" not in path.parts and not path.name.startswith("test_"):
                found.setdefault(path.name, []).append(path)
    return {name: tuple(paths) for name, paths in found.items()}


def _is_lookup(node: ast.AST) -> bool:
    """`sys.modules.get("...")`: it asks whether a module is loaded, and loads nothing."""
    return isinstance(node, ast.Call) and ast.unparse(node.func) == "sys.modules.get"


def strings(path: Path) -> tuple[str, ...]:
    """The strings of a Python file that can name what it loads: no docstrings and no lookups of a loaded module.
    Every test has the conftest files, so there a text with a space in it (a message that points to a page) is left out
    too."""
    stat = path.stat()
    return _parsed_strings(ROOT, path, stat.st_mtime_ns, stat.st_size)


@functools.cache
def _parsed_strings(checkout: Path, path: Path, mtime_ns: int, size: int) -> tuple[str, ...]:
    found: list[str] = []
    todo: list[ast.AST] = [ast.parse(path.read_text())]
    while todo:
        node = todo.pop()
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            found.append(node.value)
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)) or _is_lookup(node):
            continue
        todo.extend(ast.iter_child_nodes(node))
    if path.name == "conftest.py":
        found = [text for text in found if not re.search(r"\s", text)]
    return tuple(found)


def folder_names(path: Path) -> frozenset[str]:
    """The strings of a Python file as folder names: `ROOT / "images" / "builder"` names `images/builder`, and neither
    `images` nor `builder` alone."""
    stat = path.stat()
    return _parsed_folder_names(ROOT, path, stat.st_mtime_ns, stat.st_size)


@functools.cache
def _parsed_folder_names(checkout: Path, path: Path, mtime_ns: int, size: int) -> frozenset[str]:
    found: set[str] = set()
    todo: list[ast.AST] = [ast.parse(path.read_text())]
    while todo:
        node = todo.pop()
        parts: list[str] = []
        while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and isinstance(node.right, ast.Constant):
            parts.insert(0, str(node.right.value).strip("/"))
            node = node.left
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            parts.insert(0, node.value.strip("/"))
        if parts:
            found.add("/".join(parts))
        todo.extend(ast.iter_child_nodes(node))
    return frozenset(found)


def _named(path: Path) -> list[Path]:
    """The Python files that the strings of a file under tests/ name."""
    stat = path.stat()
    return list(_parsed_names(ROOT, path, stat.st_mtime_ns, stat.st_size))


@functools.cache
def _parsed_names(checkout: Path, path: Path, mtime_ns: int, size: int) -> tuple[Path, ...]:
    found: set[Path] = set()
    for text in _parsed_strings(checkout, path, mtime_ns, size):
        for name in _FILE_IN_TEXT.findall(text):
            base = name.rpartition("/")[2]
            if "/" in name and (checkout / name).is_file():
                found.add(checkout / name)
            elif base not in _COMMON_NAMES:
                found.update(_python_files(checkout).get(base, ()))
        modules = _MODULE_IN_TEXT.findall(text)
        for module, names in _IMPORT_IN_TEXT.findall(text):
            modules += [module, *(f"{module}.{name.split()[0]}" for name in names.split(",") if name.strip())]
        for module in modules:
            found.update(_module_files(module))
    # A named test is an example or an entry of a list, not a file that this one runs.
    return tuple(sorted(f for f in found if not f.name.startswith("test_") and f != path))


def _module_files(module: str) -> list[Path]:
    """The files that importing a module runs: its own and the `__init__` of each parent package."""
    parts = module.split(".")
    return [f for end in range(1, len(parts) + 1) if (f := _module_file(".".join(parts[:end])))]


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
    """The files one file pulls in directly: its imports, their parent packages, its conftest files and packages, and,
    for a file under tests/, the files that its strings name. A script also finds the modules beside it."""
    found: list[Path] = []
    folder = path.relative_to(ROOT).parts[0]
    for module in _imports(path):
        found += _module_files(module)
        beside = path.parent / f"{module.split('.')[0]}.py"
        if folder == "scripts" and beside.is_file():
            found.append(beside)
    for parent in path.parents:
        if parent == ROOT:
            break
        found += [f for name in ("conftest.py", "__init__.py") if (f := parent / name).is_file() and f != path]
    if folder == "tests":
        found += _named(path)
    return found
