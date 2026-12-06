"""Which files can change what a CI test stage runs: the import closure of its tests."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Files that change what every stage installs or runs, besides imports.
FIXTURES_DIR = "tests/fixtures"
ENVIRONMENT_FILES = ("pyproject.toml", "uv.lock", "flake.nix", "flake.lock", "ci.yaml", "Makefile")
# The pipeline definitions under this folder are CI config too: a change to one can alter any stage.
CONFIG_DIR = ".tekton"
# Where each first-party package's modules live; any other module is a path from the repository root.
PACKAGE_ROOTS = {"mapgen": "src", "mapgen_trace": "packages/mapgen-trace/src"}


def makefile_tests(variable: str) -> list[str]:
    """The test paths a Makefile variable such as SIM_TESTS lists."""
    match = re.search(rf"^{variable} := (.*)$", (ROOT / "Makefile").read_text(), re.MULTILINE)
    assert match, variable
    return match.group(1).split()


def _module_file(module: str) -> Path | None:
    parts = module.split(".")
    root = PACKAGE_ROOTS.get(parts[0])
    base = ROOT.joinpath(root, *parts) if root else ROOT.joinpath(*parts)
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _imports(path: Path) -> set[str]:
    relative = path.relative_to(ROOT)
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
    return found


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


def covers(patterns: list[str], file: str) -> bool:
    """Whether a path pattern ('dir/**', '**/*.ext' or an exact file) matches the file."""
    for pattern in patterns:
        if pattern.endswith("/**") and file.startswith(pattern[:-2]):
            return True
        if pattern == file:
            return True
    return False


def stage_paths(stage: str) -> list[str]:
    """The `paths` list of a stage in ci.yaml (read without a YAML library)."""
    text = (ROOT / "ci.yaml").read_text()
    block = re.search(rf"^  {stage}:\n((?:    .*\n|\n)*)", text, re.MULTILINE)
    assert block, stage
    listing = re.search(r"^    paths:\n((?:      .*\n)*)", block.group(1), re.MULTILINE)
    assert listing, f"stage {stage} has no paths"
    return [
        re.sub(r"^\s*-\s*|\s*(#.*)?$", "", line).strip("\"'")
        for line in listing.group(1).splitlines()
        if line.strip().startswith("-")
    ]


def fixture_patterns(variable: str) -> list[str]:
    """`paths` globs for the fixture folders (and top-level fixture files) the tests of a Makefile variable name.

    A name counts when a test file in the closure writes it as a string literal or after `fixtures/`.
    """
    root = ROOT / FIXTURES_DIR
    texts = [
        (ROOT / f).read_text()
        for f in closure(makefile_tests(variable))
        if f.startswith("tests/") and f != "tests/conftest.py"
    ]
    found: list[str] = []
    for entry in sorted(root.iterdir()):
        name = re.escape(entry.name)
        pattern = re.compile(rf"[\"']{name}[\"']|fixtures/{name}\b")
        if any(pattern.search(text) for text in texts):
            found.append(f"{FIXTURES_DIR}/{entry.name}/**" if entry.is_dir() else f"{FIXTURES_DIR}/{entry.name}")
    return found


def required_files(variable: str) -> set[str]:
    """Every file whose change can alter what the tests of a Makefile variable do."""
    tests = makefile_tests(variable)
    wanted = closure(tests)
    wanted.update(ENVIRONMENT_FILES)
    wanted.update(str(p.relative_to(ROOT)) for p in (ROOT / CONFIG_DIR).rglob("*") if p.is_file())
    wanted.update(t for t in tests if (ROOT / t).is_file())
    # Data files the packages the tests import ship; the fixtures the tests read are listed by fixture_patterns.
    wanted.update(
        str(p.relative_to(ROOT))
        for name, root in PACKAGE_ROOTS.items()
        if f"{root}/{name}/__init__.py" in wanted
        for p in (ROOT / root / name).rglob("*")
        if p.is_file() and p.suffix not in {".py", ".pyc"} and "__pycache__" not in p.parts
    )
    return wanted


def compress(files: set[str]) -> list[str]:
    """A short `paths` list covering the files: a `dir/**` glob where the whole directory is in the set."""
    out: set[str] = set()
    directories = {str(Path(f).parent) for f in files}
    for directory in directories:
        everything = {
            str(p.relative_to(ROOT))
            for p in (ROOT / directory).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
        }
        if everything <= files:
            out.add(f"{directory}/**")
    out = {p for p in out if not any(o != p and p.startswith(o[:-2]) for o in out)}
    out.update(f for f in files if not covers(sorted(out), f))
    return sorted(out)


if __name__ == "__main__":
    import sys

    for stage, variable in (
        ("sim", "SIM_TESTS"),
        ("sim-2", "SIM_TESTS"),
        ("sim-3", "SIM_TESTS"),
        ("sim-4", "SIM_TESTS"),
        ("sim-slow", "SIM_SLOW_TESTS"),
        ("sim-slow-2", "SIM_SLOW_TESTS"),
        ("solve", "SOLVE_TESTS"),
    ):
        if stage in sys.argv[1:]:
            for pattern in sorted([*compress(required_files(variable)), *fixture_patterns(variable)]):
                print(f'      - "{pattern}"')
