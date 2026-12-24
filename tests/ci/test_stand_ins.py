"""A test that puts a function of its own in the place of one of `src` takes every keyword that `src` passes to it. A
new argument then fails here, in the quick run, and not only in the daily run that plays the test."""

from __future__ import annotations

import ast
import functools
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parents[2]
_Function = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), str(path))


@functools.cache
def _module(name: str) -> ast.Module | None:
    base = ROOT / "src" / Path(*name.split("."))
    for path in (base.with_suffix(".py"), base / "__init__.py"):
        if path.is_file():
            return _tree(path)
    return None


def _name(path: Path) -> str:
    return ".".join(path.relative_to(ROOT / "src").with_suffix("").parts).removesuffix(".__init__")


@functools.cache
def _all_definitions() -> dict[str, dict[str, str]]:
    """For each module of `src`, the functions that it defines or imports from `src`, by name: the module that defines
    each."""
    found: dict[str, dict[str, str]] = {}
    imports: list[tuple[str, str, str, str]] = []
    for path in (ROOT / "src" / "mapgen").rglob("*.py"):
        module = _name(path)
        own = found[module] = {}
        for node in _tree(path).body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                own[node.name] = module
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("mapgen"):
                imports += [(module, node.module, a.name, a.asname or a.name) for a in node.names]
    # An import of an import: go round until nothing more is found.
    before = -1
    while before != (now := sum(map(len, found.values()))):
        before = now
        for module, source, name, held in imports:
            if name in found.get(source, {}):
                found[module][held] = found[source][name]
    return found


def _definitions(module: str) -> dict[str, str]:
    return _all_definitions().get(module, {})


@functools.cache
def _passed() -> dict[tuple[str, str], set[str]]:
    """For each function of `src`, by (module, name), the keywords of the calls of it in `src`."""
    passed: dict[tuple[str, str], set[str]] = {}
    for path in (ROOT / "src" / "mapgen").rglob("*.py"):
        module = _name(path)
        tree = _tree(path)
        aliases = _aliases(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func, target = node.func, None
            if isinstance(func, ast.Name):
                source = _definitions(module).get(func.id)
                target = (source, func.id) if source else None
            elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id in aliases:
                source = _definitions(aliases[func.value.id]).get(func.attr)
                target = (source, func.attr) if source else None
            if target:
                passed.setdefault(target, set()).update(k.arg for k in node.keywords if k.arg)
    return passed


def _aliases(tree: ast.Module) -> dict[str, str]:
    """The names under which `tree` holds a module of `src`."""
    found: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("mapgen"):
            for alias in node.names:
                if _module(f"{node.module}.{alias.name}"):
                    found[alias.asname or alias.name] = f"{node.module}.{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname and alias.name.startswith("mapgen"):
                    found[alias.asname] = alias.name
    return found


def _missing(stand_in: _Function, keywords: set[str]) -> set[str]:
    args = stand_in.args
    if args.kwarg:
        return set()
    return keywords - {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}


def _local(tree: ast.Module, name: str, use: ast.Call) -> _Function | None:
    """The function `name` that `use` means: the last one defined above it in the functions around it or the module."""
    around = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and use in ast.walk(f)]
    for scope in (*reversed(around), tree):
        above = [
            n
            for n in ast.walk(scope)
            if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name == name and n.lineno < use.lineno
        ]
        if above:
            return max(above, key=lambda n: n.lineno)
    return None


def _stand_ins(path: Path) -> list[str]:
    tree = _tree(path)
    aliases = _aliases(tree)
    found = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "setattr"):
            continue
        if len(node.args) != 3 or not isinstance(node.args[1], ast.Constant):
            continue
        holder, new, name = node.args[0], node.args[2], str(node.args[1].value)
        if not (isinstance(holder, ast.Name) and holder.id in aliases):
            continue
        stand_in: _Function | None = new if isinstance(new, ast.Lambda) else None
        if isinstance(new, ast.Name):
            stand_in = _local(tree, new.id, node)
        source = _definitions(aliases[holder.id]).get(name)
        if stand_in is None or source is None:
            continue
        missing = _missing(stand_in, _passed().get((source, name), set()))
        if missing:
            where = f"{path.relative_to(ROOT)}:{node.lineno}"
            found.append(f"{where}: the stand-in for {source}.{name} does not take {sorted(missing)}")
    return found


def test_every_stand_in_takes_the_keywords_that_src_passes() -> None:
    assert [problem for path in sorted((ROOT / "tests").rglob("*.py")) for problem in _stand_ins(path)] == []


def test_a_stand_in_that_misses_a_keyword_is_seen() -> None:
    lambda_of = lambda text: ast.parse(text, mode="eval").body  # noqa: E731
    assert _missing(lambda_of("lambda folder, *, exported=False: 0"), {"exported", "plants"}) == {"plants"}
    assert _missing(lambda_of("lambda folder, **more: 0"), {"plants"}) == set()
    assert "plants" in _passed()["mapgen.sim.regions", "shared_sources"]
