"""Analyzers: each reads one corpus map and returns results that the framework
wraps in one JSON document.

An analyzer is a function decorated with `register`, which records its name,
schema version, one-line description and the corpus files it reads. The
framework hashes those files, calls the function and writes

    {"schema": {"name", "version"}, "map", "inputs": [{"file", "sha256"}], "results"}

through the shared serializer (`mapgen.analyze.output`). Coordinates in
results are Hammer units in the BSP's world frame.
"""

import hashlib
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from mapgen.analyze.output import dumps

_CHUNK = 1 << 20

# The corpus files an analyzer may read, by kind: the file name for a map.
INPUT_FILES: Mapping[str, Callable[[str], str]] = {
    "bsp": lambda map_name: f"{map_name}.bsp",
    "nav": lambda map_name: f"{map_name}.nav",
    "script": lambda map_name: f"{map_name}.txt",
    "overview": lambda map_name: "overview.txt",
}

# Analyzer and map names: they become output file and directory names.
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
_MAP_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


class AnalyzeError(Exception):
    """An analyzer can't run on this map (a missing input file, a bad name)."""


@dataclass(frozen=True)
class MapFiles:
    """The corpus files of one map that an analyzer declared it reads."""

    map_name: str
    paths: Mapping[str, Path]

    def path(self, kind: str) -> Path:
        """The file of this kind; only kinds the analyzer declared are present."""
        try:
            return self.paths[kind]
        except KeyError as error:
            raise AnalyzeError(f"input {kind!r} was not declared by this analyzer") from error


AnalyzerFunction = Callable[[MapFiles], Mapping[str, object]]


@dataclass(frozen=True)
class Analyzer:
    """A registered analyzer."""

    name: str
    version: int
    description: str
    inputs: tuple[str, ...]
    function: AnalyzerFunction


class Registry:
    """Analyzers by name."""

    def __init__(self) -> None:
        self._analyzers: dict[str, Analyzer] = {}

    def register(
        self, name: str, *, version: int, description: str, inputs: Sequence[str]
    ) -> Callable[[AnalyzerFunction], AnalyzerFunction]:
        """Decorator that adds an analyzer under name. Names are unique."""
        if not _NAME.fullmatch(name) or name == "all":
            raise ValueError(f"analyzer name {name!r}: lowercase letters, digits, '-' and '_', not 'all'")
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError(f"analyzer {name}: version must be a positive integer")
        if not description or "\n" in description:
            raise ValueError(f"analyzer {name}: description must be one line")
        unknown = sorted(set(inputs) - set(INPUT_FILES))
        if unknown or not inputs:
            raise ValueError(f"analyzer {name}: inputs must be some of {sorted(INPUT_FILES)}, got {list(inputs)}")
        if name in self._analyzers:
            raise ValueError(f"analyzer {name} is already registered")

        def decorate(function: AnalyzerFunction) -> AnalyzerFunction:
            self._analyzers[name] = Analyzer(name, version, description, tuple(sorted(set(inputs))), function)
            return function

        return decorate

    def __getitem__(self, name: str) -> Analyzer:
        return self._analyzers[name]

    def __contains__(self, name: object) -> bool:
        return name in self._analyzers

    def __iter__(self) -> Iterator[Analyzer]:
        """Every analyzer, sorted by name."""
        return iter(sorted(self._analyzers.values(), key=lambda analyzer: analyzer.name))

    def names(self) -> list[str]:
        return [analyzer.name for analyzer in self]


REGISTRY = Registry()
register = REGISTRY.register


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def check_map_name(map_name: str) -> None:
    """Map names become directory names: refuse anything that could leave one."""
    if not _MAP_NAME.fullmatch(map_name):
        raise AnalyzeError(f"map name {map_name!r}: only letters, digits, '-' and '_'")


def analyze(analyzer: Analyzer, corpus: Path, map_name: str) -> dict[str, object]:
    """Runs analyzer on one corpus map and returns its document."""
    check_map_name(map_name)
    paths: dict[str, Path] = {}
    inputs = []
    for kind in analyzer.inputs:
        file_name = INPUT_FILES[kind](map_name)
        path = corpus / map_name / file_name
        if not path.is_file():
            raise AnalyzeError(f"{analyzer.name}: {map_name} has no {file_name}")
        paths[kind] = path
        inputs.append({"file": f"{map_name}/{file_name}", "sha256": _sha256(path)})
    results = analyzer.function(MapFiles(map_name, paths))
    return {
        "schema": {"name": analyzer.name, "version": analyzer.version},
        "map": map_name,
        "inputs": sorted(inputs, key=lambda entry: entry["file"]),
        "results": dict(results),
    }


def write(analyzer: Analyzer, corpus: Path, map_name: str, out: Path) -> Path:
    """Runs analyzer on one map and writes `<out>/<map>/<analyzer>.json`."""
    data = dumps(analyze(analyzer, corpus, map_name))
    target = out / map_name / f"{analyzer.name}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target


def registered() -> Registry:
    """The registry with every analyzer module of this package imported.

    The modules register themselves on import; add each new one here."""
    import mapgen.analyze.entities  # noqa: PLC0415
    import mapgen.analyze.limits  # noqa: F401, PLC0415

    return REGISTRY
