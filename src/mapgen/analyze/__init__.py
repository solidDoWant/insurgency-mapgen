"""Analyzers: each reads one corpus map and returns results that the framework
wraps in one JSON document.

An analyzer is a function decorated with `register`, which records its name,
schema version, one-line description, the corpus files it reads and the other
analyzers whose output it uses. The framework hashes the files, gets the used
analyzers' output for the same map, calls the function and writes

    {"schema": {"name", "version"}, "map",
     "inputs": [{"file", "sha256"}, ..., {"analyzer", "version", "sha256"}, ...],
     "results"}

through the shared serializer (`mapgen.analyze.output`). Coordinates in
results are Hammer units in the BSP's world frame.
"""

import hashlib
import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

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
    """The corpus files of one map that an analyzer declared it reads, and the
    results of the analyzers it declared it uses."""

    map_name: str
    paths: Mapping[str, Path]
    outputs: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    # The corpus directory that holds the static props' ``models/`` tree, or
    # None when the corpus has none (props are then left out of collision).
    models_root: Path | None = None

    def path(self, kind: str) -> Path:
        """The file of this kind; only kinds the analyzer declared are present."""
        try:
            return self.paths[kind]
        except KeyError as error:
            raise AnalyzeError(f"input {kind!r} was not declared by this analyzer") from error

    def output(self, analyzer: str) -> Mapping[str, object]:
        """The `results` of a used analyzer on this map, as read back from its JSON."""
        try:
            return self.outputs[analyzer]
        except KeyError as error:
            raise AnalyzeError(f"analyzer {analyzer!r} was not declared as used by this analyzer") from error


AnalyzerFunction = Callable[[MapFiles], Mapping[str, object]]


@dataclass(frozen=True)
class Analyzer:
    """A registered analyzer."""

    name: str
    version: int
    description: str
    inputs: tuple[str, ...]
    function: AnalyzerFunction
    uses: tuple[str, ...] = ()


class Registry:
    """Analyzers by name."""

    def __init__(self) -> None:
        self._analyzers: dict[str, Analyzer] = {}

    def register(
        self,
        name: str,
        *,
        version: int,
        description: str,
        inputs: Sequence[str],
        uses: Sequence[str] = (),
    ) -> Callable[[AnalyzerFunction], AnalyzerFunction]:
        """Decorator that adds an analyzer under name. Names are unique.

        `uses` names other analyzers whose output this one reads; `check`
        confirms they exist and form no cycle once every analyzer is registered."""
        if not _NAME.fullmatch(name) or name == "all":
            raise ValueError(f"analyzer name {name!r}: lowercase letters, digits, '-' and '_', not 'all'")
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError(f"analyzer {name}: version must be a positive integer")
        if not description or "\n" in description:
            raise ValueError(f"analyzer {name}: description must be one line")
        unknown = sorted(set(inputs) - set(INPUT_FILES))
        if unknown or not inputs:
            raise ValueError(f"analyzer {name}: inputs must be some of {sorted(INPUT_FILES)}, got {list(inputs)}")
        if isinstance(uses, str):
            raise ValueError(f"analyzer {name}: uses must be a list of analyzer names")
        if name in self._analyzers:
            raise ValueError(f"analyzer {name} is already registered")

        def decorate(function: AnalyzerFunction) -> AnalyzerFunction:
            self._analyzers[name] = Analyzer(
                name, version, description, tuple(sorted(set(inputs))), function, tuple(sorted(set(uses)))
            )
            return function

        return decorate

    def check(self) -> None:
        """Fails when an analyzer uses an unknown analyzer or the uses form a cycle."""
        graph: nx.DiGraph[str] = nx.DiGraph()
        for analyzer in self:
            graph.add_node(analyzer.name)
            for used in analyzer.uses:
                if used not in self._analyzers:
                    raise ValueError(f"analyzer {analyzer.name} uses unknown analyzer {used!r}")
                graph.add_edge(analyzer.name, used)
        try:
            edges = nx.find_cycle(graph)
        except nx.NetworkXNoCycle:
            return
        # Start the reported cycle at its smallest name so the message is stable.
        names = [str(edge[0]) for edge in edges]
        first = names.index(min(names))
        names = names[first:] + names[:first]
        raise ValueError(f"analyzer dependency cycle: {' -> '.join([*names, names[0]])}")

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


def _input_order(entry: Mapping[str, object]) -> tuple[int, str]:
    """Files first, by path; then used analyzers, by name."""
    if "file" in entry:
        return (0, str(entry["file"]))
    return (1, str(entry["analyzer"]))


class _MapRun:
    """Runs analyzers on one map, each at most once, giving each the output of
    the analyzers it uses. With `out`, a used analyzer's JSON already there is
    read when its schema, map and inputs are what a run would record now;
    otherwise the used analyzer runs and its JSON is written there."""

    def __init__(self, registry: Registry, corpus: Path, map_name: str, nav: Path | None, out: Path | None) -> None:
        check_map_name(map_name)
        registry.check()
        self.registry = registry
        self.corpus = corpus
        self.map_name = map_name
        self.nav = nav
        self.out = out
        self.documents: dict[str, bytes] = {}

    def target(self, analyzer: Analyzer) -> Path:
        assert self.out is not None
        return self.out / self.map_name / f"{analyzer.name}.json"

    def _files(self, analyzer: Analyzer) -> tuple[dict[str, Path], list[dict[str, object]]]:
        paths: dict[str, Path] = {}
        inputs: list[dict[str, object]] = []
        for kind in analyzer.inputs:
            if kind == "nav" and self.nav is not None:
                path = self.nav
                record = path.name
            else:
                file_name = INPUT_FILES[kind](self.map_name)
                path = self.corpus / self.map_name / file_name
                record = f"{self.map_name}/{file_name}"
            if not path.is_file():
                raise AnalyzeError(f"{analyzer.name}: {self.map_name} has no {path.name} at {path.parent}")
            paths[kind] = path
            inputs.append({"file": record, "sha256": _sha256(path)})
        return paths, inputs

    def _current(self, analyzer: Analyzer, inputs: list[dict[str, object]]) -> bytes | None:
        if self.out is None:
            return None
        target = self.target(analyzer)
        if not target.is_file():
            return None
        data = target.read_bytes()
        try:
            existing = json.loads(data)
        except ValueError:
            return None
        if not isinstance(existing, dict) or not isinstance(existing.get("results"), dict):
            return None
        wanted = {"name": analyzer.name, "version": analyzer.version}
        if existing.get("schema") != wanted or existing.get("map") != self.map_name or existing.get("inputs") != inputs:
            return None
        return data

    def document(self, analyzer: Analyzer, *, reuse: bool) -> bytes:
        """The analyzer's JSON for this map: from this run, from `out` when
        reuse is allowed and it is current, or from running it."""
        if analyzer.name in self.documents:
            return self.documents[analyzer.name]
        paths, inputs = self._files(analyzer)
        outputs: dict[str, Mapping[str, object]] = {}
        for used in analyzer.uses:
            dependency = self.registry[used]
            data = self.document(dependency, reuse=True)
            results = json.loads(data)["results"]
            outputs[used] = results
            inputs.append({"analyzer": used, "version": dependency.version, "sha256": hashlib.sha256(data).hexdigest()})
        inputs.sort(key=_input_order)
        current = self._current(analyzer, inputs) if reuse else None
        if current is None:
            models_root = self.corpus if (self.corpus / "models").is_dir() else None
            results = analyzer.function(MapFiles(self.map_name, paths, outputs, models_root))
            current = dumps(
                {
                    "schema": {"name": analyzer.name, "version": analyzer.version},
                    "map": self.map_name,
                    "inputs": inputs,
                    "results": dict(results),
                }
            )
            if self.out is not None:
                target = self.target(analyzer)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(current)
        self.documents[analyzer.name] = current
        return current


def analyze(
    analyzer: Analyzer,
    corpus: Path,
    map_name: str,
    *,
    nav: Path | None = None,
    registry: Registry | None = None,
) -> dict[str, object]:
    """Runs analyzer on one corpus map and returns its document.

    The analyzers it uses run in memory. `nav` replaces the corpus nav for
    every analyzer that reads one. `registry` resolves used analyzers
    (default: every analyzer in the package)."""
    run = _MapRun(registered() if registry is None else registry, corpus, map_name, nav, None)
    document: dict[str, object] = json.loads(run.document(analyzer, reuse=False))
    return document


def write(
    analyzer: Analyzer,
    corpus: Path,
    map_name: str,
    out: Path,
    *,
    nav: Path | None = None,
    registry: Registry | None = None,
) -> Path:
    """Runs analyzer on one map and writes `<out>/<map>/<analyzer>.json`.

    The output of each used analyzer is read from `out` when it is current,
    otherwise it runs and is written there too."""
    run = _MapRun(registered() if registry is None else registry, corpus, map_name, nav, out)
    run.document(analyzer, reuse=False)
    return run.target(analyzer)


def registered() -> Registry:
    """The registry with every analyzer module of this package imported.

    The modules register themselves on import; add each new one here."""
    import mapgen.analyze.approaches  # noqa: PLC0415
    import mapgen.analyze.entities  # noqa: PLC0415
    import mapgen.analyze.exposure  # noqa: PLC0415
    import mapgen.analyze.limits  # noqa: PLC0415
    import mapgen.analyze.objective_profile  # noqa: PLC0415
    import mapgen.analyze.objectives  # noqa: PLC0415
    import mapgen.analyze.routes  # noqa: PLC0415
    import mapgen.analyze.sightlines  # noqa: PLC0415
    import mapgen.analyze.spawn_safety  # noqa: F401, PLC0415

    REGISTRY.check()
    return REGISTRY
