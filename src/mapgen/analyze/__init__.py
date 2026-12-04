"""Analyzers: each reads one corpus map and returns results that the framework
wraps in one JSON document.

An analyzer is a function decorated with `register`, which records its name,
schema version, one-line description, the corpus files it reads and the other
analyzers whose output it uses. The framework hashes the files, gets the used
analyzers' output for the same map, calls the function and writes

    {"schema": {"name", "version"}, "map",
     "inputs": [{"file", "sha256"}, ..., {"models": "none"}, {"analyzer", "version", "sha256"}, ...],
     "results"}

through the shared serializer (`mapgen.analyze.output`). Coordinates in
results are Hammer units in the BSP's world frame.
"""

import hashlib
import json
import re
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

from mapgen.analyze import cache as output_cache
from mapgen.analyze.output import dumps
from mapgen.geometry.collision import static_prop_models
from mapgen.model.bsp_file import open_bsp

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
    # True when the analyzer builds the collision mesh, so the physics models
    # of the static props are among its inputs.
    physics_models: bool = False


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
        physics_models: bool = False,
    ) -> Callable[[AnalyzerFunction], AnalyzerFunction]:
        """Decorator that adds an analyzer under name. Names are unique.

        `uses` names other analyzers whose output this one reads; `check`
        confirms they exist and form no cycle once every analyzer is registered.
        `physics_models` says it reads the static props' `.phy` files, which
        its document then lists under `inputs`."""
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
                name,
                version,
                description,
                tuple(sorted(set(inputs))),
                function,
                tuple(sorted(set(uses))),
                physics_models,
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
    """Files first, by path; then the note that the corpus has no models; then
    used analyzers, by name."""
    if "file" in entry:
        return (0, str(entry["file"]))
    if "models" in entry:
        return (1, "")
    return (2, str(entry["analyzer"]))


class _MapRun:
    """Runs analyzers on one map, each at most once, giving each the output of
    the analyzers it uses. With `out`, every analyzer that runs writes its JSON
    there. Nothing is read back from `out`. `documents` is shared by the runs of
    one map, so an analyzer used by several others runs once."""

    def __init__(
        self,
        registry: Registry,
        corpus: Path,
        map_name: str,
        nav: Path | None,
        out: Path | None,
        *,
        documents: dict[str, bytes] | None = None,
        cache: Path | None = None,
    ) -> None:
        check_map_name(map_name)
        registry.check()
        self.registry = registry
        self.corpus = corpus
        self.map_name = map_name
        self.nav = nav
        self.out = out
        self.documents: dict[str, bytes] = {} if documents is None else documents
        self.cache = cache
        self._hashes: dict[Path, str] = {}
        self._keys: dict[str, str] = {}
        self._shared: dict[str, tuple[dict[str, Path], list[dict[str, object]]]] = {}
        self._models: dict[Path, list[dict[str, object]]] = {}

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
            inputs.append({"file": record, "sha256": self._hash(path)})
        return paths, inputs

    def _hash(self, path: Path) -> str:
        if path not in self._hashes:
            self._hashes[path] = _sha256(path)
        return self._hashes[path]

    def _model_inputs(self, bsp_path: Path, models_root: Path | None) -> list[dict[str, object]]:
        """The `.phy` files the map's solid props read, or the note that the
        corpus has no `models/` directory (props then do not collide)."""
        if models_root is None:
            return [{"models": "none"}]
        if bsp_path not in self._models:
            files = static_prop_models(open_bsp(bsp_path), models_root)
            self._models[bsp_path] = [
                {"file": path.relative_to(models_root).as_posix(), "sha256": self._hash(path)} for path in files
            ]
        return self._models[bsp_path]

    def _file_inputs(self, analyzer: Analyzer) -> tuple[dict[str, Path], list[dict[str, object]]]:
        """The paths and the input entries of the files (and prop models) the analyzer reads."""
        if analyzer.name not in self._shared:
            paths, inputs = self._files(analyzer)
            if analyzer.physics_models:
                inputs += self._model_inputs(paths["bsp"], self._models_root())
            self._shared[analyzer.name] = (paths, inputs)
        paths, inputs = self._shared[analyzer.name]
        return paths, list(inputs)

    def _models_root(self) -> Path | None:
        return self.corpus if (self.corpus / "models").is_dir() else None

    def key(self, analyzer: Analyzer) -> str:
        """The cache key: the analyzer's code and schema version, the hash of every input
        file, the map, and the keys of the analyzers it uses (so upstream changes reach it)."""
        if analyzer.name not in self._keys:
            _, inputs = self._file_inputs(analyzer)
            self._keys[analyzer.name] = output_cache.make_key(
                {
                    "code": code_key(analyzer, self.registry),
                    "map": self.map_name,
                    "inputs": inputs,
                    "uses": {used: self.key(self.registry[used]) for used in analyzer.uses},
                    "models_root": self._models_root() is not None,
                }
            )
        return self._keys[analyzer.name]

    def document(self, analyzer: Analyzer) -> bytes:
        """The analyzer's JSON for this map: from this run's earlier work, or
        from running it (and writing it to `out`). Files already in `out` are
        never read, so a result never depends on what an older run left."""
        if analyzer.name in self.documents:
            return self.documents[analyzer.name]
        key = self.key(analyzer) if self.cache is not None else ""
        if self.cache is not None and (cached := output_cache.load(self.cache, key)) is not None:
            if self.out is not None:
                # Used analyzers are written to `out` too, even though a hit needs none of their output.
                for used in analyzer.uses:
                    self.document(self.registry[used])
            return self._finish(analyzer, cached)
        paths, inputs = self._file_inputs(analyzer)
        outputs: dict[str, Mapping[str, object]] = {}
        for used in analyzer.uses:
            dependency = self.registry[used]
            data = self.document(dependency)
            results = json.loads(data)["results"]
            outputs[used] = results
            inputs.append({"analyzer": used, "version": dependency.version, "sha256": hashlib.sha256(data).hexdigest()})
        models_root = self._models_root()
        inputs.sort(key=_input_order)
        results = analyzer.function(MapFiles(self.map_name, paths, outputs, models_root))
        current = dumps(
            {
                "schema": {"name": analyzer.name, "version": analyzer.version},
                "map": self.map_name,
                "inputs": inputs,
                "results": dict(results),
            }
        )
        if self.cache is not None:
            output_cache.store(self.cache, key, current)
        return self._finish(analyzer, current)

    def _finish(self, analyzer: Analyzer, current: bytes) -> bytes:
        if self.out is not None:
            target = self.target(analyzer)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(current)
        self.documents[analyzer.name] = current
        return current


def code_key(analyzer: Analyzer, registry: Registry) -> str:
    """Hash of what the analyzer's code is: its module and the `mapgen` modules that imports,
    its name, its schema version and the code keys of the analyzers it uses."""
    module_file = getattr(sys.modules.get(analyzer.function.__module__), "__file__", None)
    return output_cache.make_key(
        {
            "analyzer": analyzer.name,
            "version": analyzer.version,
            "code": output_cache.code_hash(Path(module_file)) if module_file else "",
            "uses": {used: code_key(registry[used], registry) for used in analyzer.uses},
        }
    )


def analyze(
    analyzer: Analyzer,
    corpus: Path,
    map_name: str,
    *,
    nav: Path | None = None,
    registry: Registry | None = None,
    cache: Path | None = None,
) -> dict[str, object]:
    """Runs analyzer on one corpus map and returns its document.

    The analyzers it uses run in memory. `nav` replaces the corpus nav for
    every analyzer that reads one. `registry` resolves used analyzers
    (default: every analyzer in the package). With `cache` (a directory), a
    document already stored under its key is reused and a new one is stored."""
    run = _MapRun(registered() if registry is None else registry, corpus, map_name, nav, None, cache=cache)
    document: dict[str, object] = json.loads(run.document(analyzer))
    return document


def write(
    analyzer: Analyzer,
    corpus: Path,
    map_name: str,
    out: Path,
    *,
    nav: Path | None = None,
    registry: Registry | None = None,
    documents: dict[str, bytes] | None = None,
    cache: Path | None = None,
) -> Path:
    """Runs analyzer on one map and writes `<out>/<map>/<analyzer>.json`.

    Each used analyzer runs and is written there too; files already in `out`
    are never read. Pass the same `documents` dict to several calls for one
    map (and one `nav`) to run each analyzer once across them. With `cache`, a
    document stored under its key is reused (and still written to `out`)."""
    run = _MapRun(
        registered() if registry is None else registry, corpus, map_name, nav, out, documents=documents, cache=cache
    )
    run.document(analyzer)
    return run.target(analyzer)


def registered() -> Registry:
    """The registry with every analyzer module of this package imported.

    The modules register themselves on import; add each new one here."""
    import mapgen.analyze.approaches  # noqa: PLC0415
    import mapgen.analyze.doors  # noqa: PLC0415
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
