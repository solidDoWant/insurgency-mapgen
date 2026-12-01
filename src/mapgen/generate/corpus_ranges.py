"""The corpus ranges the prompts quote, committed as `corpus_ranges.json`.

They are reduced from the `corpus-metrics` document (`mapgen corpus metrics`) to
numbers, metric keys and corpus map names only, so nothing else about the official
maps reaches a prompt or the repository. The document is stamped with the sha256 of
the corpus MANIFEST.json it was made from; a corpus test checks the stamp is current.
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping
from importlib import resources
from pathlib import Path

from mapgen.analyze.output import dumps
from mapgen.corpus import default_corpus_dir
from mapgen.corpus.manifest import MANIFEST_NAME

CORPUS_RANGES_SCHEMA = {"name": "corpus-ranges", "version": 1}
COMMITTED_NAME = "corpus_ranges.json"
SCOPES = ("map", "stage")
STATISTICS = ("count", "min", "q1", "median", "q3", "max")


class CorpusRangesError(ValueError):
    """The corpus-metrics document cannot be reduced."""


def manifest_sha256(manifest: Path) -> str:
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def reduce_metrics(metrics: Mapping[str, object], manifest_digest: str) -> dict[str, object]:
    """The corpus-ranges document for a corpus-metrics document."""
    maps = metrics.get("maps")
    entries = metrics.get("metrics")
    if not isinstance(maps, list) or not all(isinstance(name, str) for name in maps) or not isinstance(entries, list):
        raise CorpusRangesError("not a corpus-metrics document: needs `maps` and `metrics` lists")
    by_scope: dict[str, dict[str, dict[str, float]]] = {scope: {} for scope in SCOPES}
    for entry in entries:
        if not isinstance(entry, Mapping) or entry.get("scope") not in SCOPES or not isinstance(entry.get("name"), str):
            raise CorpusRangesError(f"not a metric entry: {entry!r}")
        stats = {}
        for key in STATISTICS:
            value = entry.get(key)
            if not isinstance(value, int | float) or isinstance(value, bool):
                raise CorpusRangesError(f"{entry['name']}: {key} is not a number")
            stats[key] = value
        by_scope[str(entry["scope"])][str(entry["name"])] = stats
    return {
        "schema": dict(CORPUS_RANGES_SCHEMA),
        "manifest_sha256": manifest_digest,
        "maps": sorted(maps),
        "metrics": {scope: dict(sorted(found.items())) for scope, found in by_scope.items()},
    }


def render(document: Mapping[str, object]) -> bytes:
    return dumps(document)


def committed() -> dict[str, object]:
    """The corpus-ranges document shipped with the package."""
    text = resources.files("mapgen.generate").joinpath(COMMITTED_NAME).read_text(encoding="utf-8")
    document = json.loads(text)
    assert isinstance(document, dict)
    return document


def committed_path() -> Path:
    return Path(__file__).with_name(COMMITTED_NAME)


def main(argv: list[str] | None = None) -> int:
    """Write corpus_ranges.json from a corpus-metrics file and the corpus manifest."""
    parser = argparse.ArgumentParser(prog="python -m mapgen.generate.corpus_ranges", description=main.__doc__)
    parser.add_argument("metrics", type=Path, help="the corpus-metrics file (`mapgen corpus metrics`)")
    parser.add_argument(
        "--corpus", type=Path, help="the corpus directory (default: $MAPGEN_CORPUS, else /workspace/corpus)"
    )
    parser.add_argument("--out", type=Path, default=committed_path(), help="output file (default: the packaged one)")
    arguments = parser.parse_args(argv)
    corpus: Path = arguments.corpus if arguments.corpus is not None else default_corpus_dir()
    try:
        metrics = json.loads(arguments.metrics.read_text(encoding="utf-8"))
        if not isinstance(metrics, dict):
            raise CorpusRangesError(f"{arguments.metrics}: not a JSON object")
        document = reduce_metrics(metrics, manifest_sha256(corpus / MANIFEST_NAME))
    except (OSError, json.JSONDecodeError, CorpusRangesError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    arguments.out.write_bytes(render(document))
    print(arguments.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
