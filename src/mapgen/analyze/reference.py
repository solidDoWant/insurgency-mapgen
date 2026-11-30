"""Writes docs/dev/metrics.md from the analyzer registry.

Run as `python -m mapgen.analyze.reference <path>`; scripts/docs/generate-reference.sh
does, and `make docs-check` fails when the committed page differs.
"""

import sys
from pathlib import Path

from mapgen.analyze import INPUT_FILES, Registry, registered
from mapgen.analyze.output import FLOAT_PLACES

_HEADER = """\
# Metric definitions

For: people who change the analyzers or read their JSON. You know Python and this repository.

This page is made from the code by `scripts/docs/generate-reference.sh`. Do not edit it by hand.

## The JSON document

Each analyzer reads one map from the corpus and writes one JSON file, `<out>/<map>/<analyzer>.json`. Run it with `mapgen analyze <analyzer> <map> [--out DIR]`, or run every analyzer with `mapgen analyze all <map>`. The default for `--out` is `build/analyze`.

The document has these keys, and no others:

| Key | Value |
| --- | --- |
| `schema` | `name`: the analyzer name. `version`: an integer. The version goes up when the results change form or meaning. |
| `map` | The corpus map name, for example `ministry_coop`. |
| `inputs` | The corpus files that the analyzer read: `file` (the path in the corpus) and `sha256`. |
| `results` | The analyzer's results. |

All coordinates are in Hammer units, in the world frame of the map's BSP.

The same inputs always give the same bytes. The keys are sorted, floats have at most {places} decimal places, lists have a fixed order, and there are no times or full paths.

## Corpus ranges

`mapgen corpus metrics [--analyzed DIR] [--out FILE]` reads the documents that `mapgen analyze all` wrote for every corpus map (default `build/analyze`) and writes `build/corpus/metrics.json` (schema `corpus-metrics`, version 1). Metrics are found in the documents, so a new analyzer appears without a change. Every number under `results` is one metric, named `<analyzer>.<path>`. Numbers in the objects of a `stages` list (each with a `stage` key) are per-stage metrics: they have scope `stage` and pool over all stages of all maps. Other lists are skipped.

Each metric has `count`, `min`, `q1`, `median`, `q3`, `max`, `min_at` and `max_at` (the map, and the stage for stage scope), and the sorted `values`. A map's percentile for a metric is the share of corpus values below it plus half the share equal to it (0 to 100); `mapgen.analyze.ranges.map_percentiles` gives it for one map.

## Analyzers

| Analyzer | Version | Reads | What it gives |
| --- | --- | --- | --- |
"""  # noqa: E501 (Markdown paragraphs are one line each)


def render(registry: Registry) -> str:
    """The metrics page for every analyzer in registry."""
    lines = [_HEADER.replace("{places}", str(FLOAT_PLACES))]
    for analyzer in registry:
        reads = ", ".join(f"`{INPUT_FILES[kind]('<map>')}`" for kind in analyzer.inputs)
        lines.append(f"| `{analyzer.name}` | {analyzer.version} | {reads} | {analyzer.description} |\n")
    return "".join(lines)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m mapgen.analyze.reference <path>", file=sys.stderr)
        return 2
    Path(argv[0]).write_text(render(registered()), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
