"""Writes docs/dev/metrics.md from the analyzer registry.

Run as `python -m mapgen.analyze.reference <path>`; scripts/docs/generate-reference.sh
does, and `make docs-check` fails when the committed page differs.
"""

import sys
from pathlib import Path

from mapgen.analyze import INPUT_FILES, Registry, registered
from mapgen.analyze.output import FLOAT_PLACES
from mapgen.model import navgraph

_HEADER = """\
# Metric definitions

For: people who change the analyzers or read their JSON. You know Python and this repository.

This page is made from the code by `scripts/docs/generate-reference.sh`. Do not edit it by hand.

## The JSON document

Each analyzer reads one map from the corpus and writes one JSON file, `<out>/<map>/<analyzer>.json`. Run it with `mapgen analyze <analyzer> <map> [--out DIR]`, or run every analyzer with `mapgen analyze all <map>`. The default for `--out` is `build/analyze`.

An analyzer can use the results of other analyzers for the same map. The table below lists them as `<analyzer>` output. If the JSON of a used analyzer is in the output directory and is current, the analyzer reads it. Current means that the schema version, the map and the inputs are the same as a new run would record. If it is not current, the used analyzer runs first and writes its JSON there.

`--nav PATH` gives every analyzer that reads the nav the file `PATH` instead of `<corpus>/<map>/<map>.nav`. This also applies to the analyzers that it uses. Analyzers that do not read the nav do not change. Use a different `--out` for a replacement nav, because the output for the corpus nav is replaced otherwise.

The document has these keys, and no others:

| Key | Value |
| --- | --- |
| `schema` | `name`: the analyzer name. `version`: an integer. The version goes up when the results change form or meaning. |
| `map` | The corpus map name, for example `ministry_coop`. |
| `inputs` | What the analyzer read. First the files: `file` (the path in the corpus, or only the file name of a `--nav` replacement) and `sha256`. Then the used analyzers, by name: `analyzer`, `version` (its schema version) and `sha256` (of its JSON file). |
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


def _travel_section() -> str:
    rows = [
        ("Sprint speed", f"{navgraph.SPRINT_SPEED:g} units/s", "Default speed in every area."),
        ("Walk speed", f"{navgraph.WALK_SPEED:g} units/s", "Areas with the walk or precise attribute."),
        ("Crouch speed", f"{navgraph.CROUCH_SPEED:g} units/s", "Areas with the crouch attribute."),
        ("Stairs factor", f"{navgraph.STAIRS_FACTOR:g}", "Multiplies the speed in areas with the stairs attribute."),
        ("Ladder speed", f"{navgraph.LADDER_SPEED:g} units/s", "Along the ladder."),
        (
            "Jump penalty",
            f"{navgraph.JUMP_PENALTY:g} s",
            "Added to an edge into a jump area, or into any area that is more than "
            f"{navgraph.STEP_HEIGHT:g} units higher (unless it has no-jump).",
        ),
        (
            "Jump height",
            f"{navgraph.JUMP_HEIGHT:g} units",
            "An edge that rises more than this is removed, so a high drop exists downward only.",
        ),
        (
            "Fall time",
            f"sqrt(2h / {navgraph.GRAVITY:g}) s",
            "Added to an edge that drops h units, more than the step height.",
        ),
    ]
    lines = [
        "\n## Nav graph travel costs\n\n",
        "The nav graph (`mapgen.model.navgraph`) has one node per nav area and one directed edge per connection, "
        "and two per ladder and top area. Each edge has `distance` (Hammer units, from the centre of one area "
        "through the middle of the shared edge to the centre of the next), `time` (seconds) and `kind` "
        "(`walk`, `jump`, `drop` or `ladder`). The time for each half of the edge uses the speed of the area "
        "that half lies in. These are estimates from Insurgency's movement values; they get checked against "
        "bot round timings.\n\n",
        "| Factor | Value | Used for |\n| --- | --- | --- |\n",
    ]
    lines += [f"| {name} | {value} | {use} |\n" for name, value, use in rows]
    return "".join(lines)


def render(registry: Registry) -> str:
    """The metrics page for every analyzer in registry."""
    lines = [_HEADER.replace("{places}", str(FLOAT_PLACES))]
    for analyzer in registry:
        reads = ", ".join(
            [f"`{INPUT_FILES[kind]('<map>')}`" for kind in analyzer.inputs]
            + [f"`{used}` output" for used in analyzer.uses]
        )
        lines.append(f"| `{analyzer.name}` | {analyzer.version} | {reads} | {analyzer.description} |\n")
    return "".join(lines) + _travel_section()


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m mapgen.analyze.reference <path>", file=sys.stderr)
        return 2
    Path(argv[0]).write_text(render(registered()), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
