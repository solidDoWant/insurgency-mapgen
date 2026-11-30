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

The same inputs always give the same bytes. The keys are sorted, floats have at most 6 decimal places, lists have a fixed order, and there are no times or full paths.

## Analyzers

| Analyzer | Version | Reads | What it gives |
| --- | --- | --- | --- |
| `bsp-limits` | 1 | `<map>.bsp` | Each BSP lump and the edict count as percent of the engine limit, and the top entity classes. |
| `entity-counts` | 1 | `<map>.bsp` | Number of BSP entities of each classname, and the total. |
