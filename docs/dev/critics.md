# Critics

The critics turn a revision's build results into a short ranked list of findings. The code is in `mapgen.critics`.

## Findings

A finding has a severity (`blocking` or `plan`), a kind, a short message and the spec IDs it names. A blocking finding also has a gate item number. The list serializes through the shared JSON writer with `schema_version` 1, so the same findings give the same bytes.

Ranking: blocking first, then gate item, first spec ID, kind and message. The list is cut to 20 findings. The document says how many were dropped from the end.

## Blocking findings

The blocking findings are the gate items and nothing more.

| Item | Kinds | Spec IDs |
| --- | --- | --- |
| 0 brief conformance | `brief_stage_count`, `brief_objective_kind`, `brief_size` | the stages, the stage, or the areas on the edges of the box |
| 1 lint | `lint_<code>` | from the lint finding |
| 2 build | `compile_error`, `leak`, `nav_failed`, `map_load_failed` | the compile log's mapped IDs; none for the last two |
| 3 validation | `validation_<code>` | from the validation finding |
| 4 objective check | `objective_check_failed` | the stage, its objective area and both spawn areas |
| 5 bot rounds | `no_kills`, `stuck_rate`, `bot_round_failed` | stage 1, its spawn areas and objective area; for the stuck rate, the areas within 256 units of a stuck cluster, or every area |
| 6 telemetry | `first_objective_not_completed`, `telemetry_missing` | stage 1, its spawn areas and objective area |

`telemetry_missing` blocks when no round reports `stages_reached`: the critic says so and does not guess. A stage after the first that no round reached gives a non-blocking `stage_not_reached` finding.

## Size class footprints

The size limits come from `mapgen.generate.brief` (small 3072, medium 6144 units on x and y). The x and y extents of the nav mesh of each official map are in `CORPUS_FOOTPRINTS` in `mapgen/critics/blocking.py`. Every official map is wider than 6144 on at least one axis, so the limits sit well below the corpus. Only the operator changes the limits.
