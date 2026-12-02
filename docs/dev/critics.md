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
| 4 objective check | `objective_check_failed` (also when the build skipped its rounds because the check failed) | the stage, its objective area and both spawn areas |
| 5 bot rounds | `no_kills`, `stuck_rate`, `bot_round_failed` | stage 1, its spawn areas and objective area; for the stuck rate, the areas within 256 units of a stuck cluster, or every area |

The gate has no item for the first objective: the bots of the official maps reach it in too few rounds (see the calibration in `tests/corpus/expected.json`). Two findings do not block. `telemetry_missing` says that no round reports `stages_reached`; the critic does not guess. `stage_not_reached` names a stage that no round reached.

## Size class footprints

The size limits come from `mapgen.generate.brief` (small 3072, medium 6144 units on x and y). The x and y extents of the nav mesh of each official map are in `CORPUS_FOOTPRINTS` in `mapgen/critics/blocking.py`. Every official map is wider than 6144 on at least one axis, so the limits sit well below the corpus. Only the operator changes the limits.
