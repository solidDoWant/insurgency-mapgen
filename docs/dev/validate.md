# The checkpoint validator

For: developers who work on `mapgen validate`.

```
mapgen validate <dir>/<name>.bsp
```

The command checks a compiled map. It reads `<name>.nav`, `<name>.txt` and `<name>.ids.json` from the folder of the BSP. If one of them is missing, the command reports it as a finding. The command does not lint the spec.

The command prints a JSON document on stdout with `schema_version`, `map`, `passed`, `finding_count` and `findings`. A finding has a `code`, the `spec_ids` it concerns, the `stage` name or `null`, and a `message`. The command also prints one text line for each finding on stderr. It exits 1 when there is a finding. The findings are sorted, so the same map always gives the same bytes.

## Checks

| Code | Meaning |
| --- | --- |
| `missing_file` | A sibling file is not next to the BSP. |
| `stage_unresolved` | A stage does not resolve in the objective graph. The `spec_ids` hold the stage name. |
| `spawn_outside_zone` | A spawn point is in no spawn zone of its team. Ring points (key `objective_ring`) are exempt. |
| `spawn_clearance` | The player hull of a spawn point is closer than 8 units to a wall, a ceiling or cover. The floor does not count. |
| `spawn_off_nav` | A spawn point has no nav area within 16 units above or below it. A bot there has no path and stands still. |
| `spawn_unconnected` | The nav area under a spawn point has no walkable path to the nav areas of its stage's objective. |
| `spawn_sightline` | A spawn zone sees the other team's spawn zone or the capture zone of its stage, or, in the counterattack after a stage, its defenders' zone sees the next stage's attackers' zone. The check casts BSP rays between the spawn points and the capture zone points, with the eye heights, zone pairs and point spread of the spec lint (`mapgen.spec.rays`): standing, the top of the zone and crouched. The message names the stage or the counterattack, both zones and one ray's end points. |
| `bad_team` | A spawn zone or spawn point has a team other than 2 or 3. |
| `capture_zone_unlinked` | A capture zone links to a control point that does not exist. |
| `viewpoint_count` | The map has no `ins_viewpoint`, or more than one. |
| `limit_near` | A BSP lump or the edict count uses 80% or more of its limit. |

## Spec IDs

A finding names the `mapgen_id` key of the entity. If the entity has none, the finding names the smallest element in `<name>.ids.json` whose box holds the point. On a tie, the lowest spec ID wins. The file holds `{"schema_version": 1, "elements": {"<spec id>": {"mins": [x, y, z], "maxs": [x, y, z]}}}`. The build writes more keys, and the validator ignores them.

The code is in `src/mapgen/build/validate.py`. The clearance test uses the brushes of the collision model and a linear program from scipy.
