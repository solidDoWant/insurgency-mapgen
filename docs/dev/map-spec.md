# The map spec and its linter

For: developers who write or read map specs. You know YAML and the design in `docs/design/phase-2.md`.

A map spec is a YAML file that describes a checkpoint map. The design document `docs/design/phase-2.md` defines the format, with its review decisions at the end. `specs/examples/first.yaml` is a full example.

## Lint a spec

```
mapgen spec lint <spec.yaml>
```

The command prints a JSON document on stdout with `schema_version`, `finding_count` and `findings`. A finding has a `code`, the spec `ids` it involves, and a `message`. The command also prints one text line for each finding on stderr, drawn from that document. It exits 1 when there is a finding. The findings are sorted, so the same spec always gives the same bytes.

The code is in `src/mapgen/spec/`. `model.py` reads the spec with ruamel.yaml in safe mode, so a duplicate key is an error. Then pydantic checks the types and rejects unknown keys. `lint.py` checks the rules that need more than one element.

## Geometry rules

An area is an inner box. Walls, floors and ceilings are 16-unit slabs outside it. Two areas share a wall when their inner boxes are exactly 16 apart on x or y and overlap on the other two axes. The shared section is the part of the wall that both areas touch. An opening's `offset` starts at the west or south end of the shared section. The bottom of an opening is at the higher of the two floors.

An opening between two floor heights must have a ramp. Without a ramp, reachability does not use the opening. Windows never count for reachability.

Spawn points sit on a 64-unit grid: the player hull plus a margin, so two bots never overlap. Every point keeps at least 32 units (one hull width) from walls, the ceiling, cover and the zone's edge, because the nav generator makes no area closer to a wall than that and a point on no nav area fails the build. Each team has at least `map.min_spawn_points` points (default 32) in every stage. The written-map check also reports a team with fewer points or two points closer than 64 units. The grid starts 32 units in from the zone's `min`, stops 32 units before its far edge and fills x first, then y. A cell counts when the player hull (32 by 32 by 72, 1 unit above the floor) stays 16 units from the area's walls, its ceiling and all cover.

`capture-zone-off-floor` means that the capture zone's brush does not span the height 36 units above the floor of its area. The objective check looks for nav areas at that height, so such a zone covers none. The solvers move the zone's bottom to the floor and make it at least 48 units tall.

`capture-zone-crosses-wall` means that the capture zone is not inside one area, so a wall cuts through it. The message names the areas the zone touches. The spec check on the written VMF fails when a written zone is not inside one area.

`capture-zone-not-flush` means that a capture zone edge is too far from what bounds it, or too close to a wall. In a room, an edge more than 24 units (the 8-unit inset plus one grid step) from its wall is a finding. In a yard, an edge more than 64 units from the wall or the cover face past it is a finding; a zone 768 units across or more is exempt on that axis. An edge less than 8 units from a wall is also a finding. The solvers set the zone to the room's interior, 8 units inside every wall. In a yard they grow each edge to 8 units inside the wall or to the cover face around the zone, up to 384 units each way from its centre. The map writer applies the same rule, so the written zone never crosses a wall. The grid check skips a capture zone's horizontal values, because of the 8-unit inset.

## Finding codes

| Group | Codes |
| --- | --- |
| Reader | `bad-yaml`, `unknown-key`, `bad-id`, `duplicate-id`, `missing-value`, `bad-value` |
| Structure | `off-grid`, `bad-size`, `unknown-reference`, `overlapping-areas`, `areas-too-close`, `sky-too-low`, `opening-not-on-shared-wall`, `opening-outside-shared-section`, `opening-too-tall`, `openings-overlap`, `window-without-sill`, `opening-needs-ramp`, `ramp-without-height-change`, `ramp-too-steep`, `ramp-too-long`, `cover-outside-area`, `cover-overlaps-cover`, `cover-blocks-path`, `cover-near-miss-gap`, `bad-target-range` |
| Player fit | `room-too-low`, `door-too-small`, `window-too-small` |
| Objectives | `too-few-stages`, `missing-objective`, `missing-spawn`, `capture-zone-too-small`, `capture-zone-off-floor`, `capture-zone-crosses-wall`, `capture-zone-not-flush`, `objective-outside-area`, `spawn-zone-outside-area`, `spawn-zone-crosses-areas` |
| Reachability | `unreachable-objective` |
| Spawns | `too-few-spawn-points`, `spawn-zone-too-small`, `defender-spawn-in-objective-area`, `defender-spawn-on-attacker-route`, `defender-spawn-behind-objective`, `defender-spawn-in-held-territory`, `defender-spawn-too-far`, `attacker-spawn-not-taken`, `spawn-points-bunched`, `spawn-area-few-exits`, `spawn-sightline` |

A stage's defenders spawn in another area than its objective, and in no area on a shortest route from the attackers' area to the objective's area. A defenders spawn is also beyond the objective: the objective's area lies on a shortest walk from the attackers' area to it. An area that is merely further away, but reached around the objective (for example on the approach to a later objective), is not beyond it, and neither is one behind the attackers (`defender-spawn-behind-objective`), and at most 3 areas from the objective's area by walking: defenders spawned further away never meet the attackers (`defender-spawn-too-far`). A defenders spawn is never in held territory: an area the attackers spawned in, captured, or walked through on the shortest route to the objective in an earlier stage (`defender-spawn-in-held-territory`, a blocking finding). For the final stage this leaves the rooms beyond the objective. The `defender areas` solver moves a spawn that breaks these rules into the nearest area that does not.

A spawn zone, as written to the map, stays inside its own area and touches no other (`spawn-zone-crosses-areas`). From the second stage on, the attackers spawn in ground already taken: the area is reached from the first stage's attacker area without passing the objective area of this stage or a later one (`attacker-spawn-not-taken`). The `attacker areas` solver moves the spawn into the nearest taken area that holds its points. When no area fits, the finding stays in the lint output.

`spawn-sightline` means a capture zone or a spawn zone has a straight line to the other team's spawn zone. It checks every stage and the counterattack after it. A stage pairs its attackers' zone, its defenders' zone and its capture zone. The map script enables both zones of a stage together. When the attackers capture a point the script moves on, so in the counterattack the attackers respawn in the next stage's attackers' zone while the defenders still come from the captured stage's defenders' zone. The check pairs that attackers' zone with the captured defenders' zone; the capture zone is not paired with it, because the next attackers' zone normally lies at the captured point. The last stage has no next zone, so its counterattack adds no pair. A capture zone gives a fixed 3 by 3 grid, laid on the zone the map writes (the spec's zone after the fit), not on the spec's own zone, of floor points, corners included. A spawn zone gives the spawn points the build lays in it, at most 9 of them picked evenly. Each pair is tested with every combination of three eye heights at its two ends: standing (64), the top of the zone (128) and crouched (46). `mapgen.spec.rays` holds the pairs, the heights and the point spread, and the compiled-map check `spawn_sightline` uses the same ones, so the two differ only in the geometry the rays hit. A ray passes through the inside of areas and the cut of each opening, and stops at walls, floors and ceilings. Cover stops it only when it reaches the ceiling of its area. The message names the stage or counterattack, both zones and one ray (`mapgen.spec.sightline` has the function for other checks).

`spawn-points-bunched` means the points of a team, spaced evenly through the clear cells of its zone, span less than 160 units (attackers) or 420 units (defenders) along their longest side. `spawn-area-few-exits` means the area has fewer than 2 openings a player can walk through (windows do not count); its message names an area that shares a wall with it and is not yet joined, as the place for a second exit. Both limits come from the official maps' spawn points.

`cover-blocks-path` means that a cover box overlaps a ramp or the 64-unit approach on either side of an opening.
The message names the opening or ramp that is blocked and gives the shortest move (axis, direction and distance in units) that clears it.

`cover-near-miss-gap` means that two cover boxes, or a cover box and the wall of its area, face each other across an open gap narrower than 40 units: the player's 32-unit hull width plus an 8-unit margin. A gap of 0 (touching) or of 40 or more is fine. The `cover gaps` solver closes such a gap by stretching the cover with the later ID until it touches.

## Build a spec

```
mapgen build <spec.yaml> --out DIR
```

The command runs the linter first. It stops with exit status 1 when there is any finding. Otherwise it writes three files into `DIR`:

- `mg_<name>_coop.vmf`: the geometry. The same spec gives the same bytes.
- `mg_<name>_coop.txt`: the map script. It has the `checkpoint` block: `AttackingTeam security`, one `controlpoint` per stage (named after the stage ID), and `spawnzones` that map stage index `i` to `spawnzone_<i+1>`. The block always sets `disablespawns 1`, as every stock script does. A cache stage adds an `obj_weapon_cache` and its `point_controlpoint` (team 3) in the `entities` block. The stock maps have no resupply entity: a Security player resupplies inside an enabled Security `ins_spawnzone`, so the spec check requires each stage to have one with the stock keys that covers its Security spawn points. The map-script reader (`mapgen.model.mapscript`) reads it back. The code is `script.py`.
- `mg_<name>_coop.ids.json`: the spec-ID map. It lists the spec ID of each VMF solid and entity, and the bounding box (`mins`, `maxs`) of each spec element. `mapgen validate` and `mapgen report --built` read it.
- `resource/overviews/mg_<name>_coop.txt`, `materials/overviews/mg_<name>_coop.vmt` and `.vtf`: the in-game map. They are a 1024 by 1024 top-down picture of the areas, shaded by floor height, and the file that tells the game where it sits (`pos_x`, `pos_y` and `scale`: the world position of the picture's top-left corner and the world units per pixel). Copy the three files over the game folder with the BSP, so that fastdl sends them. The code is in `src/mapgen/build/overview.py`.

Every brush is in the VMF visgroup that has the spec ID of the element that made it. Walls cut by an opening, above and below the gap, belong to the opening. A wall that two areas share is written once, under the area whose ID sorts first. The hull around the map belongs to the ID `map`. The code is in `src/mapgen/build/`: `layout.py` makes the pieces and `vmf.py` writes them with srctools. srctools does not write visgroups on world brushes, so `vmf.py` adds those lines to its output.

Every entity has a `mapgen_id` key. `entities.py` writes them: `light_environment` and `env_sun` (ID `map`, in the first yard), one `light` per room (ID of the room, centred, 16 units under the ceiling, `_light` `238 227 196 50`, no light in yards), one `ins_viewpoint` and one `info_player_start`, and for each stage two `ins_spawnzone` brushes named `spawnzone_<n>` (team 2 for attackers, 3 for defenders; all start disabled with `StartDisabled 1`, as in the stock maps, and the map script's `spawnzones` turns on each stage's zone) with their `ins_spawnpoint`s. A capture stage also has a `point_controlpoint` named after the stage and a linked `trigger_capture_zone`. A cache stage has an `env_explosion` named `boom_<stage id>` 24 units above the cache's position (`iMagnitude` 500, `spawnflags` 2, Repeatable), which the map keeps for tests; the objective check destroys the cache with the plugin's `mapgen_damage_cache` command instead. Caches and block zones are not written. The writer sets every cover block and every cache on the floor of its area (the spec's z values for them are ignored), and the written-map check reports a cover block or cache that does not rest on that floor. Spawn points fill the 64-unit grid in the zone, x first then y, and skip cells whose player hull is within 16 units of a wall, ceiling or cover; the linter uses the same rule.

## Report on a built map

```
mapgen report <map> --built <dir> [--spec <spec.yaml>] [--ids <file>] [--botlog <events.json>]
```

The command reads `<dir>/<map>/<map>.bsp` and `<map>.nav`. It runs the analyzers on them and writes the usual report page. It does not need `mapgen analyze` first. It still reads the corpus ranges from `--ranges`.

With `--built`, the page also has two sections:

- Targets: each entry of the `targets` list in `--spec`. A stage target `<analyzer>.<path>` reads the stage metric `<analyzer>.stages.<path>`. The row shows the value, the range the author wants, the corpus range, and the result: `inside`, `outside` or `missing`.
- Findings: each analyzer problem and each stuck cluster in the `--botlog` file (the JSON that `mapgen botlog` writes). A cluster is a group of at least 5 stuck events, each linked to another within 128 units. An analyzer problem sits at the objective of its stage. A cluster sits at its centre. Each finding lists the spec IDs of the elements whose box lies within 256 units of it.

The spec-ID map is `<map>.ids.json` beside the BSP, or the file from `--ids`. It has `schema` (`{"name": "spec-ids", "version": 1}`) and `elements`, a list of `{"id", "min", "max"}` with world coordinates.  The file `mapgen build` writes holds `elements` as an object instead: `{"<id>": {"mins": [x, y, z], "maxs": [x, y, z]}}`. Both forms are read. The code is in `src/mapgen/report/built.py`.

## Solvers

`mapgen.generate.solvers.solve(spec, name)` fixes the mechanical lint findings and returns the fixed spec and a change log. Each solver reads fresh lint findings and acts only on the elements they name, in this order:

1. `grid`: round every value of an off-grid element to the nearest multiple of 16 (ties go away from zero).
2. `openings`: move an opening into the shared wall; if it is still too wide, shrink it, but never below 48 for a door or 16 for other kinds.
3. `ramps`: set `run` to the height difference, rounded up to the grid.
4. `capture zones`: grow a zone around its centre to 128, then shift it inside its area.
5. `defender areas`: move a defender spawn that breaks the rule above to the nearest area (by walking distance from the objective) that follows it, and cut its zone to fit. This changes the spawn's `area` name, the one reference a solver rewrites.
6. `cover blocks`: nudge each cover box that blocks a path (`cover-blocks-path`), overlaps other cover (`cover-overlaps-cover`; the later ID moves) or sticks out of its area (`cover-outside-area`) to the nearest grid position inside its area that clears every other cover and path; if none does, shrink it by whole grid steps (a box that sticks out is shrunk the fewest steps that let it fit). It never leaves its area. If no fix fits inside the area, the box stays and the Builder gets a `cover-unsolved` finding that names the cover and the area; the Builder never gets the three lint findings. The pass moves only cover, so it runs before the cover gap and spawn passes and the spacing step still runs last.
7. `spawns`: raise `points` to the minimum for the team (`map.min_spawn_points`, default 32, for both teams); a higher value stays, and `points` is never lowered. Shift a spawn zone inside its area. If it holds too few clear points, move it to the nearest grid position that holds enough; if no position does, stretch it over its whole area. If the whole area still gives `spawn-zone-too-small` or `spawn-points-bunched`, move the spawn (and its whole-area zone) to the nearest connected area that clears every spawn lint, preferring one with enough exits; the spec holds one area per spawn, so a spawn is not split. The spacing step runs last, after every pass that moves a zone or an area. When no area clears the spacing rule, the Builder gets a `spawn-spacing-unmet` finding that names the areas the solver tried, never `spawn-points-bunched`. The Builder need not count spawn points: the solver tops them up and sizes the zone.
8. `sightlines`: for each `spawn-sightline` finding, try three fixes in order and stop at the first that works. (1) Narrow or move an opening on the ray (a door stays at least 48 wide; the least change is tried first). (2) Add an L-entry: a ceiling-high cover stub, one wall thick, standing out from the wall at an edge of the door, in either room of the opening (shortest stub first); it is logged as a new `cover` element named `stub_<opening>_<n>`. (3) Move a spawn zone of the pair (defenders first, then attackers; a capture zone never moves) to the nearest connected area, first the whole floor, then smaller positions. A fix is taken only when the pair no longer sees each other, no other pair starts to, and no new lint finding appears (for a spawn move: no new hard spawn lint). If none works, the spec stays and the lint finding remains.
9. `map name`: set `map.name` from the brief.

A solver changes numbers only, except the `defender areas` and `spawns` ones, which can also change a spawn's `area`. It never adds, deletes or renames an element. A finding it cannot fix stays in the lint output. Each log entry is `{solver, id, field, before, after}`, sorted by solver order and then ID. `change_log_document` turns the log into JSON with a schema version.

## Respawn ring

The tug2 `bm2_respawn` plugin ignores spawn zones. It moves a respawning bot to any `ins_spawnpoint` at most 400 units (`sm_botspawn_objmax`) from the active objective's control point (3D distance; the search widens by 50 units per retry, up to 750 units, only when it finds none) and at least 500 units (`sm_botspawn_capped`) from the last captured objective. `entities.py` therefore writes, for each objective, up to 6 extra `ins_spawnpoint`s (team 3, key `objective_ring` set to the stage ID) on the spawn grid, within 750 units of the objective (300 to 400 when the map has room, any floor within 400 otherwise, and any floor within 750 when that still leaves fewer than 2 points), outside its capture zone and at least 500 units from the previous objective. A ring point lies on the defenders' side: never in the objective's area (the capture room), never in an area on the attackers' shortest route from their spawn to the objective, and only in an area further from the attackers' spawn than the objective is. No sight line may join it to the attackers' spawn zone or the capture zone; the test is the one the `spawn-sightline` lint uses (`mapgen.spec.sightline`). A point that breaks a rule is dropped, and the count is never filled by relaxing a rule: too few points give `ring-points-short`. The generator keeps ring points more than 400 units from every other objective. The layout plan has the same rule for every stage, not only the last: an area that joins the objective's area, is off the route and lies further from the attackers' start. When a stage has none, `add_rooms_beyond_objectives` adds a room with two halls behind that objective before the Builder runs. An area at the objective's own distance from the attackers does not count. `src/mapgen/spec/ring.py` holds the rules.

The ring search covers every area: the objective's own and the areas next to it. When fewer than 2 floor cells pass the rules, `ring_shortages` returns a `ring-points-short` finding that names the rules which turned the floor away, and lists them for each area within 750 units of the objective. `mapgen generate` adds it to the lint findings, so it is a design finding that costs a revision and never a pipeline fault. The written-map check (`check_written_map`) therefore only sees a shortage when a map was built outside that path. It refuses a build when a stage has fewer than 2 usable ring points, or a ring point breaks one of the rules above. A spawn point of another stage (a ring point or a spawn zone point) within 400 units of an objective is only a warning: `mapgen remote-build` and `mapgen generate` print it as a `note:` line, and `mapgen validate` lists it under `warnings` in its JSON (it does not fail the map). Compact maps cannot always avoid it. Ring points are in no spawn zone, so `validate` accepts them as the only points allowed outside a zone.
