# insurgency-mapgen specification

## Purpose

Build Insurgency (2014) co-op Checkpoint maps with no human working in Hammer. The design doc (shared separately) has the full vision: tiers, quality bar, architecture, feedback tooling and the reasons behind them. This file is the build reference for the parts being built now.

**Phase 1 is the measuring stick.** Before anything is generated, the project needs analyzers that describe what a good checkpoint map is, in numbers, using the 13 official checkpoint maps. Later phases judge generated maps against those numbers.

## Principles

Reviewers and workers enforce these.

1. **Valve and New World Interactive content never enters git or a public registry.** No BSPs, nav files, map scripts, materials, models or game binaries from the game in the repository, test fixtures or images pushed outside the private Harbor. The official maps live in a corpus directory outside the repository (see Corpus). Test fixtures are maps this project wrote itself.
2. **Every analyzer is deterministic and machine-readable first.** The same inputs give byte-identical JSON. Every human view (a plan image, a report page) is drawn from that JSON, never computed separately.
3. **Metrics are calibrated on the official corpus.** A metric is only useful once its spread across the 13 official maps is known. Analyzers are checked against facts about those maps that a person can confirm in game.
4. **Use maintained libraries for formats and algorithms.** srctools for BSP, VMF, KeyValues and VPK; numpy for geometry; trimesh (with its Embree back end) for ray casts; networkx for graphs. Write a parser only when no library reads the format (the Insurgency nav mesh), and record that choice in the code.
5. **Spec-ID provenance (from Phase 2).** Every brush and entity a generator writes carries the ID of the spec element that produced it, so every analyzer finding can point back at its cause.
6. **Layering rule (Phase 4).** Each level-0 term names the order that it grades. Level 0 carries out the order of level 1 and is graded on outcomes only: it reached the ordered point, the time it took, a fall, a hit and its damage, a throw that lands, a pickup done. No reward term grades the path taken (a path error, a round fired, a reload, a dwell) or pays for acting like the scripted policy (owner rule, 2026-12-16, issue 3531 and its clarification on issue 3532). Under a route order ("take this route", "via these points"), keeping to the ordered route is an outcome; under a destination order ("get to X"), only arrival and time are graded. Every level-0 order today is a destination order (one move point, no via points), so no stage grades the path. Those numbers are diagnostics. The one list of outcome terms is `curriculum.OUTCOME_TERMS`. Level 0 is never graded on a tactic, such as when to peek, when to reload or how long to stay in sight. Level 0's input is its own state (position, view, velocity, stance, ammo estimate, reload, weapon and recoil state), the order, and what the bot itself sees of the target that the order names (whether it is in sight, and its position while it is). It reads nothing else of level 1's or level 2's state. The reload, the gait, the crouch, the prone stance, the weapon switch and the fire mode come from the order, and the motor applies them. The jump, the lean and the slide are level 0's own. Level 1 chooses tactics and is scored on outcomes only: damage, deaths, time and the objective. No level-1 reward reads the intent error or any other measure of level 0's execution. That measure is a diagnostic.

## Environment

- **Agents** work in a Coder VM with no cluster and no game access. The official corpus is on the VM's persistent disk at `/workspace/corpus` (read-only; `MAPGEN_CORPUS` overrides the path), copied there by the operator.
- **The operator** (the owner's top-level Claude session) handles everything that needs the cluster, the game or the Steam account. That covers:
  - compiling maps with the `compile` image (Insurgency's vbsp, vvis and vrad under Wine);
  - running the dedicated server (nav generation, bot rounds and their logs);
  - running the game client (GPU screenshots, timedemos);
  - extending the corpus.

  Agents ask for these with a `needs-human` + `area:ops` issue that states exactly what to run and what to return.
- **CI** is the cluster's Tekton (`ci-insurgency-mapgen`). It has no game files, so it tests on synthetic data and on this project's own fixture maps.
- **Container images** (`images/`) are built by CI and pushed only to the private Harbor project `insurgency-mapgen`.

## Corpus

`/workspace/corpus/<map>/` for each official checkpoint map: buhriz, contact, district, drycanal, embassy, heights, market, ministry, revolt, siege, sinjar, tell and verticality (all `_coop`). Each directory holds:

| File | Source |
| --- | --- |
| `<map>.bsp` | `insurgency/maps/` |
| `<map>.nav` | `insurgency/maps/` (the shipped, hand-tuned nav mesh). contact_coop and verticality_coop ship no `_coop` nav: the game loads the base map's (`contact.nav`, `verticality.nav`), so the corpus holds those under the coop name, and the manifest says so |
| `<map>.txt` | the map script, from `maps/` inside `insurgency_misc_000.vpk` |
| `overview.txt` | `resource/overviews/<map>.txt` from the same VPK, if present |

`/workspace/corpus/models/` holds the `.mdl` file of every static prop that the maps use, and the `.phy` physics model next to it when the game has one. The files are at their game paths, in lower case. The sight analyzers count a static prop as solid only when its `.phy` file is there.

Plus `MANIFEST.json`, which lists every file with its size and sha256 and the game build it came from. The `models` object lists the model files. `mapgen corpus import` builds this directory from a game install, so the operator can rebuild it after a game update. Agents never write to the corpus.

## Architecture (Phase 1)

One Python package, `mapgen`, with a CLI of the same name. Every command reads files and writes JSON (and, where useful, images), with no shared state:

```
corpus import ─▶ corpus dir
                     │
          ┌──────────┴──────────┐
          ▼                     ▼
   map model (BSP entities,   nav graph (areas,
   collision geometry,        connections, ladders,
   map script)                hiding spots, places)
          └──────────┬──────────┘
                     ▼
   objective graph: per stage, the objective, its capture zone or cache,
   and the attacker and defender spawn zones in use
                     │
   ┌────────┬────────┼─────────┬──────────┬──────────┐
   ▼        ▼        ▼         ▼          ▼          ▼
 routes  sightlines exposure  spawn     objective   limits
                     & cover   safety    profile
   └────────┴────────┴────┬────┴──────────┴──────────┘
                          ▼
            corpus metric ranges ──▶ map report (HTML) + plan views (PNG)
```

- **Map model:** entities (spawn zones and points, control points, capture zones, caches, block zones, viewpoints), the world's collision brushes, displacements (terrain) and solid static props (as the convex pieces of their `.phy` physics models) as a triangle mesh for ray casts, and the parsed map script. Map-script entities (for example caches placed by the script) are merged in, marked as script-placed.
- **Nav graph:** the Insurgency nav format (version 16 in the shipped files; tug2's `gg2_stats2` is a reference reader) loaded into a networkx graph, with edge costs for walking, crouching, jumping and dropping.
- **Objective graph:** checkpoint stages in order. Each stage has its objective (capture zone or cache), and the spawn zones the map script enables for it, resolved to positions and nav areas.
- **Analyzers** each take a map and write one JSON document with a schema version. The metric definitions live in `docs/dev/metrics.md`, generated from the code.
- **Bot-log ingest:** parses dedicated-server logs (kills with positions, "stuck" bot events, round results) into the same coordinate frame, so plan views can show them. The operator supplies the logs.

## Testing

- **Unit and property tests** (pytest, hypothesis) on synthetic data: nav graphs and geometry built in code, small map scripts written in tests.
- **Fixture maps:** a handful of tiny maps this project writes as VMFs (a box, two rooms and a corridor, a checkpoint with two stages, a ladder, a displacement). The operator compiles them with the `compile` image and adds the BSPs and generated navs to `tests/fixtures/`. These are the project's own content, so they can be committed. Tests on them run in CI.
- **Corpus tests** (`make corpus-check`) run every analyzer on the corpus and compare against `tests/corpus/expected.json`: facts about the official maps, each confirmed by the operator in game or from the shipped files. They run on the VM, not in CI, because CI has no game files. A worker runs only the maps its change touches; the full run is a phase-end check.
- **In-game checks** are done by the operator at phase end, as listed in the acceptance checklist.

## Won't do in Phase 1

- Decompiling BSPs to VMF (BSPSource or similar).
- Workshop maps in the corpus.
- The reachability sweep (a brute-force player-hull flood), the draw-cost estimator and the textured renderer.
- Any map generation, VMF writing or linting, which is Phase 2.
- Learned models of any kind.
- A web service. Reports are static files.

## Repository layout

```
SPEC.md  CLAUDE.md  README.md  Makefile  flake.nix  pyproject.toml  uv.lock  ci.yaml
src/mapgen/        package: corpus/, model/ (bsp, nav, mapscript), analyze/, report/, cli.py
tests/             unit tests; fixtures/ (own maps); corpus/expected.json
docs/              README.md (audiences), user/, admin/, dev/, agents/
images/            compile/, client/ (operator-run container images)
.tekton/           CI runs
```

## Documentation plan

| Audience | Knows | Needs | Where |
| --- | --- | --- | --- |
| Owner | Insurgency, the cluster, the design doc | how to read a map report, what each metric means for play | `docs/user/` |
| Operator | the cluster, the images, the game setup | how to rebuild the corpus, compile fixtures, run bot rounds | `docs/admin/` |
| Developers and agents | Python, this repository | the data model, metric definitions (generated), how to add an analyzer | `docs/dev/` |
| Agents | the playbooks | process | `docs/agents/` |

## CI time

CI time is a cost on every change: longer runs mean slower and more expensive development, and a worker that waits more than about 5 minutes loses its prompt cache. The owner's guidance is to be smart about it rather than to meet a fixed number:

- Phase 1 has no game in CI, so a pull request run should stay **under 5 minutes**.
- Later stages that start a server or client have fixed start-up costs. They run only when the files they test change, in parallel with everything else, and their setup is measured step by step so it can be cut down.
- Workers report a noticeable change in CI time in the PR; the planner investigates when master runs grow. Only the owner sets a hard limit.
- Each sim path has a throughput budget that CI enforces: see Performance budgets in `docs/design/phase-4.md`.

## Phases

| Phase | Result the owner can use | Gate |
| --- | --- | --- |
| 1. Measure | A report for each of the 13 official checkpoint maps, plus corpus-wide ranges for every metric | Phase 1 checklist below |
| 2. Build | A hand-written spec becomes a playable checkpoint map: spec format, VMF writer with spec IDs, map-script writer, checkpoint validator, and a build service on the cluster for compile, nav and bot rounds (design: `docs/design/phase-2.md`) | `docs/acceptance/phase-2.md`: a hand-written spec loads on the server, bots play it, and its report reads inside the corpus ranges where intended |
| 3. Tier 1, playable greybox | Director + Builder loop (headless Claude Code), solvers, plan critics, bot match farm with SourceMod telemetry (design: `docs/design/phase-3.md`) | `docs/acceptance/phase-3.md`: 20 generated maps in a row pass every automated gate with no human fixes |
| 4. Playtest model | A fast simulator built from each map's nav mesh and BSP, calibrated against the engine; puppet players driven by the same policies inside the real game; a simulator pre-screen in the generator (design: `docs/design/phase-4.md`) | `docs/acceptance/phase-4.md`: the simulator ranks the stock maps the way the engine does, and the generator scores in the simulator and confirms in the engine |
| 5. Tier 2, community-good | Asset catalog, themed module kits, lighting, screenshot rig, vision critics, ratings and `!fb` notes | Blind rating at or above the median Workshop checkpoint map |
| 6. Tier 3, official-grade | Population search, pattern library, preference model, performance tuning, ship polish | Players can't tell it from official maps better than chance |

Later phases are listed at feature level. The planner breaks each one down when it starts, from the design doc.

## Phase 1 acceptance checklist

Owner-approved and frozen. Agents never add to it. Each scenario lists its tests on a `Tests:` line once they exist. **(O)** marks scenarios the operator verifies in the game or on the cluster.

**Corpus and models**

1. `mapgen corpus import <game dir> <out>` builds the corpus for all 13 maps with a manifest (same layout as the operator's), and a second run on the same install produces identical output.
2. For each corpus map, the map-script reader returns the attacking team, the ordered objective list and the spawn zone per stage exactly as written in the script.
3. For each corpus map, the BSP reader lists every spawn zone (with its team and enabled state), spawn point, control point, capture zone and cache, with positions and bounds.
4. Script-placed entities (ministry_coop's caches) appear in the map model with the script's positions, marked as script-placed.
5. The nav reader loads every shipped corpus nav file and every fixture nav. Area count, connection count and ladder count match the file, and the reader round-trips a fixture without loss.
6. For each corpus map, the objective graph gives every stage in order: objective position, capture zone or cache, and attacker and defender spawn zones, each resolved to nav areas.
7. **(O)** For three maps the operator picks, the objective order and spawn zones match what happens in a bot round on the server.

**Analyzers** (each writes JSON with a schema version, and runs on every corpus map)

8. Routes: walking distance and estimated travel time from the attacker spawn to each objective, per stage.
9. Routes: the number of distinct approaches to each objective (paths that share no chokepoint), with each approach's path.
10. Routes: chokepoints between consecutive objectives, ranked, with their positions.
11. Sightlines: distribution of sightline lengths from sampled standing eye positions, ray-cast against the world's collision geometry.
12. Sightlines: long open lanes (sightlines above a threshold that cross an approach) listed with endpoints.
13. Exposure: for each approach, the share of its length visible from defender positions near the objective, and the share with crouch or full cover within reach.
14. Spawn safety: shortest line of sight and shortest walk from each active spawn zone to space the enemy can reach, per stage.
15. Objective profile: capture zone or cache footprint, number of entrances, and the defender positions that see the objective.
16. Limits: each BSP lump and entity limit as percent used, with the largest contributors.
17. Bot-log ingest: a server log the operator supplies becomes kill, death and stuck-event points in map coordinates, with the stage each happened in.

**Corpus ranges and reports**

18. `mapgen corpus metrics` writes the spread (min, quartiles, max) of every metric across the 13 maps.
19. Each map has a plan view (top-down PNG) with layers for nav areas, objectives and spawn zones, routes, chokepoints, long lanes, and (when given) bot-log points.
20. **(O)** For three maps, the plan view's objective and spawn positions line up with the game's own overview of the same map.
21. Each map has an HTML report: plan views, every metric, and where the map falls in the corpus range for each.
22. An index page lists all 13 maps with their headline metrics side by side.
23. **(O)** On ministry_coop, the stuck events from a bot round on the generated nav (Phase 0) and on the shipped nav plot where the operator saw them; the report shows the difference.
24. The full corpus run (all analyzers, all 13 maps, reports) finishes in under 30 minutes on the agents' VM.
25. Every analyzer gives byte-identical JSON on two runs.

## Open questions

- Which sightline length counts as a "long lane" for Insurgency's weapons: set from the corpus distribution in Phase 1, then reviewed with the owner.
- How travel time is estimated (walk speed, crouch and climb penalties): start from the game's movement values, then check against bot round timings from the operator.
