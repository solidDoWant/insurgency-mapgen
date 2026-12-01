# Phase 2 design: build

**Result:** a hand-written map spec becomes a playable checkpoint map with no human in the loop. `mapgen build` turns a spec into a VMF and a map script; a build service on the cluster compiles them, generates the nav mesh and plays a bot round; the Phase 1 analyzers report on the result. The operator wrote this design; the owner delegated the decisions. It is fixed for the phase, like `SPEC.md`.

Phase 2 builds the machinery, not the creativity: specs are written by hand (an LLM writes them in Phase 3), and maps are greyboxes with dev textures (art is Phase 4).

## The pieces

```
spec (YAML) ──lint──▶ spec model ──▶ VMF writer ──▶ map.vmf ─┐
                                 └─▶ map-script writer ─▶ map.txt ─┤
                                                                    ▼
                build service (cluster, Temporal workflow): compile ─▶ nav_generate ─▶ bot round
                                                                    │
                              BSP, nav, logs, summary ◀─────────────┘
                                                                    ▼
                          checkpoint validator + Phase 1 analyzers + report
```

## 1. The map spec

A YAML file, `mapspec` version 1. Units are Hammer units, and every coordinate and size is a multiple of 16 (the build grid). North is +y. Every element has an `id` (lower case, `[a-z0-9_]+`, unique in the file); that id is its **spec ID**.

- `map`: `name` (the BSP name, `mg_<name>_coop`), `sky_height` (the height of the sky ceiling over yards), `light` (sun angle and brightness for `light_environment`).
- `areas`: axis-aligned boxes. Each has `id`, `kind` (`room`: floor, four walls and a ceiling; `yard`: floor and four walls, open to the sky), `min` (x, y, z of the floor corner) and `size` (x, y, z: inner width, depth and height). Areas may touch but never overlap.
- `openings`: gaps in the wall two touching areas share. `id`, `between` (two area ids), `offset` (from the shared wall's west or south end), `width`, `height`, and `kind` (`door`: from the floor up; `window`: from `sill` height up; `gap`: the whole wall height).
- `ramps`: a sloped floor joining two areas with different floor heights through an opening. `id`, `opening`, `run` (horizontal length). Slopes are at most 45°.
- `cover`: solid boxes inside an area. `id`, `area`, `min`, `size`. They block movement and sight.
- `stages`: in play order. Each has `id`, an `objective` (`capture` with a `zone` box, or `cache` with a `position`), an `attackers` and a `defenders` spawn (each an `area`, a `zone` box and a `points` count), and optional `block_zones` (boxes, team defenders). The attacking team is Security.
- `targets` (optional): metric ranges the author intends, for example the stage-1 walk distance from the attacker spawn, checked by the report against the corpus range.

`specs/examples/` holds the specs the phase uses, starting with `first.yaml`: three stages (capture, cache, capture) in about a dozen areas, two approaches per objective.

## 2. Spec linter

`mapgen spec lint <spec>` checks the spec before any geometry exists, and every other command runs it first. Every finding names the spec IDs involved and is one of:

- **Structure:** unknown keys, duplicate ids, references to ids that don't exist, sizes or coordinates off the 16-unit grid, overlapping areas, openings on walls the two areas don't share or wider than the wall, ramps steeper than 45°.
- **Player fit:** door openings at least 48 wide and 96 high, windows at least 48 high, rooms at least 96 high, cover that leaves no gap narrower than 48 where the spec means a path.
- **Objectives:** at least two stages, each with both spawns and an objective; capture zones at least 128 × 128; caches inside an area.
- **Reachability:** on the graph of areas joined by openings (windows excluded), every stage's attacker spawn area reaches its objective's area, and so does its defender spawn area.
- **Spawns:** at least 8 attacker and 16 defender points per stage, and room for them in the zone at 48-unit spacing.

## 3. VMF writer

`mapgen build <spec> --out DIR` writes `DIR/<name>.vmf` with srctools' VMF writer. Same spec, same bytes.

- **Geometry:** each area becomes 16-unit-thick slabs: floor, walls and (rooms) ceiling. Walls with openings are split into the solid pieces around the gap. Yards get a `tools/toolsskybox` ceiling at `sky_height`, and the whole map sits inside a sealed hull, so the map can't leak by construction. Cover boxes are solid brushes; ramps are wedge brushes.
- **Textures:** dev textures only (`dev/dev_measuregeneric01` for floors, `dev/dev_measurewall01` for walls, `tools/toolsnodraw` for faces nobody sees), aligned to world space.
- **Entities:** `light_environment` and `env_sun` from `map.light`; one `ins_viewpoint`; for each stage, `ins_spawnzone` brush entities for both teams (named `spawnzone_<n>`, team numbers 2 and 3) with `ins_spawnpoint`s on a 48-unit grid at least 8 units from any surface; `point_controlpoint` plus `trigger_capture_zone` for captures; `ins_blockzone` brushes; `info_player_start`. Caches are placed by the map script, as NWI recommends.
- **Spec IDs:** every brush is in a VMF visgroup named after the spec ID that produced it, and every entity carries a `mapgen_id` key with it. A compile error, analyzer finding or bot-log point can then be traced to its spec element.

## 4. Map-script writer and checkpoint validator

- `mapgen build` also writes `DIR/<name>.txt`: a `checkpoint` block with `AttackingTeam security`, the control point names in stage order, `spawnzones` by stage index, and an `entities` block placing each cache (`obj_weapon_cache` with its `ControlPoint`). The Phase 1 map-script reader reads it back to the same stages.
- `mapgen validate DIR/<name>.bsp` runs on a compiled map: the Phase 1 objective graph resolves every stage; spawn points sit inside their zone with 8 units of clearance; team numbers and control point links match the script; one `ins_viewpoint` exists; the limits analyzer stays under 80% of every limit. Findings name spec IDs, read back from `mapgen_id` keys and the stage names.

## 5. Build service

Agents have no cluster access, so compile and game runs go through a build service the operator deploys. Agents write it; the operator deploys and wires it. The build is a **Temporal workflow**, because it is a long, multi-step job that needs a queue, retries, durable state and, later, parallel builds, and because Phase 3's design loop (generate, build, analyze, critique, revise) is a Temporal workflow that uses this one as a child.

- **The workflow, `BuildMap`:** input is a build id and the location of the uploaded VMF and map script. Activities, in order:
  1. **compile:** Insurgency's tools under Wine (`compile-map`); on failure, return the parsed errors and stop.
  2. **nav:** `nav_generate` at the default view distance on the **x64 dedicated server under Wine** (GUI mode on Xvfb, controlled over RCON: `spikes/03-nav/RESULTS.md`).
  3. **bot round:** on the same server, 6 Security against 6 Insurgent bots, 15 minutes by default, logs on (`spikes/02-bot-vs-bot/RESULTS.md`).
  4. **collect:** write the BSP, nav, compile log, server log and a summary JSON (compile time, nav area count, kills, stuck events, rounds, stages reached) to the build's artifact folder.

  Each activity heartbeats, has a timeout and retries on infrastructure failures (a crashed server, a lost pod), but not on a compile error or a leak, which are results. Workflow and activity code is deterministic in the Temporal sense; anything that touches files, processes or the clock is an activity.
- **Workers:** one worker type on task queue `mapgen-build`, one build at a time per worker pod (the game server needs the pod's CPUs). Each pod has the Windows client volume read-only and its own ext4 clone of the dedicated server, plus the shared artifact volume. Workers scale on task-queue backlog with KEDA, from 0 to a small maximum, as other Temporal workers in the cluster do.
- **Gateway:** the agents' VM has no Temporal identity, and build artifacts exceed Temporal's payload size, so a small HTTP gateway is the agents' interface: `POST /builds` (tarball of VMF, map script and options; it stores them in the artifact volume and starts `BuildMap`), `GET /builds/<id>` (the workflow's status and summary), `GET /builds/<id>/<file>` (artifacts). `mapgen remote-build <spec>` builds locally, sends the request, waits and downloads into `DIR`.
- **Where and how it ships:** like `solidDoWant/media-processor`, the cluster's existing Temporal worker service:
  - a container image in `images/builder` (Wine, Xvfb, Python with the Temporal SDK `temporalio`, the worker and gateway code, no game files), pushed to the private Harbor like the other images;
  - a Helm chart in `deploy/chart` modelled on media-processor's: `config.temporal` (address, namespace, task queue, JWT from a file that tbot rotates, TLS with the cluster root CA, a KEDA API-key Secret), one controller per worker group plus the gateway, KEDA scaling on task-queue backlog, and volume mounts for the game files and artifacts. CI publishes the chart (it holds no game content).
  - The operator opens an infra-mk3 pull request that deploys it in the Kubernetes namespace `insurgency-mapgen`, labelled `temporal.home.arpa/enabled=true`, so the cluster creates the Temporal namespace `insurgency-mapgen`. The PR has: the HelmRelease, the Teleport bot, role, token and workload identity (`insurgency-mapgen:write`) with the tbot config, the KEDA-auth tbot Deployment (`insurgency-mapgen:read`), network policies (the agents' VM may reach the gateway only), the game-file volumes and their download jobs, alerts and a dashboard. **The owner approves and merges it**; nothing is deployed before that.
  - Game files: the dedicated server downloads anonymously (a Job); the Windows client needs the project's Steam account, whose saved login the operator copies or recreates in that namespace.
- **Content boundary:** the gateway serves only what a build produced from this project's own spec (the BSP, nav and logs of our map), never game files.
- **Tests:** workflow logic runs in CI with Temporal's test environment and fake activities that return canned artifacts. Real builds run on the VM tier against the deployed service (`make build-check`), not in CI.

## 6. The gate

Phase 2 is done when `specs/examples/first.yaml` goes through the whole loop: lint, build, remote compile, nav and bot round, validate and report, with these results: the server loads it in checkpoint mode; bots fight (kills in the log) with a stuck rate no worse than twice the median of shipped-nav corpus rounds measured the same way; and the report shows each declared `targets` metric inside the corpus range. The operator plays it in the game client and confirms the stages advance in order.

## Won't do in Phase 2

- Generating specs by program or LLM (Phase 3).
- Real textures, props, lighting design, cubemaps, overviews (Phase 4 onward).
- Displacements, ladders, curved geometry, water.
- Counterattack and wave tuning.
- vvis optimisation beyond what a box layout gets for free.

## CI time

Everything in sections 1–4 is fast, synthetic and runs in CI. The build service's real runs (minutes each) never run in CI: they run on the VM tier and in the operator's checks. A pull request run stays under 5 minutes.
