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
- **Textures:** dev textures only (`dev/dev_measuregeneric01` for floors and walls, as `dev/dev_measurewall01` does not exist in the game (operator report, #162 comment 7297938994); `tools/toolsnodraw` for faces that touch no playable air at all), aligned to world space.
- **Entities:** `light_environment` and `env_sun` from `map.light`; one `ins_viewpoint`; for each stage, `ins_spawnzone` brush entities for both teams (named `spawnzone_<n>`, team numbers 2 and 3) with `ins_spawnpoint`s on a 48-unit grid at least 8 units from any surface; `point_controlpoint` plus `trigger_capture_zone` for captures; an `env_explosion` named `boom_<stage id>` 24 units above each cache, for the objective check; `ins_blockzone` brushes; `info_player_start`. Caches are placed by the map script, as NWI recommends.
- **Spec IDs:** every brush is in a VMF visgroup named after the spec ID that produced it, and every entity carries a `mapgen_id` key with it. A compile error, analyzer finding or bot-log point can then be traced to its spec element.

## 4. Map-script writer and checkpoint validator

- `mapgen build` also writes `DIR/<name>.txt`: a `checkpoint` block with `AttackingTeam security`, the control point names in stage order, `spawnzones` by stage index, and an `entities` block placing each cache (`obj_weapon_cache` with its `ControlPoint`). The Phase 1 map-script reader reads it back to the same stages.
- `mapgen validate DIR/<name>.bsp` runs on a compiled map: the Phase 1 objective graph resolves every stage; spawn points sit inside their zone with 8 units of clearance; team numbers and control point links match the script; one `ins_viewpoint` exists; the limits analyzer stays under 80% of every limit. Findings name spec IDs, read back from `mapgen_id` keys and the stage names.

## 5. Build service

Agents have no cluster access, so compile and game runs go through a build service the operator deploys. Agents write it; the operator deploys and wires it. The build is a **Temporal workflow**, because it is a long, multi-step job that needs a queue, retries, durable state and, later, parallel builds, and because Phase 3's design loop (generate, build, analyze, critique, revise) is a Temporal workflow that uses this one as a child.

- **The workflow, `BuildMap`:** input is a build id and the location of the uploaded VMF and map script. Activities, in order:
  1. **compile:** Insurgency's tools under Wine (`compile-map`); on failure, return the parsed errors and stop.
  2. **nav:** `nav_generate` at the default view distance on the **x64 dedicated server under Wine** (GUI mode on Xvfb, controlled over RCON: the Phase 0 experiments, kept in git tag `phase-0-spikes`).
  3. **bot round:** on the same server, 6 Security against 6 Insurgent bots, 15 minutes by default, logs on (Phase 0 experiments, git tag `phase-0-spikes`).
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

**Open question for the owner:** should generated maps place ladders? Today they are on this list. The map inventory (`doors` analyzer) now lists the ladders and the jump-reachable surfaces outside the nav on the stock maps, which shows how much the stock maps use them. No decision yet.

## CI time

Everything in sections 1–4 is fast, synthetic and runs in CI. The build service's real runs (minutes each) never run in CI: they run on the VM tier and in the operator's checks. A pull request run stays under 5 minutes.

## Review decisions

The operator's answers to the Phase 2 design review (#124), on the owner's behalf. They are part of this design and override anything above that they contradict.

**Geometry**

1. **Walls (H1).** `min` and `size` are the inner box. Walls, floors and ceilings are 16-unit slabs outside it. Two areas share one wall when their inner boxes are exactly 16 apart on one axis and overlap on the others; the shared slab is written once. Stacked areas share one 16-unit floor/ceiling slab the same way. Inner boxes closer than 16 (or overlapping) are a lint error; farther than 16 gives two independent walls with solid space between.
2. **Floor changes and ramps (H6).** An opening between areas with different floor heights must have a `ramp`, or lint fails, and the reachability graph never uses it without one. The opening's bottom is at the higher floor. The ramp is a wedge in the lower area, as wide as the opening, against the shared wall, rising toward the opening from the lower floor to the higher one over `run` units: `run ≥ height difference` (at most 45°) and `run` no longer than the lower area's depth.
3. **Cover (H4, M7).** Drop "no gap narrower than 48". Instead, lint that cover never overlaps another cover box, an opening's 64-unit approach on either side, or a ramp. All coordinates (`cover`, `zone`, `position`) are absolute; lint that zones, caches and cover lie inside their stated area.
4. **Openings (M6).** `offset` is measured from the start (west or south end) of the **shared section** of the two walls. Lint: openings overlapping on one wall, `sill + height` above the wall, a window without `sill`, an opening outside the shared section. A wall shared with several areas has one shared section per pair.
5. **Yards and sky (M5).** Yard walls go up to `sky_height`, and `sky_height` must be at least 16 above every area's top (lint). Rooms next to yards are sealed by their own ceilings.
6. **Lights (M18).** One `light` per room, centred, 16 units under the ceiling, fixed brightness, so rooms aren't black in the client.

**Entities and script**

7. **Names and teams (M3, M12, M13).** Team 2 is Security, 3 is Insurgents. Stage index `i` (0-based) uses spawn zones named `spawnzone_{i+1}` for both teams; the script's `spawnzones` maps key `"i"` to that name. Each stage's control point is named after the stage's spec id. Cache stages: the script places `obj_weapon_cache` **and** its `point_controlpoint` (no team key, as in the stock scripts), with `disablespawns 1`, as ministry_coop does. Copy every other keyvalue from the SDK example (`sdk_coop_checkpoint`, in git tag `phase-0-spikes` under `spikes/04-wine-compile`) and the corpus entity lumps.
8. **Block zones (M16).** Optional in Phase 2 and unused by `first.yaml`. They need no stage linking until a later phase uses them.
9. **Spawn points (H9, M4).** The grid is anchored at the zone's `min` plus 24 on x and y, filled in x-then-y order; the writer takes the first `points` cells that pass the clearance test. Clearance: the player hull (32 × 32 × 72, origin at the bottom centre), lifted 1 unit off the floor, is at least 8 units from every wall, ceiling and cover brush (the floor doesn't count). Lint and validate use this same rule; validate tests it against the Phase 1 collision mesh.
10. **The spec-ID map (H5, M19).** `mapgen build` also writes `<map>.ids.json`: each VMF solid and entity id with its spec ID, and each spec element's world bounding box. A coordinate maps to the smallest element box containing it (ties: lowest spec ID). `validate` reads `<map>.nav`, `<map>.txt` and `<map>.ids.json` from the BSP's folder and reports any that are missing. It does not run lint (L2).
11. **File names (L1, M14).** Every file uses the full map name (`mg_<name>_coop.vmf`, `.txt`, `.ids.json`, `.bsp`, `.nav`). The build service renames whatever `nav_generate` writes (it may use the base name) to `<map>.nav`.

**Build service**

12. **Bot round recipe (M15).** Replaced by decision 36. On the x64 server: `mp_coop_ai_teammates 1`, `mp_coop_ai_teammate_count 0`, `ins_bot_add 6` (Security) and `ins_bot_add_t2 6` (Insurgents), then `mp_waitingforplayers_cancel 1` and `mp_restartround 1`, repeated until the log shows the round running. Bots are counted from "entered the game" lines. The operator confirms this recipe on the x64 server before the service issues start.
13. **Stages reached (C1).** Not measurable in Phase 2: the stock server logs no captures, and SourceMod is buggy on the x64 server. The summary reports `stages_reached: null`. Scenario 18 requires only a played round with kills; stage progression is the operator's check in scenario 24. Capture telemetry comes with the Phase 3 bot farm.
14. **A round counts (M11)** when it reaches its length or ends with `Round_Win` after at least 5 minutes. The summary records the end reason.
15. **No nav fix-up in Phase 2 (H8).** Box layouts with ramps and no drops must pass as `nav_generate` makes them. If `first` fails scenario 19, the phase pauses for a design change from the operator; agents don't add a fix-up step.
16. **Baseline for the stuck rate (H3, H7).** The service gets a second request kind, `POST /baselines {map, rounds}`: it runs a **stock** map from the server clone with its shipped nav, skipping compile and nav generation, and returns only the server log and the summary, never game files. Server logs and summaries of stock-map rounds are allowed in responses, on the VM and in the repository. The operator runs it once on ministry_coop, embassy_coop and siege_coop, two 15-minute rounds each, and the numbers go in `tests/corpus/expected.json`. Stuck rate = stuck events ÷ (bots × minutes the round ran). Scenario 19's limit is `max(2 × baseline median, 0.2)` stuck events per bot-minute.
17. **Time (H2).** Scenario 23's 30 minutes covers one round of the default length, measured from submission to the last artifact, excluding time waiting in the queue. Scenario 19's three rounds are a separate `remote-build --rounds 3` run.
18. **Faults for tests (H10, L8).** `mapgen remote-build --vmf FILE` (test use only) sends a hand-edited VMF instead of building one. Scenario 16 plants its faults by editing the built `first` BSP's entity lump with srctools. The operator compiles three project-made VMFs (clean, leaking, failing) and commits their real compile logs as fixtures for the CI fake runner. A leak test VMF is written without the hull and with one yard wall missing. Compile errors are: a `**** leaked ****` line, a vbsp/vvis/vrad line starting with `Error` or naming a `MAX_MAP_` overflow, a non-zero exit, or a missing output.
19. **Requests and artifacts (M9, H11).** Uploads are at most 50 MB; extraction rejects absolute paths, `..`, links and anything outside the build folder. Every API call carries a bearer token from a Secret. Options: `rounds` (1–3), `round_minutes` (5–30, default 15), `bots_per_team` (default 6). The artifact endpoint serves only `<map>.bsp`, `<map>.nav`, `<map>.lin`, `compile.log`, `server.log` and `summary.json`, copied into a separate output folder at the end of a build, never files from the server clone. The summary JSON has a schema version and reads kills and stuck events with the Phase 1 bot-log ingest.

**Reports and tests**

20. **Targets (M1, L9).** `targets` is a list of `{metric: "<analyzer>.<path>", stage: <index or null>, min, max}`. Scenario 21 checks each value is inside the author's `[min, max]`; the report also shows the corpus min–max. `first.yaml`'s author picks targets that the corpus range contains.
21. **Findings near elements (M8).** "Elements around" a point: spec elements whose box is within 256 units. A stuck cluster: connected components of stuck events linked within 128 units, at least 5 events.
22. **Smaller points.** Reachability in scenario 17 means the routes analyzer finds a path from the stage's spawn areas to its objective's areas (M10). Scenario 8's flood fill uses a 16-unit voxel grid with sky brushes as solid (L3). A scenario that needs the service and finds it unreachable counts as not passing (L5). Byte-identical output covers the VMF, the script and the id map, not compile outputs or the nav (L6). Allowed libraries: ruamel.yaml (safe mode, duplicate keys are errors) and pydantic (`extra="forbid"`) for specs (M17); numpy plus scipy for the flood fill, networkx for clusters (L7). An early issue writes `specs/examples/first.yaml`, which must pass its own lint, and blocks scenarios 1 and 6 (L4).

**Build service runtime (second answers: N1–N10)**

23. **Activities (N1).** `BuildMap` has two activities. `compile` writes the BSP and its logs to the build's folder on the shared `build-artifacts` volume. `playtest` runs on one pod from start to end: it makes the pod's fresh server clone, copies the BSP in, runs `nav_generate`, then every requested round, then copies the nav and logs out. No server state crosses activities; only files on `build-artifacts` do.
24. **Scaling (N2).** *The scaling part is replaced by decision 38; the SIGTERM drain and the grace period stay.* KEDA scales the workers on the `mapgen-build` task-queue backlog: minimum 0, maximum 2, cooldown 900 s. On SIGTERM a worker stops polling and finishes its running activity; `terminationGracePeriodSeconds` is 6600 (longer than the longest playtest: 3 rounds × 30 minutes plus nav and setup). The gateway runs as one replica, never scaled to zero.
25. **Timeouts and retries (N3).** `compile`: start-to-close 60 minutes, heartbeat 2 minutes. `playtest`: start-to-close `rounds × round_minutes + 30` minutes, heartbeat 2 minutes. Both: at most 3 attempts, and only infrastructure failures retry (pod lost, Wine or server failing to start, heartbeat timeout). Map results never retry: compile errors, leaks, a failed `nav_generate`, too few bots. A server crash while loading our map retries once on a fresh clone; if it crashes again, that is the result `map_load_failed`.
26. **Failed builds still report (N4, N5).** Every build ends with `summary.json`, whatever happened, plus whatever logs and files it got to (`compile.log` and `<map>.lin` after a failed compile). The build states are `queued`, `running`, `succeeded` and `failed`. A failed build's summary has `failure`, one of `compile_error`, `leak`, `nav_failed`, `map_load_failed`, `bot_round_failed` or `infrastructure`. The agents choose the rest of the JSON fields and document them in `docs/user`.
27. **Ids, layout and retention (N8).** The build id is the Temporal workflow id, `build-<ULID>`. Artifacts go in `/artifacts/<build id>/` on `build-artifacts`. The gateway deletes builds older than 14 days.
28. **Gateway access (N6, D7).** URL `https://mapgen-build.<cluster domain>`, given to the VM as `MAPGEN_BUILD_URL`, with the token in `MAPGEN_BUILD_TOKEN`. `GET /healthz` needs no token and returns 200 when the gateway can reach Temporal.
29. **Tests (N7, N9, N10).** CI tests the workflow with the Temporal Python SDK's time-skipping test environment. Its server binary is pinned and baked into the CI image, so tests download nothing. Workflow and activity inputs and outputs are versioned dataclasses; the agents settle the wording findings.

**Build service runtime (third answer)**

36. **The bot round runs on the Linux server (replaces decision 12).** This is the owner's decision in #49 (comment 7299595280).
    - The x64 server under Wine only generates the nav. It runs only in GUI mode on Xvfb with a 24-bit screen (`Xvfb :99 -screen 0 1024x768x24`, `DISPLAY=:99`). An 8-bit screen or no display crashes it in `CTextConsoleWin32::GetLine`. Its log file is buffered, and `log off` flushes it.
    - The round runs on the 32-bit Linux server (`srcds_linux` from the same dedicated-server clone, on the pod's ext4 volume). It loads the nav that the x64 server wrote. Its stdin is the console, so no RCON is needed. After the console prints `Setting breakpad`, the worker waits until the console has printed nothing for 5 s (at most 45 s), then writes this recipe one line at a time (the same commands as `tests/botlogs/README.md`) and logs each sent command with its time in `console-linux.log`: `log on`, `sv_logecho 1`, `mp_checkpoint_counterattack_disable 1`, `ins_bot_count_checkpoint` with the Insurgent count, `mp_coop_ai_teammates 1`, `mp_coop_ai_teammate_count 0`, `ins_bot_add_t2 6`, `ins_bot_add 6`, `mp_waitingforplayers_cancel 1`, `mp_restartround 1`. Every 60 s without a bot in the game log, and until `GR_STATE_RND_RUNNING` shows, it re-sends the last two commands (at most twice). Until both a Security and an Insurgent bot have joined, it also re-sends them. With a team still missing 3 minutes after the recipe, the round stops and fails as `bot_round_failed` with the console tail.
    - Bot counts in the summary come from `entered the game` and `joined team` lines.
    - The builder image has the 32-bit runtime of the Linux server, as the spike server pod has.
    - Not tested yet: whether the Linux server loads a nav generated at view distance 6000. The first real build tests that. If it fails, the phase pauses for the operator.

37. **Engine time scale for bot rounds (experiment).** This is the owner's approval in #49 (comment 7303836832). Build and baseline requests take an optional `timescale`, an integer from 1 to 8. ~~The default is 1, so builds and the gate's baselines do not change.~~ Replaced by decision 39: the default is 4. When it is not 1, the Linux server gets `sv_cheats 1` and `host_timescale <n>` right after both teams' bots have joined, and the wait for the round end shrinks by that factor. Rounds are measured in game time: `minutes` is wall minutes × `timescale`, and the stuck rate uses game minutes. Each round also reports `timescale`, `wall_minutes` and the server's frame time (`null` until a console format is confirmed). The operator compares runs. A later decision sets any new default.

39. **Default time scale 4, and three 15-minute rounds (replaces the default in decision 37).** This is the operator's decision in #230 (comment 7307068547). Three Ministry runs at each setting showed that time scale 4 agrees with time scale 1 within noise. One round of 10 to 15 minutes is too noisy for the stuck-rate gate at any speed.
    - Builds and baselines default to `timescale` 4. The range stays 1 to 8.
    - Builds and baselines default to 3 rounds of 15 game-minutes: about 11 real minutes at time scale 4, and 45 game-minutes per map.
    - The gate compares builds and baselines at the same time scale. Each summary records it, and the gate refuses to compare different time scales.

38. **The worker runs as a KEDA `ScaledJob` (replaces the scaling part of decision 24).** This is the operator's decision in #49 (comment 7306254321). The worker never runs more than one replica as a Deployment: this cluster's KEDA has no metrics API server (`v1beta1.external.metrics.k8s.io` is not registered). A `ScaledObject` only switches 0↔1; the HPA that would go 1→2 fails with `FailedGetExternalMetric`. So every build and baseline ran one at a time. The worker now runs as a `ScaledJob`, the pattern the cluster's other Temporal workers use. The `ScaledJob` controller does not need the metrics API. Engine checks and baselines later got their own task queues (`mapgen-build-engine-check`, `mapgen-build-baseline`), each with its own `ScaledJob`; the baseline group is capped (`worker.baselineMaxReplicas`, default 4), so a crowd of long baselines cannot hold every worker (operator instruction).
    - One Job per polling interval while the `mapgen-build` queue has a backlog: `maxReplicaCount: 2`, `pollingInterval: 30`.
    - **Idle exit:** the worker polls, runs activities, and exits 0 after `MAPGEN_WORKER_IDLE_EXIT_AFTER` (default 5 minutes) with nothing running. Scaling needs no SIGTERM drain any more; the drain stays for pod deletion.
    - `terminationGracePeriodSeconds` stays 6600. Job `backoffLimit: 0` (Temporal retries activities, not Kubernetes). `ttlSecondsAfterFinished: 900`.
    - The chart renders the `ScaledJob` and its `TriggerAuthentication` instead of the Deployment and `ScaledObject`. Pod spec, volumes, labels and env stay the same, so infra-mk3 needs no change.
    - **Per-worker client clone.** This is the operator's addition in #49 (comment 7306967575). The `client-windows` volume is a Ceph RBD ReadWriteOnce volume, which attaches to one node at a time, so a second worker on another node waited with `FailedAttachVolume`. Each worker pod now gets its own clone of it, a generic ephemeral volume with a `dataSource` of the `volumes.clientWindows` claim (30Gi, the `volumes.serverStorageClass` class), mounted read-only at `/game/client`, like the `server` volume. The client does not move to CephFS: the game's 32-bit tools break on 64-bit inode numbers.

**How the build service ships (D1–D9)**

30. **The chart contract (D1, D6).** The chart is the project's own, with no library-chart dependency. Its values follow media-processor's `config.temporal` shape:

    ```yaml
    image: {repository: "", tag: "", digest: ""}   # set by the HelmRelease and by CI packaging
    imagePullSecrets: [harbor-pull]
    config:
      temporal:
        address: temporal-frontend.data.svc.cluster.local:7233
        namespace: insurgency-mapgen
        taskQueue: mapgen-build
        apiKey: {value: file:///var/run/teleport/jwt/jwt_svid}
        tls: {enabled: true, caCert: {secretKeyRef: {name: root-ca-pub-cert, key: ca.pem}}}
        keda: {apiKey: {secretKeyRef: {name: insurgency-mapgen-temporal-keda-auth, key: jwt_svid}}}
    tbot: {configMap: insurgency-mapgen-tbot-config}   # sidecar in both pods; JWT emptyDir at /var/run/teleport/jwt
    gateway: {tokenSecret: {name: mapgen-build-token, key: token}, port: 8080}
    worker: {maxReplicas: 2, baselineMaxReplicas: 4, engineCheckMaxReplicas: 1, terminationGracePeriodSeconds: 6600}
    volumes:
      clientWindows: client-windows       # PVC, mounted read-only on workers only
      serverGolden: dedicated-server      # dataSource of each worker's generic ephemeral volume, storage class ssd-replicated-3x (ext4 RBD)
      artifacts: build-artifacts          # RWX CephFS, gateway and workers
    ```

    The fixed names (release `insurgency-mapgen`, controllers `gateway` and `worker`, ServiceAccount `insurgency-mapgen`, health port 8081, metrics port 9090) are in my comment on #124. Write this shape into `values.schema.json`. These are written out here because agents can't read media-processor or infra-mk3.
31. **The builder image (D2).** It is built from the repository root with `images/builder/Dockerfile`. It installs `mapgen` from `uv.lock` and adds Wine and the runtime tools. Its push runs also trigger on `src/**`, `pyproject.toml` and `uv.lock`. Its tag follows the commit (`sha-<12 hex>`), not a hand-bumped `IMAGE_REVISION`, so every merged service change gets a new image. It goes to the private Harbor only, like the other images.
32. **The chart (D3).** CI packages `deploy/chart` on pushes to master that change the chart or the builder image. It pushes the package to `oci://<harbor>/insurgency-mapgen/charts/insurgency-mapgen` as `ci-release`. The package's `appVersion` and `image.tag`/`image.digest` are that build's. Its `version` is `0.1.<number of commits on master>`. Add `helm` to the flake. The chart's files never name the Harbor host; the HelmRelease supplies it. If `helm push` through registrygate fails, file a `needs-human` + `area:ops` issue and the operator fixes the credential.
33. **Updates (D4).** The infra-mk3 OCIRepository follows the semver range `>=0.1.0 <1.0.0`. The owner approves the range once, when they approve the deployment PR. After that, a merged builder change deploys itself within Flux's interval, with no new infra PR. Changes to the chart's contract (decision 30) still need the operator first.
34. **Chart checks (D5, D8).** A `chart` stage in `ci.yaml` for `deploy/**` runs `helm lint --strict`, `helm template` (defaults and `deploy/chart/ci-values.yaml`), `kubeconform -strict` against Kubernetes 1.37 plus pinned KEDA CRD schemas, and `scripts/check-images.py` on the rendered output. Add a pytest on the rendered YAML: the gateway mounts no game-file volume, and workers mount the client read-only. Add `kubeconform` to the flake. The Steam login lives only on the `steam-home` volume in the cluster, never in an image or the chart. The summary includes the server's `PatchVersion`, read from `steam.inf`.
