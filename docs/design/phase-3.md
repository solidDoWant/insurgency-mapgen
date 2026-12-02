# Phase 3 design: Tier 1, playable greybox

**Result:** `mapgen generate` turns a short brief into a playable checkpoint greybox with no human in the loop. An LLM writes and revises the map spec; code checks every revision with the Phase 1 analyzers and the Phase 2 build service; the loop stops when the map passes every automated gate or runs out of revisions. **Phase gate: 20 generated maps in a row pass every automated gate with no human fixes.**

The operator wrote this design. The owner chose where the loop runs, how the bot farm is built and how revisions are limited; the acceptance checklist (`docs/acceptance/phase-3.md`) is owner-approved and frozen like Phase 2's. Maps stay greyboxes with dev textures; art is Phase 5 (Tier 2; Phase 4 became the playtest model).

## The loop

```
brief ──▶ Director ──▶ layout plan ──▶ Builder ──▶ spec (YAML)
            ▲                                         │
            │                       solvers (deterministic fix-ups)
            │                                         ▼
            │                          lint ─▶ remote build (compile, nav,
            │                                  objective check, bot rounds
            │                                  with telemetry)
            │                                         ▼
            └───── feedback ◀── critics ◀── analyzers + summary + telemetry
```

- **Brief:** a small YAML file: map name, seed, stage count (3–5), objective mix (captures and caches), size class (small or medium), and an optional theme word. `mapgen brief new` writes a random one from a seed, so the gate can draw briefs without a person.
- **Director:** an LLM call that turns the brief into a **layout plan**: the stages in order, which area each objective sits in, the attacker's routes between stages (at least two per stage), and the intended pace (distances, open or tight). It works at the level of areas and stages, never coordinates.
- **Builder:** an LLM call that turns the layout plan into a full Phase 2 spec (`mapspec` v1): areas with coordinates, openings, ramps, cover, spawn zones and objectives. It may also be asked to revise a spec from feedback.
- **Solvers:** deterministic code that fixes mechanical problems so the LLM spends its effort on design: snapping to the grid, sizing ramps (`run ≥ height`), placing spawn points that clear walls, ramps and cover (decision 9 and #270), making every opening fit its shared wall, and sizing capture zones to the 128 minimum. A solver records every change it makes, so a critic can tell the LLM when the same problem keeps coming back.
- **Critics:** code that turns analyzer and build output into a short ranked list of findings, each naming the spec IDs it concerns:
  - **blocking:** lint errors, compile errors and leaks (mapped to spec IDs, Phase 2), validation findings, a failed objective check, bot rounds with no kills or a stuck rate over the limit, and stages the bots never reach (from telemetry);
  - **plan critics:** metrics outside the corpus range for their key (Phase 1 ranges: route count, chokepoints, objective distance, spawn exposure, sight lengths). These are non-blocking unless the brief's targets name them.
- **Feedback:** the critics' findings, the solvers' change log and the previous spec go back to the Builder for the next revision. If the Builder's revision doesn't change anything a blocking finding names, the loop asks the Director for a new layout plan instead.
- **Stopping:** the loop stops when a revision passes every blocking gate (the map **passes**), or after **`max_revisions`** revisions (the map **fails**). The default is **3**. The owner asked to start low and raise it only once rounds show measurable progress (fewer blocking findings per revision). The operator decides any change and records it as a decision.

## Where the LLM runs

- **Now: on the agents' VM.** `mapgen generate` runs headless Claude Code (`claude -p`) with the VM's existing login, so it uses the owner's subscription like the agents. No new cluster service.
- **Later: a cluster service.** Unattended generation at scale (Phase 6's population search) will need the loop as a Temporal workflow. To keep that possible without a rewrite, the loop is a library (`mapgen.generate`) behind a small `LLM` interface with one method: send a prompt, get text. Phase 3 ships two implementations: the `claude -p` subprocess and a **recorded** one that replays saved responses for tests. Nothing in the loop may depend on the VM's paths or shell.
- **Prompts** live in the repository (`src/mapgen/generate/prompts/`), versioned, with the spec schema and the corpus ranges included from code, not copied by hand.
- **Records:** every run writes `generate/<map>/` with the brief, each prompt and response, each spec revision, each build summary, the critics' findings and a `run.json` (model, prompt versions, seed, revisions, outcome, tokens if Claude reports them). No game content is ever in a prompt or a record.
- **Model:** the default model of the VM's Claude Code, recorded in `run.json`. Changing it is an operator decision.

## Bot farm and telemetry

The bot farm is the **existing build service**, not a new one: same namespace, queue, workflow and playtest activity.

- **Workers:** the cap rises from 2 to **4** (an infra-mk3 values change the operator makes in a PR for the owner). Generation keeps up to 4 builds in flight; baselines and builds share the queue.
- **SourceMod telemetry:** the 32-bit Linux round server gets **MetaMod:Source and SourceMod** (pinned versions, downloaded at image build from alliedmods.net, checksums in the repo; they are GPL and not game content) and a project plugin, `mapgen_telemetry` (SourcePawn, source in `images/builder/sourcemod/`, compiled at image build). It writes game-log lines:
  - stage start and end with the stage index and end reason;
  - each capture (`controlpoint_captured`) and cache destroyed (`object_destroyed`), with the team and time;
  - every bot's position, team and nav area every 5 seconds, as one line per sample;
  - stuck events as today.

  SourceMod's x64 bug (#2370) doesn't apply: rounds run on the 32-bit server (decision 36).
- **Summary:** `stages_reached` (decision 13 left it `null`) becomes real, with per-stage capture times. The position samples go into a per-round `telemetry.jsonl` artifact. The Phase 1 bot-log ingest reads it for plan views (kills, deaths, stuck points and movement heat).
- **Objective check:** the scripted check (decision 40) must pass on generated maps. #293 (the stage 1 capture by a teleported bot) is a Phase 3 prerequisite.

## The gate

A generated map **passes** when its final revision has:

1. no lint errors;
2. a successful build: no compile errors, no leak;
3. no validation findings;
4. a passing objective check: every stage's objective completes and the spawns move;
5. three bot rounds at the default time scale with kills in total > 0 and a pooled stuck rate at or under the limit (decision 16, baselines in `tests/corpus/expected.json`);
6. ~~**telemetry:** the bots capture or destroy the first objective in at least one of the three rounds.~~ Dropped (decision 44 on #50): the calibration below shows the official maps do not meet it.

Plan critics don't block (Tier 1 is about playable, not good; Tier 2 judges quality).

**20 in a row:** `mapgen gate` draws briefs from consecutive seeds and runs `mapgen generate` on each. The streak counts passing maps and resets to 0 on any failure. The gate passes at 20. Any human change to the code, prompts or solvers during a streak starts a new streak. Briefs must cover 3, 4 and 5 stages, both objective types and both size classes.

## Testing and CI

- CI never calls an LLM and never builds on the cluster. The loop is tested with the **recorded LLM** and the build service's fake runner: recorded transcripts of real runs (the operator captures a few) drive deterministic loop tests.
- Solvers and critics are pure functions with unit and property tests (hypothesis).
- `make generate-check` (VM only, like `build-check`) runs one real `mapgen generate` on a fixed brief.
- The SourceMod plugin compiles in CI (spcomp in the builder image build), and its log-line parser has fixtures from a real round.

## Won't do in Phase 3

- Art, textures, props, lighting beyond decision 6, displacements (Phase 5).
- Human playtests and ratings (Phase 5).
- The loop as a cluster service (later; the interface above keeps it possible).
- Search over many candidates per brief (Phase 6).
- Maps with more than 5 stages, or larger than the medium size class.
- Fine-tuning or any model other than Claude via Claude Code.

## CI time

The new stages are unit tests for solvers, critics and the loop (recorded LLM), and the plugin compile in the builder image build. Expected added time on the `unit` stage: under 20 s, in parallel with the existing tests; the plugin compile adds under 30 s to builder image builds only.

## Review decisions

The operator's answers to the Phase 3 design review (#298). They are part of this design and override anything above that they contradict. Numbers refer to the review's findings. The acceptance checklist is unchanged; these decisions only pin down how its scenarios are met.

**Gate and stopping**

1. **Caches (1).** A cache stage is done when `mapgen_telemetry` logs its `destroyed` event, for every stage including the last; "spawns moved" is no longer the cache signal. Until the plugin ships, `brief new` makes the **last stage a capture**, and the brief-conformance critic enforces it.
2. **Blocking = the gate (2).** The blocking findings are exactly gate items 0–5 (item 0 is brief conformance, decision 6 below), nothing more. "No kills" means none over the three rounds in total. Stages reached late or never are **non-blocking** findings.
3. **Gate item 6 is calibrated (18).** When the plugin ships, the operator re-runs the decision-16 baselines (ministry, embassy, siege, 3 × 15 game minutes) with telemetry and records `stages_reached` per round in `tests/corpus/expected.json`. Item 6 stays only if most official baseline rounds meet it; otherwise the operator replaces it with the corpus-calibrated rule.
   Result (decision 44 on #50): 1 of 9 baseline rounds completed the first objective, so item 6 became "Security bots reach the first objective" (a Security `pos` sample in stage 1's capture zone or within 256 units of its cache). That rule was calibrated on the same 9 rounds: only embassy_coop round 3 meets it, ministry_coop and siege_coop never. It does not stay, and item 6 is dropped. The values are in `tests/corpus/expected.json`.

**Briefs (3, 10)**

4. **Schema:** `brief: {version: 1}`, `name` (`[a-z0-9_]+`, BSP `mg_<name>_coop`, default `gen<seed:04d>`), `seed` (1 to 2³¹−1), `stages` (3–5), `objectives` (a list of `capture`/`cache`, one per stage, last `capture` until decision 1's plugin), `size` (`small`/`medium`), `theme` (optional, from a word list in the repository). ruamel.yaml safe mode and pydantic `extra="forbid"`, as for specs.
5. **Balanced by design:** stage count, size class and "has a cache" come from a fixed cycle of the 12 combinations, indexed by `(seed − 1) mod 12`; only cache positions and the theme are drawn, from `hashlib.sha256(f"{seed}:{field}")`. Never `random.choice`, `randint`, `shuffle` or numpy `Generator`. Any 12 consecutive seeds cover every value, so seeds 1–100 and any 20-map streak do too. `mapgen gate --from-seed N` continues after a reset.
6. **Brief conformance (6)** is a blocking critic at lint time (gate item 0): stage count = `brief.stages`, each stage's objective kind = `brief.objectives[i]`, and the x/y bounding box of all areas inside the size class: small ≤ 3072 × 3072, medium ≤ 6144 × 6144 (calibrate against the corpus footprints and record the result; change the numbers only by operator decision).

**Solvers (4)**

7. Each solver acts only on elements named by lint findings of its own codes, in this fixed order: **grid, openings, ramps, capture zones, spawns**. It changes only numeric fields of existing elements, in one documented direction:
   - grid: nearest multiple of 16, ties away from zero;
   - openings: move into the shared section first, then shrink, never below the player-fit minimum;
   - ramps: `run` = height difference rounded up to the grid;
   - capture zones: grow around the centre to 128, then shift to stay inside the area;
   - spawns: shift the zone inside its area; never lower `points`;
   - the map name is set from the brief.

   A solver never adds, deletes or renames an element, and never changes an `id`, a reference or a `kind`. A finding it can't fix stays and blocks. Change-log entries are `{solver, id, field, before, after}`, sorted by solver order and id. Tests: a clean spec is unchanged, and `solve(solve(s)) == solve(s)` (hypothesis).

**The loop (5, 8, 9, 11, 15, 16, 21)**

8. **Re-plan rule:** B is the set of spec IDs named by revision n's blocking findings. If B is empty, never re-plan. Otherwise compare the Builder's parsed output for n+1, **before** the solvers, with spec n **after** the solvers, element by element by id as canonical JSON. If every id in B is present and equal, the revision is unchanged: skip its build, call the Director, then the Builder. A re-plan counts as one revision. Record `replanned` in `run.json`.
9. **Counting:** revision 1 is the first spec, so a run has at most `max_revisions` Builder outputs. A response without exactly one fenced `yaml` block, or with YAML failing the schema, is a revision with a blocking `spec_unparseable` finding. LLM transport errors, usage limits, build `infrastructure` failures and `GateError` give the outcome **`error`**: no revision used, and `mapgen gate` stops without touching the streak and re-runs that seed when resumed.
10. **Isolation:** `claude -p` runs in an empty temporary directory, with built-in tools off, `--strict-mcp-config` with no servers, user settings, memory and `CLAUDE.md` not loaded (`--bare` or `--setting-sources` as available), no session persistence, `--output-format json`, and an explicit `--model`. Confirm the flag names with `claude --help` on the VM.
11. **Model:** pinned in code to **`claude-sonnet-5-5`** for both the Director and the Builder. Changing it (to Opus if the pass rate is poor) is an operator decision.
12. **The LLM interface** returns `{text, model, input_tokens, output_tokens}`, with `null` tokens when Claude reports none.
13. **Records:** `--out` defaults to `./generate`. The map name is checked against `[a-z0-9_]+` before it becomes a path, and an existing folder is an error unless `--force`. Files: `NN-director.prompt.md`, `NN-director.response.md` (the same for `-builder`), `rNN.spec.yaml`, `rNN.summary.json`, `rNN.findings.json` and `run.json` `{schema, model, claude_version, prompt_versions, seed, brief_sha256, revisions, replans, outcome, wall_seconds, tokens}`. The layout plan is YAML with a schema (`layout-plan` v1, ids `[a-z0-9_]+` that the Builder reuses as area and stage ids).
14. **The streak** is counted in **seed order**: a result is held until every lower seed has one. `gate/streak.json` (schema-versioned) records the git commit, prompt versions, model id, Claude Code version, builder image tag and baseline set, plus `{seed, map, outcome, revisions, wall_seconds, tokens}` per map. If any recorded value differs from the current one, `mapgen gate` starts a new streak.
15. **Recorded LLM:** replays in order (response k answers call k), stores each prompt's sha256 and fails on a mismatch. Prompts contain no build ids, times or token counts. Each recorded transcript also stores every revision's build summary and analyzer JSON (this project's maps, not game content), which the loop tests feed to the critics through the fake runner.

**Critics (12, 13, 14)**

16. **IDs per result:**
    - objective check: the stage id, its objective id and both spawn ids;
    - stuck rate: the elements within 256 units of each stuck cluster (decision 21), or every area id when there's no cluster;
    - no kills, and first objective not completed: stage 1's id, its spawn areas and its objective area;
    - `nav_failed` and `map_load_failed`: no ids.

    **Ranking:** blocking first, then gate item order, first spec id, code and message. The list is capped at 20; findings past 20 are dropped from the end, with a count.
17. **Plan critics never block in Phase 3.** They use exact `<analyzer>.<path>` keys from `analyze/ranges.py` with their scope (`map` or `stage`). "Outside" means below `min` or above `max` of `corpus-metrics` v1.
18. **Corpus ranges in CI:** commit the ranges document (numbers, metric keys and corpus map names only) as `src/mapgen/generate/corpus_ranges.json`, generated by a `make` target on the VM, stamped with the `MANIFEST.json` sha256. A corpus test checks it is current.

**Telemetry (7, 17, 22, 23)**

19. **Log lines:** `LogToGame` lines `mapgen_telemetry <event> key=value …`: `stage_start i=`, `stage_end i= reason=`, `captured i= team= t=`, `destroyed i= team= t=`, `pos uid= team= x= y= z= t=` (one line per live bot per sample). `t` is `GetGameTime()` minus the round start, in game seconds with 2 decimals; the timer runs every 5.0 game seconds from round start. The plugin logs no nav areas: the ingest finds each sample's area from `<map>.nav`. The ingest rounds x/y/z to whole units, writes JSON with `sort_keys`, and sorts by `(t, uid)`. Files are `telemetry-<round>.jsonl` (1-based) and go on decision 19's allow list. The operator confirms the timer runs in game time under `host_timescale` from the fixture round.
20. **`stages_reached`:** `rounds[i].stages_reached` is the number of objectives completed in that round, counting across the game rounds inside it (0 to N); `rounds[i].captures` is `[{stage, t}]`. The summary-level `stages_reached` is the maximum over rounds. Raise the summary `schema_version`.
21. **Scenario 11's test:** a pytest checks the pinned versions and sha256 values in `images/builder/sourcemod/` against the Dockerfile, and runs `spcomp` on the plugin when it's on PATH (skipping with a message otherwise).
22. **Scenario 13's layers:** kills, deaths and stuck points come from `server.log`; heat comes from the telemetry files, as `numpy.histogram2d` with 64-unit cells normalized to the maximum, drawn with Pillow.

**Content and docs (19, 20)**

23. **Scenario 10's tests:** a CI test that the prompt builder takes only the listed inputs (brief, plan, spec, findings, change log, schema, ranges file) and that every ranges value is a number, a metric key or a corpus map name; and a `corpus` test that no prompt or record of a recorded run contains any line of 24 or more characters from a corpus map script or entity lump.
24. **Decisions 40 and 41** are copied into `docs/design/phase-2.md`. #293 blocks every issue for scenarios 14–17. The working capture recipe for #293 is on that issue: `nb_stop 0`, `nb_blind 1`, `nb_player_move 0`, wait out spawn protection, `setpos_player <index> X Y Z`.
