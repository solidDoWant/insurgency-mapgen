# Phase 3 design: Tier 1, playable greybox

**Result:** `mapgen generate` turns a short brief into a playable checkpoint greybox with no human in the loop. An LLM writes and revises the map spec; code checks every revision with the Phase 1 analyzers and the Phase 2 build service; the loop stops when the map passes every automated gate or runs out of revisions. **Phase gate: 20 generated maps in a row pass every automated gate with no human fixes.**

The operator wrote this design. The owner chose where the loop runs, how the bot farm is built and how revisions are limited; the acceptance checklist (`docs/acceptance/phase-3.md`) is owner-approved and frozen like Phase 2's. Maps stay greyboxes with dev textures; art is Phase 4.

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
- **Later: a cluster service.** Unattended generation at scale (Phase 5's population search) will need the loop as a Temporal workflow. To keep that possible without a rewrite, the loop is a library (`mapgen.generate`) behind a small `LLM` interface with one method: send a prompt, get text. Phase 3 ships two implementations: the `claude -p` subprocess and a **recorded** one that replays saved responses for tests. Nothing in the loop may depend on the VM's paths or shell.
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
6. **telemetry:** the bots capture or destroy the first objective in at least one of the three rounds.

Plan critics don't block (Tier 1 is about playable, not good; Tier 2 judges quality).

**20 in a row:** `mapgen gate` draws briefs from consecutive seeds and runs `mapgen generate` on each. The streak counts passing maps and resets to 0 on any failure. The gate passes at 20. Any human change to the code, prompts or solvers during a streak starts a new streak. Briefs must cover 3, 4 and 5 stages, both objective types and both size classes.

## Testing and CI

- CI never calls an LLM and never builds on the cluster. The loop is tested with the **recorded LLM** and the build service's fake runner: recorded transcripts of real runs (the operator captures a few) drive deterministic loop tests.
- Solvers and critics are pure functions with unit and property tests (hypothesis).
- `make generate-check` (VM only, like `build-check`) runs one real `mapgen generate` on a fixed brief.
- The SourceMod plugin compiles in CI (spcomp in the builder image build), and its log-line parser has fixtures from a real round.

## Won't do in Phase 3

- Art, textures, props, lighting beyond decision 6, displacements (Phase 4).
- Human playtests and ratings (Phase 4).
- The loop as a cluster service (later; the interface above keeps it possible).
- Search over many candidates per brief (Phase 5).
- Maps with more than 5 stages, or larger than the medium size class.
- Fine-tuning or any model other than Claude via Claude Code.

## CI time

The new stages are unit tests for solvers, critics and the loop (recorded LLM), and the plugin compile in the builder image build. Expected added time on the `unit` stage: under 20 s, in parallel with the existing tests; the plugin compile adds under 30 s to builder image builds only.
