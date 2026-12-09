# Generate a map from a brief

`mapgen generate` turns a [brief](brief.md) into a map with no person in the loop. A language model writes the map spec. The command checks each spec with the linter, the build service and the critics. It stops when a spec passes, or after a fixed number of tries.

## Before you start

- Run the command on the agents' VM. By default it runs `claude -p` with the login of the VM.
- To call the Anthropic API directly instead, set `ANTHROPIC_API_KEY` or pass `--llm api`. Use `--llm claude` to force `claude -p`. With the default `--llm auto`, the API is used only when the key is set. The command prints which backend ran. The API backend reports its cost from a price table in the code.
- Set `MAPGEN_BUILD_URL` and `MAPGEN_BUILD_TOKEN`. [Build a map on the build service](remote-build.md) says how.

## Run

```
mapgen brief new --seed 7 --out brief.yaml
mapgen generate brief.yaml
```

Each run does these steps:

1. The Director (one call to the model) turns the brief into a layout plan: the stages, the areas and the routes between them.
2. The Builder (one call to the model) turns the plan into a map spec.
3. The solvers fix the mechanical problems of the spec, and the linter checks it.
4. If the linter finds no problem, the build service compiles the map, makes the nav mesh, runs the objective check and plays three bot rounds with the director on (6 Security bots, the default director options). Without a human player, stock Security bots stay at spawn, so the kill and stuck items would measure nothing. `mapgen gate` plays its rounds the same way. The gate records the git commit of the tool's own checkout in its streak (whatever folder you run it from), so a build of the tool with the director on starts a new streak. If the commit cannot be found, the gate starts a new streak each run.
5. The critics turn the results into findings. A finding is blocking when it fails the gate.

If a revision has a blocking finding, the Builder gets the findings and writes the next revision. A revision is one answer of the Builder.

The command uses these flags:

- `--out DIR`: the folder for the records. The default is `./generate`.
- `--force`: replace `DIR/<map>/` when it exists. Without this flag, an existing folder is an error.
- `--max-revisions N`: the largest number of revisions. The default is 3.
- `--replay FILE`: replay a `transcript.json` of an earlier run. The command then calls neither the model nor the build service.
- `--round-minutes`, `--timescale`, `--wait-minutes`: the same as for `mapgen remote-build`.

## The outcome

- `passed`: a revision has no blocking finding. The command exits 0.
- `failed`: every revision up to `--max-revisions` has a blocking finding. The command exits 1.
- `error`: the model, the build service or the gate failed, for example at a usage limit. The revision that was in progress does not count. The command exits 1.

A pipeline fault also ends the run with `error`. It is a blocking finding that no change to the spec can fix, because it does not come from a spec element. Today there are two kinds. `validation_missing_file`: the build left out the `.nav`, `.txt` or `.ids.json` file. `written_map_mismatch`: before any build is sent, the VMF and map script are read back and compared with the spec, and they differ. A `capture` stage must have a capture zone and a control point and no `obj_weapon_cache`. A `cache` stage must have exactly one `obj_weapon_cache`, tied to its control point. The stage order and the number of spawn zones must match. The message names the stage and both kinds. `mapgen remote-build` and the gate run the same check and stop before they send a build. The run does not send it to the Director or the Builder, and it starts no new revision. A build that fails for a service reason (`infrastructure`, a timeout, no readable `summary.json`) also ends the run with `error`. Compile errors, leaks, lint findings, critic findings and `objective_check_failed` stay design findings and cost a revision.

An answer of the Builder that does not hold exactly one fenced `yaml` block, or whose YAML is not a valid spec, gets up to 2 repair retries. The same holds for the Director's layout plan. Each retry sends the error back to the Builder or the Director and does not count as a revision. When a spec still fails after 2 retries, the revision ends with one blocking `spec_unparseable` finding.

## The records

The command writes all records to `<out>/<map>/`. The map name contains only `a` to `z`, `0` to `9` and `_`.

| File | What it holds |
| --- | --- |
| `brief.yaml` | The brief. |
| `NN-director.prompt.md`, `NN-director.response.md` | The prompt and the answer of a Director call. `NN` counts every call of the run. |
| `NN-builder.prompt.md`, `NN-builder.response.md` | The prompt and the answer of a Builder call. |
| `plan.yaml` | The layout plan (`layout-plan` version 1). |
| `rNN.spec.yaml` | The spec of revision `NN`, after the solvers. |
| `rNN.plan-stage-N.png` | A top-down picture of stage `N` of revision `NN`, drawn from its spec: rooms and yards, openings, cover, the objective, both spawn zones and the ring points. It is there even when the linter stopped the revision. |
| `rNN.changes.json` | The changes that the solvers made to revision `NN`. |
| `rNN.summary.json` | The build summary of revision `NN`. It is missing when the linter stopped the revision. |
| `rNN.validation.json` | The validation findings of the compiled map. |
| `rNN.findings.json` | The findings of the critics on revision `NN`. |
| `rNN.build/` | The files that the build service returned. |
| `run.json` | The result of the run. |
| `transcript.json` | Every model answer and every build result, so that `--replay` can run the same run again. |

`run.json` holds these keys:

- `schema`: `{"name": "generate-run", "version": 1}`.
- `model` and `claude_version`: the model and the Claude Code version.
- `prompt_versions`: the version of each prompt template.
- `seed` and `brief_sha256`: the seed of the brief and the SHA-256 of the brief file.
- `revisions` and `outcome`: the revisions used and the outcome.
- `replans` and `replanned`: how many times the Director wrote a new layout plan, and the revision numbers. The loop asks again when the Builder's answer leaves every element that a blocking finding names the same as before. That revision then skips its build and counts as one revision.
- `schema_repairs`: one entry for each repair retry, with the `role` (`builder` or `director`), the `revision` (0 for the first plan), the `attempt` (1 or 2) and the `error` that was sent back. When a plan still fails after 2 retries, the run ends with `error`.
- `plan_repairs`: one entry for each room the generator added to a Director plan, with the `revision` and the `added_room` id. The generator adds a room behind an objective when no area that joins the objective's area lies further from the attackers' start, off the route. This holds for every stage, so the defenders have somewhere to spawn and the ring points have floor. It adds two halls too, each joined to the objective and to the room by an L-turn, so the room has two exits and no straight sight line into the objective.
- `error`: why the run ended with `error`, or `null`.
- `pipeline_fault`: when a pipeline fault ended the run, an object with the `revision`, the finding `kind` and its `message`. Otherwise `null`.
- `wall_seconds`: the time that the run took.
- `tokens`: over all calls, `input_tokens`, `output_tokens`, `cache_creation_input_tokens` and `cache_read_input_tokens`, and `total_cost_usd`, the cost in US dollars. `input_tokens` leaves out cached input, so the two cache counts show the real input. Each is `null` when Claude Code reports no value. Each call in `transcript.json` has the same five values. The command prints the total cost when it ends.

No prompt and no record contains game content.

## The simulator screen

The simulator can check each revision before the engine does. Add one of these flags to `mapgen generate` or `mapgen gate`:

- `--sim`: the build service compiles the revision and makes its nav mesh. The simulator then plays 200 rounds on it. Only a revision that passes goes on to the engine (the objective check and the bot rounds). A revision that fails is a blocking finding (`simulator_thresholds`) that goes back to the Builder, and it uses up a revision.
- `--sim-shadow`: every revision goes to both. A simulator failure does not stop the engine, and only the engine decides. Use it to count how often the two agree.
- `--sim-thresholds FILE`: the thresholds file. The default is `sim_thresholds.json` in the `mapgen/generate` package folder.

The flags exclude each other. Without a flag, the simulator is off. Keep it off until the simulator is calibrated on real engine data.

A revision fails when one of these values is outside the lowest-to-highest range of the 13 stock maps: attackers' objectives per round, the median seconds per objective, the share of rounds that take the first objective, the share of the defenders' alive time within 800 units of the objective, and how many of the first stage's routes at least 15% of rounds use (only for maps with 2 or more routes). A median that does not exist also fails.

### Exploit search (shadow mode)

Add `--exploit-search` to `mapgen generate` or `mapgen gate` to search each compiled revision for exploits. The search plays about 2000 simulated rounds. It stops starting new matches after 180 seconds. It starts from the best genomes (sets of policy parameters) in a co-evolution archive: pass one with `--exploit-archive archive.json`. Without it, the search uses the default policies.

It writes `rNN.exploit.json` in the map's folder and lists the findings that fired in `run.json`. It reports four findings, each with its numbers:

- `attackers_win_too_easily`: the best attackers take every objective in at least 90% of their rounds.
- `defenders_always_hold`: the best defenders stop the attackers in at least 90% of their rounds.
- `kills_at_spawn`: at least half of the kills (and at least 10) happen within 800 units of a spawn point.
- `one_route_decides`: on a stage with 2 or more routes, one route is the way in for at least 90% of the rounds that reach the objective (at least 10 rounds).

These findings never block a map. The design gives no numbers for them. The 90% and 50% limits are first values. The shadow runs record the numbers, so the limits can be set from the stock maps' range later.

Make the thresholds file after each calibration, with the fitted parameters of the calibration report:

```
mapgen sim thresholds calibration.json [--corpus DIR] [--out FILE] [--rounds 200]
```

The file holds the ranges, each stock map's values, the parameters and their hash. `mapgen generate` refuses a file made for another simulator version, or one whose parameters do not match their hash. Make it again whenever the parameters change. Simulator files of the stock maps are cached in `$MAPGEN_SIM_CACHE` (default `/workspace/sim-cache`), never in the repository.

The simulator needs the compiled map, so each revision first goes to the build service as a compile-only build (no rounds). The full build of that revision then reuses the map and nav of the compile-only build, so nothing compiles twice. A compile-only build that fails (a compile error or a leak) stops the run with a build service error.

`run.json` has a `sim` entry: `mode`, `simulator_version`, `thresholds_sha256` and `revisions`. Each revision has `simulator` (the verdict: `passed`, the `values` and the `violations`) and `engine` (`passed`, `failed` or `skipped`). The verdict is also in `r<NN>.sim.json`.

## `mapgen gate`

`mapgen gate` runs `mapgen generate` on briefs from consecutive seeds and keeps a streak of passing maps. The gate passes when the streak reaches 20.

```
mapgen gate [--out gate] [--from-seed N] [--target 20] [--max-maps 100] [--parallel 5] [--max-revisions 3]
```

- Each seed gives the same brief as `mapgen brief new --seed N`. The first call starts at seed 1. Later calls continue after the last seed. `--from-seed N` starts at seed `N` instead. Use it after a reset to move on to new seeds. It drops the results of seeds `N` and up, and the results before `N` too when they do not end at `N - 1`.
- A map that passes adds 1 to the streak. A map that fails sets the streak to 0.
- A run that ends with `error` (an LLM error, a usage limit, a build service failure) stops the gate. The error does not change the streak. The next call runs that seed again.
- `--parallel N` (default 5) runs up to `N` seeds at once, in consecutive order from the first seed. A new seed starts as soon as one ends. The gate records results in seed order, so a seed that ends early waits for every lower seed and `streak.json` does not depend on which seed ends first. The gate starts no new seed when the seeds already started could reach `--target`. After a failure it starts no new seed until the running seeds end, then goes on. After an `error` it starts no new seed. Running seeds below the error seed end and count. Running seeds above it end too, but the gate drops their results and runs them again on the next call. `--max-maps` counts seeds started. `--parallel 1` runs one seed at a time. Each seed uses the build service, so keep `N` at a level it handles (5 works).
- The command exits 0 when the streak reaches `--target`. It exits 1 when it stops with a lower streak or on an error.
- The records of each map are in `<out>/<map>/`, as for `mapgen generate`. A seed that runs again replaces its folder.

### `gate/streak.json`

| Key | What it holds |
| --- | --- |
| `schema` | `{"name": "gate-streak", "version": 1}`. |
| `environment` | The values the maps were made with: `git_commit`, `prompt_versions`, `model`, `claude_version`, `builder_tag`, `baselines_sha256`, and when the simulator is on, `sim_mode`, `sim_version` and `sim_thresholds_sha256`. |
| `maps` | One entry per map, in seed order: `seed`, `map`, `outcome`, `revisions`, `wall_seconds` and `tokens`. With the simulator on, an entry also has `sim`: the verdicts of each revision, as in `run.json`. |
| `streak` | The passing maps at the end of `maps`. A result counts only when every lower seed has a result. |
| `target`, `passed` | The streak that passes the gate, and whether the streak reached it. |
| `totals` | `maps`, `revisions`, `wall_seconds` and the five usage values of `tokens` (token counts and `total_cost_usd`) over all `maps`. A usage total is `null` when no map has a value. `mapgen gate` prints the total cost when it ends. |

When any value in `environment` differs from the current one, the gate drops the old results and starts a new streak. The builder image tag is the exception: the gate learns it from the first build, then compares each later build with it.
