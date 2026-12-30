# Training dashboard

`mapgen sim dashboard RUN_DIR [--out FILE]` generates a standalone HTML report from a training run folder (default: `RUN_DIR/dashboard.html`). The single-page report requires no server, JavaScript, or network access and opens directly from disk. Links to checkpoints and replays are relative to the output file, so keep the page in the run folder or pass an `--out` path where relative links still resolve.

## Run folder layout

Every file is optional so dashboards can render while a run is still in progress.

| Path | Contents |
| --- | --- |
| `config.yaml` | Run configuration displayed on the page. `name` sets the page title; `stage` provides the stage name if `metrics.jsonl` has none. |
| `metrics.jsonl` | One JSON object per line with a numeric `step`. `stage`, `rounds_per_minute`, and `workers` populate the summary; all other numeric fields plot as learning curves. |
| `checkpoints/` | One file or directory per checkpoint, each listed with a link. |
| `exams/level1_exam.json` | Level-1 exam output. Level-1 stage pages display its diagnostic `observations` table by skill tier (including `blast_damage` share from known grenades and friendly blast damage per throw), `not_measured` badges naming any missing field, and `setup_balance` (scripted-vs-scripted win shares, draws, and rounds per region/goal pair; asymmetric setups are always shown, never filtered). Level-1 stage pages also plot damage concentration from `concentration_<side>_<ratio>` fields in PPO `metrics.jsonl` rows when present. |
| `exams/league.json` | Level-1 league history (`mapgen.sim.league`). Level-1 stage pages show win rates against each pool member by step. |
| `exams/*.json` | Per-exam objects with `checkpoint`, `stage`, `summary`, `scores`, and `elo`. `mapgen.sim.elo` rates checkpoints against frozen pool members and the scripted benchmark (fixed at 1000). |
| `run.json` | Optional run metadata. Pinned `level1` and `level0` checkpoint records add summary rows showing the 12-char SHA-256 prefix, fingerprint, and any `fields` / `models_changed`, `reason`, and `failing` exam rules. Badges: `[stale]` for `retrain` or `reexamine-failed`, `[re-examined]` for `reexamined`, none for `ok`. The static/live site displays the same rows in a "Pinned lower-level checkpoints" section on stage pages. |
| `replays/` | `.mp4`, `.gif`, and `.npz` files. A `checkpoints/step-N.*` entry with a matching `replays/step-N.mp4` or `.gif` gets a `replay video` link. |

Runs with `curriculum: level1` in `config.yaml` are mapped through `mapgen.report.level1_run`: `metrics.jsonl` rows have `phase: ppo` and update counter `step` mapped to `u + 1` under stage `level1-1-one-v-one` (preserving `phase_step` without plotting it). While training runs, the trainer writes `phase.json` (`setup`, then `training` with completed updates) and `stages.json` (`training`, `passed`, `failed`). Refused configs or resumes raise `Level1InputError` without mutating state. Stopped runs remain `training` at their last step, resumed runs log immediately from that step, and the live site marks stale heartbeats as `paused`.

Output is deterministic (byte-identical for the same folder) and all folder text is HTML-escaped. Malformed `metrics.jsonl` lines or exam files raise an error naming the file.

## Exam replay GIFs

`mapgen sim exam-replays RUN_DIR` renders each `replays/step-N.json` exam trajectory as a top-down `replays/step-N.gif` (first four exam scenarios sequentially: bot, aim vector, target, and hit aim line) using the `mapgen sim render` renderer. Pillow produces deterministic GIF bytes for identical trajectories. Re-run after new checkpoints and rebuild the dashboard.

## Multi-page curriculum site

`mapgen sim dashboard RUN_DIR --site --out SITE_DIR` writes a static multi-page site with zero server, CDN, or network dependencies. `site.js` handles theme persistence (header toggle cycles `auto` / `light` / `dark`), renders SVG charts from each figure's `Values` table, and drives checkpoint comparison and copy buttons. Without JavaScript, the underlying data tables remain visible. Colors and fonts live in `site.css` CSS variables, and output is deterministic.

Build a local preview from the synthetic fixture:

```sh
mapgen sim dashboard tests/fixtures/synthetic_run --site --out /tmp/preview
```

`tests/fixtures/synthetic_run/make.py` generates the fixture (synthetic data, no game content); re-run and commit after format changes.

| Page | Purpose |
| --- | --- |
| `index.html` | Curriculum overview: stages grouped by level with status, start time, duration, checkpoint, and margin; current stage progress and ETA (`unknown` until a rate exists); and an Alerts box showing at most one sustained regression (active training stage, main PPO exam metrics below best for 3 consecutive exams beyond noise) plus stalled metrics. Stage pages list every drop. |
| `stage-NAME.html` | Stage deep-dive: learning curves, pass verdict and margins, train vs. hold-out gap, skill/range/urgency/weapon breakdowns, and replay links. |
| `checkpoints.html` | Checkpoint explorer: per-stage exam tables with regression flags and multi-checkpoint side-by-side comparison cards. At viewport widths of 1100 px or wider, stage headers and table headers stay sticky while scrolling. |
| `episode-STEP-K.html` | Redirect to `player.html` with that checkpoint and episode selected. |
| `player.html` | Interactive 2D/3D replay player (`?a=STEP`, plus `&b=STEP` for side-by-side comparison). |
| `run.html` | Run configuration, commit hash, device, throughput history, JIT compile log, and resume command. |

### Core training runs

A `run.json` with `schema: "core_train_run"` identifies a unified-core run (ignoring any adjacent `curriculum.json` or `phase.json`). `mapgen.report.core_site` builds `index.html`, `checkpoints.html`, and `run.html`. Overview shows stages, gameplay performance, exam tables, and a collapsed "PPO & optimizer health" section with `metrics.jsonl` curves. Passing a parent directory containing multiple core runs (e.g. `l0`, `l1`, `l2`) generates a top-level comparison page.

A stage is marked `passed` only when `exams.json` confirms it, overriding `"passed"` in `stages.json`. Exam tables show model scores alongside scripted and random baselines and list every `pass.*` condition with failures highlighted. Without an exam, a completed stage displays as `finished, no exam`. `stages.json` and `heartbeat.json` are optional. Truncated `metrics.jsonl` lines are skipped and counted; `NaN` and `Infinity` values are omitted from charts.

"Gameplay performance" reads `scores` from `exams.json`, keeping each stage separate so 1v1 and 8v8 exams are never mixed on one chart. Each stage section renders:

- **KPI cards** showing the latest score, delta vs. the previous exam (`+`/`-`, `better`/`worse`, color-coded), baselines, and best value so far. Lower is better for deaths, damage taken, aim error, extreme pitch fraction, team kills, and stuck-walking fraction; higher is better for all other metrics (including empty-mag reload rate).
- **Exam comparison table** with pass conditions, verdicts, and latest-vs-previous deltas.
- **Per-metric step charts** for every score recorded by the stage's exams.
- **Per-map breakdown** from `MAP_kills` and `MAP_obj` keys.

Core tracked metrics (round win rate, Elo, gate score, kills, team kills, objectives, objective progress, stuck while walking, empty-mag reload rate, yaw/pitch aim error) always appear on cards and comparison tables; unrecorded metrics read `not measured`, never `0`. `elo` and `gate_score` may live at top-level or inside `scores`. Aliases `aim_yaw_error_deg`, `aim_pitch_error_deg`, `kills`, `team_kills`, and `objectives` normalize to the canonical keys.

Baseline reference lines render only when the exam provides `scripted_`, `random_`, or `idle_` (or `baseline.<who>.`) values. Non-stepped checkpoints (such as `latest`) are omitted from step charts with a note.

The overview opens with alerts (`mapgen.report.core_alerts`):

- **Regression:** A tracked metric drops more than 5% worse than its best prior value across 3 consecutive stepped exams (requires at least 4 stepped exams per stage; missing scores and sentinel `0.0` values for `stuck_walk_frac` / `directive_progress_u` are skipped).
- **Stalled:** Any metric in `WATCHED_METRICS`, `mean_reward`, or `her_mean_reward` stays identical across the last 3 `metrics.jsonl` rows.
- **Clip / Freeze:** Collision findings from `collision_audit.json`. Consecutive ticks for one bot collapse into one finding; 5 display inline and the rest collapse into a details list.

If `exams.json` is absent, `exams_raw.json` is read instead (unreadable exam files show a `Not checked` alert).

Generate `collision_audit.json` from replays with:

```sh
scripts/sim/fuzz-collision.py MAPS_DIR --replay RUN/replays/step-00000000.json --json-out RUN/collision_audit.json
```

Pass `--replay` once per replay file. Findings with step, episode, tick, and bot link directly to `player.html?a=STEP&episode=K&tick=T&bot=B`. Movement-test findings (no `--replay`) omit the link. Missing or malformed audit files are silently ignored.

### Core run replays

`python -m mapgen.sim.core_replays RUN_DIR MAPS_DIR` replays held-out exam maps from saved checkpoints (accepting a level directory or a parent containing `l0`/`l1`) and writes player files into `replays/`, enabling `player.html`. Match `--held-out`, `--episodes`, `--max-ticks`, and `--seed` to the exam config. Level 2 is rejected (core exams do not run a commander).

When `step-N.json` includes a `players` array, the player renders the full match: blue attackers, red defenders, white rings on the model-controlled team, crosses for dead players, stance shapes (disc = standing, small ringed disc = crouched, elongated = prone), look ticks, yellow shot tracers, and yellow objective capture rings. Clicking a player opens a floating card showing team, HP, ammo, stance, lean, speed, and weapon stats (hover/focus weapon name), plus quick actions for camera follow, 1P eye, path toggle, spread cone, and inspector. Older replays without weapon or spread fields gracefully omit them.

In Layers, **Paths** toggles trajectory display (`None`, `Selected`, `Model team`, `Attackers`, `Defenders`, `All`); a single path ramps dark-to-light while multiple paths use distinct colors matched to roster underlines. The **Events** tab logs kills, deaths, hits, shots, reloads, weapon switches, and captures with category/player filters and type toggles (shots off by default). Clicking any event jumps to its tick. The 3D view requires `--serve --maps`.

### Curriculum stage definitions

`src/mapgen/sim/curriculum.py` defines each stage's `level`, `metrics` (key, label, direction), pass `rules` (comparing policy against scripted benchmark, warm start, or fixed threshold with margin), and inspector `fields`. The trainer writes this definition to `curriculum.json` (falling back to code if absent), so adding a stage requires no dashboard edits.

Optional files read by the site:

| Path | Contents |
| --- | --- |
| `curriculum.json` | Stage definitions as above. |
| `stages.json` | `current`, `step`, `stopped_unbuilt`, `eta_seconds`, and per-stage entries with `state` (`training`, `exam pending`, `passed`, `failed`), `started`, `duration_seconds`, `checkpoint`, and `margin`. With `continue_after_cap`, failed capped stages show as `capped`. With `advance_on_fail` (`continued: true`), failed stages show as `failed (continued)` with an overview warning, and subsequent stages carry a `started after X failed` note. Unlisted stages are `not started`. |
| `exams.json` | Trainer exam records, optionally including `stage`, `elo`, and `skills`. |
| `metrics.jsonl`, `timing.jsonl` | Per-step training metrics tagged by stage, plus wall-clock timing for throughput and ETA. Level-0 trainers log training metrics and `exam_<key>` at checkpoints without overwriting rollout `return`. When `own_return` is logged, the stage page plots own-stage rollouts alongside the greedy exam return; otherwise it falls back to whole-batch `return`. |
| `run.json` | `commit`, `device`, `resume_command`, and (for level-1/level-2) pinned lower-level checkpoint metadata (`source`, `path`, `sha256`, `fingerprint`, `check`, `models_changed`). |

A stage metric flags a regression when its training-split exam drops more than 5% worse than the stage's best prior exam. Markers render only on that metric's chart within its x-range, with tooltips stating the drop and best checkpoint. Series whose total span stays within 5% of peak magnitude label as `plateaued`, and y-axes span at least 10% of peak magnitude to avoid magnifying noise. Stall detection watches `return`, losses (`WATCHED_METRICS` in `mapgen.report.site`), and stage-declared metrics across the last 3 rows; hyperparameters and schedules are never flagged.

If `exams.json` is missing in a core level folder, `exams_raw.json` supplies scores, baselines, Elo, and gate score without pass verdicts. `best_checkpoint.json` populates the run comparison matrix only.

### Exam metric labels

Under the layering rule (`SPEC.md`), runs with level-0 order inputs carry no tactical reward shaping terms (`exposed`, `bad_reload`, `miss_extra`, grenade dwell). `bad_reload_seconds`, `exposed_seconds`, and `dwell` remain as diagnostics until their exam rules are retired. Level-1 exams report tactics as diagnostic observations (`exposure`, `misses`, `grenade_landing`, `reload_timing`, plus `intent_error` with alerts via `mapgen.sim.level1intent` against the pinned level-0 scripted `path_error` limit when available). `exposure` and `reload_timing` (count of reloads started with an enemy in sight) are always measured; `misses`, `grenade_landing`, and `intent_error` show `not_measured` when recorded without a level-0 motor behind the learners. `level2pin.examine_level1` runs the pinned level-0 checkpoint (verified by SHA-256) and writes `exams/level1_exam.json`.

Metric labels, descriptions, and directions live in `FAMILIES` in `mapgen.sim.metric_help` and drive both the dashboard and the tables below. Per-kind variants (`flat`, `slope`, `stairs`, `drop`, etc.) group under their family header.

| Key | Label | Better | What it measures |
| --- | --- | --- | --- |
| `reach_rate` | Reach rate | ↑ | Fraction of exam episodes where the bot reached its goal (per kind: `KIND regions only`) |
| `time` | Time to goal | ↓ | Mean seconds to reach the goal (per kind: `KIND regions only`) |
| `fall_rate` | Fall rate | ↓ | Fraction of exam episodes with fall damage (per kind: `KIND regions only`) |
| `fall_health` | Fall damage | ↓ | Mean HP lost to falls per episode (per kind: `KIND regions only`) |
| `speed_held` | Ordered speed held | ↑ | Fraction of steps within 15% of ordered speed (walk, run, or crouch) on flat, slope, and stairs episodes (per kind: `KIND orders only`) |
| `stance_held` | Ordered stance held | ↑ | Fraction of steps matching the ordered stance (standing or crouched) (per kind: `KIND orders only`) |
| `ordered_reach_rate` | Ordered reach rate | ↑ | Fraction of ordered episodes reaching the goal (denominator for time ratio) (per kind: `KIND orders only`) |
| `time_ratio` | Path time ratio | ↓ | Mean actual-to-ordered travel time for episodes reaching the goal (under 1 is faster than ordered) (per kind: `KIND orders only`) |
| `final_distance` | Final distance to goal | ↓ | Median distance (units) from the goal at episode end (per kind: `KIND regions only`) |
| `final_distance_p90` | Final distance to goal (p90) | ↓ | 90th-percentile distance (units) from the goal at episode end (per kind: `KIND regions only`) |
| `closest_distance` | Closest distance to goal | ↓ | Median minimum distance (units) reached from the goal (per kind: `KIND regions only`) |
| `hit_rate` | Hit rate | ↑ | Fraction of shots hitting the target (per kind: `KIND targets only`) |
| `hit_rate_in_sight` | Hit rate in sight | ↑ | Fraction of in-sight, fire-ordered steps scoring a hit (per kind: `KIND targets only`) |
| `carried_out_rate` | Orders completed | ↑ | Fraction of ordered peeks and corner pies completed (watch point held, returned to cover) (per kind: `KIND orders only`) |
| `health_removed` | Damage dealt | ↑ | Mean HP dealt to the target in fire-ordered episodes (per kind: `KIND episodes only`) |
| `health_lost` | Damage taken | ↓ | Mean HP lost to the target per episode (per kind: `KIND episodes only`) |
| `fired_against_order_rate` | Hold-fire violations | ↓ | Fraction of hold-fire episodes where the bot fired anyway (per kind: `KIND episodes only`) |
| `time_to_first_hit` | Time to first hit | ↓ | Mean seconds to first ordered hit (full episode duration if none) (per kind: `KIND targets only`) |
| `on_point_rate` | Turn-on-point rate | ↑ | Fraction of turn-ordered episodes where aim reached the ordered point (per kind: `KIND points only`) |
| `time_to_point` | Time to ordered point | ↓ | Mean seconds until aim reached the ordered point (full episode if never) (per kind: `KIND points only`) |
| `kill_rate` | Kill rate | ↑ | Fraction of fire-ordered episodes where the bot killed the target (per kind: `KIND episodes only`) |
| `time_to_kill` | Time to kill | ↓ | Mean seconds to kill the target (full episode if it survived) (per kind: `KIND episodes only`) |
| `health_per_second_in_sight` | DPS in sight | ↑ | Mean HP dealt per second while the living target is in sight (per kind: `KIND episodes only`) |
| `time_to_goal` | Time to goal (all episodes) | ↓ | Mean seconds to reach the goal (full episode duration if unreached) (per kind: `KIND episodes only`) |
| `reload_seconds` | Ordered reload time | ↓ | Mean seconds from reload order to completion (per kind: `KIND episodes only`) |
| `episodes` | Episodes | ↑ | Exam episode count (per kind: `KIND only`) |
| `setups_rejected` | Rejected setups | ↓ | Exam setups redrawn due to insufficient target visibility along the route (per kind: `KIND targets only`) |
| `fire_on_target` | Moving-target hit rate | ↑ | Fraction of in-sight rounds hitting a moving target |
| `fire_on_target_run` | Run-speed hit rate | ↑ | Fraction of in-sight rounds hitting while moving at least 125 u/s under orders |
| `ordered_fire_rate` | Ordered fire rate | ↑ | Rounds per second while in sight with fire ordered (excluding lowered weapon) |
| `rounds_against_order` | Hold-fire rounds | ↓ | Mean rounds per episode fired during a hold-fire order |
| `bad_reload_seconds` | Poor reload timing (s) | ↓ | Mean avoidable downtime (s) in sight: wasted firing time from premature reloads plus time spent empty without reloading |
| `lead` | Target lead | ↑ | Mean degrees aimed ahead of a moving target (diagnostic only; bullets are hitscan) |
| `exposed_seconds` | Exposure time | ↓ | Mean seconds spent in the target's line of sight (per kind: `KIND scenario only`) |
| `success` | Grenades on target | ↑ | Fraction of grenade throws detonating near the target (per kind: `KIND throws only`) |
| `error` | Grenade landing error | ↓ | Mean detonation distance (units) from the target (per kind: `KIND throws only`) |
| `dwell` | Grenade fuse dwell | ↓ | Mean seconds a grenade sat on the ground before detonating (per kind: `KIND throws only`) |
| `path_error` | Path error | ↓ | Mean distance (units) from the bot to its planned route |
| `return` | Return | ↑ | Mean total episode reward |
| `lives_ratio` | Lives ratio | ↑ | Enemy lives taken per friendly life lost |
| `exchange_ratio` | Exchange ratio | ↑ | Enemies killed per friendly death |
| `objective_success` | Objectives captured | ↑ | Fraction of exam rounds capturing the objective |
| `attack_lead` | Attack margin | ↑ | Margin above 1.1x scripted commander attack score (mid tier, mid skill) |
| `attack_lead_stock` | Attack margin (stock bots) | ↑ | Margin above 1.1x scripted commander attack score vs. stock bots |
| `defend_lead` | Defense margin | ↑ | Margin below 0.9x scripted defenders' objective loss rate |
| `exam_rules_held` | Exam rules passing | ↑ | Fraction of attack and defense exam pass rules satisfied |
| `win_rate` | Round win rate | ↑ | Fraction of exam rounds won |

### Training metric labels

Unified-core runs log these fields per iteration. Metrics without a fixed good/bad direction omit the arrow.

| Key | Label | Better | What it measures |
| --- | --- | --- | --- |
| `mean_reward` | Mean reward per step | ↑ | Environment reward per rollout step before HER relabeling |
| `explained_variance` | Explained variance | ↑ | Fraction of return variance explained by the value network (1.0 = exact) |
| `value_loss` | Value loss | none | Value network loss (also small when reward variance is low) |
| `policy_loss` | Policy loss | none | PPO clipped surrogate loss (not a direct measure of play strength) |
| `entropy` | Entropy | none | Action distribution entropy summed across action dimensions |
| `approx_kl` | Approx KL | none | Approximate KL divergence of the policy update; high values trigger early epoch stop |
| `clip_fraction` | Clip fraction | none | Fraction of samples clipped by the PPO ratio bound |
| `epochs_run` | Epochs run | none | PPO epochs executed in the iteration |
| `her_mean_reward` | HER step reward | none | Step reward after HER relabeling (1 on achieved goal, 0 otherwise) |
| `her_relabeled_frac` | HER relabeled fraction | none | Fraction of rollout steps relabeled with a future achieved goal |
| `pickup_completion_rate` | Pickup completion rate | ↑ | Cumulative completed / issued pickup orders (0 if none issued) |
| `train_cache_damage` | Training cache damage | ↑ | Total explosive damage dealt to weapon caches during the rollout iteration |
| `pickup_ordered` | Pickup orders (iter) | none | Pickup orders issued this iteration |
| `pickup_completed` | Pickups completed (iter) | none | Pickup orders completed this iteration |
| `pickup_ordered_total` | Pickup orders (total) | none | Cumulative pickup orders issued |
| `pickup_completed_total` | Pickups completed (total) | none | Cumulative pickup orders completed |
| `pfsp_opponent_win_rate` | Opponent win rate | none | Running win rate against the current iteration's opponent |
| `pfsp_opponent_idx` | Opponent slot | none | Opponent pool index (slot 0 = scripted baseline) |
| `pfsp_pool_size` | Opponent pool size | none | Total opponents in the PFSP pool |
| `pfsp_episodes` | PFSP episodes | none | Completed episodes contributing to opponent win rate this iteration |
| `pfsp_use_learned` | Learned opponent | none | 1 if playing a learned snapshot, 0 if playing the scripted baseline |

Aim, move-and-shoot, positional, and movement exams also break down scores by starting range bucket (`mapgen.sim.ranges`): `close` (under 300 u), `mid` (300–1000 u), and `long` (1000–3000 u) using `hit_rate_<bucket>`, `time_to_first_hit_<bucket>`, `reach_rate_<bucket>`, and `episodes_<bucket>`. Aim exams additionally record `range_episodes_drawn_<bucket>` and `range_fallbacks_<bucket>`; buckets with fallbacks display an explicit badge so unfillable range targets are never silent. Empty buckets show `not measured`, never `0`.

### Light episode records and re-simulation

Training does not log per-tick full state. Instead, exams emit compact light records at `replays/step-N.episode-K.light.json` (`episode-light/1`, schema in `mapgen.report.episode_schema`): seed, checkpoint step, commit, tick duration, per-bot actions, and ~1 Hz position keyframes (~1.5 KB per 60-tick 4-bot episode).

To inspect an episode in detail, the live dashboard re-simulates it with recorded actions forced (deterministic across GPU training and CPU inspection) and caches `replays/step-N.episode-K.full.json` (`episode-full/1`) containing stage-declared `INSPECTOR_FIELDS` plus events. Positions are verified against keyframes; drift beyond `resim.tolerance` hides the inspector with a drift notice. Deleting a referenced checkpoint prevents rebuilding its replay.

The replay player (`mapgen.report.player`, `player.html`, `player.js`) renders `replays/step-N.json` on a 2D canvas alongside an optional 3D iframe. Features:

- **Playback & comparison:** Play/pause, scrub bar, speed control (`0.25x`–`4x`), frame stepping, episode/map filters, and synchronized dual-checkpoint compare mode (warning if seeds differ). Episodes with an `end` marker stop at completion and grey out trailing frozen frames unless `Play past end` is checked.
- **2D map detail:** Walkable navmesh tiles shaded by elevation, collision-mesh wall slices at the nearest eye height (hysteresis of 24 u; pinnable via Layers), faint outside-region nav areas, cyan region outline, route up to goal, red drop arrows, aim line with Z-height deltas, and full legend tooltips. Wall slices derive from game geometry, so keep `replays/` local.
- **Workspace layout (above 1000 px):** Single-screen non-scrolling flex column:
  - **Top bar:** Checkpoint, compare, episode, and map pickers; live match status; 2D/3D/Both mode switch; side panel toggle.
  - **Viewport:** Side-by-side 2D canvas (auto-resizing) and 3D iframe, with loading/status overlays.
  - **Side panel:** `Match & Roster` (players, task, result), `Events` (filterable event log), and `Inspector` (bot fields + health/ammo/event strip).
  - **Bottom dock:** Scrub bar with clickable event marks, playback controls, camera modes, Layers, Legend, and `?` shortcut modal.
- **Responsive layout (1000 px or narrower):** Panels stack vertically with scrolling while the dock stays sticky at the bottom.
- **Centralized UI copy & shortcuts:** `mapgen.report.copy` holds copy for the replay player, 3D viewer, run overview, and core pages (injected as JSON blocks read by `ui.js`), plus `SHORTCUTS` shared by the `?` modal, `player.js`, and `map3d.js`. Curriculum and sweep copy lives in `site.py`, `sweep_site.py`, and `site.js`.
- **Event log & URL deep links:** Matched kill+death+killer-hit events collapse into one row (`A0 killed D1`) with a pink `TK` badge for friendly fire (never suicides). Consecutive shot bursts within 2 frames collapse (`A3 fired ×25`). URL state (`player.html?a=STEP&b=STEP&episode=K&tick=T&bot=B&side=b`) updates while paused; out-of-range ticks clamp and invalid checkpoints fall back to the first available with a dismissible notice.
- **Security:** Replay files must resolve strictly inside `RUN_DIR/replays/`; all run-folder text is written via `textContent`. Static sites embed replay JSON inline and disable on-demand re-simulation (directing users to `--serve`); live sites fetch `/api/replays/...` lazily and call `/api/resim?step=N&episode=K` on demand.

## Screenshots and browser tests

The dev shell omits Chromium to keep the CI image lean; the flake exposes nixpkgs `chromium` on demand:

```sh
make dashboard-shots                 # synthetic demo run -> /tmp/dashboard-shots
make dashboard-shots RUN=path/to/run OUT=/tmp/my-shots
make dashboard-shots RUN=sweep       # demo sweep (or pass a real sweep folder)
```

This renders `{index,stage,checkpoints,player}-{1920,1440}.png` (or `sweep-{overview,trials,charts,compare,run}-{1920,1440}.png`). Always keep `OUT` outside the repository.

Browser tests carry `@pytest.mark.browser` and use `Browser` from `mapgen.report.headless_browser` (skipped automatically when no browser is available):

```sh
MAPGEN_BROWSER="$(scripts/dashboard-browser.sh)" ./scripts/agents/pytest-capped.sh -m browser
```

## Live server

`mapgen sim dashboard RUN_DIR --serve [--port 8000] [--host ADDRESS] [--allow-host HOST] [--allow-all-hosts]` runs `mapgen.report.live`. A background thread watches the run folder every second and rebuilds pages only on change; HTTP requests serve directly from the latest build. `live.js` polls `/api/progress` every 3 seconds and swaps `main` in place when `revision` changes while preserving scroll position, open `details` panels, and checked checkpoints (showing a reload banner if selections are active). `metrics.html` pulls `/api/metrics` and plots every numeric column with smoothing and plateau bands.

Asset URLs include `?v=VERSION` (`mapgen.report.assets`, hashed from assets and page code). If `asset_version` changes on a live server restart, open pages show a Reload banner.

### Serving multiple runs and levels

```sh
mapgen sim dashboard ~/cal --serve --maps EXPORT_DIR
```

`mapgen.report.runs` serves a directory of runs (`<run>/{l0,l1,l2}/`) or direct level folders (`l0/`, `l1/`, `l2/`):

- The top page compares runs (newest/highest name first; top 3 expanded, rest collapsed) with `L0`, `L1`, and `L2` columns. Scores are never compared across levels.
- Missing exams or collision audits show `not checked`.
- A switcher bar below the header jumps between runs and levels while staying on the current page (falling back to `index.html` if the target lacks that page).
- Added or removed runs appear dynamically without restarting; only discovered directory names are routable.
- Map data is shared across runs, and the 8 most recently viewed levels stay cached.
- Folders containing sweeps (or legacy runs without level subdirectories) route to the sweep dashboard.

The live player fetches `/api/replays/index.json` every 3 seconds and loads `step-N.json` on demand, caching parsed replays per file revision. 2D ground tiles render once onto an offscreen canvas; 3D frames render on demand.

Optional `stages.json` fields (`plateaued`, `plateau_from`, `plateau_to`, `best_checkpoint`, `plateau_flat`, `plateau_window`, `rule_results`) populate live stage facts, plateau bands, and best-checkpoint badges (`best so far`, `handed on`, `failed at best`, `ended by request`).

The server allows `GET` and `HEAD` only, validates `Host` headers, confines static file serving strictly to `replays/` and `checkpoints/`, skips truncated trailing `metrics.jsonl` lines, and returns HTTP 503 for earlier malformed lines.

### Remote access and Host validation

By default, the server binds to `127.0.0.1` and accepts only `127.0.0.1` or `localhost` in the `Host` header.

| Flag | Effect |
| --- | --- |
| `--host ADDRESS` | Bind address (also automatically allowed in `Host`). |
| `--allow-host HOST` | Add an allowed `Host` name or IP without port (repeatable). |
| `--allow-all-hosts` | Disable `Host` header validation. |

For LAN access, bind to a network interface and allow the hostnames/IPs clients will use:

```sh
mapgen sim dashboard RUN_DIR --serve --host 0.0.0.0 --allow-host gpu-box --allow-host 192.168.1.20
```

Use `--allow-host` alone behind a local reverse proxy. From Windows to WSL, try `http://localhost:8000/` first before binding to the WSL IP. Host matching is exact, case-insensitive, port-stripped, and accepts IPv6 with or without brackets.

The server has no authentication. Binding to a network address exposes run files to anyone who can reach the port. `Host` validation defends browsers against DNS rebinding; avoid `--allow-all-hosts` in favor of `--allow-host`.

## Sweep dashboard

`mapgen sim dashboard SWEEP_DIR --site --out SITE_DIR` (or `--serve`) builds the sweep dashboard (`mapgen.report.sweep_site`, `sweep_charts`) when `status.json` has `schema: "sweep_status"` (`docs/dev/sim-sweep.md`). Pointing at a parent directory containing sweeps and standalone runs generates a top-level index with `All runs` breadcrumbs.

| Page | Contents |
| --- | --- |
| `index.html` | Trial status counts, chosen trial (smallest model within noise band of top score) with size-comparison table, elapsed/ETA (or completion timestamp when finished), GPU memory/state, stall alert, and best-score curve. |
| `trials.html` | Sortable table of all trials (settings, score, seed mean ± spread, duration, PPO stats, reason, seed run links) with horizontal scrolling and pinned trial/status/score columns. |
| `charts.html` | Optuna PED-ANOVA parameter importance and score-vs-setting scatter plots. |
| `compare.html` | Side-by-side hold-out exam means and learning curves for selected trials (`?t=1,3,6`). |
| `trial-NNNN/seed-S/` | Standard run dashboard for each seed with breadcrumb back to the sweep. |

A stall alert fires when 6 consecutive completed trials fail to beat the best prior trial beyond its seed spread. Trials deduplicate by trial number across resumes, and `run` paths are confined to the sweep folder. `--serve` (`SweepServer`) rebuilds into a temp directory on changes and injects `LIVE = true` into `sweep.js` to reload when `/api/revision` changes.

Tests live in `tests/report/test_sweep_site.py` and `tests/report/test_sweep_in_browser.py` using `tests/report/sweep_fixture.py`.

## 3D map viewer

`mapgen sim map3d EXPORT_DIR --out VIEWER_DIR` generates a standalone three.js viewer (`map3d.html`) from `mapgen sim export-regions` output.

The viewer displays the collision mesh (separating static props when marked), height-colored nav areas, and toggleable nav connections (walk, stairs, drop, jump, ladder). Map data files load lazily on selection (`script` tag injection) and render in minimal draw calls (`window.map3d.drawCalls()`).

- **Controls:** Drag = orbit, right/Shift+drag = pan, wheel = zoom, `W A S D Q E` = fly.
- **Visibility inspection:** Click an area to highlight it (yellow) and all visible areas (green) from the ray or nav sight matrix. `Alt+click` a second area to cast the same 25-ray visibility check in-browser (green = clear, red = blocked) and flag any mismatch with the matrix.
- **Region outlines:** Pass `--region [LEVEL:]MAP@ANCHOR` (repeatable; default level 0) to outline sampled episode regions (magenta = L0, cyan = L1) and mark the anchor.
- **Mesh decimation:** `mapgen.report.map3d.reduce_marked_mesh` merges vertices within 0.5 u, strips degenerate/duplicate faces, and caps display meshes at 400,000 largest faces (visibility matrices still use exact geometry).
- **Interior visibility:** Height cut (on by default; snaps to 72 u above a clicked area) clips roofs while keeping areas, rays, and bots visible; `areas on top` disables depth testing for overlays.

`map3d-data/` contains game-derived geometry. Keep viewer outputs local and never commit or publish them. Bundled `three.min.js` (MIT) is unmodified.

Passing `--maps EXPORT_DIR` to `mapgen sim dashboard` adds a `3D map` link to the site nav (`--site` writes viewer files into `SITE_DIR`; `--serve` generates map data on first request and caches it under `mapgen/map3d` or `--map-cache DIR`). `--maps` is not supported for sweep folders.

### Embedded 3D replay

With `--maps` (or `player.html?viewer=URL&map=NAME`), the player embeds `map3d.html` alongside the 2D canvas and syncs frame-by-frame. Without maps, 3D controls stay disabled and no viewer files are requested.

The viewer renders bots from floor to eye height (stand 64, crouch 44, prone 16 u), look vectors, in-browser sight rays, shot tracers, damage floor rings, lean tilt, active objective capture columns (`A · 42%`, `A ✓`), and a 1P Eye HUD with crosshair and spread circle. `Behind aim` locks Follow 3P rotation to player aim (cancelled by mouse drag). `O` focuses the active objective, `M` cycles live model players, and `R` resets the view. State syncs back to the player via `window.view3dState`.
