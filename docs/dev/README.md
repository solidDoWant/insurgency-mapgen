# insurgency-mapgen for developers

For: people who change the code. You know Python and this repository.

insurgency-mapgen is one Python package, `mapgen`, with a command line tool of the same name. [`SPEC.md`](../../SPEC.md) describes the architecture: the corpus, the map model, the nav graph, the objective graph and the analyzers.

The page on the data model is not written yet. [`nav-format.md`](nav-format.md) describes the nav file format that `mapgen.model.nav` reads and writes. The metric definitions and the form of the analyzer JSON are in [`metrics.md`](metrics.md). That page is made from the code. [`build-gateway.md`](build-gateway.md) describes the HTTP interface of the build service. [`sim-policy.md`](sim-policy.md) describes the policy interface the simulator and the puppet players share. [`puppet-protocol.md`](puppet-protocol.md) describes how the puppet plugin and the brain talk. [`engine-check.md`](engine-check.md) describes the engine check against the golden values. [`sim-core.md`](sim-core.md) describes the simulator core and its result JSON. [`sim-evolve.md`](sim-evolve.md) describes the co-evolution of the policies. [`sim-confirm.md`](sim-confirm.md) describes the engine confirmation of the best strategies. [`sim-dashboard.md`](sim-dashboard.md) describes the static training dashboard page. [`sim-bench.md`](sim-bench.md) describes the speed benchmark and the JAX port. [`ci-guard.md`](ci-guard.md) describes how the scheduler reverts a merge that turns master red and retries an infrastructure failure once. [`ci-fast-lane.md`](ci-fast-lane.md) describes the short CI run of a pull request and the `ci:full` label.

## Add an analyzer

1. Write a function in a module under `src/mapgen/analyze/`. It takes a `MapFiles` and returns a dict of results. Results must not hold sets, NaN or infinity. Sort every list that has no natural order.
2. Put the `register` decorator on the function. Give the name, an integer schema version, a description of one line, and the corpus files that it reads (`bsp`, `nav`, `script` or `overview`). If the analyzer needs the results of other analyzers, name them in `uses`. The function gets their results for the same map from `files.output("<name>")`.
3. Import the module in `registered()` in `src/mapgen/analyze/__init__.py`.
4. Run `./scripts/docs/generate-reference.sh` and commit `docs/dev/metrics.md`.

Increase the schema version when the results change form or meaning.

An analyzer that uses other analyzers does not compute their results again. The framework runs each used analyzer once for the map, and never reads JSON an earlier run left in the output directory. `registered()` fails when an analyzer uses an unknown analyzer, or when the uses form a cycle. The error names the cycle.

If the analyzer reads the nav, it can read a replacement nav. The framework gives `files.path("nav")` the replacement path, and the analyzer does not change.

## Simulator map

`mapgen sim map <bsp> [--out DIR]` writes two files: `<out>/<name>.simmap.json` and `<out>/<name>.simvis.npy`. The default `--out` is `$MAPGEN_SIM_CACHE`, or `/workspace/sim-cache` when that variable is not set. Simulator files of stock maps go in that cache and never in the repository. The command reads the `.nav` and the `.txt` map script next to the BSP, through the nav parser, the nav graph and the objective graph. The JSON file has `schema` (`sim_map`, version 8), `map`, `nav_sha256` (the SHA-256 digest of the input `.nav`), `attacking_team` and:

- `areas`: every nav area with `id`, `center`, `attributes`, `corners` (north-west, north-east, south-east, south-west), `place`, `light` (the light level at the area's eye) and `glare` (up to 4 light sources a viewer there faces, strongest first, each with `kind` (`light`, `light_spot` or `sun`), `position` and `light`). The design page explains how the light level is computed.
- `edges`: every way to walk from one area to another, with `distance` (units), `seconds` (at the game's speeds), `kind` (`walk`, `jump`, `drop` or `ladder`) and `stock_bots` (false when stock bots do not use the edge).
- `stages`: for each stage, the `objective` (`kind`, `position`, `nav_areas`), the `attacker_spawn` and `defender_spawn` zones (`name`, `team`, `spawn_points`, `nav_areas`), any `problems`, `broken_areas`, `stand_in_area` and `unreachable`. The `broken_areas` are the nav areas over a breakable brush that an earlier stage's objective broke (`mapgen.sim.breaks`). Routes in the stage leave them out. When no attacker can walk from the spawn to a cache, `stand_in_area` is the reachable area that stands in for it (`mapgen.sim.reach`), or null. `unreachable` is true when no area can stand in. The design page gives the rule.
- `doors`: every door, and every glass or thin breakable, from the `doors` analyzer's reader. Each has `entity` (its index in the entity lump), `kind` (`door` or `breakable`), `mins` and `maxs` (its box), `opening_mode` (`touch`, `use` or `none`), `locked`, `closed` (the state at round start) and `crossings`. The `crossings` are the connected area pairs whose center-to-center line crosses the box. `mapgen.sim.doors.apply_doors` turns them into changes to the edges and the sight matrices.
- `climb_areas` and `climb_edges`: the areas of the surfaces that a jump reaches and the nav leaves out, and the ladder and surface edges that the nav leaves out, in the format of `areas` and `edges`. They are not played until `mapgen.sim.climbs.apply_climbs` adds them. The design page gives the rules.

The reader does not read files of an older version. They have no ladders and surfaces outside the nav. Rebuild them with `mapgen sim map`.

The `.npy` file holds the nav visibility. It is one NumPy record with two fields. `nav_sha256` is the same digest as in the JSON file. `visible` is a matrix of `np.packbits` rows in the order of `areas`: bit `j` of row `i` is set when area `i` sees area `j`. The reader refuses a pair of files whose digests are different.

The nav stores visibility as changes to another area's list. The simulator resolves it with the rule of the Source SDK 2013 (`CNavArea::IsPotentiallyVisible`):

1. An area starts with the list that its inherit source stores. The inherit source is the area in `inherit_visibility_from`.
2. Each entry of the area's own list replaces the entry for the same area.
3. An area is visible when bit 0 of its entry's attribute is set. An entry with attribute 0 removes the area.

Only one level is used, as in the game. The list of the inherit source is used as it is stored, so a chain or a cycle of inherit sources cannot loop. If the inherit source is 0 or not an area of the nav, the area inherits nothing. Entries for unknown areas are ignored. If a list has two entries for one area, the first entry is used.

The same inputs give the same bytes in both files. The files do not hold the BSP's collision data. In code, `mapgen.sim.map.SimMap` builds from data in code, and `SimMap.collision_mesh()` reads the BSP it was built from.

### Sight by rays

`SimMap.ray_sees(mesh, a, b)` tells whether a ray links two nav areas. Each area gives 5 sample points (its centre and the points halfway to each corner), raised by an eye height of 64 units. The areas are linked when any of the 25 segments crosses no part of the collision mesh (`SimMap.collision_mesh(models_root)`: brushes, displacements and static props with a `.phy` file). This is the same sight rule as the sight analyzers.

`SimMap.with_ray_visibility(mesh)` returns a copy that holds the simulator's own area-to-area visibility from rays: two areas are linked when `ray_sees` is true for them and their centres are at most 4096 units apart (the range of the sight analyzers). The matrix is symmetric, because both eyes have the same height. The simulator uses it as its filter, and `ray_sees` is the per-pair check at engagement time. `ray_visible(a, b)` and `ray_visible_from(a)` read it. The nav's own matrix stays as it is, for the reader check below. Only the standing eye height (64) is done: crouch and prone heights would triple the cost of a matrix that already takes about a minute per 5000 areas.

`write_sim_map` writes the matrix as `<name>.simray.npy`, beside `<name>.simvis.npy`, in the same form and with the sha256 of the input `.nav`. `read_sim_map` refuses a file from a different `.nav`. The file is optional: a map without one has `ray_visibility` set to `None`.

`mapgen.sim.explosives` holds the explosive facts and the per-map explosive tables. `explosive_facts()` reads the committed stock theater values and gives, for each stock-kit explosive, the blast `radius`, `damage`, `penetration_radius`, `fuse` and `launch_speed` that the theater sets, each with its theater `file` and `key`. The theater holds no smoke duration and no launcher range, so these are not facts. `build_tables(sim, mesh)` builds two tables of packed bit rows in the layout of `SimMap.visibility`. The blast table has one matrix for each distinct blast radius: row i, bit j is set when a blast in area i reaches area j. That is true when the area centres are at most the radius apart and the areas see each other (the ray visibility when the map has it, else the nav visibility), and an area always reaches itself. The wall penetration radius is not used. The throw table: row i, bit j is set when a grenade thrown from the eye of a player in area i, at the theater's throw speed, can land at the centre of area j. The low arc or the high arc must be in range, and each arc is cast as 24 rays against the collision mesh. An area never reaches itself. `write_tables` and `read_tables` keep the tables in `<name>.simexp.npy`, beside the map files, with the sha256 of the `.nav`. The explosives hooks read them. The same inputs give the same bytes.

Both cores keep a health value for each agent (`health`, rounds × agents, from 0 to 100). A spawn or a respawn (`place`) sets it to 100. A blast lowers it, as the explosives rules below say. A dead agent has health 0. A bullet hit still kills an agent outright, so bullets never leave an agent with less than 100. The cores have no resupply yet. The array observations (`TeamObservations.health`, and `TeamStep.health` of the NumPy core) give each player its health.

`mapgen.sim.explosive_use` lets agents use explosives in a round. The module docstring gives the full rules. An `ExplosiveCommand` tells an agent to throw a grenade or fire a launcher at a nav area at a tick. The scripted policies send no commands, so only callers and tests send them. `Explosives` is the hook of the NumPy core, and `mapgen.sim.jaxexplosives.JaxExplosives` is the hook of the JAX core. Put the hook before the checkpoint rules. `ExplosiveFeatures` has one switch for each kind (`frag`, `smoke`, `launcher`). Each switch is off by default. A switch that is off gives the same bytes as a batch without the hook. Each agent has a count of each kind, and each use takes one. An agent with none cannot use one. The rules in short:

- A throw goes only where the throw table reaches. The grenade goes off at the centre of the target area after the theater fuse.
- A blast damages each living agent in an area that the blast table reaches. The damage falls off in a straight line from `detonatedamage` at the centre to 0 at the radius. The hook takes the damage from the agent's health, and the agent dies when its health falls to 0.
- A smoke cloud blocks the line between the eyes of two agents for `smoke_seconds`, from the tick after it goes off.
- A launcher hits the target area when the area of the agent sees it within `launcher_range`. A hit on an area of the active cache destroys the cache.

The theater holds no smoke duration, no smoke radius and no launcher range. They are parameters. `smoke_seconds` is 18 by default, the value of the `gg2_bot_smoke_suppress` plugin, not a value from the game. `smoke_radius` is 256 units by default, an estimate. `launcher_range` is 4096 units by default, the sight range of the simulator.

`SimMap.ray_agreement(mesh)` compares rays with the nav's visibility on 2000 ordered pairs of different areas, drawn with a fixed seed. The agreement is the share of pairs where both give the same answer. It also counts the pairs the nav sees and rays do not (`nav_only`), and the reverse (`ray_only`). The corpus test fails a stock map when `nav_only` is more than 1% of the pairs (20 of 2000): a pair the nav sees and rays block points to a reader or mesh bug. The share is only reported. On the 13 stock maps it is 0.89 to 0.97, because the nav lists only the pairs its generator tested and misses 3% to 11% of the sight lines that rays find. The fixtures are not compared, because their nav is hand-built, but they get a ray matrix.

## Plan views

`mapgen plan <map> [--out DIR] [--corpus DIR] [--nav FILE] [--events FILE]` writes `<out>/<map>/stage-<n>.png`, one picture per checkpoint stage (default `--out` is `build/plan`). Each picture is 1600 by 1600 pixels. It shows the nav areas, shaded from blue (low) to yellow (high). Higher areas are drawn over lower ones, so the floors of a multi-level map stay apart. It also shows the stage's objective (red), attacker spawn zone (green) and defender spawn zone (orange), with labels. The objectives of other stages are small grey rings. The picture is drawn from the `objectives` results and the nav, and the font is the one Pillow bundles, so the same inputs give the same bytes.

`mapgen botlog <log> <map> [--out FILE] [--corpus DIR] [--nav FILE] [--telemetry FILE...]` turns a dedicated-server log into JSON (default `--out` is `build/botlog/events.json`). It lists kills, stuck events (bot, position, path goal, duration) and round results. Each has the stage it happened in. `events` holds the kill, death and stuck points in the form `mapgen plan --events` reads. The server logs only the victim's position, so `killer_position` is always null. The server logs no captures, so stages come from `<log>.stages` when that file exists next to the log. It has one `HH:MM:SS stage N` line per stage start. Without it, each event goes to the stage with the nearest objective, measured on the map plane. `stage_method` says which was used. The stages file has times of day only, and the log's dates place them, so a round may run past midnight (not longer than a day). `second` counts from midnight of the log's first day and keeps rising after midnight. Lines that do not parse are counted in `skipped_lines`, and the command goes on. With `--telemetry` (the `telemetry-<round>.jsonl` files of a build), the file also holds `heat`: a sorted list of `{"cell": [i, j], "heat": 0..1}`. Cell `[i, j]` covers x from `i * 64` to `(i + 1) * 64` and y from `j * 64` to `(j + 1) * 64`. `heat` is the sample count of the cell divided by the count of the busiest cell. Telemetry lines that do not parse are counted in `skipped_telemetry_lines`.

`mapgen nav-compare <ours.nav> <stock.nav>` prints JSON (`schema_version`, `ours`, `stock`, `differences`) for the nav features that bots read: area count and size, area attributes, hiding spots and their flags, encounter paths, place names and the Insurgency per-area data. `differences` holds only the keys on which the two navs differ. With `--point X,Y,Z` (repeat for more points) and `--radius` (default 1500), each nav also lists how many hiding spots lie within that radius of each point. The output is the same for the same inputs.

`mapgen spawn-stay <bsp> <script> <log>... [--stage N]` reads the `mapgen_telemetry pos` lines of rounds played with `puppet_hold` and prints, per round and per map, how many Insurgent bots are inside the defender `ins_spawnzone` boxes of the stage at 30 s and at 60 s after the round starts. For each bot it uses the latest sample at or before that time; a bot on the edge of a box counts as inside. The times are `CHECK_SECONDS` in `mapgen.build.spawn_stay`.

`mapgen theater-upgrades <insurgency_misc_dir.vpk>` reads the stock theater from the game's archive with srctools and prints JSON (`schema_version` 1): per weapon of the stock kits, the upgrades it may use whose fields change magazines or reloads, and which upgrades the bot kits use. `#base` depth (8), the file count (64) and each file's size (4 MiB) are bounded. The theater layout it expects is in the docstring of `mapgen.build.theater_upgrades`.

`mapgen theater-records <theater>` reads a theater and prints JSON with typed records. `<theater>` is the game's `insurgency_misc_dir.vpk` (its `scripts/theaters/default.theater`), a theater file, or a directory that holds `default.theater`. Use the file or the directory form to read the modified theater of a server.

The command merges the `#base` files and the `import` keys the same way as the game. The rule and its source are in the docstring of `mapgen.build.theater`. In short, a derived file keeps its own values. A base key that has no key of the same name on the derived side is added after the derived keys. A definition with `IsBase` set gets no record. The bounds are: 8 levels of `#base`, 64 files, 4 MiB for each file, 2,000,000 keys, and 32 levels of `import`. A `#base` name cannot point outside the theater directory.

The JSON has these keys:

- `schema_version`: 2. Version 2 added the `sway` block of a weapon, the player block and vector values. A version 1 report has none of them.
- `theater`: `file` (the entry file), `sha256` (the hash of the bytes of the entry file), `merged_sha256` (the hash of the merged result in a fixed text form, so that comments and layout do not change it), and `files` (each file that was read, with its hash).
- `fields`: for each section, the fields that a record of that section can hold. A field that ends in `/*` takes each value of that block, for example the damage curve of an ammo type.
- `records`: for `weapons`, `ammo`, `explosives`, `weapon_upgrades` and `player_templates`, one record for each definition, in theater order. A record has `name`, `values` (each with `value`, the source `file` and the `key` path in that file), `lists` (the items of `buy_order`, `allowed_items` and `allowed_weapons` as `kind:name`), and `missing` (the fields that the theater does not hold for that definition).
- `player` (with `player_fields`): one record for the player block, `player_settings`, with its `health` and the numbers of its `speed` and `suppression` blocks. It is `null` when the theater has no player block.
- `light_items` (with `light_item_fields`): the flashlight, laser and night-vision definitions of `weapon_upgrades` and `gear`, found by a name that holds `flashlight`, `laser`, `nightvision` or `nvg`. Each has a `kind` (`flashlight`, `laser` or `night_vision`), its `section`, and a record like the ones above. Its `values` hold every number written in the definition, and `lists` holds the weapons an attachment fits.

A value is a number, a definition name, or a list of two to four numbers for a vector such as `ballistics/spread`. The report holds only numbers, definition names and key paths. It never holds other text from the theater. The report comes from game files. Do not commit it.

`mapgen theater-values <stock report> <tug report>` reads two `theater-records` reports: one of the stock theater (`insurgency_misc_dir.vpk`) and one of the TUG 3.9 theater (`theaters/vendor/tug-scripts-3.9/theater_tug_39_default_checkpoint.theater` in the tug2 repository). It writes `src/mapgen/sim/theater_values.json` (`--out`) and the table in `docs/design/game-mechanics.md` (`--page`). `mapgen.sim.theater_values.KEYS` lists the keys; a key that ends in `/*` gives one row for each key that either theater holds under it (the ammo damage curve and the hit group tables, and the armour hit group factors of the `player_gear` items that the kits wear). `mapgen.sim.bullet_damage` gives the damage of one bullet from those rows: the curve at a distance, and the ammo and player hit group factors as separate numbers (how the server combines them is not settled). The file holds, for each key, a cell for each theater: `set` with the `value`, the `key` path and the `file` (the theater file name), `unset`, `absent` (no such definition) or `not_read` (a report of schema 1). A row that a theater leaves unset also has `engine_default`: the value that the server uses (`read` false when the server never reads the key), the function and the offset where it is set, and a note. A key with no entry in `ENGINE_DEFAULTS` gets `known` false and a reason. `engine_library` gives the path and the sha256 of the server library that the defaults come from. The file holds numbers, definition names and key paths only, so you can commit it. `make docs-check` rewrites the table from the committed file and fails if the table changes.

`python -m mapgen.sim.kit_values <stock report>` writes `src/mapgen/sim/kit_values.json`: each stock class (without the VIP ones) with its team and its default `buy_order` entries, and for each kit primary and explosive the theater values the loadout reads, each with its theater file and key path. `mapgen.sim.loadout.sample(round_seed, team, count)` gives each agent a class uniformly from its team's classes and that class's kit as a `Loadout`. Each agent has its own generator from the round seed, the team and its index, so a round gives the same loadouts in any batch. A kit primary with no measured reloads plays with a stand-in's (`mapgen.sim.kits.STAND_INS`, listed in the calibration report). The `Loadout.optic` is the optic upgrade in the `buy_order` (`none` when there is none); it has no effect yet.

`mapgen trace convert <trace.json.gz> <out>` checks a version 2 human trace and writes its Parquet copy as three files. [human-trace.md](human-trace.md#converting-to-parquet) describes it.

`mapgen bot-idle <log>...` reads the `mapgen_telemetry pos` lines of a round and prints each bot's time to first move and the fraction of bots that are idle. A bot has moved when a sample is at least 64 units from its first sample. A bot is idle when it first moves more than 30 s after its first sample, or never moves in a log longer than 30 s. A bot seen for less than 30 s that has not moved is `unknown` and is not counted.

`mapgen bot-reaction --bsp <map.bsp> <log>...` measures how long Insurgent bots take to react after they first see a Security puppet. Each log is one round on that map. A bot sees a puppet when a ray between the two eyes (64 units above the logged positions) crosses nothing in the map's collision mesh. The puppet's position is its latest sample at most 2 s old, and a dead puppet is not seen. The bot reacts at the earliest of: a turn of at least 20 degrees toward the puppet (needs the eye angles in the `pos` lines), a move of at least 64 units from where it first saw the puppet, or a `weapon_fire` line. The reaction time is that moment minus the sight time. A bot that does not react is censored: `reaction_seconds` is `null` and `observed_seconds` runs to the earliest of its last sample, its death and the puppet's death. Bots that never see a puppet are not listed. The JSON has `bots` per round and a `summary` per round and for the whole map: the median, the spread (min, 25th and 75th percentile, max) and `slow_share`, the share of bots slower than 2 s (a censored bot counts as slow when observed for more than 2 s). The output is the same for the same inputs.

`--events` adds bot-log points. The file is JSON: `{"events": [{"kind": "kill", "position": [x, y, z], "stage": 0}]}`. `kind` is `kill` (green circle), `death` (pink cross) or `stuck` (white square). `stage` is a stage index, or `null` to draw the point on every picture. If the file has a `heat` list, the picture shows it as orange cells under the points, more opaque where the heat is higher. `mapgen.report.plan.render_plan` also takes `Polyline` layers; the route, chokepoint and long-lane analyzers use them when they exist.

## Getting started

Run `nix develop`, or let `direnv` load `.envrc`. The dev shell has Python 3.12, uv, ruff, shellcheck and the other tools. It does not have the Python packages. uv installs them into `.venv` from `uv.lock`, and every `make` target runs them through `uv run`.

Run `make help` for the full list of commands. The ones you need most:

- `make fmt`: format the code and sort the imports.
- `make lint`: run ruff, mypy in strict mode, shellcheck and the repository checks. It reports every failure before it stops.
- `make test`: run the unit and property tests, and the tests of the scripts. Its steps print their times, and pytest lists the 10 slowest tests. A plain `pytest` selects the same tests. It leaves out the `corpus` and `service` tests; the `service` tests send real builds to the build service. Pass `-m corpus` or `-m service` to run them, and set `MAPGEN_LIVE_TESTS=1` (see "Live tests").
- `make corpus-check`: run the corpus tests on the official maps. It needs `MAPGEN_LIVE_TESTS=1`. Set `MAPS` to run only some maps, for example `make corpus-check MAPS="ministry_coop"`.
- `make corpus-ranges`: write `src/mapgen/generate/corpus_ranges.json` again from the corpus. The Director and Builder prompts quote these ranges. The file holds only numbers, metric keys and corpus map names, and the sha256 of the corpus `MANIFEST.json`. A corpus test fails when that sha256 differs from the corpus. Run the target on the VM and commit the file.

To add a Python package, run `uv add <package>` and commit `pyproject.toml` and `uv.lock`.

### The output cache

`mapgen analyze` and `mapgen corpus run` store each document in the cache folder under a key (`src/mapgen/analyze/cache.py`). The key holds the sha256 of every input file (including the prop models), the map, the schema version, a hash of the analyzer module and of every `mapgen` module it imports, and the keys of the analyzers it uses. A change to any of them gives a new key. Pass `cache=` to `analyze()` or `write()` to use it from code. Imports inside `registered()` do not count, or each key would depend on all analyzers.

The corpus determinism test reads its first pass through the cache. It runs the second pass from scratch with no cache, but only for analyzers whose code key differs from the one in `determinism.json` in the cache folder (written after a pass on all maps). Set `MAPGEN_FULL_DETERMINISM=1` to run every analyzer from scratch.

## Test tiers

- Unit and property tests use pytest and hypothesis on data made in the tests. `make test` runs them, and CI runs them on every pull request.
- Fixture maps are small maps that this project wrote. The operator compiles them and adds them to `tests/fixtures/`. Their tests are unit tests and run in CI.
- Corpus tests run on the official maps. They have the `corpus` marker and take the `corpus_dir` or `corpus_maps` fixture from `tests/conftest.py`. When the corpus is missing, they skip with a message. They do not run in CI, because CI has no game files.

### Live tests

Tests with the `corpus` or `service` marker run only when the environment has `MAPGEN_LIVE_TESTS=1`. Any other value, or no value, skips them with a message, whatever `-m` selects. `tests/conftest.py` does this check once for all tests. `make corpus-check` and `make build-check` do not set the variable. They stop and say how to set it.

A `service` test sends real builds to the live build service. Agents never set the variable for `service` tests. Only the operator does. Agents may set it for `make corpus-check`, because corpus tests read only the local corpus.

## Acceptance tests

The checklist for a phase is `docs/acceptance/phase-N.md`. Each scenario names its tests on a `Tests:` line, as pytest node IDs. `make scoreboard` runs those tests and prints which scenarios pass. A scenario whose tests are live shows `live: not run` when `MAPGEN_LIVE_TESTS` is not `1`. It is neither passing nor failing, and the scoreboard prints how many scenarios are in that state. A test name describes the behaviour that the test checks. It never names a scenario number. [`sim-rules.md`](sim-rules.md) describes the engagement model and the checkpoint rules.
