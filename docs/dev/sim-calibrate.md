# Calibrating the simulator

For: developers and operators of the simulator.

`mapgen sim calibrate ENGINE_DIR` fits the simulator to engine telemetry. It then checks that the simulator ranks the stock maps the way the engine does. The code is `mapgen.sim.calibrate`.

## Input

The command reads two things.

1. The engine telemetry in `ENGINE_DIR/<map>/<run>/`. Each run folder holds the `summary.json` of a build (see `docs/user/build-summary.md`) and one `telemetry-N.jsonl` and one server log for each round in its `rounds` list. The server log of round 1 is `server-logs.log`, of round 2 `server-logs-2.log`, and so on. The command reads the victim position of each `killed` line with the parser in `mapgen.model.botlog`. The command reads `minutes`, `captures` and `stuck_episodes` of each round, and the keys `uid`, `team`, `x`, `y` and `t` of each telemetry line. Use two run folders of three rounds for each map. The command compares the first two run folders (in name order) to get the spread of the engine against itself.
2. The map files `<corpus>/<map>/<map>.bsp`, with the nav and script next to it. Set the folder with `--corpus`.

## What the command does

1. It picks the held-out maps (4 by default) with `--split-seed`. With the default seed and count, the held-out maps are the pinned four (`regions.CALIBRATION_HELD_OUT_MAPS`: `heights_coop`, `revolt_coop`, `siege_coop`, `verticality_coop`) that are among the maps; level 2 holds out the same four, so a new map never changes them. Another seed or count picks them by the seed. The other maps are the fit maps.
2. It fits six parameters with scipy `differential_evolution` and the seed `--seed`. The parameters and their bounds are in `PARAMETERS` (the same table as `FIT_PARAMETERS` in `mapgen.sim.jaxstock`) and in the report. One, `engagement_correction`, multiplies the kill rate of every weapon on both sides. The report flags it when it is outside 0.8 to 1.25 (`expected` and `outside_expected` in its entry): such a value shows that the engagement model, not the theater, is wrong. Five are for the stock defenders. The attackers are not fitted: they play with the reaction time of the puppets and the default route spread and aggression of the scripted attackers. The physics values come from the stock theater and are not fitted. The loss is the sum of the EMDs of the fit maps. The fit measures occupancy and kill locations on 256-unit cells, and the report measures them on 64-unit cells. The report header records both cell sizes, and the generations and population of the fit (4 and 2 by default). Each EMD is divided by the EMD between the two engine runs of the same map. scipy gives the loss the whole population of a generation at once (`vectorized=True`, `updating="deferred"`). On each fit map, the command plays the candidates in batched loops (`jax.vmap` over the parameter vectors). The free memory sets how many candidates go in one batch (see [Memory](#memory)). Each candidate gets the same rounds and the same loss as when it plays alone, so the batch size does not change the report.
3. It plays `--rounds` simulated rounds (200) on every map with the fitted values, and writes the report to `--out`. It plays each map in batches of `REPORT_CHUNK` rounds (25), so the peak memory does not grow with `--rounds`. The rounds and their seeds do not depend on the batch size, so the report is the same for any size. It prints a line to stderr when each map starts and when each batch ends, with the elapsed seconds and the peak memory of the process.
4. It writes the wall time of the fit in seconds (`fit_seconds`) to `<report name>.timing.json` beside the report, for example `calibration.timing.json`, and prints it on stderr. The time is not in the report, so the same inputs and seed give the same report bytes.

## Memory

Measured on the VM (CPU, 2 maps `market_coop` and `ministry_coop`, `--max-iterations 1 --population 1`):

- The fit: peak 1.45 GiB.
- Playing the 200 report rounds of a map in batches of 25: peak 1.54 GiB, about 17 seconds a batch after the first.
- Measuring the distances of a map (the EMD of the 64-unit occupancy cells): peak 5.4 GiB for `market_coop`, 7.9 GiB for `ministry_coop`, and 10 to 20 minutes for each map, with no output until it ends. This step, not the play, sets the peak memory of the command. The log line `measuring the distances` marks its start.

The whole run finished in 41 minutes with a peak of 8.0 GiB (`/usr/bin/time -v`, exit status 0). Size the calibration pool for at least 8 GiB, and more for maps with many cells.

### Batch size of the fit

The memory of a fit batch grows with its candidates. It does not grow with the rounds, because the loop plays the rounds one after the other. Measured on the VM (CPU, one map, 6 attackers against 6 defenders, a fresh process for each line, peak resident memory):

| Map | Candidates | Rounds | Peak |
| --- | --- | --- | --- |
| `ministry_coop` | 1 | 20 | 816 MiB |
| `ministry_coop` | 2 | 20 | 999 MiB |
| `ministry_coop` | 4 | 20 | 1181 MiB |
| `ministry_coop` | 8 | 20 | 1603 MiB |
| `ministry_coop` | 2 | 40 | 1015 MiB |
| `market_coop` | 1 | 20 | 1093 MiB |
| `market_coop` | 4 | 20 | 1822 MiB |

These values are from before the candidates shared the tables of the map. With shared tables, the peak was 985 MiB for 4 and 1054 MiB for 8 candidates on `ministry_coop`, and 1089 MiB for 1 and 1215 MiB for 4 candidates on `market_coop`. A candidate now needs about 35 MiB on `ministry_coop` and about 45 MiB on `market_coop`. The process with JAX and one map needs about 450 MiB before the play.

Before each batch, the command reads the free memory with `mapgen.memory.memory_budget`:

1. In a pod, it uses the limit of the cgroup minus its use (`/sys/fs/cgroup/memory.max` minus `memory.current`). The value `max` means no limit.
2. Otherwise, it uses `MemAvailable` from `/proc/meminfo`.
3. On a GPU, the free memory of the device is also a limit.

It keeps 20% of that free memory back. The batch then holds the budget divided by the memory of one candidate on that map. Before the first batch of a map, the fit compiles the loop of the map for one candidate and does not play it. XLA (the compiler that JAX uses) then gives the device memory that the loop needs: its arguments, its outputs and its temporary buffers (`candidate_bytes` in `mapgen.sim.calibrate`). The fit compiles the loop for one and for two candidates, and counts the population as the plan for one candidate plus the growth of the plan for each added candidate (`candidate_estimate`), so the shared tables count once. A candidate counts as that share of the population. This number counts the shared tables of the map one time for each candidate, so it is above the real need of a candidate in a larger batch. After each batch, the count is the growth of the peak memory for each candidate, times 1.3 (`MEASURED_SAFETY`). On a GPU, the fit measures the memory of the device (`peak_bytes_in_use` minus `bytes_in_use` before the batch, from `mapgen.memory.device_usage`), because the peak memory of the process does not count the buffers on the device. On the CPU, it measures the resident memory of the process. The plan no longer holds it down, because it is several times above the real need on large maps. A batch that stays under an earlier peak shows no growth and leaves the count as it was. Each batch prints a line to stderr with the map, the candidates, the budget, the estimate for each candidate, the planned and measured memory for each candidate, the estimate for the next batch, the loop passes, the exact chunks and their ratio, and the peak memory of the process. A pass is one return of the loop to the host. An exact chunk is a chunk of ticks that the loop played again on the exact movement path because an agent still had an edge to finish after `MOVE_PASSES` steps. A ratio near 100% means the fast path does not help. The counts are for one batch and are `n/a` for the ratio when the loop made no pass.

The last batch of a map is often smaller than the others. The fit fills it up to the size of the batch with the first candidates of the population and drops their results. So the last batch uses the loop that the full batches compiled, and the fit compiles one loop for each map, not two. Each compile of a loop prints `calibrate: compiling <map>` to stderr before it starts and `calibrate: compiled <map> in Ns` when it ends. A long compile then shows in the log as a compile.

The first evaluation of the fit compiles its loops before any map plays (`mapgen.sim.aot`). First it compiles the loop of each map for one candidate, which gives the estimate for the map. Then it compiles the loop for the first batch of each map. The compiles run in parallel threads, because XLA does not hold the global lock of Python while it compiles. The first compile of each round runs alone. The estimate for one compile is the largest of three values: the growth of the peak memory of the process during that first compile, the memory XLA plans to run the compiled loop (`planned_bytes`), and 256 MiB (`COMPILE_FLOOR`). Before each later compile starts, the fit reads the memory budget again. The number of compiles at the same time is the least of the CPU cores, the compiles left and the budget divided by the estimate, and at least one. Each time, the fit prints `calibrate: compile ahead:` with the budget, the estimate and that number. After each compile, the line `calibrate: compiled <map> in Ns` also gives the peak memory of the process. If a later batch has another size, its loop compiles when it runs. The losses are the same with or without the compiles ahead of time. `fit_loss(..., compile_ahead=False)` turns them off.

The walk tables give the fastest walk from each area to each other area. `load_inputs` reads them from the simulator cache, next to the map files, as `<map>.human.simwalk.npy` and `<map>.stock_bot.simwalk.npy`. A stock bot whose map has no climb edges uses the human table, so that map has one file. Each table has a stamp file (`.simwalk.json`). The stamp holds the SHA-256 of the BSP, of the `.nav` and of the edges and their times. If the stamp does not match, the fit builds the table again with the Dijkstra search of scipy and writes it. For each map the fit prints `calibrate: walk tables <map>: built in Ns` or `calibrate: walk tables <map>: read from cache in Ns`. When two walks take the same time, scipy picks one of them. The pick is the same on each run, but it can differ from the walk that networkx picks (`mapgen.sim.walks`).

The batches of a map share one copy of its large tables on the device: the sight matrix and the walk tables (`shared_table` in `mapgen.sim.jaxbatch`). A batch for a new map drops the tables of the least recently used map, past the number of maps that play at the same time. When the fit has scored the population on a map, it reads the memory budget again. If the budget is less than the next map needs for the whole population (its estimate per candidate times the candidates), the fit drops the compiled loops of the map. Then the peak memory of the fit is that of one map, not the sum over the fit maps. The next generation uploads and compiles the map again. The persistent compile cache makes that compile a read from the disk. If the budget holds the next map too, the fit keeps the loops, because a compile in each generation costs time. The fit then prints a line that says `released` or `kept` and gives the memory in use (the device memory on a GPU, the resident memory on the CPU).

The fit scores several maps at the same time, each map in its own thread. Before each population, it reads the memory budget and chooses the number of maps (`choose_fit_concurrency` in `mapgen.sim.calibrate`). That number is the least of three values, and at least one:

1. The CPU cores divided by the threads that one map uses (`FIT_MAP_THREADS`, 2).
2. The fit maps.
3. The maps whose population memory the budget holds together. The fit counts from the largest map down, so the figure is safe. A map that has a measured memory per candidate from an earlier population counts at that figure times 1.3 (`CONCURRENCY_SAFETY`), not at the XLA plan, which is several times higher on large maps. A map without a measure counts at its estimate. The fit decides again before each population, so the first population may score one map at a time and a later one several.

The fit prints `calibrate: fit: scoring N of M maps at once` with these numbers. For each map, largest first, it gives `estimate/measured` in MiB for the population, and `-` for the measured value of a map that has no measure yet. Each map prints a line when it starts and when it is scored. Each thread sizes its batches from the budget divided by the number of threads. When all maps are scored, the fit drops the compiled loops if the budget cannot hold the maps that start the next population. Each map gives its own part of each loss, and the fit adds the parts in the order of the fit maps. Thus the losses are the same at any number of maps at once.

The fit uses threads, not processes. The threads share one XLA client, one cache of compiled loops and one pool of device memory. A process for each map starts its own XLA client, and on a GPU its own pool of device memory, and compiles each loop again. XLA does not hold the global lock of Python while a loop runs. `mapgen sim calibrate --fit-maps-at-once N` sets the number. Use `--fit-maps-at-once 1` to score the maps one after the other, for example to debug the fit.

Each run folder's `summary.json` records the server rules of the baseline (`rules`, see `docs/user/build-summary.md`). The simulator plays the `round-server` profile: counterattacks off, no reinforcement waves, a fixed number of bots. The command refuses a run folder whose recorded profile, `counterattack_disabled`, `reinforcement_waves` or `bots_scale_with_players` differs, and names the rule. It does not fit such a baseline. A summary written before the rules were recorded loads, and the report lists it under `rules.runs_without_recorded_rules`. Bot counts and the round time follow the engine runs and are not compared.

The report is JSON through the shared writer, with the schema `sim-calibration` and a version. For each map it holds the EMD of occupancy (64-unit cells), kill locations, lifetimes and time per objective and objectives per round (the count each round reaches; the loss compares the engine's and the simulator's counts, so a simulator that reaches too few objectives is penalised even when the times match). The fit's progress lines show each distribution's share of the loss. The report also holds `loss_terms`: the terms of the fitted vector's loss. There is one row for each fit map and distribution, sorted by map name and then in the order of the distributions. A row gives the engine spread, the floor of the distribution, the divisor used, the EMD on 256-unit cells, the term (EMD divided by the divisor) and its share of the total loss (the shares sum to 1). The report plays the fitted vector for the report's rounds, not the fit's, so the total is near the fit's loss but is not the same number. The fit block gives `spread_floors`. The report schema is version 9 (it added `kits.spares`, see the kits paragraph below). Version 8: kill locations count a victim that a respawn wave put back on its feet in the same tick, at the place where it stood at the end of the tick before (the wave has already moved it to the respawn point).

How the fit's loss divides each EMD:

- The spread of a map is the EMD between its first two usable runs, on the same 256-unit cells as the EMDs of the fit.
- A term divides by the larger of the spread and the floor of its distribution. The floor is the 25th percentile (linear method) of the known spreads of that distribution over the fit maps. A held-out map does not set a floor. A distribution with no known spread on any fit map is an error that names it. (`SPREAD_FLOOR` is only a guard against a zero divisor.)
- Every fit map needs at least two usable runs. If not, the command stops before the fit with an error that names each such map and its run count. Held-out maps need only one run. The stuck-episode entry is `null`, because simulated agents never get stuck. The report also holds the engine's stuck episodes for each round.

## Inputs and staleness

The report has an `inputs` block with what it was made from:

- `simulator_model_version`: the sha256 of the source of every `.py` file in `mapgen.sim`. The fitted numbers and the policies are in that code, so a change to either changes the hash. It is not `SIM_VERSION`: that string is bumped by hand, and only for the screen.
- `simulator_rules`: the profile and compared rule values the simulator plays.
- `maps` and `baselines`: the map list, and for each baseline (the run folder name, which is the build id) its `builder_tag` (the puppet plugin and brain ship in that image), `plugin_sha256`, `theater_merged_sha256` and `rules` (profile and values). A value the summary lacks is `null`.

`mapgen sim calibrate --status REPORT [ENGINE_DIR]` does not fit. It compares the current inputs with the report's and prints JSON (schema `sim-calibration-status`) that lists each changed input by name, for example `baselines.market_coop.build-1.theater_merged_sha256`, with the recorded and current value. It exits 1 when one changed, 0 when none did, and 2 when the report cannot be read. Without `ENGINE_DIR` it checks only the simulator inputs.

`mapgen sim thresholds` copies the `inputs` block into the thresholds file as `calibration_inputs`. `mapgen generate --sim` and `--sim-shadow` compare the simulator inputs at the start and print a warning on stderr that names what changed. The warning never stops the run. `mapgen sim evolve` does not read a calibration, so it does not warn.

## Refit from stored baselines

`mapgen sim calibrate ENGINE_DIR --refit REPORT` refits the simulator against the baselines in `ENGINE_DIR` and starts no engine round. It first checks that the baselines still match the report. The key of a baseline is its map, and in each run its `builder_tag`, `theater_merged_sha256` and `rules` (profile and values). The command reads them from `summary.json` and never moves or changes a stored file.

- Only the simulator changed (its hash or rules differ, the baselines match): the command fits as usual and writes `--out`.
- A baseline key differs, or a run was added or removed: the command does not fit. It prints JSON (schema `sim-calibration-refit`) with `"refit": false` and `rebaseline`, the sorted list of the maps that need new baselines, and exits 1. A map whose baselines match is not listed, so a fix of one map re-runs one map. Requesting the new baselines is the operator's job.

It exits 2 when the report cannot be read.

## Warm start

When the fit ends, and before the report starts, the command writes the fit to `<report name>.fit.json` beside the report, for example `calibration.fit.json` (schema `sim-calibration-fit`, version 1; the `fit` block of the report, the seed, the split and the inputs). The file is written to a temporary file and renamed, so it is whole or absent. A report that runs out of memory then leaves the fit. `mapgen sim calibrate ENGINE_DIR --fit-from FIT` skips the fit and runs only the report from the fitted parameters in that file; with the same seed and inputs, the report is the same as a full run. The command stops with an error when the schema version or the parameter list of the file differs from the current simulator.

`mapgen sim calibrate ENGINE_DIR --neutral` also skips the fit, and uses no fitted values. `engagement_correction` and `defender_rate_scale` are 1.0. The others are what the simulator uses when nothing is fitted: `defender_reaction` is the shared engagement reaction time, and `hold_scale`, `hold_seconds` and `hunt_chance` are the defaults of `stock_params` (`neutral_vector` in `mapgen.sim.calibrate` names each source). The `fit` block of the report then has `search.kind` `neutral`, `loss` null and zero iterations, so it cannot pass for a fit. No `.fit.json` is written. The command refuses `--neutral` together with `--fit-from` or `--warm-start`.

`mapgen sim calibrate ENGINE_DIR --warm-start REPORT` starts the fit from the fitted parameters of a previous report and runs a short local search. Use it for a recalibration after a small change. Run the full global search only for a first fit or a big model change.

- The search is `differential_evolution` with an `init` population: the previous optimum first, then candidates drawn around it (a normal draw with a standard deviation of `WARM_SPREAD`, 0.1, of each bound's range, clipped to the bounds, seeded by `--seed`). The default is `WARM_ITERATIONS` (2) generations of `WARM_POPULATION` (1) times 10 candidates, so about 30 evaluations against about 100 for the global fit. `--max-iterations` and `--population` still override them. We use this search, and not a local optimizer, because the loss is noisy and has no gradient, and because differential evolution never drops its best member: the warm fit never ends with a higher loss than the previous parameters. This holds when the fit maps, `--fit-rounds`, `--seed` and the split are the same as in the source report.
- The command refuses the report (exit 1, a message on stderr) when it has no fit parameters, when its parameter names differ from `PARAMETERS` (a big model change: run the global fit), or when a value is missing, not finite or outside its bounds.
- The report says which search ran in `fit.search`: `kind` is `global` or `warm`, `source_inputs_sha256` is the sha256 of the `inputs` block of the source report (`null` for a global fit), and `evaluations` counts the candidates scored. The wall time of the fit is `fit_seconds` in the timing file beside the report, as for any fit.
- The same seed, inputs and source report give the same report bytes.

## The simulated players

In the engine, the puppets are the attackers and the game's stock bots are the defenders. So every simulated round plays the scripted attackers against the stock-defender policy ([Stock defenders](sim-stock-defenders.md)), on the JAX core. The report header names the defender policy in `defender_policy` (`"stock"`). The parameter vector goes through `fit_inputs` into the compiled loop as inputs, so all vectors of a fit use one compile. A vector that does not have six values stops the command with an error that names the six parameters. A report from an older calibration with another parameter list cannot be used. Run the calibration again.

Every simulated round plays with guns: fire cycles, magazines and reloads (`mapgen.sim.guns`). Each side carries the weapons of the engine baselines (`mapgen.sim.kits`). The puppets carry one fixed weapon for each slot, the same in every baseline run: `mp5`, `mk18`, `m16a4`, `m590`, `m16a4` and `m14`. A seventh attacker starts the list again. The stock bots choose a weapon for each life, so the logs show only which weapon made each kill. The defenders are spread over `rpk`, `akm` and `sterling` in proportion to the gun kills of those weapons in the baselines. A kill share is not a carry share, because a better gun kills more often. Explosives are not in the simulator. The TUG theater gives the fire cycle, the magazine and the spare magazines. The engine baselines played with the stock theater's spares, which differ for some weapons (for example 3 against 4 for rifles, and 1 against 3 for `rpk`). Some reload times are not measured yet. The empty reloads of `m16a4`, `mk18`, `m14` and `mp5` are measured, but not their tactical reloads. No reload of `akm`, `rpk` and `sterling` is measured. A weapon takes each missing reload time from a measured weapon of the same class: `m4a1` for `m16a4`, `mk18`, `m14` and `akm`, `ump45` for `mp5` and `sterling`, and `m249` for `rpk`. The report lists the kits in `kits`, with the note on kill shares in `kits.defender_split`. `kits.reloads` marks each of these weapons with `"status": "stand-in"`. It names the weapon in `from` and the reload values taken from it in `fields`. `kits.racks` marks each weapon that takes its rack time from the same stand-in, with `"status": "stand-in"` and the weapon in `from`. `kits.spares` names each kit weapon whose spare magazines differ, as `{"baseline": n, "simulator": m}`, until the baselines are played again on the TUG theater. The `kits` block came in at schema version 5, `kits.racks` at version 7 and `kits.spares` at version 9. A reader that does not know a key can skip it.

`python -m mapgen.sim.compare` (the engine and the simulator in the same numbers) also plays the stock defenders. Give it a fitted vector with `--vector`, six values in `PARAMETERS` order. Without `--vector`, it uses the middle of each bound. The simulator screen also reads the six-value vector. It plays the attackers against the scripted defenders at their default settings. The fitted reaction time and kill-rate multiplier of the defenders apply in its engagement model.

## Comparing the two sides

The engine logs a position every 5 seconds and has no spawn event and no kill position. The simulator is sampled the same way. A life is a run of samples of one player. A kill location is the victim position of a `killed` line in the server log (in the simulator, the victim position at the kill). The server log times are wall-clock times, so they do not end a life: a life is known to within 5 seconds. The team sizes of the simulated rounds are the players of each team at the first telemetry sample of the first run of the map. The time of an objective is the time since the previous capture. An objective that is not taken is censored at the round end.

## Comparing the two sides by stage

`python -m mapgen.sim.stage_compare ENGINE_DIR CORPUS_DIR --out DIR` writes `DIR/<map>.json` and `DIR/<map>.md` for each map. It takes the same `--maps`, `--rounds`, `--seed` and `--vector` options as `mapgen.sim.compare`, and reads the engine rounds and plays the simulator rounds with the same functions. It plays the simulator, so run it on the build service or the operator's machine, not in CI.

For the whole map and for each stage, a row gives the engine value, the simulator value and their difference. The rows are sorted by the largest absolute difference. The values are:

- the share of each side's rounds that reached each stage (the raw counts are in `engine_count` and `simulator_count`, so a side with more rounds does not look like a gap), objectives taken per round, the share of rounds that reached a stage and took it, and the share of rounds that ended as `attackers_win`, `defenders_win` or `time`;
- the median seconds from the stage start to the first kill of the stage;
- attacker deaths and defender deaths per round that reached the stage;
- attacker deaths per round in each distance bin (0-400, 400-800, 800-1200, 1200-1600, 1600-2400 and 2400+ units) from the active objective.

A stage starts at the previous capture. A value with nothing to measure is `null` (`not recorded` in the table) and sorts last. The JSON has a `schema` and a `version`. The same inputs give the same bytes.

The engine data has no first sighting or first shot, so the first kill of the stage stands in; the document lists this in `not_recorded`. The engine log has victim positions and no nav areas, so deaths are binned by distance. Neither number is estimated. A round that ended on `Round_Win` shows as `attackers_win` whether the attackers took every objective or killed every defender: the engine summary does not tell the two apart.

## Rank agreement

For each map the report gives the mean objectives of the attackers per round, and the Kaplan-Meier median of the time per objective. The held-out maps get Kendall tau-b between the simulator and the pooled engine rounds, and between the two engine runs. The check needs tau of at least 0.6 on both metrics.

The corpus test `tests/corpus/test_corpus_sim_calibration.py` reads a calibration report (the file in `MAPGEN_CALIBRATION_REPORT`) and checks the held-out maps, the round counts and both tau values in it. It does not fit or recompute anything. It skips when the file is missing.

## Run time

The occupancy EMD is an exact transport problem, so its cost grows with the square of the number of occupied cells. On random data, one 64-unit-cell comparison took about 10 seconds for 470 cells on each side and about 80 seconds for 870 cells on each side. One 256-unit-cell comparison took 0.6 seconds for 225 cells on each side. The fit makes two such comparisons (occupancy and kills) for each fit map in each loss evaluation, plus the simulated rounds.

One loss evaluation on one map was measured before and after the change to the stock defenders. The map was `ministry_coop`, with 20 rounds of 6 against 6, on the CPU of the VM. The times are after the first compile, and the median of three evaluations. A short test run used part of the CPU during the second measurement, so its numbers can be a little high. A repeat while other agents used all CPUs took about twice as long, so measure on a quiet machine before you compare.

| Defenders | Simulated rounds | EMDs | Total for one map |
|---|---|---|---|
| Scripted | 3.7 s | 0.8 s | 4.5 s |
| Stock | 7.6 s | 3.6 s | 11.2 s |

The stock defenders spread out further from the objective, so the simulator's samples cover more cells and the EMDs take longer. The first batch on a map also builds the walk table and compiles the loop, which takes about a minute.

With six parameters and a population multiplier of 2, scipy's population has 12 members. With 4 generations, a fit makes about 60 evaluations. On 9 fit maps of the size of `ministry_coop`, that is about 1.7 hours on the VM's CPU (60 times 9 times 11.2 seconds), plus about one minute per map for the first batch. The report header records these numbers in `fit_cost`. If the fit is too slow, use fewer generations first, and then a lower multiplier.

### The batched fit

The fit plays the population of each generation as one batched loop on each fit map. Each candidate gets the same rounds and the same loss as when it plays alone.

On the VM, the fit was not timed before and after this change. A timing run on 4 shared CPUs used the 26 baselines of 13 maps. It took 1447 seconds only to load the 13 maps, and its fit did not end in 72 minutes. The operator times the fit on the calibration pool, and the numbers are in the calibration issue on GitHub.

### The grouped fit (an experiment)

`mapgen sim calibrate --grouped-fit` is off by default. It changes how the fit plays the maps, not the report. A team-size group is the fit maps with the same numbers of attackers and defenders. For each group, the fit pads the tables of each map to the next power of two on each axis (the `bucket` of `JaxBatch`). The axis of the agents is not padded. The batches of all maps of a group whose padded inputs have the same shapes then play the whole population as one batched loop. Each candidate gets the same rounds and the same loss as in the per-map fit.

Some maps of a group can still need a loop of their own:

- A map whose areas or edges fall in another power of two.
- A map with another number of stages. The stage count sets the length of the buffer of the position samples.
- A map with climb edges. Its stock bots have a second walk table.

Each loop gets its own size, and the loops play one after another. Before the first chunk of a loop, the fit compiles the loop for 2 and for 4 candidates on the padded shapes, and does not play it (`grouped_plan`). XLA gives the device memory of each. The loop with n candidates then needs `plan(2) + (n - 2) * (plan(4) - plan(2)) / 2`. A loop with one candidate compiles to another program, so its plan does not give the cost of an added candidate. A chunk is the whole population, or the largest power of two below it that fits the memory budget, and at least one (`grouped_chunk`). The fit reads the budget again before each chunk, and a chunk never grows past the chunk before it. The fit prints a line for each loop with its maps, the budget, the plans for 2 and 4 candidates, and the plan of the chunk. `fit_loss(..., grouped=True)` and `play_grouped` in `mapgen.sim.calibrate` are the code.

`mapgen sim calibrate-timing ENGINE_DIR` times the grouped fit. It loads the maps and picks the fit maps like `mapgen sim calibrate` (`--corpus`, `--split-seed`, `--held-out`). Then it plays one population of the fit at each `--fit-rounds` value (4, 40 and 400 by default). The candidates are drawn around the middle of the bounds with `--seed`, `--population` times ten of them. It prints JSON (schema `sim-calibration-grouped-timing`), or writes it to `--out`. The JSON gives:

- `team_size_groups` and `groups`: the number of team-size groups and the maps of each.
- `backend` and `command_buffers`: the JAX backend, and whether the GPU command buffers were on.
- For each value of `fit_rounds` in `runs`: the wall time of the evaluation (`grouped_seconds`), the number of loops (`loop_programs`), and for each loop its maps, batches, candidates, rounds and agents, the areas and edges of each map before and after the padding, and the device memory that XLA planned for the loop (`planned_bytes`) (`programs`).

A GPU command buffer is a recording of the kernels of a loop that the GPU plays again as one launch. On a GPU, the command turns them on, the same as `mapgen sim calibrate`. `--no-command-buffers` turns them off: it sets the flag to an empty value in `XLA_FLAGS`. XLA reads the flags when it starts, so run the command one time for each setting. `--per-map` also times the per-map fit (`per_map_seconds`). Its batches are sized from the same memory budget as the grouped loops. The losses are not in the output, because the command sets each spread to 1.

## The screen and its thresholds

`mapgen.sim.screen` plays a compiled map with the fitted parameters of a calibration report and judges five values against the stock maps' ranges (the list is in [Generate a map from a brief](../user/generate.md)). `mapgen sim thresholds` writes the ranges with the parameters and their sha256. Bump `SIM_VERSION` when a change to the simulator or to the metrics moves the values: a thresholds file for another version is refused.

## Suspect runs

`mapgen sim calibrate` leaves out an engine run whose `summary.json` has `suspect: true` (a stacked baseline, see [the build summary](../user/build-summary.md)). The fit, the spreads and the per-map numbers use only the other runs. A map with no other run is left out whole. The report lists the left-out runs in `suspect_baselines` (map, then run folder, then the reasons from the summary).

Each engine run also carries the winner of every round (`security`, `insurgent`, or none). A round whose `summary.json` entry has no `winner` (a baseline stored before summaries recorded it) gets it from the last `Round_Win` line of its round log (`server-logs.log`, `server-logs-2.log`, ...). Such a summary has its suspect rules checked again with these winners, and the reasons found add to the recorded ones. The stored files are only read, never changed.

Every command that plays rounds also reads the sanity flags of its rounds (`mapgen.sim.sanity`, see [the bench page](sim-bench.md)). A run is suspect when more than 2 % of its rounds carry one flag. A suspect run gives no verdict. Each output says so, with the flagged round ids:

- `mapgen sim calibrate`: every map has a `sanity` block. The report has `suspect` and `suspect_maps` (map, then flag, then round ids). `simulator_vs_engine` in `rank_agreement` gives tau whether or not the report is suspect, so read `suspect` next to it. The command also prints a line on stderr.
- The screen: a suspect run gives `passed: null`, `suspect: true` and no violations, with the `sanity` block. The generator does not reject a revision on it. `mapgen sim thresholds` stops with an error when a stock map is suspect.
- The exploit search: the document has `suspect` and `sanity`. When the run is suspect, `findings` is empty. Round ids count the rounds in the order played, pair by pair. `ExploitSettings.sanity` sets the thresholds.

A clean run gives the same output as before, plus these fields.

The simulator plays one game round. One engine round holds every game round that was played until its time limit, because the game restarts after each win. So the fit makes one sample of each complete game round of an engine round. It reads the game rounds from the round's server log in the run folder (`server-logs.log`, `server-logs-2.log`, and so on), with the parser of the build service and the round's `timescale`. A complete game round is one that ended on a `Round_Win` line. Its captures, its length, its position samples (the `mapgen_telemetry pos` lines), its kills and its stuck episodes come from its own log lines. The game restarts the round a second after the first `stage_start i=0`, before anything is played. The parser does not count that restart as a new game round (see `stages_reached` in [the build summary](../user/build-summary.md)). The fit leaves out the last game round when the time limit cut it off. A summary that older code wrote can still start with an empty `open` game round, and the fit leaves that out too. An engine round can then give no sample.

The `telemetry-N.jsonl` file holds the samples of all game rounds sorted by time, and each game round starts its clock again. So the fit reads it only when the server log shows no game round boundaries: no log, no plugin lines or no `timescale`. Then the fit compares the first played game round of the summary's `game_rounds` and leaves out the samples after its length. A summary without `game_rounds` is read as a whole.

On some maps, the fit compares only the first stages (`COMPARED_STAGES` in `mapgen.sim.calibrate`). Now the list has only verticality_coop, with 4 stages (stages 0 to 3). In its shipped nav, the cache area of stage 4 (the fifth stage) is in a group of areas that no link leads into. Neither the puppets nor the game's own bots can find a path there. So from that stage on, the engine rounds measure the gap in the nav, not play. On both sides, a round of such a map ends for the fit when the first stage that is left out starts. The fit drops the position samples and the kills after that time. The objective times count only the compared stages. The stall flag stops at the same stage (`COMPARED_STAGES` is in `mapgen.sim.sanity`). Before that stage, a stall is a round of more than 60 game seconds in which no attacker gets closer to the objective by walking distance and nothing else happens.

`buhriz_coop` is left out of the calibration whole (`LEFT_OUT_MAPS` in `mapgen.sim.calibrate`). Its engine rounds stay at stage 0 in every round, because the puppets die or get stuck there, so they measure the puppets, not play. A baseline of it in the request is skipped with a log line, not an error. Remove the entry once the puppets play the map.

On a GPU, `mapgen sim calibrate` adds `--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUSTOM_CALL,WHILE,CONDITIONAL` to `XLA_FLAGS` before the backend starts (`mapgen.sim.xlaflags`). XLA then records the kernels of a loop as a CUDA graph and replays them with one launch. On the owner's 4090, evaluation 1 of a smoke fit took 140 s, not 808 s, and the losses were the same. The fit decides that it runs on a GPU from `JAX_PLATFORMS`, or, when that is not set, from a GPU device: `/dev/nvidiactl` on Linux or `/dev/dxg` on WSL2 (WSL2 has no `/dev/nvidia*`). The fit does not start JAX to ask. At the start it prints one line to stderr, for example `calibrate: command buffers on: GPU (/dev/dxg)`, `command buffers off: CPU backend (no GPU device)` or `command buffers off: XLA_FLAGS sets --xla_gpu_enable_command_buffer`. A calibration job logs it too. A CPU run does not change. The calibration job on the build service stays on CPU, so its environment (`jax_environment`) does not change. To turn command buffers off, set `XLA_FLAGS=--xla_gpu_enable_command_buffer=`: a value in `XLA_FLAGS`, an empty one too, is kept.

## Measuring the noise of the fit's loss

`mapgen sim calibrate ENGINE_DIR --measure-noise K --noise-rounds 20,50,100 --out noise.json` does not fit. It scores one candidate K times, with the seeds `--seed`, `--seed + 1` and so on, at each `fit_rounds` value, on the fit maps. The candidate is the fitted parameters of `--warm-start REPORT`, or the middle of every parameter's range without it.

`noise.json` (schema `fit-noise`) gives, per value, every loss, their mean and standard deviation, and the same for each fit map. The JSON has no wall time, so the same inputs give the same bytes. The wall time of each value is in `noise.timing.json` beside it and in one log line per value. Run it on the device the fit uses; the numbers are the base for choosing `FIT_ROUNDS`.

## Finding the terms that make up the fit loss

`scripts/calibrate-loss-terms.py ENGINE_DIR --corpus CORPUS [--simulate] [--spreads PREVIOUS.json]` prints, for each map and distribution, the engine spread the fit uses, its floor and the divisor used, and with `--simulate` the EMD of one candidate (the middle of each bound, or `--vector`), its term and its share of the loss. The spread step takes about 15 minutes on 13 maps (the EMD of 256-unit cells), so pass an earlier output with `--spreads` to skip it. Run `--simulate` under `flock /tmp/mapgen-heavy.lock nice -n 19`. A map with fewer than two non-suspect runs has no spread (`null`); a fit map in that state stops the fit (see above). The script prints the floor of each distribution and the divisor used, from the fit maps' spreads.
