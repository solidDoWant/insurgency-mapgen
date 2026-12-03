# Calibrating the simulator

For: developers and operators of the simulator.

`mapgen sim calibrate ENGINE_DIR` fits the simulator to engine telemetry. It then checks that the simulator ranks the stock maps the way the engine does. The code is `mapgen.sim.calibrate`.

## Input

The command reads two things.

1. The engine telemetry in `ENGINE_DIR/<map>/<run>/`. Each run folder holds the `summary.json` of a build (see `docs/user/build-summary.md`) and one `telemetry-N.jsonl` and one server log for each round in its `rounds` list. The server log of round 1 is `server-logs.log`, of round 2 `server-logs-2.log`, and so on. The command reads the victim position of each `killed` line with the parser in `mapgen.model.botlog`. The command reads `minutes`, `captures` and `stuck_episodes` of each round, and the keys `uid`, `team`, `x`, `y` and `t` of each telemetry line. Use two run folders of three rounds for each map. The command compares the first two run folders (in name order) to get the spread of the engine against itself.
2. The map files `<corpus>/<map>/<map>.bsp`, with the nav and script next to it. Set the folder with `--corpus`.

## What the command does

1. It picks the held-out maps (4 by default) with `--split-seed`. The other maps are the fit maps.
2. It fits six parameters with scipy `differential_evolution` and the seed `--seed`. The parameters and their bounds are in `PARAMETERS` and in the report. The loss is the sum of the EMDs of the fit maps. The fit measures occupancy and kill locations on 256-unit cells, and the report measures them on 64-unit cells. The report header records both cell sizes, and the generations and population of the fit (8 and 2 by default). Each EMD is divided by the EMD between the two engine runs of the same map.
3. It plays `--rounds` simulated rounds (200) on every map with the fitted values, and writes the report to `--out`.

The report is JSON through the shared writer, with the schema `sim-calibration` and a version. For each map it holds the EMD of occupancy (64-unit cells), kill locations, lifetimes and time per objective. The stuck-episode entry is `null`, because simulated agents never get stuck. The report also holds the engine's stuck episodes for each round.

## Comparing the two sides

The engine logs a position every 5 seconds and has no spawn event and no kill position. The simulator is sampled the same way. A life is a run of samples of one player. A kill location is the victim position of a `killed` line in the server log (in the simulator, the victim position at the kill). The server log times are wall-clock times, so they do not end a life: a life is known to within 5 seconds. The team sizes of the simulated rounds are the players of each team at the first telemetry sample of the first run of the map. The time of an objective is the time since the previous capture. An objective that is not taken is censored at the round end.

## Rank agreement

For each map the report gives the mean objectives of the attackers per round, and the Kaplan-Meier median of the time per objective. The held-out maps get Kendall tau-b between the simulator and the pooled engine rounds, and between the two engine runs. The check needs tau of at least 0.6 on both metrics.

The corpus test `tests/corpus/test_corpus_sim_calibration.py` runs this on the data in `MAPGEN_ENGINE_TELEMETRY`. It skips if the variable is not set.

## Run time

The occupancy EMD is an exact transport problem, so its cost grows with the square of the number of occupied cells. On random data, one 64-unit-cell comparison took about 10 seconds for 470 cells on each side and about 80 seconds for 870 cells on each side. One 256-unit-cell comparison took 0.6 seconds for 225 cells on each side. The fit makes two such comparisons (occupancy and kills) for each fit map in each loss evaluation, plus the simulated rounds. With 12 members and 8 generations a fit makes about 110 evaluations. The estimate is about 2 hours on the VM. The default of 20 generations and a population multiplier of 8 would take about 16 hours.

## The screen and its thresholds

`mapgen.sim.screen` plays a compiled map with the fitted parameters of a calibration report and judges five values against the stock maps' ranges (the list is in [Generate a map from a brief](../user/generate.md)). `mapgen sim thresholds` writes the ranges with the parameters and their sha256. Bump `SIM_VERSION` when a change to the simulator or to the metrics moves the values: a thresholds file for another version is refused.

## Suspect runs

Every command that plays rounds also reads the sanity flags of its rounds (`mapgen.sim.sanity`, see [the bench page](sim-bench.md)). A run is suspect when more than 2 % of its rounds carry one flag. A suspect run gives no verdict. Each output says so, with the flagged round ids:

- `mapgen sim calibrate`: every map has a `sanity` block. The report has `suspect` and `suspect_maps` (map, then flag, then round ids). When it is suspect, `simulator_vs_engine` is `null` in `rank_agreement`: no tau comes from it. The command also prints a line on stderr.
- The screen: a suspect run gives `passed: null`, `suspect: true` and no violations, with the `sanity` block. The generator does not reject a revision on it. `mapgen sim thresholds` stops with an error when a stock map is suspect.
- The exploit search: the document has `suspect` and `sanity`. When the run is suspect, `findings` is empty. Round ids count the rounds in the order played, pair by pair. `ExploitSettings.sanity` sets the thresholds.

A clean run gives the same output as before, plus these fields.
