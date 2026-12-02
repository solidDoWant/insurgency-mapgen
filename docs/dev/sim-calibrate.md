# Calibrating the simulator

For: developers and operators of the simulator.

`mapgen sim calibrate ENGINE_DIR` fits the simulator to engine telemetry. It then checks that the simulator ranks the stock maps the way the engine does. The code is `mapgen.sim.calibrate`.

## Input

The command reads two things.

1. The engine telemetry in `ENGINE_DIR/<map>/<run>/`. Each run folder holds the `summary.json` of a build (see `docs/user/build-summary.md`) and one `telemetry-N.jsonl` for each round in its `rounds` list. The command reads `minutes`, `captures` and `stuck_episodes` of each round, and the keys `uid`, `team`, `x`, `y` and `t` of each telemetry line. Use two run folders of three rounds for each map. The command compares the first two run folders (in name order) to get the spread of the engine against itself.
2. The map files `<corpus>/<map>/<map>.bsp`, with the nav and script next to it. Set the folder with `--corpus`.

## What the command does

1. It picks the held-out maps (4 by default) with `--split-seed`. The other maps are the fit maps.
2. It fits six parameters with scipy `differential_evolution` and the seed `--seed`. The parameters and their bounds are in `PARAMETERS` and in the report. The loss is the sum of the EMDs of the fit maps. Each EMD is divided by the EMD between the two engine runs of the same map. The fit measures occupancy on 256-unit cells, because the exact transport problem grows with the square of the cell count.
3. It plays `--rounds` simulated rounds (200) on every map with the fitted values, and writes the report to `--out`.

The report is JSON through the shared writer, with the schema `sim-calibration` and a version. For each map it holds the EMD of occupancy (64-unit cells), kill locations, lifetimes and time per objective. The stuck-episode entry is `null`, because simulated agents never get stuck. The report also holds the engine's stuck episodes for each round.

## Comparing the two sides

The engine logs a position every 5 seconds and has no spawn event and no kill position. The simulator is sampled the same way. A life is a run of samples of one player. A kill location is the last position of a life that ended before the round. The time of an objective is the time since the previous capture. An objective that is not taken is censored at the round end.

## Rank agreement

For each map the report gives the mean objectives of the attackers per round, and the Kaplan-Meier median of the time per objective. The held-out maps get Kendall tau-b between the simulator and the pooled engine rounds, and between the two engine runs. The check needs tau of at least 0.6 on both metrics.

The corpus test `tests/corpus/test_corpus_sim_calibration.py` runs this on the data in `MAPGEN_ENGINE_TELEMETRY`. It skips if the variable is not set.
