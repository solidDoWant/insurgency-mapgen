# Engine confirmation

Engine confirmation replays a map's best simulated strategies in the game. It then compares the engine result with the simulator result. A strategy is a genome of the attackers' policy parameters (level 1 skills and level 2 commander) from the `archive.json` that `mapgen sim evolve` writes.

## Steps

1. Pick the strategies:

   `mapgen sim confirm plan archive.json --map NAME --count 3 --out plan/`

   This writes `plan.json` and one `strategy-N.genome.json` for each strategy, best first.

2. Replay each strategy with puppets. The puppets use the same layered skills and commander code as the simulator:

   `mapgen remote-build SPEC --out OUT --puppets 6 --puppet-strategy plan/strategy-1.genome.json`

   The option is `puppet_strategy` in the build request. The service refuses a genome that misses a parameter or is outside its bounds. The option implies `--puppet-intents`. For a stock map, use the baseline request with the same field.

3. Put the telemetry of each run in a folder named like the run: `engine/strategy-1/`, with the same files that `mapgen sim calibrate` reads (`summary.json`, `telemetry-N.jsonl` and the server logs).

4. Compare:

   `mapgen sim confirm report plan/plan.json engine/ --stock NAME --out confirmation.json`

   Use `--bsp FILE` instead of `--stock` for a generated map. The simulator plays the strategy against the default defenders for `--rounds` rounds with `--seed`.

## What the report says

For each strategy, the report holds the engine result and the simulator result: win rate (a round is won when all objectives are taken), seconds per objective (Kaplan-Meier median) and the kill positions. It marks a **disagreement** for each metric that is outside its tolerance:

| Metric | Disagrees when |
|---|---|
| `win_rate` | the win rates differ by more than 0.25 |
| `seconds_per_objective` | the times differ by more than half of the engine time, or only one side has one |
| `kill_locations` | the earth mover's distance of the kill cells is more than 512 units, or only one side has kills |

The tolerances are in `confirmation.json`. The file has a schema version (2: the simulator's kill log counts a death that a respawn wave undoes in the same tick), and the same inputs give the same bytes.

## Calibration

A disagreement is a simulator error. Give the report to the calibration:

`mapgen sim calibrate ENGINE_DIR --confirmation confirmation.json`

The calibration report then has a `confirmation` entry that lists the disagreeing strategies for each map. The fit does not read it yet.
