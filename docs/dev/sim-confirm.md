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

## A model of the simulator's core

The steps above replay a strategy. To compare a trained model of `mapgen.sim.core`, use `mapgen.sim.livematch`:

1. Play rounds of a stock map with `puppet_model` (see [the build gateway](build-gateway.md)). Copy each run folder with `summary.json` and the server logs.
2. Play the same model in the simulator, with the same number of attackers and defenders:
   `python -m mapgen.sim.livematch simulate MAPS/MAP.simmap.json model.json --model FOLDER --attackers 8 --defenders 8`
3. Do the same for each baseline. Without `--model`, the scripted policy attacks. An untrained model is a model folder like any other.
4. Write the table: `python -m mapgen.sim.livematch table --game RUN... --sim model=model.json scripted=scripted.json`

`METRICS` in the module names the numbers. The table counts the first full round of each server log. It refuses rounds with other team sizes or of another map. The times count from the end of the 15 seconds in which the players stand still.

The game plays few rounds, so its mean moves a lot by chance. The band of chance shows where the mean of the same number of simulated rounds lies. The band is wide enough that a table without a real difference shows one in at most 5% of the cases. A mean outside of the band is a difference. A mean inside of it proves nothing. The last column says how many rounds of the game show a difference of 25%.

Under the table stand the things that one side does not measure, or measures in another way.
