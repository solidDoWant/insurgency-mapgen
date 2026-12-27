# Run the whole loop for a map spec

`mapgen loop` takes a map spec from the file to a checked, reported map in one command. It puts everything in one folder.

## Before you start

- Set `MAPGEN_BUILD_URL` and `MAPGEN_BUILD_TOKEN`. [Build a map on the build service](remote-build.md) says how.
- Make the corpus ranges. Run `mapgen corpus run`. It writes `build/corpus-run/metrics.json`. The loop needs this file for the report, and it stops at once if the file is missing.

## Run

```
mapgen loop specs/examples/first.yaml --out build/first-loop --ranges build/corpus-run/metrics.json
```

The command runs six steps in this order and stops at the first one that fails:

1. `lint`: checks the spec.
2. `build`: writes the VMF, the map script and the spec-ID map.
3. `remote-build`: compiles, makes the nav mesh and plays the bot rounds on the build service.
4. `validate`: checks the compiled map.
5. `gate`: compares the stuck rate of the rounds with the shipped-nav baselines (it refuses fewer than three rounds; use `--rounds 3`) in `tests/corpus/expected.json` (`--baselines FILE` uses another file). Those baselines were played with 4 Insurgents, so the rounds ask for 4. With `--bots-per-team`, the rounds use that count for both teams.
6. `report`: writes the report with the spec's `targets` checked against the corpus ranges.

The options of `remote-build` (`--rounds`, `--round-minutes`, `--timescale`, `--bots-per-team`, `--wait-minutes`) work here too. For `first`, the loop takes under 30 minutes.

## The result

- `<out>/<map>/`: the files of the build (`<map>.bsp`, `<map>.nav`, logs, `summary.json`), the VMF, the map script and the spec-ID map.
- `<out>/report/<map>/report.html`: the report.
- `<out>/loop.json`: for each step, `passed`, `failed` or `skipped`. Steps after a failure are `skipped`. The command exits 1 when any step fails.
