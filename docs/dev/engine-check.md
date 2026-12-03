# The engine check

For: developers who change the puppet plugin, the puppet brain, the measurement code or the builder image.

The engine check runs the measurement puppet and the aim test in the round server. Then it compares the results with the golden values in `tests/fixtures/engine_golden.json`. A golden value is a number (or a fire mode) that the operator confirmed in the engine, and a tolerance. The file holds only these numbers, never engine output.

The build service does not run the check yet, and CI does not ask for it yet. Today you run the two readers and the comparator on the logs of a measurement run.

## Run the check on a log

You need the game log of a measurement run on `fixture_measure` and the weapon class table that the operator returns with it (see [`puppet-protocol.md`](puppet-protocol.md), "Measurement lines").

1. Read the measurement lines:

   ```text
   python -m mapgen.build.measure GAME.log classes.json --out measure.json
   ```

2. If the run held the views of the aim test, read the bullet lines (see [`puppet-protocol.md`](puppet-protocol.md), "Aim test"):

   ```text
   python -m mapgen.build.aim GAME.log --out aim.json
   ```

3. Compare both with the golden values:

   ```text
   python -m mapgen.build.golden measure.json --aim aim.json --golden tests/fixtures/engine_golden.json --out report.json
   ```

The comparator exits with 0 when the check passes, 1 when it fails, and 2 when it cannot read an input. For each failing value, it writes one line with the name, the result, the expected value and the value it got.

## Read the report

`report.json` has `schema_version` (1), `pass` and `values`. Each entry of `values` has `name`, `status`, `expected`, `tolerance`, `actual` and `result`. The name is a dotted path into `measure.json`:

- `jump_apex`
- `mantle.VARIANT.highest_cleared`
- `fire.WEAPON.cycle_seconds`, `fire.WEAPON.magazine` and `fire.WEAPON.mode`
- `reload.WEAPON.KIND.seconds` and `reload.WEAPON.KIND.clip_after`
- `reload_round.WEAPON.seconds`
- `round_by_round.WEAPON.first_round_seconds`, `round_by_round.WEAPON.round_seconds` and `round_by_round.WEAPON.chamber_seconds`
- `fire_control.blocked_shots`, `fire_control.teammate_hits` and `fire_control.fired_when_clear`: the fire-control test (see [`puppet-protocol.md`](puppet-protocol.md), "Measurement lines"). The gate is right when the first two are 0 and the last is `yes`.
- `aim`: the aim test. It is right when `aim.json` passes.

The result is one of these:

- `ok`: the value is within the tolerance of the expected value. A fire mode must be equal.
- `mismatch`: the value is outside the tolerance. The check fails.
- `missing`: the results do not have the value. The check fails.
- `pending`: the value is not measured yet. The check does not fail.
- `known_failure`: the value is wrong for a known reason, and it is still wrong. The check does not fail.
- `now_passes`: a known failure is now right. The check fails until the golden file marks the value `measured`. After that, the check guards the value.

## Change a golden value

Each entry of `values` in `tests/fixtures/engine_golden.json` has `name` and `status` (`measured`, `pending` or `known_failure`). A `measured` entry also has `expected`, and a number also has `tolerance`. Keep the entries sorted by name.

If your pull request changes the file, write one line in the description for each changed value that says why. For example: "measured for the first time on run X" or "the old value was wrong because Y". Take a new value only from a run that the operator confirmed. Do not take it from the output of the code that you changed.

When a fix makes a known failure right, change its status to `measured` in the same pull request.
