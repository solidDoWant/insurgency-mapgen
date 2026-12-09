# Run the engine check with a named theater

For: the operator. The engine check plays the puppet measurement runs on the round server. By default, the server uses the stock theater (the file that sets the weapons, classes and rules of a round). This page tells you how to make the check use another theater, for example the TUG 3.9 theater.

## What the server needs

1. Put the theater file in `insurgency/scripts/theaters/` of the server folder on the worker. The name is `NAME.theater`. A name has 1 to 64 letters, digits or underscores.
2. Put every file that the theater names with `#base` in the same folder. A `#base` file that is not in that folder is read from `insurgency_misc_dir.vpk`.
3. Make sure that the game version of the server runs the theater. The server must start with the theater and must not print a theater error in its console file.

The check starts each round server with `+mp_theater_override NAME` before the map loads. Without a name, the command line has no such argument, and the stock theater runs.

## What the builder needs

The worker reads the same file to choose the Security class slot for each weapon. It looks in `insurgency/scripts/theaters/NAME.theater` first. It reads `#base` files and missing files from `insurgency_misc_dir.vpk`. If the theater file is not on the worker, the check fails at once with the error `theater file NAME.theater not found`, and Temporal does not retry it.

The builder image does not change. The theater file belongs to the server folder, not to the image, and it is never committed.

## Run the check

Add `"theater": "NAME"` to `options.json` in the upload, or run the gate with `--theater-name NAME`:

```text
python -m mapgen.build.engine_gate --out check-out --theater-name NAME
```

The service stores the name in `request.json` of the build. The golden values in `tests/fixtures/engine_golden.json` come from the stock theater. A named theater can give other values, so compare the results with the theater of that name.

## Measure the damage

Add `"damage": true` to `options.json` to measure the health lost per bullet, with or without `"theater"`. One request then does all the damage runs: the service chooses the weapons and the armour from the theater. It writes the rows to `measure.json` and the comparison with the theater to `theater_compare.json`. Download both from the build. The worker must have the theater, and the check fails at once if it does not. Add `"damage_armour": ["NAME"]` to use named armour items, up to 8, instead of the armour items of the theater. For example:

```json
{"map_name": "fixture_measure", "weapons": {...}, "theater": "NAME", "damage": true}
```

For the stock theater, leave out `"theater"`. `weapons` is the table of `tests/fixtures/engine_golden.json`.

## Measure the magazines after each reload

Add `"magazine_sequence"` to `options.json` to log the rounds of each magazine that the puppet carries after each reload. The puppet gets one weapon and plays a pattern of shots and reloads. It plays the pattern once with no upgrade, then once with each upgrade that you name. For example:

```json
{"map_name": "fixture_measure", "weapons": {...}, "theater": "NAME",
 "magazine_sequence": {"weapon": "weapon_m4a1", "upgrades": ["perk_quick_reload"], "pattern": ["fire 5", "reload", "fire 10", "reload"]}}
```

- `weapon` is a weapon name of the theater.
- `upgrades` is a list of up to 7 upgrade names of the theater (the `weapon_upgrades` block). You can leave it out.
- `pattern` is a list of up to 16 entries. `fire N` fires N rounds, from 1 to 200. `reload` presses reload and waits for the end of the reload. You can leave it out. The default is the pattern of the example.

The worker reads the names from the theater that the server plays. If the weapon or an upgrade is not in that theater, the check stops at once with the error `unknown upgrade NAME`. Download `measure.json` from the build. Its `magazine_sequence` rows give, for each reload, the rounds of each carried magazine, the chambered round and the reload time. A weapon whose ammo uses no magazines, such as a revolver, has null in place of the magazine lists.
