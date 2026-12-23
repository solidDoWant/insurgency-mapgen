# Add a weapon or change the theater

For: the operator. The simulator reads the weapons and the gear from tables in `src/mapgen/sim/`. One command makes them from the server's theater. You need the theater files in one folder, and the game directory for a new weapon.

1. Run `python -m mapgen.sim.items <theater file> --game <game directory>`. Without a new model or rate, leave `--game` out.
2. If it names a gun with no times, the game directory has no model of it. Put the model files there, or measure the gun.
3. A value that no theater holds (a measured magazine size, a shot sound level) goes into `item_measurements.json`, one row each. Then run step 1 again.
4. Run `python -m mapgen.sim.items <theater file> --check` to see whether the tables are older than the theater.
5. Commit the files of `src/mapgen/sim/` that changed.

The command writes `items.json` with the hash of the theater and of each table. The simulator does not start when a table is not the one of `items.json`. The launcher table is not yet one of these tables: run `python -m mapgen.sim.launchers` for it.
