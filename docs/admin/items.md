# Add a weapon or change the theater

For: the operator. The simulator reads the weapons and the gear from tables in `src/mapgen/sim/`. One command makes them from the server's theater. You need the theater files in one folder, and the game directory for a new weapon.

1. Run `python -m mapgen.sim.items <theater file> --game <game directory>`. Without a new model or rate, leave `--game` out.
2. If it names a gun with no times, the game directory has no model of it. Put the model files there, or measure the gun.
3. A value that no theater holds (a measured magazine size, a shot sound level) goes into `item_measurements.json`, one row each. Then run step 1 again.
4. Run `python -m mapgen.sim.items <theater file> --check` to see whether the tables are older than the theater.
5. Commit the files of `src/mapgen/sim/` that changed.

The command writes `items.json` with the hash of the theater and of each table. The simulator does not start when a table is not the one of `items.json`. The launcher table is not yet one of these tables: run `python -m mapgen.sim.launchers` for it.

## After a change of thrown items

A changed fuse, damage, radius, flash time or burn value, and a new grenade or charge, need no change of code and no new training:

1. Run `python -m mapgen.sim.items <theater file>` (steps above) and commit the files.
2. Build a new image from that commit, so that the new tables are in it. The tables are files of the package.
3. Start the run again. The simulator reads the new values, and compiles its steps and throw tables again by itself.

The models read the values of the thing that a bot sees (fuse, radius, damage, smoke, flash, fire), not its name.

These changes still need code. The simulator stops with an error that names the item:

- a combination that no kind of item has a rule for, for example a smoke grenade that goes off at its first contact,
- an arming delay, a gravity or a throw speed of its own,
- more than 8 grenades of one kind in a kit.

Not read from the theater, because it holds no key for them: the size and the life of a smoke cloud, and the times of the throw animations. The launchers have their own table (`python -m mapgen.sim.launchers`).
