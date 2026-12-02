# Policy interface

For: developers of the simulator and the puppet players.

`mapgen.sim.policy` is the contract between a policy and the world it plays in. The simulator and the engine puppets both use it. The module imports the simulator map types (`mapgen.sim.map`) and no simulator core code. All times are game seconds since round start.

## Building and calling a policy

A `PolicyFactory` builds a policy once per round: `factory(sim_map, stage, seed, team)`. `sim_map` is a `SimMap`, `stage` is a `StageState` (`stage_index`) and `seed` comes from `derive_seed(round_seed, team)`. A policy that draws random numbers must use only this seed.

A policy has one method, `act(observations) -> commands`. The world calls it once per decision step (`DECISION_STEP`, 0.1 game seconds), for one team at a time. It gets the observations of that team's agents and returns one command per agent, in the same order. The policy may keep state between calls. A recorded stream always starts at round start.

A policy factory can also have the batch form, `batch(sim_map, stage, seeds, team) -> TeamPolicy`, with one seed for each round of the batch. A `TeamPolicy` has one method, `act_batch(step) -> TeamCommands`. A `TeamStep` holds one team's observations in every round of the batch as NumPy arrays (R rounds, P players). `TeamCommands` holds the commands as arrays of the same shape. A move is an area id, or -1 for "stop". The batch form must give the same commands as the one-round form. `team_step` builds a `TeamStep` from the recorded observations of each round, and `TeamCommands.command` gives the `Command` of one player.

## Observation

One player's knowledge at one step. Fields: `time` (game seconds), `player`, `position` (x, y, z), `nav_area` (area id), `view` (yaw and pitch in degrees), `health`, `enemies` and `allies` (visible players, each with `id` and `position`), `objective` (the active objective: `index`, `position`, `captured_fraction` from 0 to 1, `contested`; or null) and `events` (recent events: `kind`, `time`, optional `position`).

## Command

What one agent does next:

- `move`: one of `stop`, `n`, `ne`, `e`, `se`, `s`, `sw`, `w`, `nw`, or `PathToArea(area)` to walk to a nav area.
- `stance`: `stand`, `crouch` or `prone`.
- `aim`: `AimAgent(agent)`, `AimPoint(point)` (Hammer units) or null.
- `fire`: true or false.

## JSON

Both types have `to_dict` and `from_dict`, and each dict has `schema_version` (now 2). In JSON, `move` is a direction string or `{"area": id}`, and `aim` is `{"agent": id}`, `{"point": [x, y, z]}` or null. `write_observations` and `write_commands` write a stream as one document with a list of agents per step, through the shared deterministic writer: sorted keys, floats rounded to six places. `read_observations` and `read_commands` read it back. A wrong version, a move outside the set or an aim or stance of the wrong kind raises `PolicyFormatError`.

`replay(factory, sim_map, stage, round_seed=..., team=..., steps=...)` builds the policy and gives the command list for each recorded step. The same inputs give the same bytes. A policy with a different (round seed, team) that uses its seed gives different commands.
