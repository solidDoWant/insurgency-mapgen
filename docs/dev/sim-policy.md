# Policy interface

For: developers of the simulator and the puppet players.

`mapgen.sim.policy` is the contract between a policy and the world it plays in. The simulator and the engine puppets both use it. The module imports no simulator code.

A policy has one method, `act(observation) -> command`. It may keep state between calls.

## Observation

One player's knowledge at one tick. Fields: `tick`, `player`, `position` (x, y, z), `nav_area` (area id), `view` (yaw and pitch in degrees), `health`, `enemies` and `allies` (visible players, each with `id` and `position`), `objective` (the active objective: `index`, `position`, `captured_fraction` from 0 to 1, `contested`; or null) and `events` (recent events: `kind`, `tick`, optional `position`).

## Command

What the player does next. Fields: `move_target` (a position) or `move_direction` (one of `none`, `n`, `ne`, `e`, `se`, `s`, `sw`, `w`, `nw`; use only one of the two), `stance` (`stand`, `crouch` or `prone`), `aim_target` (a position or null) and `fire` (true or false).

## JSON

Both types have `to_dict` and `from_dict`, and each dict has `schema_version` (now 1). `write_observations` and `write_commands` write a stream as one document through the shared deterministic writer: sorted keys, floats rounded to six places. `read_observations` and `read_commands` read it back. A wrong version or a malformed value raises `PolicyFormatError`.

`replay(policy, observations)` gives the command list for a recorded observation stream. The same stream and the same policy give the same bytes.
