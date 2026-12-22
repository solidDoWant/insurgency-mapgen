# Policy interface

For: developers of the simulator and the puppet players.

`mapgen.sim.policy` is the contract between a policy and the world it plays in. The simulator and the engine puppets both use it. The module imports the simulator map types (`mapgen.sim.map`) and no simulator core code. All times are game seconds since round start.

## Building and calling a policy

A `PolicyFactory` builds a policy once per round: `factory(sim_map, stage, seed, team)`. `sim_map` is a `SimMap`, `stage` is a `StageState` (`stage_index`) and `seed` comes from `derive_seed(round_seed, team)`. A policy that draws random numbers must use only this seed.

A policy has one method, `act(observations) -> commands`. The world calls it once per decision step (`DECISION_STEP`, 0.1 game seconds), for one team at a time. It gets the observations of that team's agents and returns one command per agent, in the same order. The policy may keep state between calls. A recorded stream always starts at round start.

A policy factory can also have the batch form, `batch(sim_map, stage, seeds, team) -> TeamPolicy`, with one seed for each round of the batch. A `TeamPolicy` has one method, `act_batch(step) -> TeamCommands`. A `TeamStep` holds one team's observations in every round of the batch as NumPy arrays (R rounds, P players). `TeamCommands` holds the commands as arrays of the same shape. A move is an area id, or -1 for "stop". The batch form must give the same commands as the one-round form. `team_step` builds a `TeamStep` from the recorded observations of each round, and `TeamCommands.command` gives the `Command` of one player.

## Observation

One player's knowledge at one step. Fields: `time` (game seconds), `player`, `position` (x, y, z), `nav_area` (area id), `view` (yaw and pitch in degrees), `health`, `enemies` and `allies` (visible players, each with `id` and `position`), `objective` (the active objective: `index`, `position`, `captured_fraction` from 0 to 1, `contested`; or null) and `events` (recent events: `kind`, `time`, optional `position`) and `fog_present` (true when the map has fog; false otherwise, and by default). A player sees fog on screen, so the flag is public knowledge. The fog's start, end and density are never in the observation. The puppet plugin does not send the flag, so a live puppet reads false.

The field `gun` is what the player knows of the gun in its hands (a `GunCount`): the `rounds` in the magazine, whether a round is `chambered`, the `magazines` it carries, the `magazine_size` and `reloading`. It is null, and not in the JSON form, when the world does not count the rounds. The recorded observations of the puppet plugin have it. The array form (`TeamStep.gun`) adds the chambered round to the rounds, as the simulator counts them.

The field `loadout` is the kit that the player carries (a `LoadoutView`), or null when the world gives the player no known kit. It holds the primary weapon (`primary`), its `engagement_class` (one of `ENGAGEMENT_CLASSES`), `rate_of_fire` (rounds per second), `recoil` (each theater recoil key with its numbers), `spread` (the numbers of the theater spread value), `effective_range` (Hammer units), `magazine` (rounds), the `optic`, the `secondary`, the `explosives` and their `explosive_count`, and the `armour`. An item that the player does not carry is `none`. A number that the game leaves unset is null. `mapgen.sim.loadout` gives the view of a class kit (`Loadout.view`) and of a played round that has one fixed weapon for each agent (`fixed`). The fixed kit holds only that weapon, because those rounds carry only the gun. Each agent gets its kit from its `AgentSpec.loadout`. In the rounds that `mapgen.sim.jaxplay` plays, the engagement model takes each agent's gun and optic from its kit. With the loadout-variety switch off (`loadout_variety=False`, the default), every agent has the fixed kit of the engine baselines. With it on, `sampled_loadouts` gives each agent a class kit. The class is drawn with equal chances from the team's classes whose primary can be fired: attackers are security and defenders are insurgents. The kits come from the seed only, so every round of a seed plays the same kits. The sapper and the insurgent sniper are left out until the fire cycles of the TOZ and the Mosin are measured. You can also give the kits directly (`loadouts=`). A magnified optic lengthens the kill-rate half distance of its agent (see `docs/dev/sim-core.md`). Other optics do not change the engagement result. The armour does only when `armour=True` is set (see `docs/dev/sim-core.md`).

The batch form (`TeamStep.loadout`) and the JAX array form (`TeamObservations.loadout`) hold the numbers of the kit as `LoadoutArrays`, one value for each player: the `ENGAGEMENT_CLASSES` index, the rate of fire, the effective range, the magazine size and the explosive count. An unset value is NaN, or -1 for an integer. The recoil and spread numbers and the item names are in the one-round form only.

## Command

What one agent does next:

- `move`: one of `stop`, `n`, `ne`, `e`, `se`, `s`, `sw`, `w`, `nw`, or `PathToArea(area)` to walk to a nav area.
- `stance`: `stand`, `crouch` or `prone`.
- `aim`: `AimAgent(agent)`, `AimPoint(point)` (Hammer units) or null.
- `fire`: true or false.
- `reload`: true to order a reload. The JSON form has it only then.

## JSON

Both types have `to_dict` and `from_dict`, and each dict has `schema_version` (now 4). In JSON, `move` is a direction string or `{"area": id}`, and `aim` is `{"agent": id}`, `{"point": [x, y, z]}` or null. `write_observations` and `write_commands` write a stream as one document with a list of agents per step, through the shared deterministic writer: sorted keys, floats rounded to six places. `read_observations` and `read_commands` read it back. A wrong version, a move outside the set or an aim or stance of the wrong kind raises `PolicyFormatError`.

`replay(factory, sim_map, stage, round_seed=..., team=..., steps=...)` builds the policy and gives the command list for each recorded step. The same inputs give the same bytes. A policy with a different (round seed, team) that uses its seed gives different commands.

## Fire perception

`JaxPolicies(..., fire_perception=True)` fills the fire fields of `TeamObservations` (`heard_*` and `seen_fire_*`) every tick. The engagement model publishes the agent that each agent fired at (`fired_at` in the core state). `mapgen.sim.fireperception` turns those shots into what each player hears and sees. The level-1 and level-2 environments turn it on. Other uses leave it off, and the fields stay `None`.

When `JaxEngagement(suppression=True)` is in the hooks, `JaxPolicies` also fills `teammate_suppression` and `teammate_hit_time`. The engagement model publishes who took a gunfire hit in the last tick (`hit` in the core state). Each tick, a player takes in the hits of the teammates that it sees (`JaxBatch.teammate_sight`, the enemy sight test for teammates). A teammate that a hit killed is still seen where it fell. With suppression off, the fields stay `None` and the hook keeps no state for them.

`JaxPolicies(..., recent_fire=True)` (needs fire perception) keeps, for each team, the recent fire per area (`area_fire.<team>` in the hook state, one float per nav area in the map's area order). Each tick the fire that the team's players perceived (the nearest heard shot, the nearest seen fire, and each teammate hit that a player saw, when suppression is on) adds 1 to its area, and all amounts fade over `RECENT_SECONDS`. `area_pass.<team>` counts the rounds that passed close in the same way, at the area of the player that heard them. With `footsteps` on, `area_step.<team>` counts the enemies whose steps were heard, once a second at their noisy place, 0.2 for each. `Level2Config.recent_fire` (on by default) gives the loudest areas of the three to the commander (`mapgen.sim.soundreport`). Off, the state and the observation are unchanged.
