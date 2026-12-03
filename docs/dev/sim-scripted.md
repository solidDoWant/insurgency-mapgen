# Scripted policies

For: developers of the simulator and its calibration.

`mapgen.sim.scripted` holds the first policies. They use the interface in `sim-policy.md`. `mapgen.sim.drive.PolicyDriver` is the tick hook that runs them in a batch: every 0.1 game seconds it builds each team's observations from the batch, calls that team's policy and applies the commands. Only `PathToArea` takes effect (`Batch.set_route`); the engagement model decides shooting. Each round and team has its own policy, seeded from the batch seed, the round and the team. If a team's factory has the batch form, the driver makes one batch call for that team over all rounds (`PolicyDriver.team_policies`). If not, or with `one_round=True`, it calls the one-round policy of each round. `BatchAttackers.route_choice(round, player, stage)` gives the route an attacker took. `mapgen.sim.parallel.play_split` splits the rounds of a seed into one batch per CPU (`Batch(first_round=...)`) and joins the result documents. The joined bytes are the same for any number of processes.

## Levels

Each policy is built from the three levels of the policy hierarchy. `mapgen.sim.scripted` puts them together:

| Level | Module | Input | Output |
|---|---|---|---|
| 2, team commander | `mapgen.sim.commander` | The team's observations | An `Order` per bot: a role (`assault`, `hold` or `counterattack`) and a goal (`FollowRoute`, `HoldArea` or `MoveTo`) |
| 1, skills | `mapgen.sim.skills` | A goal and the bot's observation | An `Intent`: the area to walk to, crouch, the agent to aim at, fire |
| 0, motor control | `mapgen.sim.motor` | An `Intent` | A `Command`. For now this is a direct copy. |

Each level has a one-round form and a batch form (`BatchAttackCommander`, `BatchFollowRouteSkill`, `TeamIntents`). The policy asks the commander on every decision step. The commander changes an order only when the stage changes, a bot respawns or a defender's rotation time comes. The levels share the seeded generator of the round and team. For each bot in turn, the commander draws first and then the skill. The routes and `ScriptedParams` are in `mapgen.sim.routes`.

## Attackers

A stage has up to `max_routes` routes from the attackers' spawn areas to the objective areas. A route is a path of the walkable graph. Routes share no nav area between their ends, and none is more than `detour_limit` times as long as the shortest. Attackers walk in groups of `group_size`. Each group picks one route. With `spread` 0 it is always the shortest; with `spread` 1 every route has the same chance. Group members leave the spawn `spacing_seconds` apart, so they keep a gap. After an enemy has been in view for `reaction` seconds, an attacker keeps walking with chance `aggression`. Otherwise it stops and crouches until no enemy has been in view for `calm_seconds`. Attackers stay on the objective's areas and capture.

## Defenders

A defender picks one hold position: a nav area within `hold_radius` of the objective. It walks there. Every `rotate_seconds` (with a random jitter of half to one and a half times) it picks another. On a `counterattack` event it goes to the objective.

## Parameters

`ScriptedParams` holds every number, with the defaults in the code comments. Calibration fits them later.

## What the corpus test checks

On every stock map, 50 seeded rounds of 6 attackers against 6 defenders, 600 game seconds:

- If the first stage has two or more routes, at least two of them are each used in at least 15% of rounds (8 of 50). A route is used when a group is sent on it. A lower share could happen by chance with no spread.
- The first objective is taken in at least 20% of rounds (10 of 50). A policy that never gets there, or never meets resistance, is not a useful start.
- Defenders spend at least 60% of their alive time within 800 units of the active objective. 800 units is about the range at which a defender covers a zone from cover.

Run it with `MAPGEN_LIVE_TESTS=1 make corpus-check MAPS="ministry_coop"`.
