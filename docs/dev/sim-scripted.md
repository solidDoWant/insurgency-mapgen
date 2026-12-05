# Scripted policies

For: developers of the simulator and its calibration.

`mapgen.sim.scripted` holds the first policies. They use the interface in `sim-policy.md`. `mapgen.sim.drive.PolicyDriver` is the tick hook that runs them in a batch: every 0.1 game seconds it builds each team's observations from the batch, calls that team's policy and applies the commands. Only `PathToArea` takes effect (`Batch.set_route`); the engagement model decides shooting. Each round and team has its own policy, seeded from the batch seed, the round and the team. If a team's factory has the batch form, the driver makes one batch call for that team over all rounds (`PolicyDriver.team_policies`). If not, or with `one_round=True`, it calls the one-round policy of each round. `BatchAttackers.route_choice(round, player, stage)` gives the route an attacker took. The simulator commands now play on the JAX core and use the JAX policies of the next section. `mapgen.sim.parallel.play_split` splits the rounds of a seed into one batch per CPU (`Batch(first_round=...)`) and joins the result documents. The joined bytes are the same for any number of processes.

## Levels

Each policy is built from the three levels of the policy hierarchy. `mapgen.sim.scripted` puts them together:

| Level | Module | Input | Output |
|---|---|---|---|
| 2, team commander | `mapgen.sim.commander` | The team's observations | An `Order` per bot: a role (`assault`, `hold` or `counterattack`) and a goal (`FollowRoute`, `HoldArea` or `MoveTo`) |
| 1, skills | `mapgen.sim.skills` | A goal and the bot's observation | An `Intent`: the area to walk to, crouch, the agent to aim at, fire |
| 0, motor control | `mapgen.sim.motor` | An `Intent` | A `Command`. For now this is a direct copy. |

Each level has a one-round form and a batch form (`BatchAttackCommander`, `BatchFollowRouteSkill`, `TeamIntents`). The policy asks the commander on every decision step. The commander changes an order only when the stage changes, a bot respawns or a defender's rotation time comes. The levels share the seeded generator of the round and team. For each bot in turn, the commander draws first and then the skill. The routes and `ScriptedParams` are in `mapgen.sim.routes`.

## Level-0 primitives, level-1 skills and the limits

The new levels are in four modules. The default policies above do not use them, so calibration is unchanged. `mapgen.sim.layered` (`LayeredAttackerFactory`, `LayeredDefenderFactory`) is the opt-in policy: the same scripted commanders, played through `SkillBrain`. It has only the one-round form.

- `mapgen.sim.intent.Intent` is the one data type that level 1 sends to level 0. The puppet plugin runs the same intents. Fields: `move_to` (nav area), `move_point`, `speed`, `crouch`, `aim_at` (agent id), `aim_point`, `fire` and `primitive`. A `Primitive` has a `kind` (`pie_corner`, `peek` or `strafe_shoot`), a `point` and a `side` (1 right, -1 left). `to_dict` and `from_dict` give the JSON form, with `schema_version` 1.
- `mapgen.sim.kinematics.Motor` is level 0 for one bot: `step(intent, now, dt, agents, areas)` moves it and turns its view. The bot fires only with the view on the target. Its aim follows its own level-0 knobs (`mapgen.sim.settings.Level0Knobs`). `mapgen.sim.jaxmotor` keeps the same knobs in each bot's `MotorState`. The knobs are:
  - `reaction_time` (seconds): the bot does not turn to a new target before this time. The default is 0.3, the reaction time of the engagement model.
  - `aim_spread` (degrees): the standard deviation of the seeded error that the bot draws for each new target that is 500 units away or nearer. The default is 1.5. For a farther target, `mapgen.sim.limits.aim_spread_at` gives a smaller angle: the same offset at the target as at 500 units, but never less than 0.25 degrees. The puppet brain uses the same function.
  - `tracking_lag` (seconds): the bot aims at the place where the target was this long ago. The motor keeps the last 64 positions of the target and interpolates between them. The default is 0.1.
  - `turn_rate` (degrees per second): the fastest turn of the view. The default is 360, the default of the puppet plugin.

  All the defaults are interim values. Calibration will fit them on the puppet baselines. A `Scenario` takes the knobs of each agent in `level0`. Their reaction times go to the engagement model, and `mapgen sim play` writes them in its summary.
- `mapgen.sim.team_skills.SkillBrain` is level 1: goals `FollowRoute` (move to the objective by a route), `MoveTo`, `ClearRoom`, `HoldAngle` and `FallBack` in, intents out. It needs only observations, so a recorded stream gives the same intents in the simulator and in the puppet brain.
- `mapgen.sim.skill_params.SkillParams` lists the skill parameters with their bounds (`BOUNDS`). Evolution changes these and nothing else.
- `mapgen.sim.limits` holds the human-likeness limits. Skill parameters cannot change them: the game speeds, the default reaction time (`MIN_REACTION`), the default aim error, the delay before a teammate knows a sighting (`SHARE_DELAY`) and the timing noise of decisions (`DECISION_NOISE`). Sight comes only from the observation, which the simulator builds from visibility.

The batch core does not model the view, so `PolicyDriver` still applies only `PathToArea`. `Motor` is the level-0 step that the puppet plugin repeats in the engine.

## Attackers

A stage has up to `max_routes` routes from the attackers' spawn areas to the objective areas. A route is a path of the walkable graph. Routes share no nav area between their ends, and none is more than `detour_limit` times as long as the shortest. Attackers walk in groups of `group_size`. Each group picks one route. With `spread` 0 it is always the shortest; with `spread` 1 every route has the same chance. Group members leave the spawn `spacing_seconds` apart, so they keep a gap. After an enemy has been in view for `reaction` seconds, an attacker keeps walking with chance `aggression`. Otherwise it stops and crouches until no enemy has been in view for `calm_seconds`. Attackers stay on the objective's areas and capture.

## Defenders

A defender picks one hold position: a nav area within `hold_radius` of the objective. It walks there. Every `rotate_seconds` (with a random jitter of half to one and a half times) it picks another. On a `counterattack` event it goes to the objective.

## The JAX form

`mapgen.sim.jaxscripted` holds the same attackers and defenders as pure JAX functions. Each function takes the observations of one team in one round, the policy state, the params and a JAX key. It returns the commands and the new state (the array contract is `TeamObservations` and `TeamOrders` in `mapgen.sim.policy`). `jax.vmap` runs it over many rounds. The routes and the hold positions are found once for each map, before play, with the same code as the Python classes.

The random draws come from JAX keys, not from NumPy. So the same seed plays other rounds than the Python classes. If no draw changes the result (`spread` 0, `aggression` 0 or 1, one hold position), the commands are the same. If draws matter, the rates of the route picks, the stops, the hold picks and the hold times match the Python classes. The rounds in `tests/fixtures/sim_rounds/jax/` were recorded from the JAX functions. To record them again, run `python -m tests.sim.test_jax_scripted`. The JAX attackers also do one thing the Python classes do not. An attacker that stands at the end of its route for `SWEEP_DELAY` (10 s) sweeps the objective's nav areas, so that it finds a defender in the zone who is out of sight and the capture can finish. It walks to the nearest zone area (by walking distance) that no attacker saw yet, by the nav visibility matrix. The team keeps one "seen" time for each zone area of each stage. No two attackers walk to the same area while another area is free. If two attackers want the same area, the nearer one gets it, and the other picks again. This settling runs twice. An attacker still without an area after that takes a free area by turn, in player order: the area seen longest ago first, then the lowest area id. A tie goes to the lower area id, and between two attackers to the lower player number. An attacker picks again when it stands in its target area, or when its target area was unseen and an attacker then sees it. When every zone area was seen, the attackers check the area seen longest ago first. The walking distance is measured from the last zone area the attacker stood in, or from the end of its route before that. The zone areas are walk targets of the policy hook, so the sweep moves an attacker on the JAX core. The Python classes stay until the NumPy simulator core is removed.

Times in the JAX form are float32. A wait counts as over when it is within 1 ms of its length.

## Parameters

`ScriptedParams` holds every number, with the defaults in the code comments. Calibration fits them later.

## What the corpus test checks

On every stock map, 50 seeded rounds of 6 attackers against 6 defenders, 600 game seconds:

- If the first stage has two or more routes, at least two of them are each used in at least 15% of rounds (8 of 50). A route is used when a group is sent on it. A lower share could happen by chance with no spread.
- The first objective is taken in at least 20% of rounds (10 of 50). A policy that never gets there, or never meets resistance, is not a useful start.
- Defenders spend at least 60% of their alive time within 800 units of the active objective. 800 units is about the range at which a defender covers a zone from cover.

Run it with `MAPGEN_LIVE_TESTS=1 make corpus-check MAPS="ministry_coop"`.
