# Stock-defender policy

In the engine, the defenders of a calibration round are the game's stock Insurgent bots. The stock-defender policy models them in the simulator. Calibration and the ranking test use it for the defenders. The scripted defenders (`sim-scripted.md`) stay for training and the exploit search. Level 2 also trains against the stock defenders, in about 15% of the episodes of the attack side.

The policy is in `mapgen.sim.jaxstock`. It is a pure JAX function with the same contract as the JAX scripted policies (`TeamObservations` in, `TeamOrders` out). `stock_policies` builds the policy hook of the JAX core with the scripted attackers and the stock defenders.

## What a bot does

The rules are the game's own, read from the server library (`CINSBotActionCheckpoint` and the actions it starts). The numbers are constants of `mapgen.sim.jaxstock`; those that our server changes are in `StockParams`. The first rule that applies counts:

1. **Fight.** The bot knows an attacker, because it saw them, was hit by them, or a teammate told it. It fires at the nearest one it sees. As the attack begins it goes to a firing position: a hiding spot ahead with cover towards the attacker and a clear line. Without one it advances when the attacker is beyond the desired range of its gun, and else fires where it stands for 8 to 12 seconds (row `stock_bot.attack` of the ledger). When it loses sight, it walks to such a position, and 5 seconds later to where it last knew them. It forgets them when it finds nobody there, or after 30 seconds without news.
2. **Look.** Something caught its attention, and it walks there. A shot does so with a chance of 90% when the shooter is in its view cone, 75% with a clear line outside the cone, and 67% without a line within 1,000 units. After that no shot does for 5 seconds, or 10 without a line. Each shot of a burst draws again until one succeeds. Footsteps are tested every half second: the range is 800 units at a full run and less at a lower speed, only the first bot in range hears each walker, and the bot follows them once in 4 to 7 seconds. Half of the deaths of teammates that it sees, or that happen near it, also draw it.
3. **Counterattack.** The bot goes from hiding spot to hiding spot inside the zone, 1 to 5 seconds each. At each pick it may go for the attacker nearest to the point instead. That chance grows from 0 at 20 seconds to 1 at 60 seconds.
4. **Contested point.** With attackers in the zone, the bot goes to a random area of the zone. A bot on guard leaves within 8 seconds.
5. **Hold.** A sharpshooter goes to a hiding spot within 620 units of path around the point, crouches there and stays. It leaves when it sees an enemy or when the point changes, and now and then when attackers are in the zone. About one in eight of our server's bots has this class. The class comes with the drawn kits, so without them no bot holds a spot.
6. **Guard.** The bot stands still. In about a third of the 4-second slots it goes to a spawn point of its team and guards it for 5 to 15 seconds. It takes a way of its own there, by the game's path cost (`mapgen.sim.botpath`), and looks at the places it heard of only after that.

A bot gets excited, and that changes how it aims. Suppression and its own fire raise its arousal by 0.5 a second, a fight by 0.25, and quiet lowers it by 0.25. With our servers' settings, the head of a calm bot follows its target in 0.76 seconds and that of a fully excited one in 0.34. The time to recognise a target falls from 0.64 to 0.4 seconds.

A bot that sees its first enemy calls it out. When the line ends, the teammates in range know the enemy. The range is larger for a teammate that the speaker sees.

When the active stage changes, every bot drops its task. A dead bot forgets everything.

A bot that sees no enemy still turns its head: to an enemy it lost within 256 units for 3 seconds, to who hit it for 1 second, and to a shot or footsteps with a clear line.

## What it does not play

- The sound of a bullet that passes within 100 units, and that of a grenade.
- The retreat of a hurt or afraid bot, and the bots' lines other than the sighting. The throws, the reload in cover and the flight from a grenade are played (rows `stock_bot.grenades`, `stock_bot.cover` and `stock_bot.grenade_flight` of the ledger).
- The effect of arousal on how fast a bot can turn its head at most: even a calm bot turns half a circle in 0.23 seconds.

The length of the sighting line is not read. The simulator uses 1.5 seconds, and that is a choice.

## Reaction and aim

`JaxEngagement` takes a reaction time (`reactions`) and a kill-rate multiplier (`rate_scales`) for each agent. The fit uses them for `defender_reaction` and `defender_rate_scale`. These values are inputs of the compiled loop, so a new value does not compile the loop again.

## Why the game's bots miss late in a burst

The aim error of a bot is a distance at the target. It shrinks while the bot sees its enemy and keeps its head still. These causes make the game's bots miss after that error is gone, or keep them from firing. They come from the server library, and recordings of the game agree with them. Row `stock_bot.aim` of the ledger has the numbers.

- A fast turn of the head brings the error back. The limit is 100 degrees a second. The error is then 50 units again, and it takes 1 second to fade.
- A crouched bot that wants to sprint stands up for a moment every 2.11 seconds. Its eye rises, its head turns fast to stay on the target, and the error comes back. The recordings show this for bots that retreat, chase, reload or guard.
- A standing bot has more recoil than a crouched one. For the AKS-74U the ratio is 4 to 3.
- A retreating bot that stands still and does not see its enemy looks at its cover spot. It does not fire while it looks there. The fire test holds the bots in place, so this occurs more frequently in the test than in play.

Three questions are open:

- Does a bot in an attack also stand up every 2.11 seconds? The recorded attacks were too short to show it.
- Why does a retreating bot crouch?
- Why do some standing bots in the dark miss late without a fast turn?

The simulator plays the first three causes, but it gives the brief rise to every crouched bot that fights. It does not play the look at the cover spot.

## Fit vector

`FIT_PARAMETERS` lists the 3 fitted parameters and their bounds, in vector order. `fit_inputs` turns a vector into the engagement params, the attackers' params, the defenders' params and the reaction and rate multiplier of each side. The defenders' params are inputs of the compiled loop, so one compiled loop plays every vector.

## Cost

The design allows the policy at most 3 times the simulator time of the scripted defenders on the speed workload. The bots' tables hold a few places for each stage, so a decision costs little beside the sight tests.
