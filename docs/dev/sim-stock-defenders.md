# Stock-defender policy

In the engine, the defenders of a calibration round are the game's stock Insurgent bots. The stock-defender policy models them in the simulator. Calibration and the ranking test use it for the defenders. The scripted defenders (`sim-scripted.md`) stay for training and the exploit search. Level 2 also trains against the stock defenders, in about 15% of the episodes of the attack side.

The policy is in `mapgen.sim.jaxstock`. It is a pure JAX function with the same contract as the JAX scripted policies (`TeamObservations` in, `TeamOrders` out). `stock_policies` builds the policy hook of the JAX core with the scripted attackers and the stock defenders.

## Hold areas

The candidate hold areas of a stage are the nav areas that obey two rules:

1. The x-y distance from the objective is at most `HOLD_MAX` (4,000 units).
2. The defender spawn of the stage reaches the area on the graph of the stock bots. That graph has no ladder or surface edge that the nav leaves out (`SimMap.graph("stock_bot")`).

`hold_candidates` lists them. The bots pick in agent order. Each bot picks a candidate with the weight `exp(-d / hold_scale)`, where `d` is the distance from the objective. A bot does not pick an area that a living teammate holds or walks to, unless no other candidate is free. When a bot arrives, it holds the area for a random time. The time has an exponential distribution with the mean `hold_seconds`. Then the bot picks a new area, but not its current area.

## Hunts

Two events start a hunt:

1. The team comes to know an attacker. This is `SHARE_DELAY` seconds after the first sighting.
2. An attacker enters the nav areas of the active objective.

At each event, each living bot that holds an area and sees no attacker hunts with the chance `hunt_chance`. For a sighting, it walks to the candidate area nearest to the last known attacker. For a capture, it walks to the objective. The game tells the whole team about a capture, so the capture event does not need sight. The hunt ends after `HUNT_LIMIT` (30 seconds). It also ends when the bot is at its target and saw no attacker for `calm_seconds` since the hunt started. Then the bot picks a hold area again.

When the active stage changes, every bot picks a hold area of the new stage.

## Reaction and aim

`JaxEngagement` takes a reaction time (`reactions`) and a kill-rate multiplier (`rate_scales`) for each agent. The fit uses them for `defender_reaction` and `defender_rate_scale`. These values are inputs of the compiled loop, so a new value does not compile the loop again.

## Fit vector

`FIT_PARAMETERS` lists the 10 fitted parameters and their bounds, in vector order. `fit_inputs` turns a vector into the engagement params, the attackers' params, the defenders' params and the reaction and rate multiplier of each side. The defenders' params are inputs of the compiled loop, so one compiled loop plays every vector.

## Cost

The design allows the policy at most 3 times the simulator time of the scripted defenders on the speed workload. The stock bots walk much more than the scripted defenders, and the core pays for each walking agent. The hold weights of all stages depend only on the tables and the params, so the policy computes them once per tick for all rounds of a batch.
