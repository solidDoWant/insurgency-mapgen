# Co-evolving the simulator policies

For: developers and operators of the simulator.

`mapgen sim evolve --out DIR` makes an attacker population and a defender population play against each other. It keeps the best genomes. The code is `mapgen.sim.evolve`. It plays on the JAX core, on the device `jax.default_backend()` picks.

## Genomes

A genome is a list of numbers. It has the parameters of the team commander (level 2) and of the skills (level 1) of one side, each inside its bounds. `names(side)` and `bounds(side)` list them. The skill bounds are in `mapgen.sim.skill_params`.

The human-likeness limits are not in a genome (`mapgen.sim.limits`): game speeds, the reaction time and aim error of the engagement model, sight through real visibility, the sharing delay and the decision noise. The skills and motor control cut every request to the limits, so a genome cannot go past them. The calibrated simulator parameters stay the same for the whole run.

## The search

Each generation scores one population at a time. A genome plays simulated rounds with the layered policies (`mapgen.sim.layered`) on every map against `--opponents` opponents. About 20% of the opponents are past champions from the hall of fame of the other side. The rest come from the other side's current population. One generation of scipy `differential_evolution` then changes the population. The best genome of each population joins the hall of fame (the last 20 are kept).

The score of a match is the share of objectives the attackers take, plus a small term for the survivors. The defenders' score is one minus it.

## The archive

The MAP-Elites archive keeps the best genome of each style cell. Each axis has three bins (`low`, `mid`, `high`). The edges are in `STYLE_EDGES`, and `summary.json` lists them.

| Side | Axes |
|---|---|
| Attackers | route spread, aggression, group size |
| Defenders | hold radius, rotation time, fall-back health |

## Maps

The stock maps come from the sim cache (`--cache`, default `$MAPGEN_SIM_CACHE`). Their BSPs come from `--corpus`. Name some of them with `--stock`, or leave it out for all. Add generated maps with `--map BSP`.

## Output

Three JSON files, through the shared writer: `archive.json`, `hall-of-fame.json` and `summary.json`. Each has a `schema` with a version. The same seed, maps and settings give the same bytes.
