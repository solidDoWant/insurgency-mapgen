# Simulator core

For: developers of the simulator.

`mapgen.sim.core` plays many rounds on one simulator map (`mapgen.sim.map.SimMap`). A batch holds R rounds of the same agents in NumPy arrays and moves all of them one tick at a time. A tick is 0.1 game seconds (`TICK`). The code reads no wall clock.

## Seeds

Each round has its own random generator. The generator of round `i` comes from `np.random.SeedSequence(seed).spawn(R)[i]`. This child seed depends only on the batch seed and `i`, so a round gives the same bytes in a batch of 1 and in a batch of 1,000. Code that draws random numbers for a round must use `Batch.generators[i]`.

## Agents and routes

An `AgentSpec` has a `team`, a `gait` (`sprint`, `walk` or `crouch`) and one or more `routes`. A route is a list of area ids. The first area is where the agent starts. The core joins two areas of a route by the quickest path in the walkable graph (edge weight `time`). At the start of each round, the round's generator picks one route for each agent, in agent order. Fixed routes take the place of policies until the policies exist.

## Movement

The speeds are the constants in `mapgen.model.navgraph`: sprint 220, walk 120 and crouch 70 units per second. The layout analyzers use the same constants. One edge takes `max(edge seconds, edge distance / gait speed)` seconds. A sprinting agent thus takes the time of the graph, which includes the slower speeds of crouch, walk and stairs areas. The time to arrive is the sum of these edge times.

On a `walk` or `jump` edge, the agent goes from the center of its area to the shared border, and then to the center of the next area. It counts as inside the next area after the middle of the border. On a `ladder` or `drop` edge, the agent counts as inside the area that it leaves until it arrives. The x and y of an agent are always inside the area that it counts as inside. Its z is the height of that area's surface at that point.

The map that a batch plays can also have the ladders and jump-reachable surfaces that the nav leaves out. `mapgen.sim.climbs.apply_climbs(sim, ClimbFeatures(ladders=..., surfaces=...), movement)` adds them from `SimMap.climb_areas` and `SimMap.climb_edges`. Both flags are off by default, and then the map does not change. For `movement="stock_bot"`, the map has no edge with `SimEdge.stock_bots` false. The surface areas are present for both movement classes. `mapgen.sim.map.with_climbs` fills the climbs of a map built in code from the lists of `mapgen.analyze.climbs`. Apply it before `apply_doors`.

A batch plays the human-like map, and each team walks the graph of its movement class. The policy of the team decides the class: `mapgen.sim.climbs.movement_of` gives `stock_bot` for a policy that `stock_bot_policy` marks (the stock-defender function and `StockDefenderFactory`), and `human` for any other policy. `SimMap.graph(movement)` and `SimMap.next_hops(targets, movement)` leave out the edges with `stock_bots` false for a stock bot. The edge indices stay those of the played map. `Batch.set_route` and `JaxBatch.set_route` take the class, and `PolicyDriver` passes the class of the team. When a stock-bot team plays a map that has such edges, `JaxPolicies` puts the walks of the stock bots after the human-like walks in its next-hop table. A stock bot reads its row with an offset of the number of targets. In all other cases, the table is the same as before.

## Sight

Two agents of different teams see each other when the map's ray matrix (areas linked by BSP rays, `SimMap.ray_visibility`) says that the area of one sees the area of the other. The nav visibility is not used. A map without a ray matrix is refused with a `SimCoreError`. The core then gives these pairs to a refinement function (`refine_sight`). The default, built by `ray_sight_refiner`, casts one ray between the two agents' eyes on the collision mesh and keeps the pairs the ray does not hit. The mesh comes from the `mesh` argument, or from the map's BSP when the map has one; a map built in code needs a `mesh`. The refinement gets the map, the agent positions, the area index of each agent and the candidate pairs.

A player in a crouch-only nav area (attribute `CROUCH`) is crouched. Its eye is at `CROUCH_EYE_HEIGHT` (40 units, from `mapgen.model.exposure`) instead of the standing 64 units (`mapgen.sim.map.eye_height`). This holds in the ray matrix and in the ray for each pair, at both ends of the ray. The engagement models (NumPy and JAX) give such a player the crouched target factor, whatever its gait. Each area of the simulator map holds `light`, the light level at its eye, and `glare`, up to 4 light sources a viewer there faces (`mapgen.sim.lighting.LightSource`: kind, position, light at the eye), strongest first. `build_sim_map` fills them from the BSP's light entities. `mapgen.sim.map.with_lighting` fills them for a map built in code, from a BSP and a collision mesh. A map built in code without it has level 0 and no sources everywhere. The core does not use them yet. The ladder speed (120 units per second) and the highest climbable rise (48 units) of the walkable graph are the engine values in `docs/design/game-mechanics.md`.

## Extension points

After the movement and the sight of each tick, the batch calls each of its `hooks` with the batch and the sight matrix (rounds by agents by agents). The engagement model and the checkpoint rules plug in here.

## Ending a round

A round ends when all its agents arrived (unless the batch has `ends_on_arrival=False`), when a hook ends it, or when the time limit is reached. Agents have an `alive` flag: a dead agent does not move or see, and `Batch.place` stands agents in an area and makes them alive again. After a round ends, its agents do not move and the core records no more sightings for it.

## Results

`run_batch(...)` plays a batch to the end and returns JSON bytes from the shared deterministic writer. Keys are sorted and floats are rounded to six places. The document has these fields:

- `schema`: `{"name": "sim_rounds", "version": 1}`.
- `map`, `nav_sha256`, `seed`, `tick` and `time_limit` (game seconds).
- `rounds`: one item for each round, with `round` (the index), `ended_at` (game seconds) and `agents`.

Each agent item has `agent` (its index), `team`, `gait`, `route` (every area id of the walked path), `arrived_at` (game seconds, or null) and `first_seen`. `first_seen` is null, or `{"time", "enemy"}`: the first tick at which the agent saw an enemy, and the lowest index of the enemies it saw then.

## The JAX core

`mapgen.sim.jaxbatch.JaxBatch` is the simulator core on JAX. It has the interface of `Batch`: agents with routes and gaits, `step`, `run`, `place`, `set_route`, `area_ids`, `positions`, `alive` and `document`. It writes the same `sim_rounds` document. One tick of one round is a JAX function. The batch runs it for all rounds at once with `vmap`, compiled with `jit`. `jax.default_backend()` picks the GPU or the CPU. The NumPy core stays in the tree as a reference. `tests/sim/test_jaxbatch.py` compares the two cores in distribution on the checkpoint fixture map.

Round `i` gets a JAX key from the two words of `np.random.SeedSequence(seed).spawn(...)[i].generate_state(2)`. This is the same child seed that the NumPy core uses. A round thus gives the same bytes in a batch of 1 and in a batch of 1,000. The random numbers differ from the NumPy numbers, so the two cores agree in distribution, not byte for byte.

The checkpoint rules and the engagement model also exist as JAX hooks: `JaxCheckpointRules` and `JaxEngagement`. They run inside the compiled tick. `JaxCheckpointRules` writes the same `sim_checkpoint` document as `CheckpointRules`. `JaxEngagement` treats every target as fully exposed and keeps no list of kills. Any other hook is a Python callable. It runs on the host between two ticks and can change the batch state, as the tests do to kill or move an agent. With JAX hooks only, `run` plays the whole batch in one compiled loop.

`JaxPolicies` is the policy driver as a JAX hook. Put it before the checkpoint rules. At each decision step, it builds the observations of each team from the batch state and the sight matrix, and calls the JAX policy function of that team inside the compiled loop. The checkpoint rules write the active stage and the counterattack phase into the batch state for these observations. A move to a new area sends the agent on the quickest walk from its area, as `set_route` does. The hook finds these walks before play with networkx (`SimMap.next_hops`): one shortest-path tree into each area that the policies can name (`targets`). A move to any other area changes nothing. The simulator map keeps the tree of each target after the first batch builds it, so later batches on the same map do not search again. From these trees, the hook keeps a next-hop table (the first edge from each area towards each target) and the number of edges of each walk. A walking agent reads its next edge from the table when it starts that edge. Thus the loop never writes out a whole path, and a new order costs the same for a short walk and a long walk. The hook keeps the policy state and the last orders of each team in its own state. `mapgen.sim.jaxscripted.scripted_policies` builds the hook from the scripted attackers and defenders. `tests/sim/test_jax_policies.py` plays them on the checkpoint fixture map.

`run` compiles the whole-batch loop once and keeps it for later batches in the same process. Every device array of the batch and of its hooks goes into the loop as an input. These arrays are the map tables, the hook tables, and the tables and params of each policy. A policy function must be a `functools.partial` of its tables for this. The built-in policies are. A new parameter vector then uses the compiled loop again. The key of a kept loop is what the trace reads as Python values (the `trace_key` of each hook and the time limit) and the shape and dtype of every input. Another `max_routes` or `hold_radius` can change the shape of the policy tables. The batch then compiles a second loop for that shape. If a hook has no `trace_key`, each batch compiles its own loop. A run that records rounds (`run(record=...)`) bakes its probe into the trace. It uses a kept loop again only when it passes a `probe_key`, and only for the same key and the same recorded rounds. Without a `probe_key`, it compiles its own loop each time. The default probe and `play` pass a key. `loop_traces` counts the compiles, and `clear_loop_cache` forgets the kept loops.

The layered policy (`mapgen.sim.layered`) is also a set of JAX functions. `mapgen.sim.jaxlayered.layered_policies` builds the hook from the scripted commanders, the level-1 skills (`mapgen.sim.jaxskills`: follow a route, move, hold an angle, clear a room, fall back) and level 0 (`mapgen.sim.jaxmotor`). Its params are a `LayeredParams` pytree, so arrays from a checkpoint can replace them. `JaxLayeredAttackerFactory` gives the layered attackers in the batch form of the policy interface (`JaxTeamPolicy`). That form keeps the intents of the last step in `intents`, and `restart(seeds)` plays new rounds with the same compiled function. The puppet brain uses this form. The array observations carry no health, so a bot does not fall back by itself; a fall-back goal from the commander is played. The Python classes stay for the NumPy commands.

The JAX core uses 32-bit floats. It keeps times as whole ticks, so the times in its documents are rounded to `TIME_DIGITS` (3) decimals. Sight comes from the ray matrix alone. The core does not cast a ray for each pair of agents. `JaxBatch._refine_sight` is the place where such a check would go. The commands that play rounds (`sim calibrate`, `sim evolve`, the exploit search, `sim confirm report`, the simulator screen) play on the JAX core. `mapgen.sim.jaxplay` builds the batch for them (agents in the first stage's spawns, policies, engagement model, checkpoint rules) and holds the probes they read: positions sampled like the engine's logs, kill positions, the route of the first attacker to reach the objective and the defenders' tally. When a map has no ray matrix, the command casts one once from the collision mesh. The NumPy core stays as the reference and no command uses it. The commands play all rounds of a seed as one batch in one process, so `processes` settings no longer split the work.
