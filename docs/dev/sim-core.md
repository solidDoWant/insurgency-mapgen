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

## Sight

Two agents of different teams see each other when the map's ray matrix (areas linked by BSP rays, `SimMap.ray_visibility`) says that the area of one sees the area of the other. The nav visibility is not used. A map without a ray matrix is refused with a `SimCoreError`. The core then gives these pairs to a refinement function (`refine_sight`). The default, built by `ray_sight_refiner`, casts one ray between the two agents' eyes on the collision mesh and keeps the pairs the ray does not hit. The mesh comes from the `mesh` argument, or from the map's BSP when the map has one; a map built in code needs a `mesh`.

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
