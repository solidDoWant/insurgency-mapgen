# Phase 4 design: playtest model (simulator and puppet players)

**Result:** generated maps are judged by players that behave like people, at a scale the engine can't reach. A fast **simulator** plays thousands of rounds a minute on a map built from its nav mesh and BSP, calibrated against the real engine. **Puppet players** run the same policies inside the real game, so the engine stays the referee. **Phase gate: the simulator ranks the stock checkpoint maps the way the engine does, and the generator's gate can score a map in the simulator and confirm it in the engine.**

The operator wrote this design from the owner's direction (2026-12-02) and the prior-work research below. The owner said to start the work before reviewing it; the acceptance checklist (`docs/acceptance/phase-4.md`) is a **draft until the owner approves it**. Agents never add to it.

Phase 3's stock bots are poor playtesters: Security co-op bots only escort a human, so a bots-only round tells us little about whether attackers can take a map. The director (decisions 48–55) showed how far engine-side nudges go. This phase replaces "what do stock bots do" with "what would players do".

## Prior work this builds on

- **Behaviour cloning, not adversarial training.** No published FPS work shows GAIL or other GAN-style training beating plain behaviour cloning for human-like movement. MLMove (Durst et al., SCA 2024, arXiv 2408.13934) learned human-like CS:GO movement with a ~5M-parameter model emitting discrete movement commands, trained in about 1.5 hours on one RTX 4090, with rule-based aim; Pearce & Zhu (arXiv 2104.04258) pre-train on large noisy data and fine-tune on clean expert data; ray-cast observations are enough (arXiv 2501.00078).
- **Surrogate simulators for map evaluation** (Karavolos, Liapis, Yannakakis; DECOY, arXiv 2509.06355): a cheap model scores many maps and the real game confirms the best. Their documented failure: an optimizer exploits the surrogate's errors, so it must be re-checked against the real game regularly.
- **Evaluation:** compare distributions between real and modelled play with earth mover's distance (EMD): map occupancy, kill locations, lifetimes, time to each objective. A human-vs-bot classifier is an evaluation metric only, never a training reward (Navigation Turing Test, arXiv 2105.09637).
- **Metric split** (MAP-Elites FPS maps, arXiv 2605.30570): *topological* metrics from the layout alone (Phase 1's analyzers) versus *emergent* metrics that need play (the simulator).

## Parts

1. **Simulator map (`mapgen.sim.map`).** The input is a compiled map's `.bsp` and `.nav` (the Phase 1 readers). The simulator map holds:
   - the nav areas as a graph with walking costs and connections;
   - area-to-area visibility;
   - the spawn zones, spawn points, capture zones and caches of each stage, taken from the objective graph (Phase 1) and resolved to nav areas.

   It works for stock corpus maps and generated maps alike, and the same input gives the same bytes.
   - **Visibility rule.** The nav stores visibility as differences. An area can name an `inherit_visibility_from` area and list only its own entries. The resolved visibility of area A is the list of A's inherit source, with A's own entries replacing it entry by entry. An entry with attribute 0 removes the area. This is the Source SDK 2013 rule (`CNavArea::IsPotentiallyVisible`). An area is visible when `attribute & 1` is set (potentially visible). The "completely visible" bit (2) is not kept. A test on `fixture_checkpoint`, which inherits, checks the rule.
   - **Storage.** The JSON file holds the areas, edges and stages. Visibility is too large for JSON (one stock map has 12 million entries). It goes in a side file of `np.packbits` rows (an `N` by `N` bit matrix) in `.npy` format with deterministic bytes. The JSON records the sha256 of the input `.nav`, and the side file is valid only for that hash.
   - **Cache.** Files for stock maps are derived from game files. They live in `$MAPGEN_SIM_CACHE` (default `/workspace/sim-cache`), never in the repository, never as fixtures. Tests use the maps in `tests/fixtures/` only.
   - **Ray occluders.** Line-of-sight rays use the Phase 1 collision mesh (`load_collision_mesh`: brushes plus static props with a `.phy` file), the same sight definition as the Phase 1 sight analyzers. The eye height, the sample points per area, the sample size and the seed are constants in the code. The simulator map holds its own area-to-area visibility matrix from these rays (5 sample points per area, eye height 64, areas up to 4096 units apart), cached as a packed `.npy` file beside the nav's and tied to the same `.nav` hash. The simulator uses it as its filter, because the nav misses 3% to 11% of real sight lines. The NumPy core also checks each agent pair with a ray at engagement time. The JAX core uses the matrix only: that ray check uses trimesh and Embree, which cannot run in a jitted loop. "Rays on" in the speed workload means the matrix. A finer per-pair sight check (a JAX ray-triangle test or a finer precomputed table) is added only if calibration or the confirmation runs show sight errors that trace to the matrix. The nav-versus-rays comparison is a reader check: it blocks when the pairs the nav sees but rays block are more than 1% of the sampled pairs (20 of 2000), and the agreement share is reported, not gated. The fixtures are exempt from the comparison and not from the matrix (decision 73).
   - **Light level.** Each area holds a light level and its strongest light sources (`mapgen.sim.lighting`). Both are computed once, when the simulator map is built, so a round pays nothing for them. The level is the light at the area's center at eye height. It comes from the light entities of the BSP, not from its lightmaps. The reason is the library rule: srctools reads the entities and their keys, but it does not decode the lightmap data, and the project does not write its own reader for it. The level adds three parts:
     - Each `light` and `light_spot` that a ray from the eye reaches. Its share is its brightness (the fourth number of `_light`, weighted by the luma of its color) times the attenuation of the map compiler. The compiler scales the attenuation so that a light has its set brightness at 100 units. A spot gives its full share inside `_inner_cone` and nothing outside `_cone`. A light more than 4096 units away gives nothing.
     - The sun of `light_environment` (`_light`), when a ray from the eye toward the sun reaches the sky.
     - The sky light of `light_environment` (`_ambient`), times the share of 9 fixed upward rays that reach the sky.

     Rays use the collision mesh without static props. Texture lights and light that bounces off walls are not counted. Each area also keeps up to 4 visible sources (a light or the sun), strongest first, with the position and the light at the eye. The glare effect uses them. The simulator map's schema is version 7. A file of an older version is refused and must be built again.
   - **Doors and glass.** The simulator map holds every door, and every glass or thin breakable, from the `doors` analyzer's reader. Each has its box, its opening mode, whether it is locked, its state at round start (closed or open; glass is intact) and the nav connections whose center-to-center line crosses the box. `mapgen.sim.doors.apply_doors` applies them before a batch, so the per-tick code of both backends does not change. Two curriculum feature flags (item A of Part 10) control them, and both are off by default:
     - `doors`: a closed door blocks sight, and passing it costs its opening time. The nav and ray matrices lose each area pair whose eye line crosses the box of a closed door. Each crossing edge gets the opening time of the door's mode (touch or use). A locked door, or a door that only a trigger or a script opens, removes its crossing edges. The opening times have no built-in values. They come from a measurement in the game, and until then the caller gives them.
     - `glass_blocks`: intact glass and thin breakables block sight and remove their crossing edges. With the flag off, sight and movement go through them, as before. Breaking them is not simulated yet, so they stay intact for the whole round.

     A door that a player opens stays closed in the agent state: each pass costs its opening time, and the simulator keeps no open or closed state for each round.
   - **Floors that an objective breaks.** A map can break a `func_breakable` when an objective falls. For example, on buhriz_coop the destruction of cache B breaks the dock under the route to the next stage. The shipped nav still has the areas on that dock. Rule: when an output of an objective's entity (the cache, the control point or the capture zone) sends `Break` to a `func_breakable`, the nav areas over that brush are gone in every stage after the objective's stage. An area is over the brush when a point from 1 to 8 units under its center, in steps of 1 unit, is inside one of the brush's brushes. A dock's deck can be only 4 units thick. A target that ends in `*` names every entity whose name starts with the rest. Each stage of the simulator map holds these areas in `broken_areas`. The puppet brain routes each puppet on the graph of its stage without them. A puppet that stands on such an area keeps that area, so it can walk off to a neighbor that is still there. A puppet with no walk to its goal on the graph of its stage walks along that graph to the area nearest to the objective that it can reach. It never moves in a straight line through walls. The simulator also leaves each stage's `broken_areas` out of its walks, with the same rule for an agent with no walk to its goal (operator decision, decision log 7441851619): the puppets and the simulated agents play the same map, and a broken dock is real game state.
   - **Objectives that no walk reaches.** Some shipped navs leave an objective with no walk from the attackers' spawn. On verticality_coop, the cache of stage 2 is on a rooftop island that no nav edge reaches, and only one-way drops from outside the spawn lead to the cache of stage 4. Rule (operator decision, decision log 7441851619): when no attacker can walk from the stage's attacker spawn to the objective's areas (on the walk graph without the stage's `broken_areas`), the reachable area nearest to a cache is the stage's `stand_in_area`. The routes end there, and an attacker there destroys the cache, as an attacker in the cache's own areas does. The area must be at most 600 units (the charge radius) from the cache, and a ray from one of its eye points to the cache must cross no part of the collision mesh. When no reachable area passes both checks, or the objective is a capture zone, the stage is marked `unreachable` and nothing stands in for it: the simulator never fakes a capture. This is an approximation of a player who throws or plants a charge from below. A real player may also reach the cache by a path that the nav and the climb data miss.
   - **Sight range of the puppets.** The plugin reports every enemy that a trace reaches, at any distance. The simulator sees no farther than 4096 units, the range of its visibility matrix. The puppet brain drops each enemy more than 4096 units from the puppet before the policy reads the observation. Without this rule, puppets on buhriz_coop stopped to aim at enemies about 5,000 units away that their shots could not reach, and close defenders killed them. This rule keeps the puppets and the simulator consistent. It is not a claim about human players: a real player with optics can engage beyond 4096 units on a long sight line. If training or map ranking later needs long-range engagements, `MAX_RANGE` is raised for the simulator and the puppets together.
   - **Aim error by distance.** The puppets and the simulated agents draw one aim error for each new target. The error is an offset at the target, in units, not a fixed angle. Up to 500 units (`AIM_NEAR_RANGE`), the error is the angle of the `aim_spread` knob (default 1.5 degrees, standard deviation on each axis). Farther away, the error is the offset that this angle makes at 500 units (about 13 units with the default). The angle gets smaller with the distance, but it is never less than 0.25 degrees (`AIM_FLOOR_DEG`) and never more than `aim_spread`. With the default knob, the floor applies from 3,000 units. This models a player who zooms, uses optics and takes time on a far target. A fixed 1.5 degrees is about 68 units at 2,600 units, wider than a body. With it, the puppets on buhriz_coop fired about 145 shots for each kill at 2,000 to 4,000 units, and the stock bots about 25 (operator's decision, /pm 7440000888 on #1041). The simulator and the puppet brain use the same rule and the same constants (`mapgen.sim.limits.aim_spread_at`), so that calibration compares like with like.
   - **Ladders and surfaces outside the nav.** Players use ladders and jump onto surfaces that the nav of a stock map leaves out. The simulator map keeps them apart from the played areas and edges, in `climb_areas` and `climb_edges`. They come from the lists of `mapgen.analyze.climbs`:
     - Each BSP ladder that the nav does not join (`joined_by_nav` false) gives a `ladder` edge in each direction. The edge joins the area at the bottom of the ladder and the area at the top. An end belongs to the area whose box, widened by 32 units, holds it in x and y, and whose floor is nearest in height, at most 64 units away. The lowest id breaks a tie. A ladder whose two ends find the same area, or no area, or two areas that the nav already links, gives no edge. The time is the walk to and from the ladder at sprint speed, plus the ladder length at the ladder speed.
     - Each reachable surface gives a new area, with an id after the highest nav id. It gets a `jump` edge up from the area it is reached from (walk time plus the jump penalty) and a `drop` edge back (walk time plus the fall time). The new area has the light, glare and place of that area.

     Every such edge has `stock_bots` false, because stock bots follow the nav only. The map files are untrusted input. An entry with a missing or non-finite value, an unknown area, a size of zero or less or a height out of the jump range is left out. The reader refuses a file whose climb edges name unknown areas. `mapgen.sim.climbs.apply_climbs` adds them before a batch, like `apply_doors`. Two curriculum feature flags (`ClimbFeatures`) control it, and both are off by default:
     - `ladders`: add the ladder edges.
     - `surfaces`: add the surface areas and their edges.

     With both flags off, the played map is the map as built. `apply_climbs` gives the map for one movement class. The human-like map has every edge. The stock-bot map has no edge with `stock_bots` false. The surface areas are in the maps of both classes, so the area indices are the same. A surface area has the sight of the area it is reached from: the same row and column in the nav and ray matrices. A player on a ledge beside an area sees about what a player in the area sees.

     A batch plays the human-like map. Each team walks the graph of its movement class, and the policy of the team decides the class. A team that the stock-defender policy plays (Part 6, decision 83) is a stock bot. A team of any other policy (scripted, skills, layered, learned, evolved) is human-like. A caller cannot set the class apart from the policy. In both backends, a stock-bot team routes without the edges that have `stock_bots` false, and its hold areas are the areas that its graph reaches. With both flags off, every edge is usable by stock bots, so the class changes nothing.
   - **Definitions.** "Connected" means a directed walk in `build_nav_graph` from the attacker spawn areas to the objective areas, and from the defender spawn areas to the objective areas. An "enabled spawn zone" is a zone that the script's `spawnzones` block names, as `build_objective_graph` resolves it. If a shipped map fails the check (some stock stages have no approach), the operator decides. The test then lists the exception with the reason.
2. **Simulator core (`mapgen.sim.core`).**
   - **Movement.** Agents move on the nav graph. The speeds are the constants in `model/navgraph.py` (sprint 220, walk 120, crouch 70, ladder 60), shared with Phase 1. Path length is the sum of the graph's edge `distance` values (centre, shared-edge midpoint, centre), with `area_speed` per half-edge as `navgraph.py` already does. An agent on a ladder or a drop edge counts as inside the area it leaves. On a ladder edge, only the eye height for sight follows the climb, from the height of the area it leaves to the height of the area it reaches, in both backends. The mount time, the dismount time and whether a climber can fire come from one module (`sim/ladders.py`). Until the ladder measurement lands, they are synthetic: no extra time, and a climber can fire. "Outside a nav area" is tested in x and y only, with the z tolerance `VERTICAL_TOLERANCE` (64).
   - **Sight.** Agents see each other through area visibility, refined by BSP rays.
   - **Combat.** Combat is an **engagement model**. The kill probability depends on distance, exposure (how much of the target is visible), stance, weapon class and reaction time.
   - **Objectives.** Objectives follow the checkpoint rules: capture time scaled by the number of attackers in the zone, cache destruction, counterattacks and reinforcement waves. The round clock resets at each capture, as in the game: each objective gets a full `mp_roundtime`, and a counterattack gets its own clock (its delay and `mp_checkpoint_counterattack_duration`, plus about 10 seconds). A round ends on time when the clock of the current objective runs out. **Elimination (owner decision).** A round also ends, with a defender win, the moment no attacker is alive after the wave check of that tick (an attacker wave that is due respawns first). This follows the checkpoint game rule (`CINSRules_Checkpoint::CheckWinConditions`, which gives the round to the defenders when the attacking team has no active players; `server_srv.so`, sha256 `5d7fa541...b483`). If the last attacker dies while a capture is in progress, the capture is lost and the defenders win. The rule counts only the attackers: defenders with no waves left and nobody alive do not end the round, and the attackers can then capture freely. The `bm2_respawn` placement of the owner's servers is an option that is **off by default**.
   - **Fixed facts and fitted values.** Fixed facts come from the game: the speeds, the capture time, the counterattack and wave rules. They are read from the game by the operator (see Order of work) and recorded as numbers with their file and key. No theater text goes into git. Calibration fits only the engagement model and the policy parameters (Part 6).
   - **Settings profiles.** A profile is a named set of settings. The default profile, `round-server`, matches our round servers: counterattacks off (`mp_checkpoint_counterattack_disable 1`), bots per team as configured (`ins_bot_count_checkpoint`), timescale 4. Calibration and the gate use it. A second profile, `owner-server`, matches the owner's servers: `bm2_respawn` placement, about 25 bots, counterattacks on. The gate does not use it.
   - **Determinism and speed.** The core is deterministic for a seed. It is CPU code, vectorised with NumPy, and plays many rounds in one batch. A JAX port (batched arrays, `jax.default_backend()` picks `gpu` or `cpu`) replaces it only if the spike of Part 10 says go. The time step is **0.1 game seconds**. The seed of round `i` comes from `np.random.SeedSequence(seed).spawn(...)[i]`, so a round gives the same bytes in a batch of 1 and in a batch of 1,000. Floats in the result JSON are rounded to a stated precision. The speed workload is fixed: 1,000 rounds of 15 game minutes, 6 v 6, `ministry_coop`, rays on (the ray matrix on the JAX core).
   - **Recording and rendering (decision 76, from the owner).** Recording and rendering are separate from simulation, and videos are made only on demand. Simulating never renders: `sim play`, the bench, calibration, evolution, the exploit search and training write results only, the outcome of each round as an `.npz` and a summary as JSON. A batch copies its results from the device to the host once, with no Python object for each round and no host work for each tick. Recording is selective. Only the chosen rounds keep their state for each tick (positions, view, alive, stage, events), in a masked buffer on the device inside the batch's own jitted run, with no host callbacks. The chosen rounds are the rounds named by `--record-rounds`, the rounds that decision 75's sanity checks flag (at most N in a run) and a small fixed sample for each training checkpoint and exam (for example the best, worst, median and one random round by outcome). Nothing else is recorded. A record is a compact `.npz` (float16 positions, quantised angles) in the run folder. Rendering is a separate command and process, `mapgen sim render`, on the CPU. The dashboard calls it the first time someone opens a replay and keeps the video. Training never waits for it. `sim play --replay` stays for convenience: it plays, then draws the recorded rounds, and times the two phases separately.
   - **Sanity flags (decision 84, from the owner).** The simulator flags its own broken-looking rounds, per round, on the device. Stall: no objective progress, no kill, no stage taken and no attacker closer to the active objective for more than 60 game seconds while both teams have living agents. An attacker is closer when its walking distance to the objective's zone is a new best for it in this stage, so a long walk to the first objective is not a stall and an attacker that stands still or paces is one. The stall clock stops at the first stage that the calibration leaves out (`COMPARED_STAGES`), the same cut that the engine rounds get: the nav gap that stops the attackers there is known (operator decision). Idle: an agent within 128 units of one place for more than 30 game seconds, while both teams have living agents, with no sight line to an enemy and no hold order, plus the share of agent-time spent idle. Objective camping: attackers in or next to the active zone for more than 20 game seconds with no capture progress and no kill in or next to the zone (a contested point with kills and respawns is normal play, not camping; owner decision). Impossible state: a NaN or out-of-bounds position, an agent off the nav graph, a stage that advances twice (negative health cannot occur, because the core tracks only alive or dead, and the ammo counts never go below zero). The thresholds are settings. A run is `suspect` when any flag's share of rounds is above 2 % (a setting). Calibration, the screen and the exploit search refuse suspect runs, and training does not use flagged rounds (the training rule, a separate issue). The summaries of `sim bench` and `sim play` report the flags, and flagged rounds are recorded as decision 76 says, at most 8 per run by default (`--record-flagged-max`), the first by round index.
   - **Library versions.** Ray results depend on the embree and trimesh versions. A bump of `uv.lock` can change the simulator's bytes, and it triggers recalibration.
3. **Policy interface.** One interface for both worlds, and the simulator and the engine puppets run the same policy code.
   - **Build.** The policy is built once per round from the simulator map, the stage state and a seed derived from (round seed, team).
   - **Call.** It is called every 0.1 game seconds, for one team at a time. This 0.1-second call is the level-1 (skills) rate of the policy hierarchy (Part 9), and level 2 (the team commander) decides about once a game second. A call takes the observations of that team's agents and returns one command per agent. The policy keeps state (rotation, group spacing and route choice need memory and the team's view). A recorded stream starts at round start, so replaying it from the start gives the same commands. The call has two forms (decision 75). The one-round form takes the observations of one round, and the puppets use it. The batch form takes one team in every round of a batch at once, as NumPy arrays in and out, and the simulator uses it. The scripted policies have both forms, with no Python loop over agents on the hot path. Both forms give the same commands on the same observations, and a test shows it. To use all CPUs, the simulator splits the rounds of a seed into one batch per CPU. Each round keeps its own seed, so the split does not change the results.
   - **Observation.** Own position (Hammer units, map frame), nav area id, view yaw and pitch (degrees), health (0 to 100), visible enemies and allies with positions, objective state, recent events and the agent's loadout (Part 10, item B). Times are game seconds since round start.
   - **Command.** A move: one of 8 directions, stop, or "path to area `id`". A stance: stand, crouch or prone. An aim target: an agent id or a world point in Hammer units. Fire: yes or no. In the hierarchy (Part 9), these commands are the level-0 intents. Level 1 sends them, and the level-0 primitives ("pie corner", "peek", "strafe-shoot") join them in Order of work step 10.
4. **Scripted policies (first).** Attackers pick a route to the active objective (one of Phase 1's `approaches` for the stage), with spread across the routes, move in loose groups with spacing, take cover when engaged, and capture. Defenders hold positions near the objective, rotate between them, and counterattack when the settings allow it. The attackers' parameters (spread, aggression, reaction) are a small set that calibration fits. The scripted defenders (and the evolved defenders of Part 9) are for training only. Calibration and scenario 12 use the stock-defender model of Part 6 instead (decision 83). Aim is rule-based: the nearest visible enemy, a reaction delay and an aim-error model. The simulator and the puppets use the same aim model. These scripted policies become the first versions of levels 0 to 2 (Part 9). Order of work step 9 splits them into the three levels with no change in behaviour.
5. **Puppet players in the engine.** A SourceMod plugin (`mapgen_puppet`) creates fake clients and drives them each tick through `OnPlayerRunCmd`. Fake clients are not NextBots, so the engine does not override their input (tug2's notes). The plugin sends observations to an external **brain** and applies its commands.
   - **Teams.** Puppets play Security (the attackers). Stock bots play the Insurgents (the defenders). Counterattacks are off and the timescale is 4. The simulator therefore models the stock bots for calibration (Part 6, Stock-defender model, decision 83).
   - **Brain.** The brain runs inside the build worker's Python process in the round server's pod. It talks to the plugin over a local socket. The 32-bit round-server image gets no new Python, so the builder image needs no new Python. The brain loads the simulator map of the map being played.
   - **Rate.** The brain decides every 0.1 game seconds, so at timescale 4 it decides every 0.025 wall seconds. The rate is in game time, as in the simulator. The brain runs levels 1 and 2 (Part 9). Today the plugin runs the scripted level 0 every tick: it carries out the brain's intents and primitives and interpolates between the brain's 10 Hz intents. A learned level 0 runs in the brain instead, at up to the tick rate (64 Hz) over the local socket (Part 9, "Where level 0 runs"). The plugin then stays a thin executor: it applies the brain's commands every tick, runs the engine traces and enforces the safety checks (line of fire, the muzzle gate).
   - **Aim.** The plugin does not snap the view to the target. It follows the shared aim model, including the reaction delay and the aim error.
   - **Option.** Puppets run on the existing build service's round servers as a build option (`puppets: N`). There is no new service.
6. **Calibration (`mapgen sim calibrate`).**
   - **Data.** The engine plays 6 puppet rounds per stock map. The simulator plays 200 rounds per map.
   - **Fit.** The fit uses scipy `differential_evolution` with a fixed seed. The loss is the sum of the EMDs below, each divided by the spread between two engine runs of the same map. The fitted parameters and their bounds are listed in the code and in the report. The fit uses 9 stock maps. The other 4 are held out. A seed picks the split once, and the report records it.
   - **EMD.** EMD is the earth mover's distance, from `scipy.stats.wasserstein_distance` (1-D) and `scipy.stats.wasserstein_distance_nd` (2-D). No hand-written EMD. Occupancy is measured over 64-unit cells (the Phase 3 heat grid), with Euclidean ground distance. The report measures occupancy and kill locations on 64-unit cells, and the fit measures both on 256-unit cells, so that a loss evaluation stays fast enough to fit (decision 76). The engine data has limits: telemetry samples every 5 seconds (`SAMPLE_SECONDS`), there is no spawn event so lifetimes are known to plus or minus 5 seconds, and a `killed` line carries only the victim's position. Simulator output is resampled to 5 seconds before comparison. The distributions are occupancy, kill locations, lifetimes and time per objective. Simulator agents on a nav graph never get stuck, so there is no "stuck episodes" distribution unless the simulator models it.
   - **Ranking.** The two ranking metrics are the attackers' objectives per round (the mean, as a count) and the time per objective (the Kaplan-Meier median, with an objective that is not taken censored at round end). The statistic is scipy's `kendalltau` (tau-b, which handles ties). Both metrics need tau of at least 0.6 over the 4 held-out maps. The report also gives tau between two engine runs, so a reader can see the highest tau the engine can reach against itself. Kills per minute is reported but is not part of the gate.
   - **Gap.** The sim-to-real gap section below applies.
   - **Stock-defender model (decision 83).** In the engine, the defenders are the game's stock Insurgent bots. So the simulator gets a policy that models them, the stock-defender policy. Calibration and the ranking test (scenario 12) use it for the defenders. Our scripted defenders (Part 4) and evolved defenders (Part 9) stay for training, the exploit search and scenario 7, because co-evolution needs an adaptive opponent. Calibration never compares them with the engine. The model exists only in the simulator: in the engine, the real stock bots play. It is a level-1 and level-2 policy behind the shared interface (Part 3), with the one-round form and the batch form, and with no Python loop over agents on the hot path. Its random choices use the generator of (round seed, team), as Part 3 says. The calibration report names the defender policy in its header.
     - **Evidence (#793, engine rounds of #676 against the simulator, 13 stock maps).** In the engine, the median distance of the stock defenders from the first objective was 550 to 1,770 units. The 90th percentile was up to 3,300 units, and the share of time within 800 units of the objective was 18% to 83%. Our scripted defenders gave 390 to 550 units, a 90th percentile of 540 to 4,960 units, and 59% to 98% within 800 units. So the stock bots spread out much further than our scripted defenders, and they did not walk toward the attackers. But in those rounds the puppets could not hurt the defenders: the operator counted 11 puppet kills of Insurgents in all 26 runs, against 790 puppet kills of other puppets. The puppet fix (#811) is merged, and the operator is running the engine rounds again (#49). The defenders' reaction, aim and hunting were never tested in the #676 rounds. So this model fixes only the bounds that the #793 numbers support, and it fits everything else.
     - **Spawn and hold areas.** A defender spawns or respawns in the defender spawn zone of the active stage, as the checkpoint rules already do. Then it walks on the nav graph to a hold area. The candidate hold areas of a stage are the walkable nav areas whose x-y distance from the centre of the active capture zone (or cache) is at most `HOLD_MAX` = 4,000 units, and that the defender spawn reaches on the nav graph. `HOLD_MAX` is a fixed constant above the largest 90th percentile of #793 (3,300 units). A bot picks one candidate with the weight `exp(-d / hold_scale)`, where `d` is that x-y distance. The bots of a team pick one after another, in agent order, and a bot never picks an area that a living teammate holds or walks to, unless no other candidate is left.
     - **Hold and move on.** A bot that reaches its hold area stays there for a time drawn from an exponential distribution with the mean `hold_seconds`. Then it picks a new hold area by the same rule, without its current area, and walks there. The stance while it holds follows the scripted defenders' rule. Level 0 is shared, so the stance is not a new behaviour.
     - **Hunt.** Two events can start a hunt: the team's set of known attackers changes from empty to not empty (with the sighting delay between teammates of Part 9), or attackers start to capture the active objective. At each such event, every living defender that holds or walks to a hold area, and does not see an attacker, makes one draw. With the chance `hunt_chance`, it hunts: it walks to the last known attacker position, or to the capture zone for a capture. The hunt ends when the bot gets there and sees no attacker for `calm_seconds` (the scripted policies' constant, 3 seconds), or after `HUNT_LIMIT` = 30 game seconds. Then the bot picks a new hold area. A bot that sees an attacker fights it through the engagement model in every state.
     - **Next stage.** When the attackers take the active objective, every defender stops what it does and picks a hold area of the new active stage.
     - **Reaction and aim.** The engagement model stays the same. The defenders get their own reaction time, `defender_reaction`, in place of the shared `reaction`. They also get `defender_rate_scale`, which multiplies their kill rate on top of `rate_scale`. In the engagement model, the kill rate stands for aim, so this is the stock bots' aim. The defenders keep today's single fixed kit until loadouts arrive (Part 10, item B).
     - **Fitted parameters and bounds.** The fit vector holds 10 parameters. The defenders' `hold_radius` leaves the fit, because the scripted defenders leave calibration.

       | Parameter | Bounds | Side | Basis of the bounds |
       |---|---|---|---|
       | `rate_scale` | 0.3 to 3.0 | both | unchanged |
       | `half_scale` | 0.5 to 2.0 | both | unchanged |
       | `reaction` | 0.1 to 1.0 s | attackers | unchanged |
       | `spread` | 0 to 1 | attackers | unchanged |
       | `aggression` | 0 to 1 | attackers | unchanged |
       | `defender_reaction` | 0.1 to 1.5 s | defenders | wide: #793 has no valid number (waits on the #49 rerun) |
       | `defender_rate_scale` | 0.2 to 5.0 | defenders | wide: #793 has no valid number (waits on the #49 rerun) |
       | `hold_scale` | 100 to 4,000 units | defenders | #793 medians of 550 to 1,770 units and a 90th percentile up to 3,300 units |
       | `hold_seconds` | 5 to 180 s | defenders | wide: #793 sampled positions every 5 s and gives no hold times |
       | `hunt_chance` | 0 to 1 | defenders | the whole range, so the fit can find that the bots never hunt |

       The fixed constants are `HOLD_MAX` (4,000 units), `HUNT_LIMIT` (30 s) and `calm_seconds` (3 s). They are not fitted.
     - **Checks on the rerun data.** These numbers wait on the operator's rerun on the fixed puppets (#49), and no worker guesses them. The fit runs on the rerun, not on the #676 rounds. If the rerun's 90th percentile of defender distance from the active objective is above 4,000 units on any map, or a fitted defender parameter ends within 2% of the width of its range from a bound, the report says so. The worker then posts the numbers and hands back `question`, and the planner sets the new bound. The worker does not widen a bound on its own.
     - **Maps left out of the fit.** `buhriz_coop` is not in the fit set (nor the report) until the puppets stop dying or getting stuck on it (#1041): its engine rounds stay at stage 0 in every round, so they measure the puppets, not play. A baseline of it in the request is skipped with a log line. Its entry is `LEFT_OUT_MAPS` in `mapgen.sim.calibrate`.
     - **Fitted distributions.** All come from the engine telemetry (team 2 is the Security puppets, team 3 the Insurgent bots) and the server logs, with the 5-second resampling and the cell sizes of the EMD rule above (decision 76). Each is an EMD divided by the spread between the two engine runs of the map, as today:
       - occupancy of the attackers, and occupancy of the defenders, as two 2-D distributions;
       - kill locations by the victim's team, as two 2-D distributions;
       - lifetimes by team, as two 1-D distributions;
       - time per objective, 1-D, as today;
       - objectives per round, 1-D: the number of objectives each round reaches (captured or destroyed), engine against simulator, scaled by its engine spread like the other terms. The time term compares only the shape of the objective times, so without this term a simulator that reaches too few objectives can still fit well. Its share of the loss is logged with the other terms in the fit's progress lines and the report;
       - the defenders' x-y distance from the centre of the active objective at each 5-second sample, 1-D. The active objective at a sample is the first stage that is not captured at that time. This is the measure of #793 (`mapgen.sim.compare`).

       A distribution with data on only one side (for example no defender deaths in the engine and some in the simulator) gives no term, as the existing rule says. The report lists every term of every map, so a missing term is visible.
     - **Ranking test.** Scenario 12 runs the 200 simulated rounds of each held-out map with the scripted attackers and the stock-defender policy, both at the fitted values. The ranking metrics and the tau rule do not change.
     - **Cost in fit time.** The fit is already slow. With 6 parameters, a population multiplier of 2 and 8 generations (about 110 loss evaluations), the #545 fit ran for more than 3 hours and 20 minutes on the VM without a report. With 10 parameters, scipy's population grows from 12 to 20 members. At 8 generations that is about 180 evaluations. By decision 76, the fit cuts the generations first: it uses 4 generations (`maxiter` 4) and keeps the multiplier at 2, about 100 evaluations, which is fewer than today. Each evaluation also makes four 2-D EMDs per map in place of two, but on the cells of one team, so each EMD is smaller. The stock-defender policy must cost no more than 3 times the scripted defenders' simulator time on the speed workload of Part 2, measured on a quiet machine (the GPU, or the VM with nothing else running). The limit was 10% more when the simulator was NumPy on the CPU. The JAX core on the GPU plays about 1,400 rounds per second with policies, so fit time is no longer the constraint, and the policy's accuracy against the engine matters more (decision of the operator on #824). The walk table is built once per map and kept with the simulator map. The worker measures one loss evaluation before and after the change, and puts both times and the new estimate of a full fit in `docs/dev/sim-calibrate.md` and the report header. If the fit is still too slow, decision 76 applies: fewer generations, and then a lower multiplier.
7. **Gate integration.** `mapgen generate` gains a simulator pre-screen. Many simulated rounds score the revision, and only maps that pass the simulator's thresholds go to the engine. The engine build (objective check and puppet rounds) stays the final gate.
   - **Thresholds.** They come from the stock maps' simulated ranges, as Phase 1's ranges did for layout metrics. The simulator version and its thresholds join the values recorded in `gate/streak.json`.
   - **Sensitivity to server settings (decision 74).** The pre-screen scores a revision at the centre settings and at samples across the server settings range (item 11). When the verdict changes across the range, the report says so, for example "balanced only with counterattacks off" or "too easy with fire support on". It runs in shadow mode at first, like the rest of the pre-screen.
   - **Failure.** A simulator failure is a blocking finding that goes back to the Builder, and it uses up a revision.
   - **Shadow mode.** With `--sim-shadow`, every revision goes to both the simulator and the engine. The run records both verdicts. The simulator pass/fail comparison against the engine (false negatives included) is measured in this mode.
8. **Human data (later in this phase).** The owner is adding anonymized telemetry to the tug2 servers. This phase defines the trace format the simulator and calibration read, and ingests it when it exists. A trace holds a schema version, a random id per session (no names, no SteamIDs), positions in Hammer units at 16 Hz or better, view yaw and pitch in degrees, and events with times in seconds. To compare a trace with engine telemetry, both are resampled to 5 seconds. The fixture trace is synthetic or recorded by the operator on a project map. Traces from tug2 never enter git. Behaviour cloning from those traces (an MLMove-sized model, trained on the owner's RTX 4090 with limited access) comes after the scripted policies are calibrated. The owner approved, in principle, the use of their RTX 4090 for training (decision 72, Part 10). The operator is confirming the machine with the owner. No training job runs before the operator confirms the machine.
9. **Hierarchical policies, co-evolution and engine confirmation (decision 71).** The owner decided that the policies become a hierarchy of three levels. The hierarchy replaces the flat team policy of Parts 3 and 4. The shared policy interface (Part 3) stays.
   - **Policy hierarchy.**

     | Level | Cadence | Input and output | First version | Learned later from |
     |---|---|---|---|---|
     | **0. Motor control** (per bot) | Every tick: 64 Hz. The scripted version runs in the engine plugin. The learned version runs in the brain, at up to 64 Hz. The simulator's kinematics in the simulator | Low-level intents ("move to p", "aim at (x,y,z)") and primitives ("pie corner", "peek", "strafe-shoot") in, usercmds (engine) or kinematic steps (simulator) out | Scripted controllers: smooth aim with a human-like delay and error, corner slicing, peeking | The level-0 curriculum stage (Part 10), warm-started by behaviour cloning from the scripted controllers. It stays reactive, with a short state. Later, human traces (behaviour cloning). Human-likeness lives at this level, and it needs the least data. |
     | **1. Skills** (per bot) | About 10 Hz, the same code in the simulator and the engine | Goals ("clear room R", "move to the objective by a route", "hold an angle", "fall back") in, level-0 intents and primitives out | State machines or behaviour trees | Evolution of the skill parameters first. Then a neural policy, warm-started by behaviour cloning from the scripted skills and trained by gradient (PPO or IMPALA-style) in the level-1 curriculum stages (Part 10). It uses part of the event history. |
     | **2. Team commander** (per team) | About 1 Hz, the same code in both | Team state (objective, known enemies, alive count) in, roles and goals per bot out ("3 cover the north door, 3 capture") | Scripted roles | Co-evolution and self-play of the scripted parameters first. Then a neural policy with an attention or transformer model over a rolling event history, warm-started by behaviour cloning from the scripted roles and trained by gradient in the level-2 curriculum stages (Part 10). Its actions are composable orders, not named tactics (Part 10, item 10). |

     Today only the scripted level 0 is different in the simulator and the engine: the puppet plugin runs the level-0 primitives tick by tick and interpolates between the brain's 10 Hz intents. A learned level 0 is the same JAX code in both worlds.

   - **Where level 0 runs (owner decision).** A learned level 0 runs in the brain, not in the plugin or in a SourceMod extension. SourcePawn has no fast numeric arrays and runs on the game thread, so model inference there would stall the server. An extension is tied to the game's binary interface, a crash in it takes the server down, and it would be a second inference stack next to JAX. In the brain, level 0 runs the same JAX code as in the simulator. The brain may run it at up to the tick rate (64 Hz) over the local socket. The plugin stays a thin executor: it applies the brain's commands every tick, runs the engine traces and enforces the safety checks (line of fire, the muzzle gate).
   - **CPU inference budget (owner decision).** One team of 16 bots, all levels (L0 at up to 64 Hz, L1 at about 10 Hz, L2 at about 1 Hz), must run in real time on 2 CPU cores. The p99 latency must be under 2 ms per tick for the batched team. The GPU is for training only. A model that needs more is a product decision for the owner, with the cost stated. `mapgen sim infer-bench` measures this budget (Part 10, item 6).
   - **Human-likeness limits.** These limits are fixed. Evolution never changes them:
     - the game's movement speeds;
     - the reaction time and the aim error from the calibrated engagement model;
     - sight only through real visibility;
     - teammates share a sighting only after a delay;
     - noise on the timing of decisions.
   - **Adversarial co-evolution.** It runs on the CPU only. It searches the parameters of the scripted policies. The neural levels of Part 10 are trained by gradient, not by evolution.
     - There are two populations: attackers and defenders. A genome holds level-2 parameters and level-1 parameters.
     - Each genome is scored against samples of the other population and against a **hall of fame** of past champions, as OpenAI Five played 20% of its games against past opponents. The hall of fame prevents cycling.
     - A **MAP-Elites archive** keeps the best genome for each style (route, aggression, group size). Maps are then tested against varied play.
     - The search uses CMA-ES or differential evolution.
     - Genomes are scored across many maps: the 13 stock maps and generated maps that rotate. Later, hundreds of Workshop maps from the owner's main and test servers join them. The Workshop corpus is a separate later item. Workshop content stays on Harbor and the VM, never in git. Navs are generated where they are missing, and maps whose objective scripts fail are skipped.
     - The simulator's parameters stay frozen at their calibrated values while the populations evolve.
   - **Per-map exploit search.** On a generated map, the exploit search plays a few thousand simulated rounds in 2 to 5 minutes. It starts from the archive. It reports four findings:
     - the best attackers win too easily (the map is indefensible);
     - the best defenders always hold (the map is unwinnable);
     - most kills are at or near the spawn zones;
     - the outcome depends on one sight line or one route.

     The search also reports **sensitivity** (decision 74): a finding that appears or goes away across the server settings range (item 11) is named with the setting, for example "too easy with fire support on".

     The findings run in **shadow mode** until they agree with the engine. In shadow mode, the gate records the findings, but they do not block a map.
   - **Engine confirmation.** Puppets replay the top strategies of each map in the engine, with the same level-1 and level-2 code. Puppets also replay them on the stock maps from time to time. A disagreement between the engine and the simulator is a simulator error, and it goes back into calibration (the surrogate-exploitation guard).
10. **Explosives, memory, the JAX spike, the curriculum and training (decision 72, addendum 3 for the framework).** The owner extended decision 71. The scripted policies of Parts 4 and 9 stay as the first version of each level, and they are the source data for behaviour cloning. The spike (item 3) gates the rest of the training infrastructure.
    1. **Explosives in the simulator.** The owner said explosives are "too core to gameplay to skip". The simulator models frags, RPGs and grenade launchers, C4 and IEDs, smoke, flash, and molotovs and incendiaries.
       - **Per-map tables.** They are precomputed per map: the blast exposure of each area (a radius plus line of sight), and throw reachability between areas.
       - **Smoke.** A smoke grenade is a timed area mask that blocks sight.
       - **Ranged cache destroy.** A launcher destroys a cache from a sight line within the launcher's range.
       - **Throws.** Throws follow real trajectories, with a few dozen rays per throw.
       - **Fixed facts.** The radius, damage, fuse and smoke duration come from the game files. They are recorded as numbers with their file and key. No theater text goes into git. Calibration fits only the usage parameters (when and where the policies use explosives).
       - **Speed.** The speed cost of explosives is measured and reported.
    2. **Memory in the policies.** Level 2 (the team commander) and, in part, level 1 use history, not only the last tick. They use an attention or transformer model over a rolling event history: sightings, contacts, losses, objective state and the team's own assignments. The models are small, a few million parameters at most. Level 0 stays reactive, with a short state. Levels 1 and 2 become neural, and they are trained by gradient (reinforcement learning such as PPO or IMPALA-style). Evolution (Part 9) stays for the search of scripted parameters. Gradient training needs a GPU. The owner approved the use of their RTX 4090 for this in principle, and the operator is confirming the machine with the owner.
    3. **The JAX spike (decision 72, addendum 3, which reverses addendum 2's choice of PyTorch).** The owner's WSL2 Ubuntu sees the RTX 4090. So GPU training runs in WSL2 with **JAX and CUDA** (`jax[cuda12]`, or the CUDA 13 build if released; WSL provides `libcuda` from `/usr/lib/wsl/lib`). Training runs only on the owner's GPU in WSL2: there are no CPU workers. There is **one codebase**: `jax.default_backend()` picks the device, and the simulator has no torch dependency. A spike decides whether the simulator moves to JAX:
       - It ports the core step: movement on the nav graph, visibility lookups, the engagement model and the checkpoint rules.
       - It measures rounds per minute at the same settings for today's NumPy simulator and JAX on the CPU. Both run on the VM. The owner measures the RTX 4090 in WSL2 with `mapgen sim bench --backend gpu --rounds N`.
       - It reports the batch size at which the GPU saturates.

       **Go rule:** go if the GPU gives at least 10 times the rounds per minute of today's NumPy simulator. On go, the environment and the policies live on the same device with no host transfers, and training runs as one process on the RTX 4090. Transformer Engine and FP8 are not used. At a few million parameters, the simulator's throughput and the batch size limit training, not the matrix maths.
    4. **Distributed batch workers.** They come only after the spike decides, and only if the CPU still matters or for evaluation and exploit search at scale.
       - **Work unit.** A work unit is one or more policy checkpoints, a map, seeds and a number of rounds. Its output is the results.
       - **Transport.** Item C says how the owner's machines run workers: by hand, with no Teleport agent and no cluster access. The Temporal transport below is **only a later option** for workers inside the cluster's reach. The owner's machines do not use it. The workers would use the project's existing Temporal, with a task queue for the simulator, and no new service.
       - **Limits.** Exposing Temporal or any other service outside the cluster is an infrastructure change. The operator makes it, and the owner approves it. Map generation stays in the cluster.
    5. **Curriculum.** The curriculum trains one or a few behaviours at a time, the lowest level first. The levels below the trained level are frozen.

       | Stage | Trains | Scenarios |
       |---|---|---|
       | L0 | Movement and path following; aim tracking within human limits; corner slicing; peeking; strafe-shoot; grenade and RPG use | Short micro-scenarios |
       | L1 1v1 | Engage, take cover, clear a room, hold an angle | Small synthetic rooms and corridors |
       | L1 many-v-many | The same skills with teammates | |
       | L1 many-v-many with respawns | | |
       | L2 many-v-many with respawns | Team roles | |
       | L2 one checkpoint | | |
       | L2 several checkpoints | | |
       | L2 caches | | |
       | L2 counterattacks | | |

       - Each stage sets the feature flags of item A. Each stage turns on only what it teaches.
       - Every stage from L0 on samples the skill knobs per agent, the team skill compositions and, from level 2, the commander knobs of item 10 (decision 73). The knob values are model inputs.
       - Episodes are micro-scenarios a few seconds long, not 15-minute rounds, until the late stages.
       - Our own generator makes the training micro-maps: corridors, corners and room clusters at different sizes.
       - Each neural level starts from behaviour cloning of our scripted policies (warm start).
       - Other methods: early termination of episodes, episodes that start in the middle of a round from saved states, population-based training, and reward shaping per stage. Level 2 uses the "team spirit" ramp of OpenAI Five.
    6. **Exams.** Training must show that it works before the owner deploys workers on other machines. Each curriculum stage has an exam: a fixed set of scripted benchmarks. A stage passes only when its exam shows learning.

       - **Inference budget.** Every stage's exam runs the inference benchmark (`mapgen sim infer-bench`) on the stage's checkpoint, on 2 CPU threads. The stage fails when the batched 16-bot team is over the budget of Part 9 (p99 under 2 ms per tick).
       - **L0:** the hit rate on moving targets within the human reaction and aim limits, and the path-following error.
       - **L1:** the win rate against the scripted benchmark, and Elo against frozen past checkpoints.
       - **L2:** the objective success against fixed defender benchmarks.

       Learning curves must improve against frozen benchmarks, not only against self-play opponents. Hold-out scenarios and maps are never used for training. A stage's exam runs with the same feature flags (item A) as its training.
       - **Skill settings (decision 73).** Each stage's exam runs at low, mid, high and mixed skill settings. A pass needs monotone results: higher skill does at least as well as lower skill. It also needs sensible style at each setting, for example fewer peeks at high reaction time. Level 2 exams also cross commander tiers with bot skills (item 10).
       - **Server settings sweeps (decision 74).** Each stage's exam also sweeps the server settings of item 11: low end, centre and high end of each range, and each switch on and off. Results must stay sensible at the ends of each range, for example no collapse in objective success and no style that breaks the rules of the setting.
    7. **Training dashboard.** The dashboard is local first (item C). It shows:
       - the curriculum stage, the exam scores and Elo against the benchmarks;
       - the learning curves, rounds per minute and the worker count;
       - the list of checkpoints, and the replays.

       `trainer dashboard <run dir>` serves one static page on localhost. The same page is also written as a plain HTML file that opens without a server. Grafana on the cluster's existing VictoriaMetrics, from metrics the trainer pushes, is second and comes later. There is no new service.

       Each checkpoint also gets a progress card. It gives the stage, the exam results in plain words (for example "aim: hits 62% of moving targets at human reaction times, was 31%") and links to the recordings.
    8. **Checkpoints in the engine, with recordings.** Any checkpoint can drive the puppets in the engine (Part 5). The level-1 and level-2 code is shared. The scripted level 0 runs on the engine side, in the plugin. A learned level 0 runs in the brain (Part 9). There are two kinds of recording:
       - an animated top-down replay (`mapgen plan` extended to MP4 or GIF) of the simulator telemetry and of the engine telemetry. It shows agents, sight cones, shots, explosions and the objective state, in the same view for both worlds, so checkpoints can be compared side by side;
       - SourceTV demos (`tv_enable 1`, `tv_record`) of engine rounds, which play in the game client.

       Recordings stay on the VM and in Harbor, never in git.
    9. **Later: the Workshop map corpus.** The owner's main and test servers have hundreds of Workshop maps. They join calibration and training (for generalisation) once calibration works on the 13 stock maps. Workshop content stays in Harbor and on the VM, never in git. Navs are generated where they are missing, and maps whose objective scripts fail are skipped.
    10. **Skill knobs as model inputs and mixed-skill teams (decision 73, from the owner).** Difficulty is a set of settings, not a set of models. One trained model covers easy to hard.
       - **Knobs at level 0.** Each agent has skill knobs at level 0. They are limits on top of the learned decisions: reaction time, aim error (spread and tracking lag), decision-timing noise, and optionally sight range and awareness delay. They are runtime settings. Changing them never needs retraining.
       - **Training across the range (domain randomisation).** Training samples the knobs per agent at the start of each episode. For example, reaction time is 150 to 600 ms, and aim error runs from low to high.
       - **Knobs as inputs.** Each agent's own knob values are an input to its level-1 model. The knob values of the whole team, per agent, are an input to level 2. The policies adapt their style to their skill. Slow or inaccurate bots hold angles and avoid peeks. Fast and accurate bots push.
       - **Team skill compositions.** Each episode samples one composition for the teams: all low, all high, mixed (a random blend, for example 2 high, 3 mid and 1 low), or uneven sides (strong attackers against weak defenders, and the reverse). Level 2 sees the skill of each agent. So it can learn to give hard jobs (entry, flank) to strong bots and easy jobs (cover, hold) to weak bots.
       - **Exams.** The exams of item 6 cover skill settings (see there).
       - **Outside the trained range.** If a setting falls outside the trained range, fine-tune from the checkpoint. Never retrain from scratch.
       - **Live play, later.** The difficulty setting of the server chooses the skill composition of the team, as one knob or as per-bot values. Nothing else changes.
       - **Commander knobs (decision 73, addenda 1 and 2, from the owner).** The team commander (level 2) has its own difficulty knobs, independent of the per-bot skill. They follow the same rules: they are randomised in training, they are inputs to the level-2 model, they are runtime settings, and no retraining is needed inside the trained range.
         - **Thinking speed.** The re-plan interval (1 s up to 10 to 30 s) and the decision latency (orders arrive late).
         - **Information.** The commander knows only what its bots report. Reports have a delay and a chance of being dropped. A weaker commander has a foggier, older picture.
         - **Memory and adaptation.** The length of the history window it attends over, and whether it adapts to the opponent's patterns within a round.
         - **Decision noise.** The sampling temperature of its policy.
         - **Coordination precision.** Timing jitter on coordinated orders. A simultaneous breach arrives staggered.
         - **Limits on composition (addendum 2).** The maximum group count (1 means everyone together), whether sync is available, and the number of routes considered.
       - **Emergent tactics over composable orders (decision 73, addendum 2, replaces the tactic masking of addendum 1).** The level-2 action space is a small vocabulary of composable orders, not named tactics:
         - split the team into up to *N* groups;
         - per group: go to area *X* by route *R* in posture *P* (aggressive, cautious, hold or overwatch);
         - start at time *T*, optionally synchronised with group *G*;
         - use smoke or explosives at a point.

         Flank, split push, bait, fake push and staggered breach must emerge as combinations. Nothing named "flank" exists in the action space. Difficulty is a limit on composition, so a commander with 1 group and no sync cannot flank, and "fewer tactics" follows from the limits.
       - **Tactic labels after the fact.** A tactic classifier tags the order patterns of each round (flank, split push, bait, rush, hold and so on). Today's scripted tactics are its labelled examples. A pattern that matches no label is reported as novel. The training dashboard (item 7) shows how often each tactic is used per checkpoint, novel patterns included, so learning is visible.
       - **Warm start of level 2.** Clone the behaviour of the current scripted commander into level 2 first, expressed in the new orders. Then improve it by co-evolution or RL.
       - **Commander exams.** The exams cover commander tiers crossed with bot skills: at least weak commander with strong bots, strong commander with weak bots, both weak and both strong. Results must be monotone in each commander knob. The style must match the limits: a commander limited to 1 group and no sync never produces flank or split patterns, as the classifier sees them. Live play later: the difficulty preset of the server sets both the commander tier and the skill mix of the bots.
    11. **Server settings as model inputs (decision 74, from the owner).** Server settings are randomised in training and given to the policies as inputs, in the same way as the skill knobs of item 10. A config change inside the trained range needs no retraining.
       - **Settings.**
         - Capture time and speed-up.
         - Counterattacks: on or off, duration, delay and finale.
         - Respawn waves and delays (`sm_respawn_*`).
         - Bot count.
         - Supply tokens, and the resupply delay, penalty and grace rules. These are a delay and a penalty, not a flat cooldown (`docs/design/game-mechanics.md`, Resupply).
         - Fire support: on or off, and the cooldown and shells per type.
         - Friendly fire (explosives).
         - `bot_damage`.
         - `bm2_respawn` placement: on or off, and the radius.
       - **Sampled per episode, given as inputs.** Training samples the settings at the start of each episode. They are inputs to the level-1 and level-2 models, so the policies adapt, for example to longer respawn delays or to fire support being on.
       - **Ranges.** Each range is centred on the owner's current main and test configs and on the round-server profile. Numeric values span about ±50% around the centre. Switches take both states. The ranges contain nothing absurd, so no training rounds are wasted.
       - **Config sync tool.** `mapgen sim profile from-tug2 <server config dir>` reads the owner's tug2 configs: `server.cfg`, `server_checkpoint.cfg`, `betterbots.cfg`, `sourcemod/plugin.*.cfg` and `configs/firesupport.cfg`. It writes the `owner-server` profile and lists every value with its file and key. It warns when a value is outside the trained range. That case is for a fine-tune from the checkpoint, never a retrain.
       - **Map evaluation across settings.** The simulator pre-screen and the exploit search report sensitivity to the settings (see item 7, Gate integration, and the per-map exploit search). Shadow mode at first, like the rest.
       - **Exams.** The exams of item 6 include settings sweeps.

## Friendly fire

Friendly fire is normal play. It is a constraint that the models must learn to handle. It is not a zero target in any metric, check or calibration rule.

While the system is being built, every friendly-fire case in a puppet round is explained by its cause. The causes are `weapon`, `explosive` and `other`. For a `weapon` case, the report also gives the line-of-fire state of the shooter. Some cases are bugs in the setup, and the cause shows which ones.

The simulator models explosive friendly damage apart from gunfire. Explosives hurt by blast exposure (Part 10, item 1). Bullets hurt along the line of fire.

Gunfire friendly fire is in place on the JAX core, with guns turned on (`JaxEngagement(..., guns=...)`, `src/mapgen/sim/jaxguns.py`). Each weapon in the table of `src/mapgen/sim/guns.py` has a spread cone, a pellet count, a hard range cutoff and a friendly-fire factor. Calibration fits the spread and the friendly-fire factor. Until then, they are 0 in the table, and tests use values built in code. The rules:
- A round flies along the line from the shooter to its target. The cone of the spread is around that line. An agent's closeness to the line is 1 on the line and 0 at the edge of the cone. The edge is a player's half-width (16 units) plus the width of the spread at the agent's distance. Only agents in front of the shooter, no further than the target, and within the cutoff count.
- A target beyond the cutoff is not hit.
- A round of a gun with more than one pellet (a shotgun) also hits each other enemy in sight with the target's kill chance, scaled by the closeness. So one shotgun shot can hit two enemies that stand close together. A single bullet hits only its target.
- A round hits a teammate with the chance `1 - exp(-friendly * pellets * closeness)`. The chance grows with the spread, with the closeness to the line and with the pellet count.
- The `sim play` summary reports the friendly kills by cause (`friendly_kills`, only `weapon` until the simulator has explosives). The `flags` block reports the rounds with friendly kills and the count. Friendly kills never make a run `suspect`.

## Scenario 7 terms

- A route is one of Phase 1's `approaches` paths. The rule applies only to stages with at least 2.
- N is 50 simulated rounds per map.
- Attackers use at least 2 approaches, each in at least 15% of rounds.
- The first objective falls in at least 20% of rounds.
- Defenders spend at least 60% of their alive time within 800 units of the active objective.

## Calibration and the sim-to-real gap

- The **engine is the referee.** The simulator never passes a map on its own.
- Calibration reruns whenever the simulator, the policies or the builder image change, and on a schedule against a fixed sample of generated maps, so an optimizer can't drift into the simulator's blind spots (the surrogate-exploitation failure).
- The engine confirmation loop (Part 9) is part of this guard. Puppets replay the top strategies in the engine, and each disagreement with the simulator goes back into calibration.
- A bump of `uv.lock` can change the simulator's bytes and triggers recalibration.
- Out of scope at first: suppression, sound and leaning. Each is added only if the ranking test fails without it. Explosives are in scope (Part 10), and peeking is a level-0 primitive (Part 9).

    The owner added three items to decision 72 (A, B and C below). Where item C disagrees with items 4 and 7, item C wins, and those items say so.

    **A. Curriculum feature flags.** The simulator gets per-scenario switches, and each curriculum stage enables only what it teaches:
    - explosives, by type;
    - respawns and counterattacks;
    - objectives: none, capture or cache;
    - smoke and flash;
    - teammates;
    - loadout variety (item B).

    For example, aim and finding enemies have no explosives. Room clearing has frags and flashes. A flag that is off means the scenario has none of that feature. A stage's exam runs with the same switches as its training.

    The switches are in `mapgen.sim.features.Features`. The defaults keep every feature that the map and the game settings have, so a run with the defaults gives the same bytes as before. With `respawns` off, every wave count is zero. With `counterattacks` off, a capture never starts a counterattack. The `objectives` switch is `all` (the map's stages as they are), `none` (the stages keep their spawn zones but have no objective), `capture` or `cache` (only the stages with an objective of that kind, in their order). With `teammates` off, each team keeps only its first agent. `Features` also holds the door and climb switches. A `CurriculumStage` names its switches. Its `Exam` has no switches of its own and uses the switches of its stage.

    **B. Loadouts are part of the model.** Bots do not share one generic kit. Each agent's observation includes its loadout:
    - the primary weapon class and its stats: rate of fire, recoil and accuracy class, effective range and magazine size;
    - the optics, and the secondary weapon;
    - the explosives in hand, and how many;
    - the armour.

    The engagement model takes the weapon and optics from the loadout. Loadouts are sampled from realistic distributions: first the game's class kits, as numbers from the game files (recorded with file and key, no theater text in git), and later the telemetry of the owner's servers. Early stages use one fixed kit. A later stage, per level, varies it (the loadout variety flag). The puppet plugin gives each puppet the sampled kit in the engine with `inventory` commands, so engine confirmation matches the simulator.

    **C. Where training runs (decision 72, addendum 3).** The owner starts training by hand on their own machines. No Teleport agent runs on them. The RTX 4090 is on the owner's Windows desktop, and its WSL2 Ubuntu sees it.
    - **GPU: WSL2 Ubuntu.** The trainer is `run.sh` plus `config.yaml`, set up with `uv`, with JAX and CUDA (`jax[cuda12]`, or the CUDA 13 build if released). WSL provides `libcuda` from `/usr/lib/wsl/lib`.
    - **GPU only.** Training runs only on the owner's GPU in WSL2. A training run must stop cleanly with a resumable checkpoint when the owner needs the GPU.
    - **Linux: the container.** Linux keeps one container image, run by hand: `docker run -v <dir>:/run <image> train --config config.yaml`. The device comes from `jax.default_backend()`.
    - **Outbound only, and optional.** Every run writes a self-contained run folder: `config.yaml`, checkpoints, `metrics.jsonl`, exam results and replays. The first version needs no cluster access. The owner copies the folder back, or the trainer pushes it to Harbor as an OCI artifact, with a robot token from the configuration.
    - **Local dashboard.** See item 7.
    - **No game files in the image.** Simulator maps are derived files, packed with the run configuration. The image carries map-derived data, so it goes to the private Harbor only. The owner pulls it with their login.
    - **GPU spike half.** The owner measures the GPU half of the spike on the RTX 4090 in WSL2, with `mapgen sim bench --backend gpu --rounds N`. The CPU half runs on the VM meanwhile.

    **D. Loadout choice is trained (decision 72, addendum 2).** The loadout is a decision of the models, not only a sampled input:
    - **Level 2 (team):** the class mix per stage, within the game's class and squad slot limits.
    - **Level 1 (bot):** the kit within the class's supply points, and when to resupply or change kit.
    - Changes apply at respawn or resupply, as in the game. Mid-round class changes are a later curriculum stage.

    **E. Resupply and ammo in the simulator (decision 72, addendum 2).** The simulator has neither today. It gets:
    - **Resupply zones,** from the map's resupply entities and the generator's resupply points (decision 63).
    - **The cooldown.** A player in a zone gets the refresh once per cooldown.
    - **The refresh:** health and ammo are refilled, and pending class or kit changes apply.
    - **Pending kit changes,** held until the next respawn or resupply.
    - **Ammo:** magazines, reloads, and a limited count of explosives.

    **The ammo part of the agent state (in place).** With guns turned on (`JaxEngagement(..., guns=...)`, `src/mapgen/sim/jaxguns.py`), each agent keeps these values:
    - The rounds in the gun, with the chambered round.
    - The list of carried magazines and the rounds in each. A round-by-round weapon keeps its loose rounds in the first entry.
    - The time until the gun can fire again, and the reload in progress (tactical, empty or round by round) with the time left.

    The rules use per-weapon values. The values come from the table in `src/mapgen/sim/guns.py`. That table takes each value from the theater where the theater holds it, and from the measurement puppet's `measure.json` for the rest. It marks a value that is not measured yet, and a weapon with such a value cannot be used. The rules:
    - A shooter fires only when its cycle time has passed, the gun holds rounds and no reload is in progress. Each round kills with the chance `1 - exp(-rate * cycle)`. Under constant fire, the kill rate is then the rate of the engagement model.
    - A gun that is empty starts an empty reload. This reload takes the empty time and gives the magazine only.
    - If no enemy is in sight and a carried magazine holds more rounds than the agent believes are in the gun (its estimate, below), the agent starts a tactical reload. On a closed-bolt weapon, the gun then holds the magazine plus the chambered round. The old magazine goes to the end of the list with its rounds.
    - A reload takes the magazine that the weapon's choice rule picks: the fullest, or the first with rounds.
    - A round-by-round weapon loads one round per step: a start time, a time per round, and a chamber time after an empty gun. If the shooter has a target and a round is in the gun, it stops loading and fires after the interrupt time.
    - A respawned agent gets a full gun and all its magazines.

    **What the policies see of the ammo.** A player in the game sees no exact count; it counts its shots, with error. Each agent keeps an estimate of the rounds in its gun (`estimate` in the gun state). Each round fired takes one off the estimate and adds a random error. The error's standard deviation is `shot + under_fire * (an enemy shoots at the agent) + per_burst_round * (rounds already fired in this burst)`, from `AmmoNoise` in `src/mapgen/sim/settings.py` (interim values until calibration fits them). The errors come from their own random stream, so the same seed gives the same bytes. A finished reload, or a respawn, sets the estimate to the true count. A gun that is empty when the agent tries to fire tells it so, and the estimate becomes 0; until then the agent trusts its estimate, so it can run dry unexpectedly. The observation of the policies (`TeamObservations.ammo_estimate` and `magazines`) holds the estimate and the number of carried magazines that hold rounds (the loose rounds for a round-by-round weapon), never the true count. The decision to reload reads the estimate too, never the true count. The tactical reload (no enemy in sight, and a carried magazine holds more rounds than the agent believes are in the gun) compares with the estimate. The empty reload starts when the estimate is 0, which the gun's click sets: the click is the only true signal. There is no magazine-check action: the puppet measurement does not measure one. Without guns, the model works as before: no ammo, and a kill rate per tick, and the observed estimate and magazines are 0.

    The game-mechanics inventory (`docs/design/game-mechanics.md`) comes before these simulator features. It records which mechanics are in the simulator now, which are later and which are out, and it sets the settings profiles and the curriculum's feature switches.

## Won't do in Phase 4

- GAN or GAIL training; pixel-based policies; a map-generating GAN.
- A new cluster service. The simulator runs as a library and CLI (on the VM, in CI for small cases, and in the existing build service's workers). Puppets run inside the existing round servers. The training dashboard is a local page, with Grafana on the existing VictoriaMetrics later, and the owner's workers run by hand with no cluster access (Part 10).
- GPU training on a machine the operator has not confirmed. The owner approved the RTX 4090 for training in principle (decision 72); training runs in the owner's WSL2 Ubuntu with JAX (addendum 3).
- Without the owner's approval: behaviour cloning from human traces.
- The Workshop map corpus before calibration works on the 13 stock maps (Part 10).
- A Teleport agent on the owner's machines, and exposing Temporal or any other cluster service outside the cluster without an operator change that the owner approves (Part 10).
- Art, textures, props and lighting (Phase 5, the old Tier 2).

## CI

Simulator tests run on small fixture maps (Phase 2's fixtures compiled with nav) and finish in seconds; the per-map rank-agreement run on the full corpus and the speed test are corpus tests (`make corpus-check`), not CI. Every design that adds CI work says which stage runs it and its expected time.

## Order of work

1. Simulator map from BSP and nav (stock and generated), with tests on the fixtures.
2. Operator requests, filed early:
   - Read the theater movement values and the capture-time and counterattack cvars from the game, and return the numbers with file and key. Numbers only.
   - Puppet rounds on all 13 stock maps (6 per map, Security puppets, stock Insurgent bots, counterattacks off, timescale 4), with the telemetry returned. This needs step 5, so the operator request is filed when the plugin works.
3. Simulator core: movement, sight, engagement, checkpoint rules; determinism and speed tests.
4. Policy interface and the scripted policies, in the simulator.
5. Puppet plugin and brain, the same policies in the engine; puppet rounds as a build option.
6. Calibration and the rank-agreement report on the stock maps. Since decision 83, this step includes the stock-defender model (Part 6) and its fit on the engine rounds of the fixed puppets.
7. Simulator pre-screen and shadow mode in `mapgen generate`.
8. Human-trace format and ingest; behaviour cloning after owner approval of training.

The hierarchy of Part 9 (decision 71) adds these steps. The current calibration (#545) keeps running on today's policies.

9. Refactor today's scripted policies into the three levels, with **no change in behaviour**: the scenario 7 and 9 tests still pass, and the calibration from #545 gives the same results.
10. Level-0 primitives (simulator and plugin) and level-1 skills.
11. Co-evolution harness, MAP-Elites archive and hall of fame.
12. Per-map exploit search in the gate, in shadow mode.
13. Puppet confirmation loop into calibration.
14. Neural policies trained on the RTX 4090 (decision 72, approved by the owner in principle) follow the order of Part 10 below. Later, and only with the owner's approval: behaviour cloning from human traces. Later, once calibration works on the 13 stock maps: the Workshop map corpus.

Part 10 (decision 72) adds these steps. **The game-mechanics inventory (step 15) comes before further simulator features** (resupply, ammo, loadouts, explosives). **The JAX spike (step 16) gates the rest of the training infrastructure.** The current calibration (#545) and the refactor of step 9 keep going, because they feed these steps.

15. The game-mechanics inventory (`docs/design/game-mechanics.md`).
16. The JAX spike (Part 10, item 3): NumPy against JAX-CPU on the VM, and JAX on the GPU in WSL2 (owner).
17. Explosives, in JAX if the spike says go.
    - 17a. Curriculum feature flags (item A), before the level-0 curriculum.
    - 17b. Loadouts (items B and D): the observation fields, the class-kit sampling and the trained class and kit choice, before the curriculum uses them in the engagement model and before engine confirmation (step 21). The puppet plugin's `inventory` commands come with step 21.
    - 17c. Resupply and ammo (item E), after the inventory and before the curriculum stages that use them.
18. The level-0 curriculum stage, with its exams, the local training dashboard (run folder and static page) and the replay video.
19. The level-1 curriculum stages.
20. The level-2 curriculum stages.
21. Engine checkpoint runs with SourceTV demos.
22. Distributed workers, only if still needed after the spike. The container image is the worker (item C). The Temporal transport is only for workers in the cluster's reach.
