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
   - **Ray occluders.** Line-of-sight rays use the Phase 1 collision mesh (`load_collision_mesh`: brushes plus static props with a `.phy` file), the same sight definition as the Phase 1 sight analyzers. The eye height, the sample points per area, the sample size and the seed are constants in the code. The simulator map holds its own area-to-area visibility matrix from these rays (5 sample points per area, eye height 64, areas up to 4096 units apart), cached as a packed `.npy` file beside the nav's and tied to the same `.nav` hash. The simulator uses it as its filter, with a per-pair ray check at engagement time, because the nav misses 3% to 11% of real sight lines. The nav-versus-rays comparison is a reader check: it blocks when the pairs the nav sees but rays block are more than 1% of the sampled pairs (20 of 2000), and the agreement share is reported, not gated. The fixtures are exempt from the comparison and not from the matrix (decision 73).
   - **Definitions.** "Connected" means a directed walk in `build_nav_graph` from the attacker spawn areas to the objective areas, and from the defender spawn areas to the objective areas. An "enabled spawn zone" is a zone that the script's `spawnzones` block names, as `build_objective_graph` resolves it. If a shipped map fails the check (some stock stages have no approach), the operator decides. The test then lists the exception with the reason.
2. **Simulator core (`mapgen.sim.core`).**
   - **Movement.** Agents move on the nav graph. The speeds are the constants in `model/navgraph.py` (sprint 220, walk 120, crouch 70, ladder 60), shared with Phase 1. Path length is the sum of the graph's edge `distance` values (centre, shared-edge midpoint, centre), with `area_speed` per half-edge as `navgraph.py` already does. An agent on a ladder or a drop edge counts as inside the area it leaves. "Outside a nav area" is tested in x and y only, with the z tolerance `VERTICAL_TOLERANCE` (64).
   - **Sight.** Agents see each other through area visibility, refined by BSP rays.
   - **Combat.** Combat is an **engagement model**. The kill probability depends on distance, exposure (how much of the target is visible), stance, weapon class and reaction time.
   - **Objectives.** Objectives follow the checkpoint rules: capture time scaled by the number of attackers in the zone, cache destruction, counterattacks and reinforcement waves. The `bm2_respawn` placement of the owner's servers is an option that is **off by default**.
   - **Fixed facts and fitted values.** Fixed facts come from the game: the speeds, the capture time, the counterattack and wave rules. They are read from the game by the operator (see Order of work) and recorded as numbers with their file and key. No theater text goes into git. Calibration fits only the engagement model and the policy parameters (Part 6).
   - **Settings profiles.** A profile is a named set of settings. The default profile, `round-server`, matches our round servers: counterattacks off (`mp_checkpoint_counterattack_disable 1`), bots per team as configured (`ins_bot_count_checkpoint`), timescale 4. Calibration and the gate use it. A second profile, `owner-server`, matches the owner's servers: `bm2_respawn` placement, about 25 bots, counterattacks on. The gate does not use it.
   - **Determinism and speed.** The core is deterministic for a seed. It is CPU code, vectorised with NumPy, and plays many rounds in one batch. The time step is **0.1 game seconds**. The seed of round `i` comes from `np.random.SeedSequence(seed).spawn(...)[i]`, so a round gives the same bytes in a batch of 1 and in a batch of 1,000. Floats in the result JSON are rounded to a stated precision. The speed workload is fixed: 1,000 rounds of 15 game minutes, 6 v 6, `ministry_coop`, rays on.
   - **Library versions.** Ray results depend on the embree and trimesh versions. A bump of `uv.lock` can change the simulator's bytes, and it triggers recalibration.
3. **Policy interface.** One interface for both worlds, and the simulator and the engine puppets run the same policy code.
   - **Build.** The policy is built once per round from the simulator map, the stage state and a seed derived from (round seed, team).
   - **Call.** It is called every 0.1 game seconds, for one team at a time. This 0.1-second call is the level-1 (skills) rate of the policy hierarchy (Part 9), and level 2 (the team commander) decides about once a game second. A call takes the observations of that team's agents and returns one command per agent. The policy keeps state (rotation, group spacing and route choice need memory and the team's view). A recorded stream starts at round start, so replaying it from the start gives the same commands. The call has two forms (decision 75). The one-round form takes the observations of one round, and the puppets use it. The batch form takes one team in every round of a batch at once, as NumPy arrays in and out, and the simulator uses it. The scripted policies have both forms, with no Python loop over agents on the hot path. Both forms give the same commands on the same observations, and a test shows it. To use all CPUs, the simulator splits the rounds of a seed into one batch per CPU. Each round keeps its own seed, so the split does not change the results.
   - **Observation.** Own position (Hammer units, map frame), nav area id, view yaw and pitch (degrees), health (0 to 100), visible enemies and allies with positions, objective state, and recent events. Times are game seconds since round start.
   - **Command.** A move: one of 8 directions, stop, or "path to area `id`". A stance: stand, crouch or prone. An aim target: an agent id or a world point in Hammer units. Fire: yes or no. In the hierarchy (Part 9), these commands are the level-0 intents. Level 1 sends them, and the level-0 primitives ("pie corner", "peek", "strafe-shoot") join them in Order of work step 10.
4. **Scripted policies (first).** Attackers pick a route to the active objective (one of Phase 1's `approaches` for the stage), with spread across the routes, move in loose groups with spacing, take cover when engaged, and capture. Defenders hold positions near the objective, rotate between them, and counterattack when the settings allow it. Parameters (spread, aggression, reaction) are a small set that calibration fits. Aim is rule-based: the nearest visible enemy, a reaction delay and an aim-error model. The simulator and the puppets use the same aim model. These scripted policies become the first versions of levels 0 to 2 (Part 9). Order of work step 9 splits them into the three levels with no change in behaviour.
5. **Puppet players in the engine.** A SourceMod plugin (`mapgen_puppet`) creates fake clients and drives them each tick through `OnPlayerRunCmd`. Fake clients are not NextBots, so the engine does not override their input (tug2's notes). The plugin sends observations to an external **brain** and applies its commands.
   - **Teams.** Puppets play Security (the attackers). Stock bots play the Insurgents (the defenders). Counterattacks are off and the timescale is 4. The sim's scripted defenders are therefore calibrated against stock bots, and Part 6 says so in its report.
   - **Brain.** The brain runs inside the build worker's Python process in the round server's pod. It talks to the plugin over a local socket. The 32-bit round-server image gets no new Python, so the builder image needs no new Python. The brain loads the simulator map of the map being played.
   - **Rate.** The brain decides every 0.1 game seconds, so at timescale 4 it decides every 0.025 wall seconds. The rate is in game time, as in the simulator. The brain runs levels 1 and 2 (Part 9). The plugin runs level 0 every tick: it carries out the brain's intents and primitives and interpolates between the brain's 10 Hz intents.
   - **Aim.** The plugin does not snap the view to the target. It follows the shared aim model, including the reaction delay and the aim error.
   - **Option.** Puppets run on the existing build service's round servers as a build option (`puppets: N`). There is no new service.
6. **Calibration (`mapgen sim calibrate`).**
   - **Data.** The engine plays 6 puppet rounds per stock map. The simulator plays 200 rounds per map.
   - **Fit.** The fit uses scipy `differential_evolution` with a fixed seed. The loss is the sum of the EMDs below, each divided by the spread between two engine runs of the same map. The fitted parameters and their bounds are listed in the code and in the report. The fit uses 9 stock maps. The other 4 are held out. A seed picks the split once, and the report records it.
   - **EMD.** EMD is the earth mover's distance, from `scipy.stats.wasserstein_distance` (1-D) and `scipy.stats.wasserstein_distance_nd` (2-D). No hand-written EMD. Occupancy is measured over 64-unit cells (the Phase 3 heat grid), with Euclidean ground distance. The report measures occupancy and kill locations on 64-unit cells, and the fit measures both on 256-unit cells, so that a loss evaluation stays fast enough to fit (decision 76). The engine data has limits: telemetry samples every 5 seconds (`SAMPLE_SECONDS`), there is no spawn event so lifetimes are known to plus or minus 5 seconds, and a `killed` line carries only the victim's position. Simulator output is resampled to 5 seconds before comparison. The distributions are occupancy, kill locations, lifetimes and time per objective. Simulator agents on a nav graph never get stuck, so there is no "stuck episodes" distribution unless the simulator models it.
   - **Ranking.** The two ranking metrics are the attackers' objectives per round (the mean, as a count) and the time per objective (the Kaplan-Meier median, with an objective that is not taken censored at round end). The statistic is scipy's `kendalltau` (tau-b, which handles ties). Both metrics need tau of at least 0.6 over the 4 held-out maps. The report also gives tau between two engine runs, so a reader can see the highest tau the engine can reach against itself. Kills per minute is reported but is not part of the gate.
   - **Gap.** The sim-to-real gap section below applies.
7. **Gate integration.** `mapgen generate` gains a simulator pre-screen. Many simulated rounds score the revision, and only maps that pass the simulator's thresholds go to the engine. The engine build (objective check and puppet rounds) stays the final gate.
   - **Thresholds.** They come from the stock maps' simulated ranges, as Phase 1's ranges did for layout metrics. The simulator version and its thresholds join the values recorded in `gate/streak.json`.
   - **Failure.** A simulator failure is a blocking finding that goes back to the Builder, and it uses up a revision.
   - **Shadow mode.** With `--sim-shadow`, every revision goes to both the simulator and the engine. The run records both verdicts. The simulator pass/fail comparison against the engine (false negatives included) is measured in this mode.
8. **Human data (later in this phase).** The owner is adding anonymized telemetry to the tug2 servers. This phase defines the trace format the simulator and calibration read, and ingests it when it exists. A trace holds a schema version, a random id per session (no names, no SteamIDs), positions in Hammer units at 16 Hz or better, view yaw and pitch in degrees, and events with times in seconds. To compare a trace with engine telemetry, both are resampled to 5 seconds. The fixture trace is synthetic or recorded by the operator on a project map. Traces from tug2 never enter git. Behaviour cloning from those traces (an MLMove-sized model, trained on the owner's RTX 4090 with limited access) comes after the scripted policies are calibrated. Running any training job needs the owner's approval first, because it is a new workload.
9. **Hierarchical policies, co-evolution and engine confirmation (decision 71).** The owner decided that the policies become a hierarchy of three levels. The hierarchy replaces the flat team policy of Parts 3 and 4. The shared policy interface (Part 3) stays.
   - **Policy hierarchy.**

     | Level | Cadence | Input and output | First version | Learned later from |
     |---|---|---|---|---|
     | **0. Motor control** (per bot) | Every tick: 64 Hz in the engine plugin, the simulator's kinematics in the simulator | Low-level intents ("move to p", "aim at (x,y,z)") and primitives ("pie corner", "peek", "strafe-shoot") in, usercmds (engine) or kinematic steps (simulator) out | Scripted controllers: smooth aim with a human-like delay and error, corner slicing, peeking | Human traces (behaviour cloning). Human-likeness lives at this level, and it needs the least data. |
     | **1. Skills** (per bot) | About 10 Hz, the same code in the simulator and the engine | Goals ("clear room R", "move to the objective by a route", "hold an angle", "fall back") in, level-0 intents and primitives out | State machines or behaviour trees | Evolution of the skill parameters, later behaviour cloning |
     | **2. Team commander** (per team) | About 1 Hz, the same code in both | Team state (objective, known enemies, alive count) in, roles and goals per bot out ("3 cover the north door, 3 capture") | Scripted roles | Co-evolution and self-play (a small search space) |

     Only level 0 is different in the simulator and the engine. The puppet plugin runs the level-0 primitives tick by tick. It interpolates between the brain's 10 Hz intents.
   - **Human-likeness limits.** These limits are fixed. Evolution never changes them:
     - the game's movement speeds;
     - the reaction time and the aim error from the calibrated engagement model;
     - sight only through real visibility;
     - teammates share a sighting only after a delay;
     - noise on the timing of decisions.
   - **Adversarial co-evolution.** It runs on the CPU only.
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

     The findings run in **shadow mode** until they agree with the engine. In shadow mode, the gate records the findings, but they do not block a map.
   - **Engine confirmation.** Puppets replay the top strategies of each map in the engine, with the same level-1 and level-2 code. Puppets also replay them on the stock maps from time to time. A disagreement between the engine and the simulator is a simulator error, and it goes back into calibration (the surrogate-exploitation guard).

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
- Out of scope at first: grenades, suppression, sound, peeking and leaning. Each is added only if the ranking test fails without it.

## Won't do in Phase 4

- GAN or GAIL training; pixel-based policies; a map-generating GAN.
- A new cluster service. The simulator runs as a library and CLI (on the VM, in CI for small cases, and in the existing build service's workers). Puppets run inside the existing round servers.
- GPU training before the owner approves it.
- Without the owner's approval: neural level-0 and level-1 policies (trained on the owner's RTX 4090), behaviour cloning from human traces, and the Workshop map corpus (Part 9).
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
6. Calibration and the rank-agreement report on the stock maps.
7. Simulator pre-screen and shadow mode in `mapgen generate`.
8. Human-trace format and ingest; behaviour cloning after owner approval of training.

The hierarchy of Part 9 (decision 71) adds these steps. The current calibration (#545) keeps running on today's policies.

9. Refactor today's scripted policies into the three levels, with **no change in behaviour**: the scenario 7 and 9 tests still pass, and the calibration from #545 gives the same results.
10. Level-0 primitives (simulator and plugin) and level-1 skills.
11. Co-evolution harness, MAP-Elites archive and hall of fame.
12. Per-map exploit search in the gate, in shadow mode.
13. Puppet confirmation loop into calibration.
14. Later, and only with the owner's approval: neural level-0 and level-1 policies trained on the RTX 4090, behaviour cloning from human traces, and the Workshop map corpus.
