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

1. **Simulator map (`mapgen.sim.map`).** From a compiled map's `.bsp` and `.nav` (the Phase 1 readers): nav areas as a graph with walking costs and connections, the nav's precomputed area-to-area visibility, and the BSP's collision brushes for exact line-of-sight rays. Spawn zones, spawn points, capture zones and caches per stage come from the objective graph (Phase 1). One file per map, cached, deterministic. Works for stock corpus maps and generated maps alike.
2. **Simulator core (`mapgen.sim.core`).** Agents move on the nav graph at speeds from the game's cvars and theater (walk, sprint, crouch); they see each other through area visibility refined by BSP rays; combat is an **engagement model** whose kill probability depends on distance, exposure (how much of the target is visible), stance, weapon class and reaction time; objectives follow checkpoint rules (capture time scaled by the number of attackers in the zone, cache destruction, counterattacks, reinforcement waves) and the owner's servers' `bm2_respawn` placement as an option. Deterministic for a seed. **CPU, vectorised (NumPy):** many rounds in one batch. A round of 15 game minutes takes well under a second.
3. **Policy interface.** One interface for both worlds: an observation (own position, nav area, view direction, health, visible enemies and allies with positions, objective state, recent events) goes in, a command comes out (a movement target or direction from a small discrete set, a stance, aim target, fire or not). The simulator and the engine puppets use the same interface and the same policy code.
4. **Scripted policies (first).** Attackers pick a route to the active objective (from the nav graph, with spread across the stage's routes), move in loose groups with spacing, take cover when engaged, and capture; defenders hold positions near the objective, rotate between them, and counterattack. Parameters (spread, aggression, reaction) are a small set that calibration fits.
5. **Puppet players in the engine.** A SourceMod plugin (`mapgen_puppet`) creates fake clients and drives them each tick through `OnPlayerRunCmd`: fake clients are not NextBots, so the engine does not override their input (tug2's notes). The plugin sends observations to an external **brain** process and applies its commands, at 10–20 Hz, over a local socket in the round server's pod. The brain runs the same policy code as the simulator. Puppets run on the existing build service's round servers as a build option (`puppets: N`); no new service.
6. **Calibration (`mapgen sim calibrate`).** Fits the engagement model and the scripted policies' parameters to engine telemetry: puppet rounds and stock-bot rounds on the stock corpus maps and on generated maps. Then it reports, per map, the EMD between engine and simulator distributions of occupancy, kill locations, lifetimes, time to each objective and stuck episodes, and the **rank agreement** (Kendall τ) of the stock maps on the outcome metrics (attackers' objectives per round, time per objective, kills per minute).
7. **Gate integration.** `mapgen generate` gains a simulator pre-screen: many simulated rounds score the revision, and only maps that pass the simulator's thresholds go to the engine. The engine build (objective check and puppet rounds) stays the final gate. Simulator thresholds come from the stock maps' simulated ranges, as Phase 1's ranges did for layout metrics.
8. **Human data (later in this phase).** The owner is adding anonymized telemetry to the tug2 servers. This phase defines the trace format the simulator and calibration read (positions at 16 Hz or better, view direction, events) and ingests it when it exists. Behaviour cloning from those traces (an MLMove-sized model, trained on the owner's RTX 4090 with limited access) comes after the scripted policies are calibrated; running any training job needs the owner's approval first, because it is a new workload.

## Calibration and the sim-to-real gap

- The **engine is the referee.** The simulator never passes a map on its own.
- Calibration reruns whenever the simulator, the policies or the builder image change, and on a schedule against a fixed sample of generated maps, so an optimizer can't drift into the simulator's blind spots (the surrogate-exploitation failure).
- Out of scope at first: grenades, suppression, sound, peeking and leaning. Each is added only if the ranking test fails without it.

## Won't do in Phase 4

- GAN or GAIL training; pixel-based policies; a map-generating GAN.
- A new cluster service. The simulator runs as a library and CLI (on the VM, in CI for small cases, and in the existing build service's workers). Puppets run inside the existing round servers.
- GPU training before the owner approves it.
- Art, textures, props and lighting (Phase 5, the old Tier 2).

## CI

Simulator tests run on small fixture maps (Phase 2's fixtures compiled with nav) and finish in seconds; the per-map rank-agreement run on the full corpus is a corpus test (`make corpus-check`), not CI. Every design that adds CI work says which stage runs it and its expected time.

## Order of work

1. Simulator map from BSP and nav (stock and generated), with tests on the fixtures.
2. Simulator core: movement, sight, engagement, checkpoint rules; determinism and speed tests.
3. Policy interface and the scripted policies, in the simulator.
4. Puppet plugin and brain, the same policies in the engine; puppet rounds as a build option.
5. Calibration and the rank-agreement report on the stock maps.
6. Simulator pre-screen in `mapgen generate`.
7. Human-trace format and ingest; behaviour cloning after owner approval of training.
