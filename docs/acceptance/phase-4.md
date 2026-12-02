# Phase 4 acceptance checklist: playtest model

**Draft, pending owner approval.** Agents never add to it. The design is `docs/design/phase-4.md`.

Each automated scenario lists its tests on its `Tests:` line, as pytest node IDs (see `scripts/acceptance-scoreboard.py`). An empty `Tests:` line means the scenario is not passing yet. Scenarios that need the corpus, the build service or an LLM pass only on the agents' VM; CI shows them `not run`.

**(O)** marks scenarios the operator verifies on the cluster or in the game. They have no tests and are left out of the count.

**Simulator map**

1. From a compiled fixture map's `.bsp` and `.nav`, the simulator map lists every nav area with its connections, walking costs and visibility, and every stage's spawn zones, spawn points and objective, resolved to nav areas; the same input gives a byte-identical file.
   Tests: `tests/sim/test_map.py::test_every_stage_resolves_spawns_and_objective_to_nav_areas`, `tests/sim/test_map.py::test_every_nav_area_is_listed_with_connections_costs_and_visibility`, `tests/sim/test_map.py::test_same_input_twice_writes_identical_bytes`
2. For every stock corpus map, the simulator map builds without errors, every objective and every enabled spawn zone resolves to connected nav areas, and line of sight from BSP rays agrees with the nav's area visibility on a fixed sample of area pairs.
   Tests:

**Simulator core**

3. The same map, policies and seed give byte-identical round results; different seeds give different rounds.
   Tests:
4. Movement follows the nav graph at the game's speeds: an agent's time between two areas matches the path length over its speed within 5%, and no agent ever stands outside a nav area.
   Tests:
5. Checkpoint rules: a capture completes in the game's capture time for the number of attackers in the zone, a cache stage completes when the cache is destroyed, stages advance and spawns move, counterattacks and waves follow the configured settings, and the round ends on the final objective or the time limit.
   Tests:
6. A batch of 1,000 rounds of 15 game minutes on a stock map runs in under 60 seconds on the VM.
   Tests:

**Policies**

7. The scripted policies run through the shared policy interface in the simulator: on every stock map attackers spread across at least two of a stage's routes and take the first objective in a share of rounds, and defenders hold near the objective.
   Tests:

**Puppet players**

8. A round server with `puppets: N` creates N puppet players that move, aim and fire under the brain's commands, and their positions come back in telemetry like any player's.
   Tests:
9. The same scripted policy drives a puppet in the engine and an agent in the simulator from the same observations to the same commands (a recorded observation stream replays to identical commands).
   Tests:
10. **(O)** On a stock map, puppet attackers take the first objective in a real round on the build service.

**Calibration**

11. `mapgen sim calibrate` fits the engagement model and policy parameters to engine telemetry and writes a report with, per map, the EMD between engine and simulator distributions of occupancy, kill locations, lifetimes, time per objective and stuck episodes.
    Tests:
12. **Phase gate (ranking):** on the stock corpus maps, the simulator's ranking agrees with the engine's (puppet rounds) on attackers' objectives per round and time per objective, Kendall τ ≥ 0.6, recorded in the calibration report.
    Tests:
13. **(O)** The operator reviews the calibration report: no metric's EMD on a stock map is worse than the spread between two engine runs of the same map by more than the margin the report states.

**Generator**

14. `mapgen generate --sim` scores each revision in the simulator first and sends only maps that pass the simulator's thresholds to the engine; the run records both verdicts.
    Tests:
15. **(O)** Over 20 generated maps, the simulator's pass/fail agrees with the engine gate's on at least 16.

**Human traces**

16. The trace format (positions at 16 Hz or better, view direction, events) is documented, and a recorded fixture trace loads into the same occupancy, kill-location and lifetime distributions the calibration compares.
    Tests:
