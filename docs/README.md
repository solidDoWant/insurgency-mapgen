# insurgency-mapgen documentation

For: anyone who wants to find the right page. You need to know nothing yet.

insurgency-mapgen has four kinds of readers. Each page is for one of them. This page says who the readers are, which pages are theirs, and what each page covers.

## Who reads these docs

| Reader | What they already know | What they need | Pages |
| --- | --- | --- | --- |
| Owner | Insurgency, the cluster, the design doc | How to read a map report, and what each metric means for play | `docs/user/` |
| Operator | The cluster, the images, the game setup | How to rebuild the corpus, compile fixtures, and run bot rounds | `docs/admin/` |
| Developers and agents | Python, this repository | The data model, the metric definitions (generated), and how to add an analyzer | `docs/dev/` |
| Agents | The playbooks | Process. Their pages do not follow the style rules for people. | `docs/agents/`, `.claude/`, `CLAUDE.md` |

The owner also reads the acceptance checklist and the status reports.

Reference tables, such as the metric definitions, are made from the code.

## Where each reader starts

- Owner: [`docs/user/`](user/README.md).
- Operator: [`docs/admin/`](admin/README.md).
- Developers: [`docs/dev/`](dev/README.md). [`SPEC.md`](../SPEC.md) has the full rules of the system.
- Agents: `CLAUDE.md`, then [`docs/agents/`](agents/planner.md).

## The tree

Every page under `docs/` is listed here. `make docs-check` fails when a page is missing from this list.

```
README.md                  The front door: what insurgency-mapgen is and its status.
SPEC.md                    The rules of the system. For developers and agents.

docs/README.md             This page.

docs/user/
  README.md                The pages for the owner: map reports and metrics.
  remote-build.md          `mapgen remote-build`: build a map on the build service and download the result.
  loop.md                  `mapgen loop`: run lint, build, remote build, validate, the stuck-rate gate and the report for a spec.
  brief.md                 `mapgen brief new` and the brief file that starts a generated map.
  generate.md              `mapgen generate`: turn a brief into a checked map, and the records each run writes.
  build-summary.md         The summary.json that every build of the build service writes.

docs/admin/
  README.md                The pages for the operator: the corpus, fixtures and requests from agents.
  build-service-chart.md   The Helm chart of the build service: what CI publishes and what the HelmRelease sets.
  calibration-smoke.md      The calibration smoke test: the command, the budgets and what a pass looks like.
  engine-check-theater.md   Run the engine check with a theater that is installed on the server.
  items.md                  Add a weapon or change the theater: make the item tables with one command.
  trace-ingest.md           The ingest of human traces from the trace bucket: variables, schedule, metrics.
  trainer-restarts.md       Run the trainer unattended: exit codes and restart limits of trainer/run.sh.
  level1-training.md        Level-1 training configuration and the GPU memory check command.

docs/dev/
  README.md                The layout, the commands, the test tiers and how to add an analyzer.
  metrics.md               The metric definitions and the analyzer JSON (made from the code).
  mechanics-ledger.md      One row per game rule the simulator plays: source, value, code, check, owner (made from the code).
  nav-format.md            The Insurgency nav file format, field by field.
  map-spec.md              The map spec reader, the linter and its finding codes.
  validate.md              `mapgen validate`: the checks on a compiled map and their finding codes.
  critics.md               The critics: the finding model, the blocking findings and how they rank.
  build-gateway.md         The HTTP interface of the build service: requests, answers and limits.
  sim-policy.md            The policy interface that the simulator and the puppet players share.
  puppet-protocol.md       The HTTP protocol between the puppet plugin and the brain.
  bullet-penetration.md    The engine's bullet penetration rule and its numbers (read from the server library).
  engine-check.md          The engine check: the golden values, the report and how to change a value.
  sim-core.md              The simulator core: rounds, movement, sight and the result JSON.
  sim-dashboard.md         The static training dashboard page written from a run folder.
  sim-bench.md             The speed benchmark of the simulator.
  sim-rules.md             The engagement model, the checkpoint rules and the game settings they read.
  sim-scripted.md          The scripted attacker and defender policies and the driver that runs them.
  sim-trainer.md           The trainer: run folder, resume and exam files of `mapgen sim train`.
  sim-trainer-level0.md    Level-0 training environment, guns, loadouts, target health, urgency, and scripted shooter.
  sim-trainer-stages.md    Level-0 exam, skill stages, movement, aim, move-and-shoot, positional primitives, and grenades.
  sim-trainer-level1.md    Level-1 league, trainer, configuration, exam, and learned aim on the bullet-damage path.
  sim-trainer-level2.md    Level-2 training environment, exam, and stages.
  sim-trainer-regions.md   Stock map region export checks, light replay records, and watching a run live.
  sim-sweep.md             The sweep space file and the trial runner for per-stage tuning.
  sim-stock-defenders.md   The policy that models the game's stock defender bots for calibration.
  sim-calibrate.md        Calibrating the simulator against engine telemetry and the rank-agreement report.
  sim-evolve.md           Co-evolving the attacker and defender policies: hall of fame and style archive.
  sim-confirm.md          Replaying top strategies in the engine and comparing them with the simulator.
  server-plugins-survey.md The gameplay plugins of the co-op servers: hooks, cvars, rules and numbers.
  human-trace.md          The anonymised human-trace format and how the simulator reads it.
  build-worker.md          The build worker: its activities, retries and how it starts.
  ci-guard.md              The automatic revert of a red master, the retry of infrastructure failures and the report of late engine check failures.
  ci-fast-lane.md          The short CI run of a pull request, and the cache of test results.

docs/acceptance/
  phase-1.md               The owner's checklist for phase 1: measure.
  phase-2.md               The owner's checklist for phase 2: build.
  phase-3.md               The owner's checklist for phase 3: generated greybox maps.
  phase-4.md               The owner's checklist for phase 4.

docs/design/
  phase-2.md               The design for phase 2: the map spec, the VMF and map-script writers, the build service.
  phase-3.md               The design for phase 3: the LLM generation loop, solvers, critics and bot telemetry.
  phase-4.md               The design for phase 4.
  hyperparameter-tuning.md The design for tuning training settings per stage.
  level-0-curriculum.md    The level-0 curriculum: skills, aggregates, exams, references and the pass rule.
  level-1-curriculum.md    The level-1 (skills) curriculum stages: policy, rewards, exams and dashboard fields.
  level-contract.md        The fields that pass between level 2 and level 1, and the loadout and dropped-item fields of level 1.
  level-2-curriculum.md    The level-2 (team commander) curriculum: stages, orders, rewards and exams.
  game-mechanics.md        Every game mechanic that changes a round, its source, and whether the simulator models it.

docs/agents/               Instructions for the agents (not for people).
  planner.md               The planner's playbook.
```

## Rules for writing the pages

- Write one page for one reader. Put each fact on the page for the reader who acts on it, and link to it from other pages.
- Write in plain English. Agents load the `simple-english` skill before they write a page for people.
- Make reference tables, such as the metric definitions, from the code, so that they stay correct.
- `make docs-check` checks the links, this list and the generated pages. It does not count words or score the style.
