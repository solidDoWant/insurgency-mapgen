# CI fast lane

A pull request gets a short CI run, the fast lane. A push to `master` runs every stage.

## What a pull request runs

- `lint`, `test-guard`, `docs` and the stage-paths guard (`tests/ci`) always run.
- `unit` runs only the test files that import a changed file, directly or through other modules. `python3 -m tests.ci.select_tests` makes the list. It uses the same import graph as the `paths` of the `sim` and `solve` stages (`tests/ci/stage_closure.py`). `unit` runs all its tests when the change can alter any test: `Makefile`, `ci.yaml`, a file under `.tekton/`, `pyproject.toml`, `uv.lock`, `flake.nix`, `flake.lock`, `tests/conftest.py`, a data file under `src/`, `packages/` or `tests/`, or a deleted file.
- `sim`, `sim-2`, `sim-3`, `sim-4`, `sim-slow`, `sim-slow-2`, `solve` and `scripts` are skipped. `trace-package` and `chart` keep their `paths`.
- `sim-pipeline` runs the whole-pipeline simulator tests (`SIM_PIPELINE_TESTS` in the `Makefile`), then the calibration smoke test. It is the last stage (`last: true` in `ci.yaml`): it starts when every other stage has ended and has the cores to itself. A push to `master` runs it, and so does a pull request with the `ci:full` label. Other pull requests skip it.
- The engine check gate runs as before, on a change to the puppet plugin.

The aim is 2 minutes of wall time, with the wait in the queue left out. Time is a target, not a gate: 300 s per stage is what a watcher reports against. A stage stops only at its 1,800 s hang guard, and a single test at 900 s.

## The `ci:full` label

A pull request with the label `ci:full` runs every stage in full, like `master`. Ask for it on a change that the import graph cannot judge: CI config, the simulator core loop, the build service, or a script that the `scripts` stage tests. The planner adds the label, or the worker asks for it in the handoff. Add the label before the run starts, or push again after you add it.

The label runs every test inside the stages that the changed paths select. It does not add the `sim`, `sim-2`, `sim-3`, `sim-4`, `sim-slow`, `sim-slow-2` or `solve` stages when the paths skip them: the `paths` lists in `ci.yaml` decide which stages the shared Pipeline creates, before the label is read. To run those stages, change `ci.yaml` or a file under `.tekton/`; both are in every `paths` list.

`scripts/ci/fast-lane.sh` reads the labels from `TEST_GUARD_PR_LABELS`, or else from `CI_PR_LABELS` (the `ci` task of the shared Pipeline sets that one). The stage containers do not get that variable, so it asks the GitHub API for the open pull request of the commit (a public, read-only call). The checkout can be a merge commit that GitHub does not know (the API answers 422), so it asks for `HEAD`, then for each parent. When it cannot learn the labels, it runs the full stage.

## Why `master` runs everything

A test that the fast lane skipped can still fail after the merge. The red-master guard reverts such a merge (see [`ci-guard.md`](ci-guard.md)). Workers still run the tests that cover their change on their own machine.

## JAX compile budget

Each stage that runs JAX tests prints the 10 tests with the most JAX compile seconds, after its `jax compiles:` line. Those seconds are wall time, so they grow when the CI node is busy; they are for reading only. Each run also saves the number of programs each test compiled (or loaded from the cache) in `compile-counts/<stage>.json` inside the JAX cache folder, so the golden cache of the last good `master` run carries it. A pull request run sets `MAPGEN_COMPILE_BUDGET_PROGRAMS=10`. It fails the stage when one test compiles more than 10 programs more than in the saved file, and the message names the test. The count does not change with the CPU load or with a cache hit. A test that is not in the saved file passes. The check does nothing when there is no saved file. The stage limit of 300 s does not change. The code is in `tests/compile_budget.py`.
