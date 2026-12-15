# CI fast lane

A pull request gets a short CI run, the fast lane. A push to `master` runs every stage. No label gives a pull request a full run.

## What a pull request runs

- `lint`, `test-guard` and `docs` always run. So do the tests in `tests/ci`, which check the CI config.
- `unit` runs only the test files that a changed file reaches. `python3 -m tests.ci.select_tests` makes the list. It uses the import graph in `tests/ci/stage_closure.py`: a test file is selected when it imports the changed file, directly or through other modules.
  - A change to `ci.yaml`, `Makefile`, `.tekton/`, `pyproject.toml`, `uv.lock`, `flake.nix` or `flake.lock` selects no test by itself. `lint` and `tests/ci` check it, and `master` runs the rest.
  - A data file selects the test files whose source names it (a fixture folder counts by its folder name). If no test names it, any source file that names it is used. If none does, the Python files in the same directory stand for it.
  - A Markdown page that a test names (for example `docs/design/game-mechanics.md`) counts as a data file of that test, so a change to the page selects it. A page name shared by several folders (`README.md`) counts only when the test also names the folder in quotes. A page that no test names selects nothing.
  - A deleted Python file selects the test files that name its module.
  - Tests that have their own stage (`SIM_TESTS`, `SOLVE_TESTS` and `SMOKE_TESTS` in the `Makefile`) are never in the `unit` selection, except the files in `UNIT_TESTS_IN_SPLIT_DIRS`: they run in `unit` (and not in their split stage), so a failure shows on the pull request.
- Each split stage (`sim`, `sim-2` to `sim-11`, `sim-slow` to `sim-slow-3`, `sim-pipeline`, `solve`) runs only its own test files that changed or that import a changed file themselves (their own `import` lines: not through other modules, not through the package; `python3 -m tests.ci.select_tests --stage STAGE`). A data file selects nothing there. A stage with no such file prints that it was skipped, and does so before the memory gate, so it never waits for memory. In a pull request run the `unit` stage goes first in the memory gate (`MEMORY_GATE_FIRST=unit`). A stage with files runs just those with `make test-selected-py`, one worker at a time (`PYTEST_WORKERS=1` in its pull request command), because each JAX test file is its own process of several hundred MiB. The pull request commands set `MEMORY_POD_LIMIT_MIB=4096`, so the memory gate starts the reached stages together while their planned peaks fit within 80% of the pod. `MEMORY_GATE_PLAN=pull-request` makes the gate plan a stage at its pull request peak (the highest peak of the stage in its last five pull request runs, plus 10%; the table and its date range are in `scripts/ci/memory-gate.sh`), not at its master peak. A stage that is not in the table keeps its master plan. To refresh the table, read the `::: stage-table` lines of the `insurgency-mapgen-pull-request-` runs (VictoriaLogs), take the highest `peak` of each stage's last five lines, write it plus 10% into `pull_request_mib`, and update the date range in the comment above it. `unit` is the exception: its line includes the stages that start beside it, so use the highest `stage-unit=` sample of the memory gate's own log in those runs, plus 10%. The master plans (`expected_mib`) are refreshed the same way from the `insurgency-mapgen-push-` runs: the highest `peak` of each stage's last five lines, rounded up to a multiple of 64 MiB, with no 10% added. Count only the runs made after the last change to the stage's test files. The pull request commands also set `MEMORY_STAGE_BUDGET_MIB=3584`, so a stage that grows past that fails and names the test file that was running. The pull request spends at most about 480 s (`PR_SECONDS`) on these files: changed test files go first, then the files that import a changed file, each costing its measured time from `tests/ci/file_seconds.json`, or 6.5 s per test function (`SECONDS_PER_TEST`) for a file with no measured time. The first file picked from each split stage also costs 45 s (`STAGE_SECONDS`): the stage's container start, venv sync, JAX import and collection, which run one stage after another in the 4 GiB pod. A heavy JAX file costs far more than that estimate, so add it to the table: `python3 -m tests.ci.select_tests --record LOG` merges the "test file times" of a CI log into it (the slower time is kept). Only a changed test file runs when it alone is over the time. Files over that time are listed in the stage log as `left to master`, and `master` runs them. A change to `rehearsal.py` and `curriculum_trainer.py` with one test selects 6 files this way; the through-the-package rule selected 54.
- Then the result cache removes the test files that already passed with the same inputs (below).
- The pytest workers follow the selection: one per 100 tests, from 1 to 4 (`MAX_WORKERS` in `select_tests.py`). A master run sets `MAPGEN_MAX_PYTEST_WORKERS=2` for the `unit` stage, because there all test stages run at the same time in one pod (see the memory comment in `ci.yaml`).
- The `scripts` stage is skipped. The `paths` of the split stages in `ci.yaml` are directory globs (`src/**`, `tests/**`, `packages/**` and the dependency files), so a new test file never changes `ci.yaml`. `trace-package` and `chart` keep their `paths`.
- The engine check gate runs as before, on a change to the puppet plugin.

The pull request pod has 4 GiB of memory and 4 CPUs (`.tekton/pull-request.yaml`). The aim is a peak under 2.5 GiB and under 3 minutes of wall time for a change to one module and its tests. Time is a target, not a gate: a stage stops only at its 1,800 s hang guard, and a single test at 900 s.

## The result cache

`tests/ci/result_cache.py` gives each test file a key: a hash of the files in its import closure, the data files that closure names, and `uv.lock`. A test file whose key already passed cannot give a new result, so it is skipped. `scripts/ci/cached-tests.sh` does this for `unit`:

- The saved keys are files in `$(uv cache dir)/test-results`. The golden cache of the last good `master` run carries that folder.
- A `master` run (`MAPGEN_SAVE_TEST_RESULTS=1`) runs the unit test files with no saved key. If every one passes, it saves their keys. A pull request run reads the keys and never saves.
- The log prints `result cache: N of M test files already passed with the same inputs`. That is the hit rate.
- A page the test names counts as an input too. A test that reads a file without naming it in the source (a path built at run time) is not tracked. Put the file name in the test as a literal.

## Why `master` runs everything

A test that the fast lane skipped can still fail after the merge. The red-master guard reverts such a merge (see [`ci-guard.md`](ci-guard.md)). Workers still run the tests that cover their change on their own machine.

## JAX compile budget

Each stage that runs JAX tests prints the 10 tests with the most JAX compile seconds, after its `jax compiles:` line. Those seconds are wall time, so they grow when the CI node is busy; they are for reading only. Each run also saves the number of programs each test compiled for the first time (cache misses) in `compile-misses/<stage>.json` inside the JAX cache folder, so the golden cache of the last good `master` run carries it. A pull request run sets `MAPGEN_COMPILE_BUDGET_PROGRAMS=10`. It fails the stage when one test compiles more than 10 programs more than in the saved file, and the message names the test. A cache load is not counted, so the result does not depend on which tests ran earlier in the same worker. The count does not change with the CPU load. A test that is not in the saved file passes. The check does nothing when there is no saved file. The run also saves the commit the counts came from (`compile-misses/<stage>.commit`). The check compares only with counts from the base of the branch: when that commit is not the base and a file under `src/`, `tests/` or `packages/`, `pyproject.toml` or `uv.lock` differs between them (or git cannot tell), the counts are stale. The stage then prints `JAX compile budget skipped` with the two commits and does not fail. This happens when `master` has merged JAX changes that its cache run has not saved yet. The code is in `tests/compile_budget.py`.

## Selective master runs

A push to `master` does not run every stage every time. `scripts/ci/master-lane.sh` wraps the test command of `unit`, `solve` and each `sim` stage and decides from the commit count:

- Every 4th commit on master's first-parent line (`MASTER_FULL_EVERY`) runs every stage in full. This is the check that catches a failure a selective run skipped, at most 3 merges later.
- Any other commit has a base: the last full commit, `HEAD~k` with `k` the commit count modulo 4. The stage runs only the test files that reach the files changed since the base (`python3 -m tests.ci.select_tests --master STAGE BASE`). A green selective run still covers every merge since the base.
  - `unit` runs the selected files, as a pull request does.
  - A split stage with no reached test prints that it was skipped and exits 0. A split stage with a reached test runs in full.
  - A stage that ran only some tests, or none, prints `::: fast-lane: selective since <sha>` last. The red-master guard and the stage-time watcher read it ([`ci-guard.md`](ci-guard.md)).
- The stage runs in full when it cannot tell: no full git history, no answer from the GitHub API (no token is needed), or a base commit whose push run is not green (cancelled, failed, or superseded). Then selective runs after it would not prove the merges before it.
- A change to `ci.yaml`, `Makefile`, `uv.lock`, `pyproject.toml`, `flake.nix`, `flake.lock`, any `conftest.py`, `.tekton/`, `scripts/ci/` or `tests/ci/` runs in full.

A docs or dashboard merge therefore runs no JAX stage, unless it changes a page a test names: the push trigger in `.tekton/push.yaml` and the `paths` of the stage that runs the test list those pages, and `tests/ci` checks both lists. `lint`, `docs`, `scripts` and the other stages keep their `paths` rules.
