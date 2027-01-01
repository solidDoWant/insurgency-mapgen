SHELL = /usr/bin/env bash -o pipefail
.SHELLFLAGS = -euc

# Every Python tool runs from .venv, built by uv from uv.lock (`--locked`
# fails when uv.lock is out of date with pyproject.toml instead of rewriting it).
UV_RUN := uv run --locked
# In CI, the run's prepare command (scripts/ci/prepare.sh) builds one environment for every stage before they
# start; no stage may change it, so they use it as it is and never sync.
ifneq ($(wildcard $(CI_SHARED_DIR)/venv.ready),)
export UV_PROJECT_ENVIRONMENT := $(CI_SHARED_DIR)/venv
export UV_NO_SYNC := 1
endif

# The stock checkpoint maps, space separated. The workshop ladder maps are a training-only role and stay out of
# the corpus ranges.
STOCK_MAP_NAMES = $(shell $(UV_RUN) python -c 'from mapgen.corpus.roles import STOCK_MAPS; print(*STOCK_MAPS)')

# pytest cuts its `FAILED` summary lines to the terminal width; a wide one keeps every node ID whole
# for the master guard, which reads them.
export COLUMNS ?= 400

# pytest worker processes. 4 suits the agents' VM, where agents share the CPUs;
# CI sets 4 for each of its two test stages.
PYTEST_WORKERS ?= 4

# On the agents' VM (where `systemd-run` exists) the local corpus run goes
# through the memory-capped wrapper; elsewhere it is plain pytest.
CAPPED_PYTEST := $(if $(shell command -v systemd-run 2>/dev/null),./scripts/agents/pytest-capped.sh,$(UV_RUN) pytest)

# The phase whose checklist `make scoreboard` scores (docs/acceptance/phase-$(PHASE).md).
PHASE ?= 1

# The corpus maps `make corpus-check` runs on, space-separated (default: all).
# Workers name the maps their change touches; the full run is a phase-end check.
MAPS ?=

# Shell scripts that shellcheck reads: everything under scripts/ and the
# images' entrypoints.
SHELL_SCRIPTS = $$(git ls-files --cached --others --exclude-standard -- 'scripts/*.sh' 'scripts/**/*.sh' 'scripts/agents/sched-status' 'images/*/bin/*' 'trainer/*.sh')

##@ General

.PHONY: help
help: ## Display this help.
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make \033[36m<target>\033[0m\n"} /^[a-zA-Z_0-9-]+:.*?##/ { printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2 } /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) } ' $(MAKEFILE_LIST)

##@ Development

.PHONY: sync
sync: ## Create or update .venv from uv.lock (every target below does this on demand).
	uv sync --locked

.PHONY: precheck
precheck: ## Checks a worker runs before handing back a PR: PR body, docs style, ruff, then model hashes and changed tests (ONLY=fast, ONLY=<names>, FRESH=1).
	./scripts/agents/precheck.py $(if $(BODY),--body $(BODY)) $(if $(ONLY),--only $(ONLY)) $(if $(FRESH),--fresh)

.PHONY: model-hashes
model-hashes: ## Rewrite tests/sim/model_source_hashes.json from the current model versions and sources.
	./scripts/agents/run-capped.sh uv run --locked python scripts/agents/model-hashes.py

.PHONY: fmt
fmt: ## Format Python code and sort imports (ruff).
	ruff format
	ruff check --select I --fix

# Threads of ty: it takes one per core by default, and the agents' VM and the CI pod share their cores. Two check the
# project in about 3 s.
TY_THREADS ?= 2

.PHONY: lint
lint: export TY_MAX_PARALLELISM := $(TY_THREADS)
lint: ## Run every linter and check (ruff lint and format, ty, shellcheck, image references, tracking IDs), then fail if any failed.
	@failed=""; \
	./scripts/ci/timed.sh ruff-check ruff check || failed="$$failed ruff-check"; \
	./scripts/ci/timed.sh ruff-format ruff format --check || failed="$$failed ruff-format"; \
	./scripts/ci/timed.sh ty $(UV_RUN) python scripts/ty.py check || failed="$$failed ty"; \
	./scripts/ci/timed.sh shellcheck shellcheck $(SHELL_SCRIPTS) || failed="$$failed shellcheck"; \
	./scripts/ci/timed.sh check-images ./scripts/check-images.py || failed="$$failed images"; \
	./scripts/ci/timed.sh check-tracking-ids ./scripts/check-tracking-ids.py || failed="$$failed tracking-ids"; \
	./scripts/ci/timed.sh check-game-files ./scripts/check-game-files.py || failed="$$failed game-files"; \
	if [ -n "$$failed" ]; then echo "lint failed:$$failed" >&2; exit 1; fi

# Seconds one unit test may run; the slowest normal test takes 25 s under load.
TEST_TIMEOUT ?= 900

# The tests that compile the JAX simulator loop. CI runs them in their own stage
# (`sim`) so a cold compile cache cannot use up the `unit` stage's time limit.
SIM_TESTS :=
SIM_TESTS += tests/build/test_puppet_brain.py
SIM_TESTS += tests/generate/test_exploit_shadow.py
SIM_TESTS += tests/generate/test_sim_screen.py
SIM_TESTS += tests/sim
# The slowest of them run in three more stages (`sim-slow`, `sim-slow-2` and `sim-slow-3`), in parallel with `sim`,
# so that a loaded CI machine does not push one stage past its limit.
SIM_SLOW_TESTS = $(SIM_SLOW_1_TESTS) $(SIM_SLOW_2_TESTS) $(SIM_SLOW_3_TESTS)
# `sim-slow` runs the first group of slow files, `sim-slow-2` the second and `sim-slow-3` (below) the third.
# Two hand-over tests of the level-0 stages run in `sim-slow-2`, which also holds the
# curriculum command tests, which play their own short runs, so `sim-pipeline`
# (2 workers on push, 12 files) keeps only the whole runs of `test_curriculum_full_runs.py`.
SIM_SLOW_1_TESTS :=
SIM_SLOW_1_TESTS += tests/sim/test_calibrate.py
SIM_SLOW_1_TESTS += tests/sim/test_ppo_guards.py
SIM_SLOW_2_TESTS :=
SIM_SLOW_2_TESTS += tests/sim/test_curriculum_command.py
SIM_SLOW_2_TESTS += tests/sim/test_level1blast.py
SIM_SLOW_2_TESTS += tests/sim/test_order_fire_scores.py
SIM_SLOW_2_TESTS += tests/sim/test_stage_handover_aim.py
SIM_SLOW_2_TESTS += tests/sim/test_stage_handover_sequence.py
SIM_SLOW_3_TESTS :=
SIM_SLOW_3_TESTS += tests/sim/test_calibrate_fit.py
SIM_SLOW_3_TESTS += tests/sim/test_movementstage.py
SIM_SLOW_3_TESTS += tests/sim/test_network_shape.py
# The slow solver property tests run in their own stage (`solve`), in parallel with `unit`.
SOLVE_TESTS := tests/generate/test_solvers.py tests/generate/test_held_territory.py
# Multi-revision generate loop and gate tests also run in the 2-worker `solve` stage to keep `unit` fast.
GENERATE_FLOW_TESTS := tests/generate/test_gate.py tests/generate/test_loop.py
# The whole-pipeline tests, the heaviest level-2 and curriculum tests (they only need spare workers: the stage runs alone, last) and the calibration smoke test run in a master-only stage (`sim-pipeline`).
# The smoke test runs alone in its process, so its peak memory is the peak of its own run.
SMOKE_TESTS := tests/smoke
SIM_PIPELINE_TESTS :=
SIM_PIPELINE_TESTS += tests/sim/test_calibrate_grouped.py
SIM_PIPELINE_TESTS += tests/sim/test_calibrate_loss_terms.py
SIM_PIPELINE_TESTS += tests/sim/test_calibrate_pipeline.py
SIM_PIPELINE_TESTS += tests/sim/test_calibrate_progress.py
SIM_PIPELINE_TESTS += tests/sim/test_confirm.py
SIM_PIPELINE_TESTS += tests/sim/test_curriculum_full_runs.py
SIM_PIPELINE_TESTS += tests/sim/test_evolve.py
SIM_PIPELINE_TESTS += tests/sim/test_fit_noise.py
SIM_PIPELINE_TESTS += tests/sim/test_jax_buckets.py
SIM_PIPELINE_TESTS += tests/sim/test_level2stage.py
SIM_PIPELINE_TESTS += tests/sim/test_suspect_runs.py
SIM_PIPELINE_TESTS += tests/sim/test_xlaflags.py
# Test files a pull request never runs, even when they changed: their whole runs need more memory and time than the
# pull request pod has. `master` runs them in their stage. Keep the list short; each file here is covered by no pull request.
MASTER_ONLY_TESTS := tests/sim/test_curriculum_full_runs.py
# Light tests that sit in a split directory but run in `unit`, so a failure shows on the pull request (the fast lane never runs the `sim` stages).
UNIT_TESTS_IN_SPLIT_DIRS := tests/sim/test_metric_help.py
# Simulator tests now run in `test-unit-fast` (warm JIT, excluding slow_bench/jit),
# compiled smoke tests (`tests/ci/jit_smoke_files.txt`) in `test-sim-jit-smoke`,
# and multi-minute benchmarks (`tests/ci/slow_bench_files.txt`) in `test-slow-bench`.
SPLIT_IGNORE := $(foreach t,$(SIM_TESTS) $(SOLVE_TESTS) $(SMOKE_TESTS),--ignore=$(t))
# The model and training tests that CI does not run for now (tests/paused_model_tests.txt says why). Every stage
# leaves them out: the shards above through tests/ci/sim_groups.py, the hand-kept lists here through `filter-out`,
# the fast lane and the `unit` stage through tests/ci/select_tests.py. `make test-paused-models` runs them.
PAUSED_MODEL_TESTS := $(shell sed -e 's/\#.*//' tests/paused_model_tests.txt)
PAUSED_IGNORE := $(foreach t,$(PAUSED_MODEL_TESTS),--ignore=$(t))
SIM_SLOW_1_RUN := $(filter-out $(PAUSED_MODEL_TESTS),$(SIM_SLOW_1_TESTS))
SIM_SLOW_2_RUN := $(filter-out $(PAUSED_MODEL_TESTS),$(SIM_SLOW_2_TESTS))
SIM_SLOW_3_RUN := $(filter-out $(PAUSED_MODEL_TESTS),$(SIM_SLOW_3_TESTS))
SIM_PIPELINE_RUN := $(filter-out $(PAUSED_MODEL_TESTS),$(SIM_PIPELINE_TESTS))
UNIT_RUN_IN_SPLIT_DIRS := $(filter-out $(PAUSED_MODEL_TESTS),$(UNIT_TESTS_IN_SPLIT_DIRS))
PYTEST_DIST ?= worksteal
PYTEST_ARGS = -n $(PYTEST_WORKERS) --dist $(PYTEST_DIST) --timeout=$(TEST_TIMEOUT) -m "not corpus and not service and not real_run" --durations=40

# A simulator stage with one worker plays each file in a process of its own (scripts/ci/pytest-each-file.sh).
SIM_PYTEST = ./scripts/ci/pytest-each-file.sh $(UV_RUN) pytest $(PYTEST_ARGS) --dist loadgroup

.PHONY: test-py
test-py: ## Run all the unit, property and JAX simulator tests (pytest, corpus and paused tests excluded). Prints the time of each step and the 10 slowest tests.
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) $(PAUSED_IGNORE)

.PHONY: test-unit-py
test-unit-py: ## Like test-py, without the JAX simulator tests (the CI `unit` stage). Also leaves out the solver tests (the `solve` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) $(SPLIT_IGNORE) $(PAUSED_IGNORE) $(UNIT_RUN_IN_SPLIT_DIRS)

# Lightweight JAX-importing non-sim unit tests routed into `sim-unit-a`..`sim-unit-h` so `unit`, `build-unit`, and `ci-tests` never load libxla/jaxlib.
NON_SIM_JAX_UNIT_TESTS := tests/build/test_intent_fields.py tests/build/test_puppet_brain_doors.py tests/build/test_puppet_orders.py tests/build/test_puppet_throw.py tests/report/test_dashboard.py tests/report/test_map3d.py tests/report/test_player_in_browser.py tests/report/test_site.py tests/report/test_sweep_site.py tests/train/test_train_scripts.py
SIM_UNIT_EXTRA_TESTS := $(NON_SIM_JAX_UNIT_TESTS) tests/ci/test_sim_groups.py

.PHONY: test-unit-core
test-unit-core: ## Run core non-simulator, non-build, non-ci unit tests in a single process without JAX.
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest -p no:xdist --timeout=$(TEST_TIMEOUT) -m "not corpus and not service and not real_run and not slow_bench and not jit" --durations=40 --ignore=tests/sim --ignore=tests/build --ignore=tests/ci $(foreach t,$(SOLVE_TESTS) $(GENERATE_FLOW_TESTS) $(NON_SIM_JAX_UNIT_TESTS),--ignore=$(t)) $(PAUSED_IGNORE)

.PHONY: test-build-unit
test-build-unit: ## Run build-service unit tests in a single process without JAX.
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest -p no:xdist --timeout=$(TEST_TIMEOUT) -m "not corpus and not service and not real_run and not slow_bench and not jit" --durations=40 $(foreach t,$(NON_SIM_JAX_UNIT_TESTS),--ignore=$(t)) $(PAUSED_IGNORE) tests/build

.PHONY: test-ci-unit
test-ci-unit: ## Run CI meta-tests in a single process without JAX.
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest -p no:xdist --timeout=$(TEST_TIMEOUT) -m "not corpus and not service and not real_run and not slow_bench and not jit" --durations=40 $(PAUSED_IGNORE) tests/ci

.PHONY: list-sim-unit-a
list-sim-unit-a: ## Print the test files selected for shard 0/8 of sim-unit without syncing the virtualenv.
	@python3 scripts/ci/list_stage_files.py sim-unit --shard 0/8 --extra $(SIM_UNIT_EXTRA_TESTS)

.PHONY: list-sim-unit-b
list-sim-unit-b: ## Print the test files selected for shard 1/8 of sim-unit without syncing the virtualenv.
	@python3 scripts/ci/list_stage_files.py sim-unit --shard 1/8 --extra $(SIM_UNIT_EXTRA_TESTS)

.PHONY: list-sim-unit-c
list-sim-unit-c: ## Print the test files selected for shard 2/8 of sim-unit without syncing the virtualenv.
	@python3 scripts/ci/list_stage_files.py sim-unit --shard 2/8 --extra $(SIM_UNIT_EXTRA_TESTS)

.PHONY: list-sim-unit-d
list-sim-unit-d: ## Print the test files selected for shard 3/8 of sim-unit without syncing the virtualenv.
	@python3 scripts/ci/list_stage_files.py sim-unit --shard 3/8 --extra $(SIM_UNIT_EXTRA_TESTS)

.PHONY: list-sim-unit-e
list-sim-unit-e: ## Print the test files selected for shard 4/8 of sim-unit without syncing the virtualenv.
	@python3 scripts/ci/list_stage_files.py sim-unit --shard 4/8 --extra $(SIM_UNIT_EXTRA_TESTS)

.PHONY: list-sim-unit-f
list-sim-unit-f: ## Print the test files selected for shard 5/8 of sim-unit without syncing the virtualenv.
	@python3 scripts/ci/list_stage_files.py sim-unit --shard 5/8 --extra $(SIM_UNIT_EXTRA_TESTS)

.PHONY: list-sim-unit-g
list-sim-unit-g: ## Print the test files selected for shard 6/8 of sim-unit without syncing the virtualenv.
	@python3 scripts/ci/list_stage_files.py sim-unit --shard 6/8 --extra $(SIM_UNIT_EXTRA_TESTS)

.PHONY: list-sim-unit-h
list-sim-unit-h: ## Print the test files selected for shard 7/8 of sim-unit without syncing the virtualenv.
	@python3 scripts/ci/list_stage_files.py sim-unit --shard 7/8 --extra $(SIM_UNIT_EXTRA_TESTS)

.PHONY: list-sim-jit-smoke-a
list-sim-jit-smoke-a: ## Print the test files selected for shard 0/2 of sim-jit-smoke without syncing the virtualenv.
	@python3 scripts/ci/list_stage_files.py jit-smoke --shard 0/2

.PHONY: list-sim-jit-smoke-b
list-sim-jit-smoke-b: ## Print the test files selected for shard 1/2 of sim-jit-smoke without syncing the virtualenv.
	@python3 scripts/ci/list_stage_files.py jit-smoke --shard 1/2

.PHONY: list-sim-jit-smoke
list-sim-jit-smoke: ## Print the test files selected for sim-jit-smoke without syncing the virtualenv.
	@python3 scripts/ci/list_stage_files.py jit-smoke

.PHONY: test-sim-unit-a
test-sim-unit-a: ## Run shard 0/8 of fast simulator rule tests and lightweight JAX-importing unit tests in a single warm shared-process pytest run.
	@mapfile -t files < <(python3 scripts/ci/list_stage_files.py sim-unit --shard 0/8 --extra $(SIM_UNIT_EXTRA_TESTS)); \
	if [ $${#files[@]} -eq 0 ]; then \
		echo "test-sim-unit-a: no files selected"; \
	else \
		./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh; \
		./scripts/ci/timed.sh pytest env MAPGEN_TEST_EAGER=0 $(UV_RUN) pytest -p no:xdist --timeout=$(TEST_TIMEOUT) -m "not corpus and not service and not real_run and not slow_bench and not jit" --durations=40 $(PAUSED_IGNORE) -- "$${files[@]}"; \
	fi

.PHONY: test-sim-unit-b
test-sim-unit-b: ## Run shard 1/8 of fast simulator rule tests and lightweight JAX-importing unit tests in a single warm shared-process pytest run.
	@mapfile -t files < <(python3 scripts/ci/list_stage_files.py sim-unit --shard 1/8 --extra $(SIM_UNIT_EXTRA_TESTS)); \
	if [ $${#files[@]} -eq 0 ]; then \
		echo "test-sim-unit-b: no files selected"; \
	else \
		./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh; \
		./scripts/ci/timed.sh pytest env MAPGEN_TEST_EAGER=0 $(UV_RUN) pytest -p no:xdist --timeout=$(TEST_TIMEOUT) -m "not corpus and not service and not real_run and not slow_bench and not jit" --durations=40 $(PAUSED_IGNORE) -- "$${files[@]}"; \
	fi

.PHONY: test-sim-unit-c
test-sim-unit-c: ## Run shard 2/8 of fast simulator rule tests and lightweight JAX-importing unit tests in a single warm shared-process pytest run.
	@mapfile -t files < <(python3 scripts/ci/list_stage_files.py sim-unit --shard 2/8 --extra $(SIM_UNIT_EXTRA_TESTS)); \
	if [ $${#files[@]} -eq 0 ]; then \
		echo "test-sim-unit-c: no files selected"; \
	else \
		./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh; \
		./scripts/ci/timed.sh pytest env MAPGEN_TEST_EAGER=0 $(UV_RUN) pytest -p no:xdist --timeout=$(TEST_TIMEOUT) -m "not corpus and not service and not real_run and not slow_bench and not jit" --durations=40 $(PAUSED_IGNORE) -- "$${files[@]}"; \
	fi

.PHONY: test-sim-unit-d
test-sim-unit-d: ## Run shard 3/8 of fast simulator rule tests and lightweight JAX-importing unit tests in a single warm shared-process pytest run.
	@mapfile -t files < <(python3 scripts/ci/list_stage_files.py sim-unit --shard 3/8 --extra $(SIM_UNIT_EXTRA_TESTS)); \
	if [ $${#files[@]} -eq 0 ]; then \
		echo "test-sim-unit-d: no files selected"; \
	else \
		./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh; \
		./scripts/ci/timed.sh pytest env MAPGEN_TEST_EAGER=0 $(UV_RUN) pytest -p no:xdist --timeout=$(TEST_TIMEOUT) -m "not corpus and not service and not real_run and not slow_bench and not jit" --durations=40 $(PAUSED_IGNORE) -- "$${files[@]}"; \
	fi

.PHONY: test-sim-unit-e
test-sim-unit-e: ## Run shard 4/8 of fast simulator rule tests and lightweight JAX-importing unit tests in a single warm shared-process pytest run.
	@mapfile -t files < <(python3 scripts/ci/list_stage_files.py sim-unit --shard 4/8 --extra $(SIM_UNIT_EXTRA_TESTS)); \
	if [ $${#files[@]} -eq 0 ]; then \
		echo "test-sim-unit-e: no files selected"; \
	else \
		./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh; \
		./scripts/ci/timed.sh pytest env MAPGEN_TEST_EAGER=0 $(UV_RUN) pytest -p no:xdist --timeout=$(TEST_TIMEOUT) -m "not corpus and not service and not real_run and not slow_bench and not jit" --durations=40 $(PAUSED_IGNORE) -- "$${files[@]}"; \
	fi

.PHONY: test-sim-unit-f
test-sim-unit-f: ## Run shard 5/8 of fast simulator rule tests and lightweight JAX-importing unit tests in a single warm shared-process pytest run.
	@mapfile -t files < <(python3 scripts/ci/list_stage_files.py sim-unit --shard 5/8 --extra $(SIM_UNIT_EXTRA_TESTS)); \
	if [ $${#files[@]} -eq 0 ]; then \
		echo "test-sim-unit-f: no files selected"; \
	else \
		./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh; \
		./scripts/ci/timed.sh pytest env MAPGEN_TEST_EAGER=0 $(UV_RUN) pytest -p no:xdist --timeout=$(TEST_TIMEOUT) -m "not corpus and not service and not real_run and not slow_bench and not jit" --durations=40 $(PAUSED_IGNORE) -- "$${files[@]}"; \
	fi

.PHONY: test-sim-unit-g
test-sim-unit-g: ## Run shard 6/8 of fast simulator rule tests and lightweight JAX-importing unit tests in a single warm shared-process pytest run.
	@mapfile -t files < <(python3 scripts/ci/list_stage_files.py sim-unit --shard 6/8 --extra $(SIM_UNIT_EXTRA_TESTS)); \
	if [ $${#files[@]} -eq 0 ]; then \
		echo "test-sim-unit-g: no files selected"; \
	else \
		./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh; \
		./scripts/ci/timed.sh pytest env MAPGEN_TEST_EAGER=0 $(UV_RUN) pytest -p no:xdist --timeout=$(TEST_TIMEOUT) -m "not corpus and not service and not real_run and not slow_bench and not jit" --durations=40 $(PAUSED_IGNORE) -- "$${files[@]}"; \
	fi

.PHONY: test-sim-unit-h
test-sim-unit-h: ## Run shard 7/8 of fast simulator rule tests and lightweight JAX-importing unit tests in a single warm shared-process pytest run.
	@mapfile -t files < <(python3 scripts/ci/list_stage_files.py sim-unit --shard 7/8 --extra $(SIM_UNIT_EXTRA_TESTS)); \
	if [ $${#files[@]} -eq 0 ]; then \
		echo "test-sim-unit-h: no files selected"; \
	else \
		./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh; \
		./scripts/ci/timed.sh pytest env MAPGEN_TEST_EAGER=0 $(UV_RUN) pytest -p no:xdist --timeout=$(TEST_TIMEOUT) -m "not corpus and not service and not real_run and not slow_bench and not jit" --durations=40 $(PAUSED_IGNORE) -- "$${files[@]}"; \
	fi

.PHONY: test-sim-unit-fast
test-sim-unit-fast: ## Run all fast simulator rule tests and lightweight JAX-importing unit tests in a single warm shared-process pytest run.
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	@mapfile -t files < <($(UV_RUN) python scripts/ci/list_stage_files.py sim-unit --extra $(SIM_UNIT_EXTRA_TESTS)); \
	./scripts/ci/timed.sh pytest env MAPGEN_TEST_EAGER=0 $(UV_RUN) pytest -p no:xdist --timeout=$(TEST_TIMEOUT) -m "not corpus and not service and not real_run and not slow_bench and not jit" --durations=40 $(PAUSED_IGNORE) -- "$${files[@]}"

.PHONY: test-unit-fast
test-unit-fast: test-unit-core test-build-unit test-ci-unit test-sim-unit-fast ## Run core unit, build-unit, ci-tests, and fast simulator rule tests (local convenience target).

.PHONY: test-unit-eager
test-unit-eager: ## Opt-in eager run (`MAPGEN_TEST_EAGER=1`) of unit and non-jit simulator rule tests.
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest env MAPGEN_TEST_EAGER=1 $(UV_RUN) pytest -p no:xdist --timeout=$(TEST_TIMEOUT) -m "not corpus and not service and not real_run and not slow_bench and not jit" --durations=40 $(foreach t,$(SOLVE_TESTS),--ignore=$(t)) $(PAUSED_IGNORE)

.PHONY: test-sim-jit-smoke-a
test-sim-jit-smoke-a: ## Run shard 0/2 of fast compiled XLA JIT smoke tests (`@pytest.mark.jit`, excluding slow_bench).
	@mapfile -t files < <(python3 scripts/ci/list_stage_files.py jit-smoke --shard 0/2); \
	if [ $${#files[@]} -eq 0 ]; then \
		echo "test-sim-jit-smoke-a: no files selected"; \
	else \
		./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh; \
		./scripts/ci/timed.sh pytest env MAPGEN_TEST_EAGER=0 $(UV_RUN) pytest -p no:xdist --timeout=$(TEST_TIMEOUT) -m "jit and not corpus and not service and not real_run and not slow_bench" --durations=40 $(PAUSED_IGNORE) -- "$${files[@]}" || [ $$? -eq 5 ]; \
	fi

.PHONY: test-sim-jit-smoke-b
test-sim-jit-smoke-b: ## Run shard 1/2 of fast compiled XLA JIT smoke tests (`@pytest.mark.jit`, excluding slow_bench).
	@mapfile -t files < <(python3 scripts/ci/list_stage_files.py jit-smoke --shard 1/2); \
	if [ $${#files[@]} -eq 0 ]; then \
		echo "test-sim-jit-smoke-b: no files selected"; \
	else \
		./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh; \
		./scripts/ci/timed.sh pytest env MAPGEN_TEST_EAGER=0 $(UV_RUN) pytest -p no:xdist --timeout=$(TEST_TIMEOUT) -m "jit and not corpus and not service and not real_run and not slow_bench" --durations=40 $(PAUSED_IGNORE) -- "$${files[@]}" || [ $$? -eq 5 ]; \
	fi

.PHONY: test-sim-jit-smoke
test-sim-jit-smoke: ## Run fast compiled XLA JIT smoke tests (`@pytest.mark.jit`, excluding slow_bench).
	@mapfile -t files < <(python3 scripts/ci/list_stage_files.py jit-smoke); \
	if [ $${#files[@]} -eq 0 ]; then \
		echo "test-sim-jit-smoke: no files selected"; \
	else \
		./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh; \
		./scripts/ci/timed.sh pytest env MAPGEN_TEST_EAGER=0 $(UV_RUN) pytest -p no:xdist --timeout=$(TEST_TIMEOUT) -m "jit and not corpus and not service and not real_run and not slow_bench" --durations=40 $(PAUSED_IGNORE) -- "$${files[@]}" || [ $$? -eq 5 ]; \
	fi

.PHONY: test-slow-bench
test-slow-bench: ## Run multi-minute slow_bench integration, training, exam, calibration, learnability, and degenerate suites (manual/scheduled).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest env MAPGEN_TEST_EAGER=0 $(UV_RUN) pytest -n $(PYTEST_WORKERS) --dist loadgroup --timeout=$(TEST_TIMEOUT) -m "slow_bench and not corpus and not service and not real_run" --durations=40 $(PAUSED_IGNORE)

.PHONY: test-selected-py
test-selected-py: ## Run the given unit test files (TESTS="tests/a tests/b.py"): the pull request fast lane's `unit` stage.
	@[ -n "$(TESTS)" ] || { echo "test-selected-py: set TESTS" >&2; exit 1; }
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	# Exit 5 is "no tests collected": a selected file whose tests are all corpus tests runs nothing here, which is not a failure.
	./scripts/ci/timed.sh pytest ./scripts/ci/pytest-each-file.sh $(UV_RUN) pytest $(PYTEST_ARGS) -- $(TESTS) || [ $$? -eq 5 ]

.PHONY: test-paused-models
test-paused-models: ## Run the model and training tests that CI leaves out for now (tests/paused_model_tests.txt), to fix them before the model work resumes.
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) --dist loadgroup $(PAUSED_MODEL_TESTS)

.PHONY: test-solve-py
test-solve-py: ## Run the slow solver property and generate flow tests (the CI `solve` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) $(SOLVE_TESTS) $(GENERATE_FLOW_TESTS)

.PHONY: perf
perf: ## Time each sim path on a small fixed workload and print the rates (PERF_ARGS="--compare" gates them against perf-baseline.json, as the CI `perf` stage does).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh perf $(UV_RUN) mapgen sim perf $(PERF_ARGS)

# Every script test, in one list: `make test-scripts` runs all of them, and a pull request those that its change reaches
# (script_tests in tests/ci/select_tests.py). tests/ci fails when a scripts/**/*_test.* file is missing here.
SCRIPT_TESTS := scripts/acceptance-scoreboard_test.py
SCRIPT_TESTS += scripts/agents/late_checks_test.py
SCRIPT_TESTS += scripts/agents/master_push_runs_test.py
SCRIPT_TESTS += scripts/agents/master-result_test.py
SCRIPT_TESTS += scripts/agents/master-sim-run_test.py
SCRIPT_TESTS += scripts/agents/master-sim_test.py
SCRIPT_TESTS += scripts/agents/master_sim_guard_test.py
SCRIPT_TESTS += scripts/agents/pytest-capped_test.sh
SCRIPT_TESTS += scripts/agents/pytest-remote-inner_test.sh
SCRIPT_TESTS += scripts/agents/pytest-remote_test.sh
SCRIPT_TESTS += scripts/agents/run-capped_test.sh
SCRIPT_TESTS += scripts/agents/scheduler_test.py
SCRIPT_TESTS += scripts/agents/speed-report_test.py
SCRIPT_TESTS += scripts/agents/time-box_test.py
SCRIPT_TESTS += scripts/agents/wait-ci_test.sh
SCRIPT_TESTS += scripts/agents/wait-deploy_test.sh
SCRIPT_TESTS += scripts/agents/wait-for_test.sh
SCRIPT_TESTS += scripts/check-game-files_test.py
SCRIPT_TESTS += scripts/check-images_test.py
SCRIPT_TESTS += scripts/check-tracking-ids_test.py
SCRIPT_TESTS += scripts/ci/builder-image-tag_test.py
SCRIPT_TESTS += scripts/ci/fast-lane_test.py
SCRIPT_TESTS += scripts/ci/git-fetch-retry_test.py
SCRIPT_TESTS += scripts/ci/harbor-trust_test.py
SCRIPT_TESTS += scripts/ci/image-superseded_test.py
SCRIPT_TESTS += scripts/ci/master-lane_test.py
SCRIPT_TESTS += scripts/ci/memory-gate_test.py
SCRIPT_TESTS += scripts/ci/prepare_test.py
SCRIPT_TESTS += scripts/ci/run-result_test.py
SCRIPT_TESTS += scripts/ci/run-superseded_test.py
SCRIPT_TESTS += scripts/ci/stage-memory_test.py
SCRIPT_TESTS += scripts/ci/test-guard_test.py
SCRIPT_TESTS += scripts/scoreboard_test.py
SCRIPT_TESTS += scripts/ty_test.py

.PHONY: refresh-stage-tables
refresh-stage-tables: ## Balance the simulator stages again: file times, shards and memory plans from the last quick and daily runs ([RUNS=12]; needs kubectl). Commit the result.
	python3 tests/ci/refresh_tables.py --runs $(or $(RUNS),12)

.PHONY: test-scripts
test-scripts: ## Run the tests of the agent, CI and check scripts (the three slow ones in parallel). Prints the time of each; a file that runs past SCRIPT_TEST_TIMEOUT seconds (default 300) fails.
	@./scripts/ci/run-script-tests.sh $(SCRIPT_TESTS)

.PHONY: test
test: test-py test-scripts ## Run the unit and property tests (corpus tests excluded), plus the tests of the agent, CI and check scripts.

.PHONY: corpus-check
corpus-check: ## Run the corpus tests against the official corpus (MAPGEN_CORPUS, default /workspace/corpus; MAPS="a_coop b_coop" for some maps; the default is the 13 stock maps, so name a workshop map with MAPS). Skips with a message when the corpus is missing. Needs MAPGEN_LIVE_TESTS=1 in the environment (agents may set it for this target only).
	@[ "$${MAPGEN_LIVE_TESTS:-}" = 1 ] || { echo "corpus-check: the corpus tests skip unless MAPGEN_LIVE_TESTS=1 is set: run 'MAPGEN_LIVE_TESTS=1 make corpus-check'" >&2; exit 1; }
	MAPGEN_CORPUS_MAPS="$(MAPS)" $(CAPPED_PYTEST) -m corpus --durations=0

.PHONY: dashboard-shots
dashboard-shots: ## Save full-page PNGs of the dashboard at 1920 and 1440 px: make dashboard-shots [RUN=run-folder] [OUT=/tmp/dashboard-shots].
	./scripts/screenshot-dashboard.sh $(RUN) $(OUT)

.PHONY: corpus-ranges
corpus-ranges: ## Rewrite src/mapgen/generate/corpus_ranges.json (the ranges the prompts quote) from the stock maps of the corpus on the VM: runs `mapgen corpus run` into build/corpus-run first. Commit the result.
	$(UV_RUN) mapgen corpus run --out build/corpus-run --maps $(STOCK_MAP_NAMES)
	$(UV_RUN) python -m mapgen.generate.corpus_ranges build/corpus-run/metrics.json

.PHONY: build-check
build-check: ## Run the tests that need the deployed build service (MAPGEN_BUILD_URL, MAPGEN_BUILD_TOKEN) on the VM. They skip with a message when GET /healthz fails. CI never runs them. Needs MAPGEN_LIVE_TESTS=1 in the environment; agents never set it for these tests.
	@[ "$${MAPGEN_LIVE_TESTS:-}" = 1 ] || { echo "build-check: the service tests skip unless MAPGEN_LIVE_TESTS=1 is set. They send real builds to the live service: only the operator sets it" >&2; exit 1; }
	$(UV_RUN) pytest -m service -rs

.PHONY: generate-check
generate-check: ## Run one real `mapgen generate` on the fixed brief in tests/fixtures/real_run/ (real LLM through `claude`, deployed build service) and check the map. VM only; skips with a message without `claude` or the service. CI never runs it. Needs MAPGEN_LIVE_TESTS=1 in the environment; only the operator sets it.
	@[ "$${MAPGEN_LIVE_TESTS:-}" = 1 ] || { echo "generate-check: the real-run tests skip unless MAPGEN_LIVE_TESTS=1 is set. They call the LLM and build on the live service: only the operator sets it" >&2; exit 1; }
	timeout 6h $(UV_RUN) pytest -m real_run -rs

.PHONY: test-guard
test-guard: ## Fail if HEAD deletes, unlists or skips a test named on a `Tests:` line of a checklist since its merge base with BASE (default origin/master; CI passes the PR labels).
	./scripts/ci/test-guard.py --base $(or $(BASE),origin/master)

##@ Acceptance and docs

.PHONY: scoreboard
scoreboard: ## Run every test named on a checklist `Tests:` line (corpus tests too, when the corpus is there and MAPGEN_LIVE_TESTS=1; otherwise their scenarios show `live: not run`) and print the scoreboard for docs/acceptance/phase-$(PHASE).md (written to build/scoreboard/).
	PHASE=$(PHASE) ./scripts/scoreboard.sh

.PHONY: docs-check
docs-check: ## Check the human-facing Markdown: links and anchors (lychee, offline), agent-prose tells, every docs/ page listed in docs/README.md. The plain-English style report is separate (docs-style-report).
	./scripts/docs/check.sh

.PHONY: docs-style-report
docs-style-report: ## Print the plain-English style violations the change adds to human-facing pages since origin/master. Fails if it adds any. FULL=1 also prints whole-page totals (for cleaning up a page).
	./scripts/docs/style_report.sh $(if $(FULL),--full)

##@ Dependencies

.PHONY: update-dependencies
update-dependencies: ## Update the Nix flake inputs and every Python dependency in uv.lock.
	nix flake update
	uv lock --upgrade

.PHONY: clean
clean: ## Remove build output and caches (keeps .venv).
	rm -rf build .pytest_cache .ruff_cache
