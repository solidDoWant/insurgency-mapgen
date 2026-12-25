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
# The other simulator files are sharded over the stages `sim` (group 1) and `sim-2` to `sim-101` by tests/ci/sim_groups.py,
# from the seconds in tests/ci/file_seconds.json. Every file under tests/sim lands in exactly one group, so a new file needs no entry here.
SIM_1_TESTS := $(shell python3 tests/ci/sim_groups.py 1)
SIM_2_TESTS := $(shell python3 tests/ci/sim_groups.py 2)
SIM_3_TESTS := $(shell python3 tests/ci/sim_groups.py 3)
SIM_4_TESTS := $(shell python3 tests/ci/sim_groups.py 4)
SIM_5_TESTS := $(shell python3 tests/ci/sim_groups.py 5)
SIM_6_TESTS := $(shell python3 tests/ci/sim_groups.py 6)
SIM_7_TESTS := $(shell python3 tests/ci/sim_groups.py 7)
SIM_8_TESTS := $(shell python3 tests/ci/sim_groups.py 8)
SIM_9_TESTS := $(shell python3 tests/ci/sim_groups.py 9)
SIM_10_TESTS := $(shell python3 tests/ci/sim_groups.py 10)
SIM_11_TESTS := $(shell python3 tests/ci/sim_groups.py 11)
SIM_12_TESTS := $(shell python3 tests/ci/sim_groups.py 12)
SIM_13_TESTS := $(shell python3 tests/ci/sim_groups.py 13)
SIM_14_TESTS := $(shell python3 tests/ci/sim_groups.py 14)
SIM_15_TESTS := $(shell python3 tests/ci/sim_groups.py 15)
SIM_16_TESTS := $(shell python3 tests/ci/sim_groups.py 16)
SIM_17_TESTS := $(shell python3 tests/ci/sim_groups.py 17)
SIM_18_TESTS := $(shell python3 tests/ci/sim_groups.py 18)
SIM_19_TESTS := $(shell python3 tests/ci/sim_groups.py 19)
SIM_20_TESTS := $(shell python3 tests/ci/sim_groups.py 20)
SIM_21_TESTS := $(shell python3 tests/ci/sim_groups.py 21)
SIM_22_TESTS := $(shell python3 tests/ci/sim_groups.py 22)
SIM_23_TESTS := $(shell python3 tests/ci/sim_groups.py 23)
SIM_24_TESTS := $(shell python3 tests/ci/sim_groups.py 24)
SIM_25_TESTS := $(shell python3 tests/ci/sim_groups.py 25)
SIM_26_TESTS := $(shell python3 tests/ci/sim_groups.py 26)
SIM_27_TESTS := $(shell python3 tests/ci/sim_groups.py 27)
SIM_28_TESTS := $(shell python3 tests/ci/sim_groups.py 28)
SIM_29_TESTS := $(shell python3 tests/ci/sim_groups.py 29)
SIM_30_TESTS := $(shell python3 tests/ci/sim_groups.py 30)
SIM_31_TESTS := $(shell python3 tests/ci/sim_groups.py 31)
SIM_32_TESTS := $(shell python3 tests/ci/sim_groups.py 32)
SIM_33_TESTS := $(shell python3 tests/ci/sim_groups.py 33)
SIM_34_TESTS := $(shell python3 tests/ci/sim_groups.py 34)
SIM_35_TESTS := $(shell python3 tests/ci/sim_groups.py 35)
SIM_36_TESTS := $(shell python3 tests/ci/sim_groups.py 36)
SIM_37_TESTS := $(shell python3 tests/ci/sim_groups.py 37)
SIM_38_TESTS := $(shell python3 tests/ci/sim_groups.py 38)
SIM_39_TESTS := $(shell python3 tests/ci/sim_groups.py 39)
SIM_40_TESTS := $(shell python3 tests/ci/sim_groups.py 40)
SIM_41_TESTS := $(shell python3 tests/ci/sim_groups.py 41)
SIM_42_TESTS := $(shell python3 tests/ci/sim_groups.py 42)
SIM_43_TESTS := $(shell python3 tests/ci/sim_groups.py 43)
SIM_44_TESTS := $(shell python3 tests/ci/sim_groups.py 44)
SIM_45_TESTS := $(shell python3 tests/ci/sim_groups.py 45)
SIM_46_TESTS := $(shell python3 tests/ci/sim_groups.py 46)
SIM_47_TESTS := $(shell python3 tests/ci/sim_groups.py 47)
SIM_48_TESTS := $(shell python3 tests/ci/sim_groups.py 48)
SIM_49_TESTS := $(shell python3 tests/ci/sim_groups.py 49)
SIM_50_TESTS := $(shell python3 tests/ci/sim_groups.py 50)
SIM_51_TESTS := $(shell python3 tests/ci/sim_groups.py 51)
SIM_52_TESTS := $(shell python3 tests/ci/sim_groups.py 52)
SIM_53_TESTS := $(shell python3 tests/ci/sim_groups.py 53)
SIM_54_TESTS := $(shell python3 tests/ci/sim_groups.py 54)
SIM_55_TESTS := $(shell python3 tests/ci/sim_groups.py 55)
SIM_56_TESTS := $(shell python3 tests/ci/sim_groups.py 56)
SIM_57_TESTS := $(shell python3 tests/ci/sim_groups.py 57)
SIM_58_TESTS := $(shell python3 tests/ci/sim_groups.py 58)
SIM_59_TESTS := $(shell python3 tests/ci/sim_groups.py 59)
SIM_60_TESTS := $(shell python3 tests/ci/sim_groups.py 60)
SIM_61_TESTS := $(shell python3 tests/ci/sim_groups.py 61)
SIM_62_TESTS := $(shell python3 tests/ci/sim_groups.py 62)
SIM_63_TESTS := $(shell python3 tests/ci/sim_groups.py 63)
SIM_64_TESTS := $(shell python3 tests/ci/sim_groups.py 64)
SIM_65_TESTS := $(shell python3 tests/ci/sim_groups.py 65)
SIM_66_TESTS := $(shell python3 tests/ci/sim_groups.py 66)
SIM_67_TESTS := $(shell python3 tests/ci/sim_groups.py 67)
SIM_68_TESTS := $(shell python3 tests/ci/sim_groups.py 68)
SIM_69_TESTS := $(shell python3 tests/ci/sim_groups.py 69)
SIM_70_TESTS := $(shell python3 tests/ci/sim_groups.py 70)
SIM_71_TESTS := $(shell python3 tests/ci/sim_groups.py 71)
SIM_72_TESTS := $(shell python3 tests/ci/sim_groups.py 72)
SIM_73_TESTS := $(shell python3 tests/ci/sim_groups.py 73)
SIM_74_TESTS := $(shell python3 tests/ci/sim_groups.py 74)
SIM_75_TESTS := $(shell python3 tests/ci/sim_groups.py 75)
SIM_76_TESTS := $(shell python3 tests/ci/sim_groups.py 76)
SIM_77_TESTS := $(shell python3 tests/ci/sim_groups.py 77)
SIM_78_TESTS := $(shell python3 tests/ci/sim_groups.py 78)
SIM_79_TESTS := $(shell python3 tests/ci/sim_groups.py 79)
SIM_80_TESTS := $(shell python3 tests/ci/sim_groups.py 80)
SIM_81_TESTS := $(shell python3 tests/ci/sim_groups.py 81)
SIM_82_TESTS := $(shell python3 tests/ci/sim_groups.py 82)
SIM_83_TESTS := $(shell python3 tests/ci/sim_groups.py 83)
SIM_84_TESTS := $(shell python3 tests/ci/sim_groups.py 84)
SIM_85_TESTS := $(shell python3 tests/ci/sim_groups.py 85)
SIM_86_TESTS := $(shell python3 tests/ci/sim_groups.py 86)
SIM_87_TESTS := $(shell python3 tests/ci/sim_groups.py 87)
SIM_88_TESTS := $(shell python3 tests/ci/sim_groups.py 88)
SIM_89_TESTS := $(shell python3 tests/ci/sim_groups.py 89)
SIM_90_TESTS := $(shell python3 tests/ci/sim_groups.py 90)
SIM_91_TESTS := $(shell python3 tests/ci/sim_groups.py 91)
SIM_92_TESTS := $(shell python3 tests/ci/sim_groups.py 92)
SIM_93_TESTS := $(shell python3 tests/ci/sim_groups.py 93)
SIM_94_TESTS := $(shell python3 tests/ci/sim_groups.py 94)
SIM_95_TESTS := $(shell python3 tests/ci/sim_groups.py 95)
SIM_96_TESTS := $(shell python3 tests/ci/sim_groups.py 96)
SIM_97_TESTS := $(shell python3 tests/ci/sim_groups.py 97)
SIM_98_TESTS := $(shell python3 tests/ci/sim_groups.py 98)
SIM_99_TESTS := $(shell python3 tests/ci/sim_groups.py 99)
SIM_100_TESTS := $(shell python3 tests/ci/sim_groups.py 100)
SIM_101_TESTS := $(shell python3 tests/ci/sim_groups.py 101)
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

.PHONY: test-selected-py
test-selected-py: ## Run the given unit test files (TESTS="tests/a tests/b.py"): the pull request fast lane's `unit` stage.
	@[ -n "$(TESTS)" ] || { echo "test-selected-py: set TESTS" >&2; exit 1; }
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	# Exit 5 is "no tests collected": a selected file whose tests are all corpus tests runs nothing here, which is not a failure.
	./scripts/ci/timed.sh pytest ./scripts/ci/pytest-each-file.sh $(UV_RUN) pytest $(PYTEST_ARGS) -- $(TESTS) || [ $$? -eq 5 ]

.PHONY: test-sim-py
test-sim-py: ## Run the JAX simulator tests except the slowest files (the CI `sim` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_1_TESTS)

.PHONY: test-sim-2-py
test-sim-2-py: ## Run the second half of the JAX simulator test files (the CI `sim-2` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest ./scripts/ci/pytest-each-file.sh $(UV_RUN) pytest $(PYTEST_ARGS) -- $(SIM_2_TESTS)

.PHONY: test-sim-3-py
test-sim-3-py: ## Run the third group of JAX simulator test files (the CI `sim-3` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_3_TESTS)

.PHONY: test-sim-4-py
test-sim-4-py: ## Run the fourth group of JAX simulator test files (the CI `sim-4` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_4_TESTS)

.PHONY: test-sim-5-py
test-sim-5-py: ## Run the fifth group of JAX simulator test files (the CI `sim-5` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_5_TESTS)

.PHONY: test-sim-pipeline-py
test-sim-pipeline-py: ## Run the whole-pipeline JAX simulator tests, then the calibration smoke test (the master-only CI `sim-pipeline` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	# One after the other: beside each other they did not fit the stage's memory limit.
	@status=0; \
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_PIPELINE_RUN) || status=$$?; \
	case $$status in 124 | 130 | 137 | 143) exit $$status ;; esac; \
	./scripts/ci/timed.sh smoke $(UV_RUN) pytest -p no:xdist --timeout=900 -m "not corpus and not service and not real_run" $(SMOKE_TESTS) || status=$$?; \
	exit $$status

.PHONY: test-sim-slow-py
test-sim-slow-py: ## Run the first of the slowest JAX simulator test files (the CI `sim-slow` stage).
	@[ -n "$(SIM_SLOW_1_RUN)" ] || { echo "test-sim-slow-py: every test file of the stage is paused (tests/paused_model_tests.txt); nothing to run"; exit 0; }; \
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh; \
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_SLOW_1_RUN)

.PHONY: test-sim-slow-2-py
test-sim-slow-2-py: ## Run the second of the slowest JAX simulator test files (the CI `sim-slow-2` stage).
	@[ -n "$(SIM_SLOW_2_RUN)" ] || { echo "test-sim-slow-2-py: every test file of the stage is paused (tests/paused_model_tests.txt); nothing to run"; exit 0; }; \
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh; \
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_SLOW_2_RUN)

.PHONY: test-sim-6-py
test-sim-6-py: ## Run the sixth group of JAX simulator test files (the CI `sim-6` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_6_TESTS)

.PHONY: test-sim-7-py
test-sim-7-py: ## Run the seventh group of JAX simulator test files (the CI `sim-7` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_7_TESTS)

.PHONY: test-sim-8-py
test-sim-8-py: ## Run the eighth group of JAX simulator test files (the CI `sim-8` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_8_TESTS)

.PHONY: test-sim-9-py
test-sim-9-py: ## Run the ninth group of JAX simulator test files (the CI `sim-9` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_9_TESTS)

.PHONY: test-sim-11-py
test-sim-11-py: ## Run the files split off `sim` and `sim-10` (the CI `sim-11` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_11_TESTS)

.PHONY: test-sim-12-py
test-sim-12-py: ## Run the twelfth group of JAX simulator test files (the CI `sim-12` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_12_TESTS)

.PHONY: test-sim-13-py
test-sim-13-py: ## Run the thirteenth group of JAX simulator test files (the CI `sim-13` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_13_TESTS)

.PHONY: test-sim-14-py
test-sim-14-py: ## Run the fourteenth group of JAX simulator test files (the CI `sim-14` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_14_TESTS)

.PHONY: test-sim-15-py
test-sim-15-py: ## Run the fifteenth group of JAX simulator test files (the CI `sim-15` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_15_TESTS)

.PHONY: test-sim-16-py
test-sim-16-py: ## Run group 16 of the JAX simulator test files (the CI `sim-16` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_16_TESTS)

.PHONY: test-sim-17-py
test-sim-17-py: ## Run group 17 of the JAX simulator test files (the CI `sim-17` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_17_TESTS)

.PHONY: test-sim-18-py
test-sim-18-py: ## Run group 18 of the JAX simulator test files (the CI `sim-18` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_18_TESTS)

.PHONY: test-sim-19-py
test-sim-19-py: ## Run group 19 of the JAX simulator test files (the CI `sim-19` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_19_TESTS)

.PHONY: test-sim-20-py
test-sim-20-py: ## Run group 20 of the JAX simulator test files (the CI `sim-20` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_20_TESTS)

.PHONY: test-sim-21-py
test-sim-21-py: ## Run group 21 of the JAX simulator test files (the CI `sim-21` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_21_TESTS)

.PHONY: test-sim-22-py
test-sim-22-py: ## Run group 22 of the JAX simulator test files (the CI `sim-22` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_22_TESTS)

.PHONY: test-sim-23-py
test-sim-23-py: ## Run group 23 of the JAX simulator test files (the CI `sim-23` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_23_TESTS)

.PHONY: test-sim-24-py
test-sim-24-py: ## Run group 24 of the JAX simulator test files (the CI `sim-24` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_24_TESTS)

.PHONY: test-sim-25-py
test-sim-25-py: ## Run group 25 of the JAX simulator test files (the CI `sim-25` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_25_TESTS)

.PHONY: test-sim-26-py
test-sim-26-py: ## Run group 26 of the JAX simulator test files (the CI `sim-26` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_26_TESTS)

.PHONY: test-sim-27-py
test-sim-27-py: ## Run group 27 of the JAX simulator test files (the CI `sim-27` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_27_TESTS)

.PHONY: test-sim-28-py
test-sim-28-py: ## Run group 28 of the JAX simulator test files (the CI `sim-28` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_28_TESTS)

.PHONY: test-sim-29-py
test-sim-29-py: ## Run group 29 of the JAX simulator test files (the CI `sim-29` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_29_TESTS)

.PHONY: test-sim-30-py
test-sim-30-py: ## Run group 30 of the JAX simulator test files (the CI `sim-30` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_30_TESTS)

.PHONY: test-sim-31-py
test-sim-31-py: ## Run group 31 of the JAX simulator test files (the CI `sim-31` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_31_TESTS)

.PHONY: test-sim-32-py
test-sim-32-py: ## Run group 32 of the JAX simulator test files (the CI `sim-32` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_32_TESTS)

.PHONY: test-sim-33-py
test-sim-33-py: ## Run group 33 of the JAX simulator test files (the CI `sim-33` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_33_TESTS)

.PHONY: test-sim-34-py
test-sim-34-py: ## Run group 34 of the JAX simulator test files (the CI `sim-34` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_34_TESTS)

.PHONY: test-sim-35-py
test-sim-35-py: ## Run group 35 of the JAX simulator test files (the CI `sim-35` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_35_TESTS)

.PHONY: test-sim-36-py
test-sim-36-py: ## Run group 36 of the JAX simulator test files (the CI `sim-36` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_36_TESTS)

.PHONY: test-sim-37-py
test-sim-37-py: ## Run group 37 of the JAX simulator test files (the CI `sim-37` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_37_TESTS)

.PHONY: test-sim-38-py
test-sim-38-py: ## Run group 38 of the JAX simulator test files (the CI `sim-38` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_38_TESTS)

.PHONY: test-sim-39-py
test-sim-39-py: ## Run group 39 of the JAX simulator test files (the CI `sim-39` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_39_TESTS)

.PHONY: test-sim-40-py
test-sim-40-py: ## Run group 40 of the JAX simulator test files (the CI `sim-40` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_40_TESTS)

.PHONY: test-sim-41-py
test-sim-41-py: ## Run group 41 of the JAX simulator test files (the CI `sim-41` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_41_TESTS)

.PHONY: test-sim-42-py
test-sim-42-py: ## Run group 42 of the JAX simulator test files (the CI `sim-42` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_42_TESTS)

.PHONY: test-sim-43-py
test-sim-43-py: ## Run group 43 of the JAX simulator test files (the CI `sim-43` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_43_TESTS)

.PHONY: test-sim-44-py
test-sim-44-py: ## Run group 44 of the JAX simulator test files (the CI `sim-44` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_44_TESTS)

.PHONY: test-sim-45-py
test-sim-45-py: ## Run group 45 of the JAX simulator test files (the CI `sim-45` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_45_TESTS)

.PHONY: test-sim-46-py
test-sim-46-py: ## Run group 46 of the JAX simulator test files (the CI `sim-46` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_46_TESTS)

.PHONY: test-sim-47-py
test-sim-47-py: ## Run group 47 of the JAX simulator test files (the CI `sim-47` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_47_TESTS)

.PHONY: test-sim-48-py
test-sim-48-py: ## Run group 48 of the JAX simulator test files (the CI `sim-48` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_48_TESTS)

.PHONY: test-sim-49-py
test-sim-49-py: ## Run group 49 of the JAX simulator test files (the CI `sim-49` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_49_TESTS)

.PHONY: test-sim-50-py
test-sim-50-py: ## Run group 50 of the JAX simulator test files (the CI `sim-50` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_50_TESTS)

.PHONY: test-sim-51-py
test-sim-51-py: ## Run group 51 of the JAX simulator test files (the CI `sim-51` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_51_TESTS)

.PHONY: test-sim-52-py
test-sim-52-py: ## Run group 52 of the JAX simulator test files (the CI `sim-52` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_52_TESTS)

.PHONY: test-sim-53-py
test-sim-53-py: ## Run group 53 of the JAX simulator test files (the CI `sim-53` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_53_TESTS)

.PHONY: test-sim-54-py
test-sim-54-py: ## Run group 54 of the JAX simulator test files (the CI `sim-54` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_54_TESTS)

.PHONY: test-sim-55-py
test-sim-55-py: ## Run group 55 of the JAX simulator test files (the CI `sim-55` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_55_TESTS)

.PHONY: test-sim-56-py
test-sim-56-py: ## Run group 56 of the JAX simulator test files (the CI `sim-56` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_56_TESTS)

.PHONY: test-sim-57-py
test-sim-57-py: ## Run group 57 of the JAX simulator test files (the CI `sim-57` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_57_TESTS)

.PHONY: test-sim-58-py
test-sim-58-py: ## Run group 58 of the JAX simulator test files (the CI `sim-58` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_58_TESTS)

.PHONY: test-sim-59-py
test-sim-59-py: ## Run group 59 of the JAX simulator test files (the CI `sim-59` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_59_TESTS)

.PHONY: test-sim-60-py
test-sim-60-py: ## Run group 60 of the JAX simulator test files (the CI `sim-60` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_60_TESTS)

.PHONY: test-sim-61-py
test-sim-61-py: ## Run group 61 of the JAX simulator test files (the CI `sim-61` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_61_TESTS)

.PHONY: test-sim-62-py
test-sim-62-py: ## Run group 62 of the JAX simulator test files (the CI `sim-62` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_62_TESTS)

.PHONY: test-sim-63-py
test-sim-63-py: ## Run group 63 of the JAX simulator test files (the CI `sim-63` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_63_TESTS)

.PHONY: test-sim-64-py
test-sim-64-py: ## Run group 64 of the JAX simulator test files (the CI `sim-64` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_64_TESTS)

.PHONY: test-sim-65-py
test-sim-65-py: ## Run group 65 of the JAX simulator test files (the CI `sim-65` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_65_TESTS)

.PHONY: test-sim-66-py
test-sim-66-py: ## Run group 66 of the JAX simulator test files (the CI `sim-66` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_66_TESTS)

.PHONY: test-sim-67-py
test-sim-67-py: ## Run group 67 of the JAX simulator test files (the CI `sim-67` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_67_TESTS)

.PHONY: test-sim-68-py
test-sim-68-py: ## Run group 68 of the JAX simulator test files (the CI `sim-68` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_68_TESTS)

.PHONY: test-sim-69-py
test-sim-69-py: ## Run group 69 of the JAX simulator test files (the CI `sim-69` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_69_TESTS)

.PHONY: test-sim-70-py
test-sim-70-py: ## Run group 70 of the JAX simulator test files (the CI `sim-70` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_70_TESTS)

.PHONY: test-sim-71-py
test-sim-71-py: ## Run group 71 of the JAX simulator test files (the CI `sim-71` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_71_TESTS)

.PHONY: test-sim-72-py
test-sim-72-py: ## Run group 72 of the JAX simulator test files (the CI `sim-72` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_72_TESTS)

.PHONY: test-sim-73-py
test-sim-73-py: ## Run group 73 of the JAX simulator test files (the CI `sim-88` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_73_TESTS)

.PHONY: test-sim-74-py
test-sim-74-py: ## Run group 74 of the JAX simulator test files (the CI `sim-74` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_74_TESTS)

.PHONY: test-sim-75-py
test-sim-75-py: ## Run group 75 of the JAX simulator test files (the CI `sim-75` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_75_TESTS)

.PHONY: test-sim-76-py
test-sim-76-py: ## Run group 76 of the JAX simulator test files (the CI `sim-76` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_76_TESTS)

.PHONY: test-sim-77-py
test-sim-77-py: ## Run group 77 of the JAX simulator test files (the CI `sim-77` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_77_TESTS)

.PHONY: test-sim-78-py
test-sim-78-py: ## Run group 78 of the JAX simulator test files (the CI `sim-78` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_78_TESTS)

.PHONY: test-sim-79-py
test-sim-79-py: ## Run group 79 of the JAX simulator test files (the CI `sim-79` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_79_TESTS)

.PHONY: test-sim-80-py
test-sim-80-py: ## Run group 80 of the JAX simulator test files (the CI `sim-80` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_80_TESTS)

.PHONY: test-sim-81-py
test-sim-81-py: ## Run group 81 of the JAX simulator test files (the CI `sim-81` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_81_TESTS)

.PHONY: test-sim-82-py
test-sim-82-py: ## Run group 82 of the JAX simulator test files (the CI `sim-82` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_82_TESTS)

.PHONY: test-sim-83-py
test-sim-83-py: ## Run group 83 of the JAX simulator test files (the CI `sim-83` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_83_TESTS)

.PHONY: test-sim-84-py
test-sim-84-py: ## Run group 84 of the JAX simulator test files (the CI `sim-84` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_84_TESTS)

.PHONY: test-sim-85-py
test-sim-85-py: ## Run group 85 of the JAX simulator test files (the CI `sim-85` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_85_TESTS)

.PHONY: test-sim-86-py
test-sim-86-py: ## Run group 86 of the JAX simulator test files (the CI `sim-86` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_86_TESTS)

.PHONY: test-sim-87-py
test-sim-87-py: ## Run group 87 of the JAX simulator test files (the CI `sim-87` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_87_TESTS)

.PHONY: test-sim-88-py
test-sim-88-py: ## Run group 88 of the JAX simulator test files (the CI `sim-88` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_88_TESTS)

.PHONY: test-sim-89-py
test-sim-89-py: ## Run group 89 of the JAX simulator test files (the CI `sim-89` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_89_TESTS)

.PHONY: test-sim-90-py
test-sim-90-py: ## Run group 90 of the JAX simulator test files (the CI `sim-90` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_90_TESTS)

.PHONY: test-sim-91-py
test-sim-91-py: ## Run group 91 of the JAX simulator test files (the CI `sim-91` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_91_TESTS)

.PHONY: test-sim-92-py
test-sim-92-py: ## Run group 92 of the JAX simulator test files (the CI `sim-92` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_92_TESTS)

.PHONY: test-sim-93-py
test-sim-93-py: ## Run group 93 of the JAX simulator test files (the CI `sim-93` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_93_TESTS)

.PHONY: test-sim-94-py
test-sim-94-py: ## Run group 94 of the JAX simulator test files (the CI `sim-94` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_94_TESTS)

.PHONY: test-sim-95-py
test-sim-95-py: ## Run group 95 of the JAX simulator test files (the CI `sim-95` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_95_TESTS)

.PHONY: test-sim-96-py
test-sim-96-py: ## Run group 96 of the JAX simulator test files (the CI `sim-96` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_96_TESTS)

.PHONY: test-sim-97-py
test-sim-97-py: ## Run group 97 of the JAX simulator test files (the CI `sim-97` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_97_TESTS)

.PHONY: test-sim-98-py
test-sim-98-py: ## Run group 98 of the JAX simulator test files (the CI `sim-98` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_98_TESTS)

.PHONY: test-sim-99-py
test-sim-99-py: ## Run group 99 of the JAX simulator test files (the CI `sim-99` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_99_TESTS)

.PHONY: test-sim-100-py
test-sim-100-py: ## Run group 100 of the JAX simulator test files (the CI `sim-100` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_100_TESTS)

.PHONY: test-sim-101-py
test-sim-101-py: ## Run group 101 of the JAX simulator test files (the CI `sim-101` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_101_TESTS)

.PHONY: test-sim-10-py
test-sim-10-py: ## Run the level exams split off the pipeline tests (the CI `sim-10` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_10_TESTS)

.PHONY: test-sim-slow-3-py
test-sim-slow-3-py: ## Run the third of the slowest JAX simulator test files (the CI `sim-slow-3` stage).
	@[ -n "$(SIM_SLOW_3_RUN)" ] || { echo "test-sim-slow-3-py: every test file of the stage is paused (tests/paused_model_tests.txt); nothing to run"; exit 0; }; \
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh; \
	./scripts/ci/timed.sh pytest $(SIM_PYTEST) -- $(SIM_SLOW_3_RUN)

.PHONY: test-paused-models
test-paused-models: ## Run the model and training tests that CI leaves out for now (tests/paused_model_tests.txt), to fix them before the model work resumes.
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) --dist loadgroup $(PAUSED_MODEL_TESTS)

.PHONY: test-solve-py
test-solve-py: ## Run only the slow solver property tests (the CI `solve` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) $(SOLVE_TESTS)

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
