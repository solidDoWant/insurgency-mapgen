#!/usr/bin/env bash
# Runs pytest under a memory cap, so one heavy local run cannot take the shared
# VM down. Usage: pytest-capped.sh [pytest arguments...]
#
# A thin wrapper over run-capped.sh (see it for how the cap works). The cap is
# 4G; PYTEST_MEMORY_MAX overrides it (a systemd size, for example 2G or 6G).
# xdist is off. Interactive runs (--pdb) are not supported: use plain
# `uv run pytest` for those.
#
# A run of tests/sim goes to the test runner when one is set up (see
# pytest-remote.sh), and runs here when the runner can't take it.
set -uo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[[ ${PYTEST_REMOTE:-1} == 0 ]] || exec "$here/pytest-remote.sh" "$@"
# A machine that must not run tests has this file. Without it, a lost connection to
# the test runner would move the run here, and that can take the machine down.
if [[ -e ${PYTEST_NEVER_LOCAL_FILE:-$HOME/.config/mapgen/no-local-tests} ]]; then
	echo "pytest-capped: this machine runs no tests (no-local-tests); start the run again when the runner answers." >&2
	exit 75
fi
# Every job has its own TMPDIR, which is deleted with it, so the default of
# tests/conftest.py would start each job with an empty JAX compile cache. All
# local runs share this folder instead. It has no size limit (with one, JAX locks
# the folder on every read); entries not written for three days are deleted.
if [[ -z ${JAX_COMPILATION_CACHE_DIR:-} ]]; then
	export JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax-tests
	mkdir -p "$JAX_COMPILATION_CACHE_DIR"
	find "$JAX_COMPILATION_CACHE_DIR" -type f -mmin +4320 -delete 2>/dev/null
fi
export RUN_CAPPED_NAME=pytest-capped
export RUN_CAPPED_MEMORY_MAX=${PYTEST_MEMORY_MAX:-4G}
exec "$here/run-capped.sh" uv run --locked pytest -p no:xdist "$@"
