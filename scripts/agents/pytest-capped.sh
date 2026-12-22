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
export RUN_CAPPED_NAME=pytest-capped
export RUN_CAPPED_MEMORY_MAX=${PYTEST_MEMORY_MAX:-4G}
exec "$here/run-capped.sh" uv run --locked pytest -p no:xdist "$@"
