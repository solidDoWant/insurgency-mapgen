#!/usr/bin/env bash
# Runs pytest under a memory cap, so one heavy local run cannot take the shared
# VM down. Usage: pytest-capped.sh [pytest arguments...]
#
# The cap is 4G; PYTEST_MEMORY_MAX overrides it (a systemd size, for example 2G
# or 6G). Swap is off for the run, the run is niced, and xdist is off. When the
# kernel kills the run for memory (exit status 137, SIGKILL), the script prints
# one line that says so and exits non-zero.
set -uo pipefail

cap=${PYTEST_MEMORY_MAX:-4G}

# `sudo` resets the environment, so name what pytest needs: HOME, PATH and the
# MAPGEN_* variables (corpus location, live-test switch).
env_args=(-E "HOME=$HOME" -E "PATH=$PATH")
while IFS='=' read -r name value; do
	[[ $name == MAPGEN_* ]] && env_args+=(-E "$name=$value")
done < <(env)

sudo -n systemd-run --scope -q -p "MemoryMax=$cap" -p MemorySwapMax=0 \
	--uid="$(id -u)" --gid="$(id -g)" "${env_args[@]}" -- \
	nice -n 19 uv run pytest -p no:xdist "$@"
status=$?

if [[ $status -eq 137 ]]; then
	echo "pytest-capped: the run was killed for memory (cap $cap). Run fewer files or tests (use -k), or ask on the issue." >&2
fi
exit "$status"
