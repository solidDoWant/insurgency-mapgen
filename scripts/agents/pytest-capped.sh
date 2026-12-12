#!/usr/bin/env bash
# Runs pytest under a memory cap, so one heavy local run cannot take the shared
# VM down. Usage: pytest-capped.sh [pytest arguments...]
#
# The cap is 4G; PYTEST_MEMORY_MAX overrides it (a systemd size, for example 2G
# or 6G). Swap is off for the run, the run is niced, and xdist is off. When the
# kernel kills any process of the run for memory, the script prints one line
# that says so and exits non-zero. When `sudo -n` does not work (CI, a laptop),
# it warns and runs pytest without a cap.
set -uo pipefail

cap=${PYTEST_MEMORY_MAX:-4G}
pytest_cmd=(uv run --locked pytest -p no:xdist)

if ! sudo -n true 2>/dev/null; then
	echo "pytest-capped: warning: 'sudo -n' does not work here, so there is NO memory cap on this run." >&2
	exec nice -n 19 "${pytest_cmd[@]}" "$@"
fi

# `sudo` empties the environment, so forward all of ours (UV_*, LD_LIBRARY_PATH,
# TMPDIR, JAX_*, ...) as explicit -E arguments. `env -0` keeps values that
# contain newlines in one piece. SUDO_* is sudo's own; skip names that are not
# plain variable names (exported shell functions).
env_args=()
while IFS= read -r -d '' entry; do
	name=${entry%%=*}
	[[ $name =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] && [[ $name != SUDO_* ]] && env_args+=(-E "$entry")
done < <(env -0)

# Runs inside the scope. It reads the scope's own memory.events before the scope
# goes away: oom_kill counts kills of any process in the cgroup, including the
# children of pytest. PYTEST_CAPPED_EVENTS names the file in the shell test.
# shellcheck disable=SC2016 # the script is meant to expand inside the scope
inner='
nice -n 19 "$@"
status=$?
events=${PYTEST_CAPPED_EVENTS:-/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)/memory.events}
kills=$(awk "\$1 == \"oom_kill\" {print \$2}" "$events" 2>/dev/null)
if [ "${kills:-0}" -gt 0 ]; then
	echo "pytest-capped: the run was killed for memory (cap $PYTEST_CAPPED_CAP). Run fewer files or tests (use -k), or ask on the issue." >&2
	[ "$status" -eq 0 ] && status=1
fi
exit "$status"
'

# OOMPolicy=continue: by default systemd stops the whole scope after the first
# kill, taking this wrapper with it before it can report.
exec sudo -n systemd-run --scope -q --unit="pytest-capped-$$" \
	-p "MemoryMax=$cap" -p MemorySwapMax=0 -p OOMPolicy=continue \
	--uid="$(id -u)" --gid="$(id -g)" "${env_args[@]}" -E "PYTEST_CAPPED_CAP=$cap" -- \
	bash -c "$inner" pytest-capped "${pytest_cmd[@]}" "$@"
