#!/usr/bin/env bash
# Runs pytest under a memory cap, so one heavy local run cannot take the shared
# VM down. Usage: pytest-capped.sh [pytest arguments...]
#
# The cap is 4G; PYTEST_MEMORY_MAX overrides it (a systemd size, for example 2G
# or 6G). Swap is off for the run, the run is niced, and xdist is off. When the
# kernel kills any process of the run for memory, the script prints one line
# that says so and exits non-zero. When `sudo -n` does not work (CI, a laptop),
# it warns and runs pytest without a cap. Interactive runs (--pdb, input from a
# terminal) are not supported: use plain `uv run pytest` for those.
set -uo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cap=${PYTEST_MEMORY_MAX:-4G}
pytest_cmd=(uv run --locked pytest -p no:xdist)

if ! sudo -n true 2>/dev/null; then
	echo "pytest-capped: warning: 'sudo -n' does not work here, so there is NO memory cap on this run." >&2
	exec nice -n 19 "${pytest_cmd[@]}" "$@"
fi

# `sudo` empties the environment, so hand ours (UV_*, LD_LIBRARY_PATH, TMPDIR,
# JAX_*, tokens, ...) to the wrapper in a mode-0600 file: command-line arguments
# show in `ps` and in sudo's log, a file does not. `env -0` keeps values that
# contain newlines in one piece. The wrapper deletes the file once it has read
# it; the trap here covers a run that never gets that far.
envfile=
trap 'rm -f "$envfile"' EXIT
# A signal that arrives before sudo has started is remembered and passed on
# once it has; after that the trap passes it on at once. sudo hands TERM to its
# child, the wrapper below.
sudo_pid=
pending=
trap 'pending=TERM; [[ -n $sudo_pid ]] && kill -TERM "$sudo_pid" 2>/dev/null' TERM INT HUP

envfile=$(mktemp "${TMPDIR:-/tmp}/pytest-capped-env.XXXXXX")
env -0 >"$envfile"

# OOMPolicy=continue: by default systemd stops the whole scope after the first
# kill, taking this wrapper with it before it can report.
sudo -n systemd-run --scope -q --unit="pytest-capped-$$" \
	-p "MemoryMax=$cap" -p MemorySwapMax=0 -p OOMPolicy=continue \
	--uid="$(id -u)" --gid="$(id -g)" \
	-E "PYTEST_CAPPED_CAP=$cap" -E "PYTEST_CAPPED_ENVFILE=$envfile" -- \
	bash "$here/pytest-capped-inner.sh" "${pytest_cmd[@]}" "$@" &
sudo_pid=$!
[[ -n $pending ]] && kill -TERM "$sudo_pid" 2>/dev/null
wait "$sudo_pid"
status=$?
while kill -0 "$sudo_pid" 2>/dev/null; do
	wait "$sudo_pid"
	status=$?
done
exit "$status"
