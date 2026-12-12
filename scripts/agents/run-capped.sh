#!/usr/bin/env bash
# Runs any command under a memory cap, so one heavy local run cannot take the
# shared VM down. Usage: run-capped.sh COMMAND [ARGUMENTS...], for example
# `run-capped.sh uv run --locked python /tmp/bench.py`. pytest-capped.sh calls
# this script for pytest.
#
# The cap is 4G; RUN_CAPPED_MEMORY_MAX (or, for pytest-capped.sh,
# PYTEST_MEMORY_MAX) overrides it (a systemd size, for example 2G or 6G). Swap is
# off for the run and the run is niced. When the kernel kills any process of the
# run for memory, the script prints one line that says so and exits non-zero.
# When `sudo -n` does not work (CI, a laptop), it warns and runs the command
# without a cap. Interactive runs (--pdb, input from a terminal) are not
# supported. RUN_CAPPED_NAME (default run-capped) names the scope and prefixes
# messages.
set -uo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
name=${RUN_CAPPED_NAME:-run-capped}
cap=${RUN_CAPPED_MEMORY_MAX:-4G}
if [[ $# -eq 0 ]]; then
	echo "usage: run-capped.sh COMMAND [ARGUMENTS...]" >&2
	exit 2
fi

if ! sudo -n true 2>/dev/null; then
	echo "$name: warning: 'sudo -n' does not work here, so there is NO memory cap on this run." >&2
	exec nice -n 19 "$@"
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

envfile=$(mktemp "${TMPDIR:-/tmp}/run-capped-env.XXXXXX")
env -0 >"$envfile"

# OOMPolicy=continue: by default systemd stops the whole scope after the first
# kill, taking this wrapper with it before it can report.
# --expand-environment=no: systemd-run would otherwise expand ${...} in the
# command's own arguments (awk '{print $1}', python -c '...${x}...').
sudo -n systemd-run --scope -q --expand-environment=no --unit="$name-$$" \
	-p "MemoryMax=$cap" -p MemorySwapMax=0 -p OOMPolicy=continue \
	--uid="$(id -u)" --gid="$(id -g)" \
	-E "RUN_CAPPED_CAP=$cap" -E "RUN_CAPPED_NAME=$name" -E "RUN_CAPPED_ENVFILE=$envfile" -- \
	bash "$here/run-capped-inner.sh" "$@" &
sudo_pid=$!
[[ -n $pending ]] && kill -TERM "$sudo_pid" 2>/dev/null
wait "$sudo_pid"
status=$?
while kill -0 "$sudo_pid" 2>/dev/null; do
	wait "$sudo_pid"
	status=$?
done
exit "$status"
