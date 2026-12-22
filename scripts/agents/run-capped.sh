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
# without a cap. Every run's scope sits in one shared slice (RUN_CAPPED_SLICE,
# default mapgen-capped.slice) whose MemoryMax (RUN_CAPPED_SLICE_MAX, default 10G
# of the VM's 16G; the agents, lint and the rest of the VM need about 5G) is set
# at each start, so all capped runs together fit the VM and a full slice kills a process inside the slice, never the sessions or the
# scheduler. A cap above that budget is refused.
#
# At most RUN_CAPPED_SLOTS runs (default 4) go at once, so that they fit the budget:
# 99 of 100 runs peak below 2.5G. The others wait their turn, first come,
# first served (run-queue.sh). A capped run inside a capped run uses its parent's
# slot. RUN_CAPPED_TIMEOUT (for example 15m) stops the command after that time;
# the wait in the queue does not count, as it would with `timeout` around this script.
#
# Interactive runs (--pdb, input from a terminal) are not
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
	exec nice -n 19 ${RUN_CAPPED_TIMEOUT:+timeout -k 10 "$RUN_CAPPED_TIMEOUT"} "$@"
fi

# Start and end of the run, its wait included, for time-box.py.
times=${MAPGEN_RUN_TIMES:-/dev/null}
began=$(date +%s)
echo "$$ $began" >>"$times"
trap 'echo "$$ $began $(date +%s)" >>"$times"' EXIT

budget=${RUN_CAPPED_SLICE_MAX:-10G}
slice=${RUN_CAPPED_SLICE:-mapgen-capped.slice}
cap_bytes=$(numfmt --from=iec "$cap" 2>/dev/null)
budget_bytes=$(numfmt --from=iec "$budget" 2>/dev/null)
if [[ -z $cap_bytes || -z $budget_bytes ]]; then
	echo "$name: cannot read the size '$cap' (cap) or '$budget' (slice budget); use a size such as 2G." >&2
	exit 2
fi
if ((cap_bytes > budget_bytes)); then
	echo "$name: a cap of $cap is above the shared budget of $budget for all capped runs; use $budget or less." >&2
	exit 2
fi

# shellcheck source=scripts/agents/run-queue.sh
source "$here/run-queue.sh"
queue=${RUN_CAPPED_QUEUE:-/tmp/mapgen-run-queue}
exec {run_queue_fd}</dev/null
if [[ -z ${RUN_CAPPED_SLOT_HELD:-} ]]; then
	if ! mkdir -p "$queue" || ! run_queue_enter "$queue" "${RUN_CAPPED_SLOTS:-4}" "$name" "$*"; then
		echo "$name: warning: cannot use the run queue in $queue; starting without it." >&2
	fi
	export RUN_CAPPED_SLOT_HELD=1
fi

if ! sudo -n systemctl start "$slice" || ! sudo -n systemctl set-property --runtime "$slice" "MemoryMax=$budget" MemorySwapMax=0; then
	echo "$name: could not set up the shared memory slice $slice." >&2
	exit 1
fi

# `sudo` empties the environment, so hand ours (UV_*, LD_LIBRARY_PATH, TMPDIR,
# JAX_*, tokens, ...) to the wrapper in a mode-0600 file: command-line arguments
# show in `ps` and in sudo's log, a file does not. `env -0` keeps values that
# contain newlines in one piece. The wrapper deletes the file once it has read
# it; the trap here covers a run that never gets that far.
envfile=
trap 'rm -f "$envfile"; echo "$$ $began $(date +%s)" >>"$times"' EXIT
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
sudo -n systemd-run --scope -q --expand-environment=no --slice="$slice" --unit="$name-$$" \
	-p "MemoryMax=$cap" -p MemorySwapMax=0 -p OOMPolicy=continue \
	--uid="$(id -u)" --gid="$(id -g)" \
	-E "RUN_CAPPED_CAP=$cap" -E "RUN_CAPPED_BUDGET=$budget" -E "RUN_CAPPED_NAME=$name" -E "RUN_CAPPED_ENVFILE=$envfile" -- \
	bash "$here/run-capped-inner.sh" "$@" {run_queue_fd}>&- &
sudo_pid=$!
[[ -n $pending ]] && kill -TERM "$sudo_pid" 2>/dev/null
wait "$sudo_pid"
status=$?
while kill -0 "$sudo_pid" 2>/dev/null; do
	wait "$sudo_pid"
	status=$?
done
exit "$status"
