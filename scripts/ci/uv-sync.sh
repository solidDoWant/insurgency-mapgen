#!/usr/bin/env bash
# `uv sync --locked` for a CI stage, with the installs of all stages run one at a time.
#
# uv takes an exclusive lock on the project directory before it syncs, and it
# keeps the lock file in the temp directory. Stages share one source tree and
# one /tmp, so they would all use the same lock file; giving each virtualenv
# its own temp directory gives it its own lock file (every stage has its own
# virtualenv, so they do not touch each other's files).
#
# That alone did not make the syncs fast: on a cold uv cache every stage
# downloaded and unpacked the same 131 packages at once, and all of them
# finished after 37 to 54 s, sharing one network link and one disk. So the
# install itself also takes a shared lock (in uv's cache directory): the first
# stage fills the cache at full speed, and the others then find every package
# there and link it in well under a second.
#
# uv logs "Waiting to acquire exclusive lock" at info level; it stays visible
# in the stage log, so a wait shows up again if the lock files ever collide.
set -eu

venv=${UV_PROJECT_ENVIRONMENT:-.venv}
lock_dir="${venv%/}.uv-tmp"
mkdir -p "$lock_dir"
export TMPDIR=$lock_dir RUST_LOG=${RUST_LOG:-uv=info}

# The shared lock covers only the part that fills uv's cache. A stage first tries
# to install the locked packages from the cache alone (`--offline`): when an
# earlier stage has filled the cache this succeeds at once and takes no lock, so
# the stages that start after the fill do not queue. Only a stage that finds
# packages missing takes the lock and syncs online; the stages behind it then
# find the cache full. The build of this repository's own packages never takes
# the lock. The CI image has no flock(1), so the lock comes from Python's fcntl.
# One line reports which path ran and how long the wait and the install took.
install_lock="$(uv cache dir)/ci-sync.lock"
mkdir -p "$(dirname "$install_lock")"
python3 -c '
import fcntl, subprocess, sys, time
lock, cmd = sys.argv[1], sys.argv[2:]
start = time.monotonic()
quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
if subprocess.call([*cmd, "--offline"], **quiet) == 0:
    print(f"uv-sync: cache was full, installed locked packages in {time.monotonic() - start:.1f} s", file=sys.stderr)
    sys.exit(0)
with open(lock, "a") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    got = time.monotonic()
    status = subprocess.call(cmd)
print(f"uv-sync: waited {got - start:.1f} s for the shared lock, filled the cache and installed in {time.monotonic() - got:.1f} s", file=sys.stderr)
sys.exit(status)
' "$install_lock" uv sync --locked --no-install-workspace "$@"
exec uv sync --locked "$@"
