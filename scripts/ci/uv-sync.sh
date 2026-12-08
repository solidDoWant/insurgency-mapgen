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

# The CI image has no flock(1), so the lock comes from Python's fcntl; the lock
# file stays open (inheritable) across the exec, so it is held until uv exits.
install_lock="$(uv cache dir)/ci-sync.lock"
mkdir -p "$(dirname "$install_lock")"
exec python3 -c '
import fcntl, os, sys
f = open(sys.argv[1], "a")
fcntl.flock(f, fcntl.LOCK_EX)
os.set_inheritable(f.fileno(), True)
os.execvp(sys.argv[2], sys.argv[2:])
' "$install_lock" uv sync --locked "$@"
