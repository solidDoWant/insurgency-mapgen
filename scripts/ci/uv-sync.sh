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
#
# In CI the run's prepare command (scripts/ci/prepare.sh) builds one environment for every stage before
# they start, and the Makefile then sets UV_NO_SYNC=1 and points UV_PROJECT_ENVIRONMENT at it: the stage
# installs nothing.
set -eu

venv=${UV_PROJECT_ENVIRONMENT:-.venv}
if [ "${UV_NO_SYNC:-}" = 1 ] && [ -x "$venv/bin/python" ]; then
  echo "uv-sync: $venv is the run's environment, built once before the stages and read-only here; nothing to install" >&2
  exit 0
fi
lock_dir="${venv%/}.uv-tmp"
mkdir -p "$lock_dir"
export TMPDIR=$lock_dir RUST_LOG=${RUST_LOG:-uv=info}

# The shared lock covers only the packages from the lockfile (the part that fills the
# cache), not the build of this repository's own packages: those take a few
# hundred milliseconds but would queue every stage behind the others' builds.
# The CI image has no flock(1), so the lock comes from Python's fcntl. The wait
# and the install are printed on their own lines, so a log shows which one is slow.
install_lock="$(uv cache dir)/ci-sync.lock"
mkdir -p "$(dirname "$install_lock")"
# The compile caches of every stage live beside uv's cache, so the log names the file system that holds it:
# a tmpfs would count them against the pod's memory.
cache_fs=$(stat -f -c %T "$(uv cache dir)" 2>/dev/null || echo unknown)
echo "uv-sync: cache $(uv cache dir) is on a $cache_fs file system: $(df -Pk "$(uv cache dir)" 2>/dev/null | awk 'NR == 2 { printf "%.1f GiB, %.1f GiB used", $2 / 1048576, $3 / 1048576 }')" >&2
# uv links packages from its cache: hard links only work when the venv is on the same file system.
mkdir -p "$(dirname "$venv")"
echo "uv-sync: link mode ${UV_LINK_MODE:-default}; cache on device $(stat -c %d "$(uv cache dir)" 2>/dev/null || echo unknown), venv folder on device $(stat -c %d "$(dirname "$venv")" 2>/dev/null || echo unknown) ($(stat -f -c %T "$(dirname "$venv")" 2>/dev/null || echo unknown))" >&2
python3 -c '
import fcntl, subprocess, sys, time
start = time.monotonic()
with open(sys.argv[1], "a") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    got = time.monotonic()
    status = subprocess.call(sys.argv[2:])
print(f"uv-sync: waited {got - start:.1f} s for the shared lock, installed locked packages in {time.monotonic() - got:.1f} s", file=sys.stderr)
sys.exit(status)
' "$install_lock" uv sync --locked --no-install-workspace "$@"
exec uv sync --locked "$@"
