#!/usr/bin/env bash
# `uv sync --locked` for a CI stage, without queueing behind the other stages.
#
# uv takes an exclusive lock on the project directory before it syncs, and it
# keeps the lock file in the temp directory. Stages share one source tree and
# one /tmp, so they all use the same lock file and run their syncs one after
# another, each waiting for the ones before it. Giving each virtualenv its own
# temp directory gives it its own lock file, so the syncs run side by side
# (every stage has its own virtualenv, so they do not touch each other's files).
#
# uv logs "Waiting to acquire exclusive lock" at info level; it stays visible
# in the stage log, so a wait shows up again if the lock files ever collide.
set -eu

venv=${UV_PROJECT_ENVIRONMENT:-.venv}
lock_dir="${venv%/}.uv-tmp"
mkdir -p "$lock_dir"
TMPDIR=$lock_dir RUST_LOG=${RUST_LOG:-uv=info} exec uv sync --locked "$@"
