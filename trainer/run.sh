#!/usr/bin/env bash
# Usage: run.sh RUN_DIR/config.yaml. The run folder is the folder of the config.
# The device comes from jax.default_backend(). SIGTERM stops with a resumable checkpoint; run again to resume.
set -euo pipefail
config="${1:?usage: run.sh RUN_DIR/config.yaml}"
exec uv run mapgen sim train --config "$config"
