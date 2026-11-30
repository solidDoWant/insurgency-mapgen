#!/usr/bin/env bash
# Regenerates the generated reference pages under docs/ (`make docs-check`
# fails when this changes them). None exist yet. The first will be the metric
# definitions, docs/dev/metrics.md, generated from the analyzers' code: add
# its generator here, run through uv (`uv run --locked python -m ...`).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
