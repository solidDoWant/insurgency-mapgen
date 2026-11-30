#!/usr/bin/env bash
# Regenerates the generated reference pages under docs/ (`make docs-check`
# fails when this changes them): the metric definitions, docs/dev/metrics.md,
# made from the analyzer registry.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
uv run --locked python -m mapgen.analyze.reference docs/dev/metrics.md
