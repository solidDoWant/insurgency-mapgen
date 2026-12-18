#!/usr/bin/env bash
# Regenerates the generated reference pages under docs/ (`make docs-check`
# fails when this changes them): the metric definitions, docs/dev/metrics.md,
# made from the analyzer registry, and the theater values table in
# docs/design/game-mechanics.md, made from src/mapgen/sim/theater_values.json.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
uv run --locked python -m mapgen.analyze.reference docs/dev/metrics.md
uv run --locked python -m mapgen.sim.theater_values docs/design/game-mechanics.md
uv run --locked python -m mapgen.sim.ledger docs/dev/mechanics-ledger.md
