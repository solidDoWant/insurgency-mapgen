#!/usr/bin/env bash
# Installs packages/mapgen-trace alone into a bare Python 3.12 virtualenv and runs its command on the
# version 2 fixture, so the package keeps working without mapgen's simulator stack (JAX, SciPy and the rest).
set -euo pipefail
cd "$(dirname "$0")/../.."

venv=$(mktemp -d)
out=$(mktemp -d)
trap 'rm -rf "$venv" "$out"' EXIT

# pip, not uv, because pip is what other projects install it with (docs/dev/human-trace.md).
python3 -m venv "$venv"
"$venv/bin/pip" install --quiet --disable-pip-version-check ./packages/mapgen-trace
if "$venv/bin/python" -c 'import jax' 2>/dev/null; then
  echo "check-trace-package: JAX is installed beside mapgen-trace; the package must not need it" >&2
  exit 1
fi
if "$venv/bin/python" -c 'import mapgen' 2>/dev/null; then
  echo "check-trace-package: mapgen is installed beside mapgen-trace; the package must stand alone" >&2
  exit 1
fi
fixture=tests/fixtures/human_trace/round_v2.json.gz
"$venv/bin/mapgen-trace" check "$fixture"
"$venv/bin/mapgen-trace" convert "$fixture" "$out/round"
"$venv/bin/mapgen-trace" check "$out/round.trace.parquet"
