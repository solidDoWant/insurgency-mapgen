#!/usr/bin/env bash
# Runs the simulator benchmark on the GPU and on the CPU of one machine (WSL2 Ubuntu).
# Usage: scripts/bench-wsl.sh DIR/NAME.simmap.json [ROUNDS]
# The map files (NAME.simmap.json, NAME.simvis.npy, NAME.simray.npy) come from the
# operator: they are derived from game files and are not in the repository.
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "usage: $0 DIR/NAME.simmap.json [ROUNDS]" >&2
    exit 2
fi
map=$1
rounds=${2:-2000}
if [ ! -f "$map" ]; then
    echo "error: $map does not exist. Ask the operator for the simulator map files." >&2
    exit 1
fi

# The repo's uv settings suit the Nix shell. A plain Ubuntu needs uv to fetch Python.
export UV_PYTHON_DOWNLOADS=automatic
export UV_PYTHON_PREFERENCE=managed

cd "$(dirname "${BASH_SOURCE[0]}")/.."
uv sync
uv pip install "jax[cuda12]"

if ! uv run python -c 'import sys, jax; sys.exit(0 if any(d.platform in ("gpu", "cuda") for d in jax.devices()) else 1)'; then
    echo "error: jax.devices() lists no CUDA device. Check that nvidia-smi works in WSL." >&2
    uv run python -c 'import jax; print(jax.devices())' >&2
    exit 1
fi

out=bench-out
mkdir -p "$out"
uv run mapgen sim bench "$map" --backend numpy --rounds "$rounds" --out "$out/numpy.json"
uv run mapgen sim bench "$map" --backend jax-gpu --rounds "$rounds" --sweep-batch --out "$out/jax-gpu.json"
echo "Attach $out/numpy.json and $out/jax-gpu.json."
