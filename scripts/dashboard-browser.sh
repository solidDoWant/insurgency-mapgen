#!/usr/bin/env bash
# Prints the path of the headless Chromium that the dashboard screenshots and
# the browser tests use: nixpkgs' chromium, pinned by flake.lock. The first run
# downloads it; later runs find it in the Nix store. Use it for the tests:
#   MAPGEN_BROWSER="$(scripts/dashboard-browser.sh)" uv run pytest -m browser
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
printf '%s/bin/chromium\n' "$(nix build "$repo#dashboard-browser" --no-link --print-out-paths 2>/dev/null)"
