#!/usr/bin/env bash
# Builds the dashboard site from a training run folder and saves full-page PNGs
# of its pages at 1920x1080 and 1440x900, with JavaScript running, so an agent
# can look at them. Pages: the overview (index), the first stage page, the
# checkpoints page and the replay player (two checkpoints in compare mode).
#
# Usage: scripts/screenshot-dashboard.sh [RUN_DIR] [OUT_DIR]
#   RUN_DIR  a training run folder (default: a demo run built into OUT_DIR/run
#            from the synthetic fixture plus several hundred replays)
#   OUT_DIR  default /tmp/dashboard-shots (keep it outside the repository)
# Writes OUT_DIR/{index,stage,checkpoints,player}-{1920,1440}.png and the site
# in OUT_DIR/site. The browser is nixpkgs' chromium, pinned by flake.lock and
# kept out of the dev shell, so the CI image does not carry it.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${2:-/tmp/dashboard-shots}"
run="${1:-}"

mkdir -p "$out"
if [[ -z "$run" ]]; then
  run="$out/run"
  python3 "$repo/scripts/make-dashboard-demo-run.py" "$run"
fi
[[ -d "$run" ]] || { echo "screenshot-dashboard: no run folder $run" >&2; exit 2; }

site="$out/site"
rm -rf "$site"
(cd "$repo" && uv run mapgen sim dashboard "$run" --site --out "$site")

stage="$(cd "$site" && find . -maxdepth 1 -name 'stage-*.html' | sort | head -n 1)"
[[ -n "$stage" ]] || { echo "screenshot-dashboard: the site has no stage page" >&2; exit 1; }
stage="${stage#./}"

browser="$("$repo/scripts/dashboard-browser.sh")"

(cd "$repo" && uv run python scripts/dashboard-shots.py "$browser" "$out" 1920x1080,1440x900 \
  "index=file://$site/index.html" \
  "stage=file://$site/$stage" \
  "checkpoints=file://$site/checkpoints.html" \
  "player=file://$site/player.html?a=4000&b=4500")
