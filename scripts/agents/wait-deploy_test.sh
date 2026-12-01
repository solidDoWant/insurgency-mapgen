#!/usr/bin/env bash
# Tests scripts/agents/wait-deploy.sh against a fake `curl` that answers /healthz
# with the tag in $FAKE_TAG (or fails when it is empty).
set -euo pipefail

script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/wait-deploy.sh"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/bin"
cat >"$work/bin/curl" <<'INNER'
#!/usr/bin/env bash
[[ -n ${FAKE_TAG:-} ]] || exit 22
printf '{"builder_tag": "%s", "status": "ok"}\n' "$FAKE_TAG"
INNER
chmod +x "$work/bin/curl"

# run NAME WANT DEPLOYED SECONDS: expected tag is sha-bbbbbbbbbbbb.
run() {
	local name=$1 want=$2 got=0
	FAKE_TAG=$3 MAPGEN_BUILD_URL=http://x WAIT_DEPLOY_EXPECTED_TAG=sha-bbbbbbbbbbbb WAIT_DEPLOY_INTERVAL=1 \
		PATH="$work/bin:$PATH" "$script" "$4" >"$work/out" 2>&1 || got=$?
	if [[ $got -ne $want ]]; then
		echo "FAIL: $name: exit $got, want $want" >&2
		cat "$work/out" >&2
		exit 1
	fi
}

run "deployed tag matches" 0 sha-bbbbbbbbbbbb 0
run "deployed tag is older" 3 sha-aaaaaaaaaaaa 0
grep -q "older" "$work/out" || { echo "FAIL: older tag not reported" >&2; exit 1; }
run "service does not answer" 3 "" 0
run "still older after a short wait" 3 sha-aaaaaaaaaaaa 2

if MAPGEN_BUILD_URL='' "$script" >/dev/null 2>&1; then status=0; else status=$?; fi
[[ $status -eq 2 ]] || { echo "FAIL: no URL: exit $status, want 2" >&2; exit 1; }

echo "wait-deploy_test: ok"
