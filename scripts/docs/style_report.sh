#!/usr/bin/env bash
# Prints a Markdown report of the plain-English style violations a change ADDS
# to the human-facing pages (scripts/docs/human_pages.sh) it touches, measured
# by scripts/docs/ste_lint.py on each page before (at the merge base with BASE)
# and after. Exits 1 when any page gains violations. Existing violations are
# never reported: whole-page totals are noise on big pages.
#
# Usage: style_report.sh [--full] [BASE]   (BASE defaults to origin/master)
#   --full  also print each page's whole-file totals (for cleaning up a page;
#           CI does not use it).
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1
full=()
if [[ "${1:-}" == "--full" ]]; then
	full=(--full)
	shift
fi
base="${1:-origin/master}"
mergebase="$(git merge-base "$base" HEAD)" || exit 1
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

mapfile -t pages < <(scripts/docs/human_pages.sh)

echo "## Style report"
echo
echo "Violations this change adds to human-facing pages, from \`scripts/docs/ste_lint.py\`. A page may not gain violations."
echo
found=0
status=0
total_net=0
# Status lines: "M<TAB>path", or "R100<TAB>old<TAB>new" for a rename.
while IFS=$'\t' read -r _ first second; do
	new="${second:-$first}"
	old="$first"
	printf '%s\n' "${pages[@]}" | grep -qxF -- "$new" || continue
	found=1
	echo "### \`$new\`"
	echo
	if git cat-file -e "$mergebase:$old" 2>/dev/null; then
		git show "$mergebase:$old" >"$tmp/old"
	else
		: >"$tmp/old"
	fi
	: >"$tmp/net"
	python3 scripts/docs/style_delta.py "${full[@]}" --net-file "$tmp/net" "$tmp/old" "$new"
	rc=$?
	if [[ "$rc" != 0 && "$rc" != 1 ]]; then
		echo "style_delta.py failed on this page."
		status=1
	else
		page_net="$(cat "$tmp/net")"
		total_net=$((total_net + page_net))
	fi
	echo
done < <(git diff --name-status -M --diff-filter=dAMR "$mergebase" -- '*.md' | grep -v '^D' || true)
if [[ "$found" == 1 ]]; then
	if ((total_net > 0)); then
		echo "Net change across touched human-facing pages: +${total_net} violation(s)."
		status=1
	elif ((total_net < 0)); then
		echo "Net change across touched human-facing pages: ${total_net} violation(s)."
	fi
else
	echo "No human-facing page changed."
fi
exit "$status"
