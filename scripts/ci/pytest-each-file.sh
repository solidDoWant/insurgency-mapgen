#!/usr/bin/env bash
# Plays each test file in a pytest process of its own, one after another, so that a stage peaks at its heaviest
# file and not at that file on top of what the files before it left behind: a single process keeps compiled
# programs, maps and freed but not returned memory from file to file. Compiled programs come from the shared cache.
#
# Usage: scripts/ci/pytest-each-file.sh PYTEST... -- FILE...
#
# Only a run with one worker (`-n 1`) is split; any other runs once with all the files, as before. Every file is
# played even after one failed. The status is 0 when every file passed or had no test to run (5 when none of them
# had one), else that of the last file that did not pass.
set -u

command=()
while [ "$#" -gt 0 ] && [ "$1" != -- ]; do
	command+=("$1")
	shift
done
[ "$#" -gt 0 ] || { echo "usage: pytest-each-file.sh PYTEST... -- FILE..." >&2; exit 2; }
shift

case " ${command[*]} " in
*" -n 1 "*) [ "$#" -gt 1 ] || exec "${command[@]}" "$@" ;;
*) exec "${command[@]}" "$@" ;;
esac

# A stopped stage (its hang guard sends INT) stops here too: pytest ends with a status of its own, after which the
# shell would go on to the next file.
stop=
trap 'stop=130' INT
trap 'stop=143' TERM

status=0
empty=0
done_files=0
exit_file=${MAPGEN_PYTEST_EXIT_FILE:-}
file_exit=$(mktemp)
for file in "$@"; do
	[ -z "$stop" ] || break
	echo "::: pytest-each-file: $file ($((done_files + 1)) of $#)"
	rm -f "$file_exit"
	code=0
	MAPGEN_PYTEST_EXIT_FILE=$file_exit "${command[@]}" "$file" || code=$?
	case $code in
	0) ;;
	5) empty=$((empty + 1)) ;;
	*)
		echo "::: pytest-each-file: $file ended with status $code" >&2
		status=$code
		;;
	esac
	# Only a status of 0 or 1 says that every test of the file ran.
	case $(cat "$file_exit" 2>/dev/null) in
	0 | 1 | 5) ;;
	*) incomplete=1 ;;
	esac
	done_files=$((done_files + 1))
done
rm -f "$file_exit"

if [ -n "$stop" ]; then
	# The files that were not started are in no list of tests: add them, so that the stage names them too.
	for file in "${@:$((done_files + 1))}"; do
		echo "::: pytest-each-file: not run: $file" >&2
		[ -z "${MAPGEN_TEST_PLAN_FILE:-}" ] || echo "$file::not-started" >>"$MAPGEN_TEST_PLAN_FILE"
	done
	exit "$stop"
fi
if [ "$status" -eq 0 ] && [ "$empty" -eq "$#" ]; then status=5; fi
if [ -n "$exit_file" ] && [ -z "${incomplete:-}" ]; then
	echo "$((status == 0 || status == 5 ? status : 1))" >"$exit_file"
fi
exit "$status"
