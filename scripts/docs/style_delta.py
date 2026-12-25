#!/usr/bin/env python3
"""Compares ste_lint.py counts for one page before and after a change.

Usage: style_delta.py [--full] OLD_FILE NEW_FILE

OLD_FILE may be /dev/null for a new page. Prints only the violations the
change added or removed, per rule. Exit status is 1 when the change adds
violations on net, else 0. With --full it also prints the whole-page totals
of NEW_FILE, for someone cleaning up a page.
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ste_lint import lint  # noqa: E402


def counts(path: str) -> dict[str, int]:
    return lint(pathlib.Path(path).read_text(encoding="utf-8"), "descriptive")["violations"]


def delta(old: dict[str, int], new: dict[str, int]) -> dict[str, int]:
    return {name: new[name] - old.get(name, 0) for name in new}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--net-file", help="Write the signed net violation delta to this file.")
    parser.add_argument("old")
    parser.add_argument("new")
    args = parser.parse_args(argv)

    old, new = counts(args.old), counts(args.new)
    diff = delta(old, new)
    net = sum(diff.values())
    if args.net_file:
        pathlib.Path(args.net_file).write_text(f"{net}\n", encoding="utf-8")
    added = sum(v for v in diff.values() if v > 0)
    if net > 0:
        print(f"This change adds {net} violation{'s' if net != 1 else ''}:")
    elif added:
        print(f"This change adds {added} but removes more: net {net}.")
    elif net < 0:
        print(f"This change removes {-net} violation{'s' if net != -1 else ''}.")
    else:
        print("No new violations.")
    for name, change in sorted(diff.items()):
        if change:
            print(f"- {name}: {change:+d}")
    if args.full:
        print()
        print(f"Whole page: {sum(new.values())} violations.")
        for name, count in sorted(new.items()):
            if count:
                print(f"- {name}: {count}")
    return 1 if net > 0 else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
