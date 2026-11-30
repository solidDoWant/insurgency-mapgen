#!/usr/bin/env python3
"""Fail when git tracks a game content file outside tests/fixtures/.

Official game content never enters git. .gitignore keeps these file types out
by default; this check catches a file added with `git add -f` or whose ignore
rule was loosened. tests/fixtures/ holds only files this project wrote.
"""

import pathlib
import subprocess
import sys

GAME_SUFFIXES = (".bsp", ".nav", ".vpk", ".mdl", ".phy", ".vvd", ".vtx", ".vtf", ".vmt")
ALLOWED_PREFIX = "tests/fixtures/"


def find_game_files(paths: list[str]) -> list[str]:
    """Return the sorted tracked paths that are game content files."""
    return sorted(p for p in paths if p.lower().endswith(GAME_SUFFIXES) and not p.startswith(ALLOWED_PREFIX))


def tracked_paths(root: pathlib.Path) -> list[str]:
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], check=True, capture_output=True, text=True).stdout
    return [p for p in out.split("\0") if p]


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    found = find_game_files(tracked_paths(root))
    for path in found:
        print(f"{path}: game content file is tracked; game files never enter git", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
