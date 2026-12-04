#!/usr/bin/env python3
"""Fail when git tracks game content: a game file, a program library or a disassembly listing.

Official game content never enters git, and the repository is public.
.gitignore keeps the game file types out by default; this check catches a file
added with `git add -f` or whose ignore rule was loosened. tests/fixtures/
holds only files this project wrote.

Agents read the game's server and client libraries for static analysis, so the
check also reads every tracked file: an ELF or PE binary (the libraries
themselves) fails anywhere, and so does a text file holding a disassembly
listing. Issues, PRs and code may quote offsets, symbol names, sizes and a few
instructions, so a listing counts only from LISTING_LINES lines up.
"""

import pathlib
import re
import subprocess
import sys

GAME_SUFFIXES = (".bsp", ".nav", ".vpk", ".mdl", ".phy", ".vvd", ".vtx", ".vtf", ".vmt")
ALLOWED_PREFIX = "tests/fixtures/"

# A file with this many disassembly-like lines is a listing, not a quote.
LISTING_LINES = 20
# objdump's `  690fb0:\tpush %ebp` and radare2's `0x00690fb0      55  push ebp`.
# Four or more hex digits keeps small numbered lists and dict literals out.
_LISTING_LINE = re.compile(rb"^[ \t]*(?:(?:0x)?[0-9a-f]{4,}:\s|0x[0-9a-f]{8}\s)", re.MULTILINE)


def find_game_files(paths: list[str]) -> list[str]:
    """Return the sorted tracked paths that are game content files."""
    return sorted(p for p in paths if p.lower().endswith(GAME_SUFFIXES) and not p.startswith(ALLOWED_PREFIX))


def _is_pe(data: bytes) -> bool:
    if data[:2] != b"MZ" or len(data) < 0x40:
        return False
    header = int.from_bytes(data[0x3C:0x40], "little")
    return data[header : header + 4] == b"PE\0\0"


def content_problem(data: bytes) -> str | None:
    """Say why a file's bytes may not be tracked, or None when they may."""
    if data[:4] == b"\x7fELF":
        return "ELF binary"
    if _is_pe(data):
        return "PE binary"
    lines = len(_LISTING_LINE.findall(data))
    if lines >= LISTING_LINES:
        return f"disassembly listing ({lines} address lines)"
    return None


def find_content_problems(root: pathlib.Path, paths: list[str]) -> list[tuple[str, str]]:
    """Return (path, reason) for each tracked file whose content may not be tracked, sorted by path."""
    found = []
    for path in sorted(paths):
        file = root / path
        if not file.is_file() or file.is_symlink():
            continue
        problem = content_problem(file.read_bytes())
        if problem is not None:
            found.append((path, problem))
    return found


def tracked_paths(root: pathlib.Path) -> list[str]:
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], check=True, capture_output=True, text=True).stdout
    return [p for p in out.split("\0") if p]


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    paths = tracked_paths(root)
    failed = False
    for path in find_game_files(paths):
        print(f"{path}: game content file is tracked; game files never enter git", file=sys.stderr)
        failed = True
    for path, problem in find_content_problems(root, paths):
        print(
            f"{path}: {problem}; game libraries and their disassembly never enter git (quote offsets,"
            " symbol names, sizes and a few instructions only)",
            file=sys.stderr,
        )
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
