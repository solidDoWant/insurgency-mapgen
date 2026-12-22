#!/usr/bin/env python3
"""Runs the locked `ty` with the arguments given to this script.

ty is a native binary, and its manylinux build names the glibc loader at /lib64, which neither the CI image nor
NixOS has. The interpreter that runs this script has a loader that works, so the script starts ty with that one.

Usage: uv run --locked python scripts/ty.py check
"""

import os
import shutil
import sys
from pathlib import Path


def loader(maps: Path = Path("/proc/self/maps")) -> str | None:
    """The dynamic loader of this process, or None where the system does not say (macOS) or uses another libc."""
    if not maps.exists():
        return None
    mapped = (line.split(maxsplit=5)[5:] for line in maps.read_text().splitlines())
    paths = (path[0] for path in mapped if path)
    return next((path for path in paths if Path(path).name.startswith("ld-linux")), None)


def command(ty: str, arguments: list[str], ld: str | None) -> list[str]:
    return [*([] if ld is None else [ld]), ty, *arguments]


def main() -> int:
    ty = shutil.which("ty")
    if ty is None:
        print("ty.py: no ty on PATH: run it as `uv run --locked python scripts/ty.py`", file=sys.stderr)
        return 127
    argv = command(ty, sys.argv[1:], loader())
    os.execv(argv[0], argv)


if __name__ == "__main__":
    sys.exit(main())
