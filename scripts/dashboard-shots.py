#!/usr/bin/env python3
"""Save full-page PNGs of web pages with a headless Chromium, with JavaScript running.

Usage: dashboard-shots.py CHROMIUM OUT_DIR WIDTHxHEIGHT[,WIDTHxHEIGHT...] NAME=URL [NAME=URL ...]

Writes OUT_DIR/NAME-WIDTH.png for every page and size. Run it with `uv run`, so `mapgen` imports.
"""

import sys
from pathlib import Path

from mapgen.report.headless_browser import launch


def main(argv: list[str]) -> int:
    if len(argv) < 5:
        print(__doc__, file=sys.stderr)
        return 2
    binary, out_arg, sizes_arg, *pages = argv[1:]
    out = Path(out_arg)
    out.mkdir(parents=True, exist_ok=True)
    sizes = [tuple(int(n) for n in size.split("x")) for size in sizes_arg.split(",")]
    with launch(binary) as browser:
        for page in pages:
            name, url = page.split("=", 1)
            for width, height in sizes:
                target = out / f"{name}-{width}.png"
                with browser.open(url, width, height) as opened:
                    opened.screenshot(width, height, target)
                print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
