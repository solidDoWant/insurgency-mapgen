"""Write the file of each map's plants and view brushes (`mapgen.sim.foliage`), to lie beside its export.

    uv run python scripts/sim/export-foliage.py --corpus CORPUS --out FOLDER [--shapes FILE] [MAP...]

CORPUS holds `MAP/MAP.bsp` and `models/`. Each `MAP.simfoliage.json` names the map file it belongs to by its digest.
FILE gives the shapes of models that CORPUS lacks, as JSON:
`{MODEL: [[[x, y, z], ...], VOLUME, AREA, [X, Y, Z]]}`: the points, volume, area and middle of
`mapgen.sim.foliage.Shape`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mapgen.sim import foliage


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("maps", nargs="*", metavar="MAP")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shapes", type=Path)
    args = parser.parse_args(argv)
    given = {} if args.shapes is None else json.loads(args.shapes.read_text())
    shapes = {model: foliage.Shape(*parts) for model, parts in given.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.maps or sorted(p.stem for p in args.corpus.glob("*/*.bsp")):
        bsp = args.corpus / name / f"{name}.bsp"
        found, missing = foliage.read_foliage(bsp, args.corpus, shapes)
        foliage.write_foliage(found, foliage.bsp_digest(bsp), args.out / f"{name}{foliage.SUFFIX}")
        print(f"{name}: {len(found.balls)} balls of plants, {len(found.dists)} view brushes; no shape for {missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
