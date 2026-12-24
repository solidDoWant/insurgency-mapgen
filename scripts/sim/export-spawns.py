"""Write the file of each map's spawn points (`mapgen.sim.spawnpoints`) for a folder of exported maps.

    uv run python scripts/sim/export-spawns.py --corpus CORPUS --out FOLDER [MAP...]

CORPUS holds `MAP/MAP.bsp`. Only the entities are read, so it takes seconds, and the file stays right when the map's
export is built again from the same BSP."""

from __future__ import annotations

import argparse
from pathlib import Path

from mapgen.hashing import file_sha256
from mapgen.sim import spawnpoints


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("maps", nargs="*", metavar="MAP")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.maps or sorted(p.stem for p in args.corpus.glob("*/*.bsp")):
        bsp = args.corpus / name / f"{name}.bsp"
        points = spawnpoints.points_of_bsp(bsp)
        blocks = spawnpoints.blocks_of_bsp(bsp)
        hurts = spawnpoints.hurts_of_bsp(bsp)
        spawnpoints.write_points(points, file_sha256(bsp), args.out / f"{name}{spawnpoints.SUFFIX}", blocks, hurts)
        without = sum(not at for at in points.values())
        print(
            f"{name}: {len(points)} zones, {sum(map(len, points.values()))} points, {without} zones without, "
            f"{len({b.name for found in blocks.values() for b in found})} block zones, {len(hurts)} triggers that hurt"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
