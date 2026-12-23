"""Write the file of each map's breakables (`mapgen.sim.breakage`) for a folder of exported maps.

    uv run python scripts/sim/export-breakables.py --corpus CORPUS --exports FOLDER [--out FOLDER]

CORPUS holds `MAP/MAP.bsp`; FOLDER holds the files of `mapgen sim export-regions`. Each `MAP.simbreaks.json` names the mesh that it belongs to by
its digest. It is read from beside the mesh, so `--out` is only for a folder that must not be written to."""

from __future__ import annotations

import argparse
from pathlib import Path

from mapgen.sim import breakage, regions

MESH = ".simmesh.npz"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    out = args.out or args.exports
    out.mkdir(parents=True, exist_ok=True)
    for mesh in sorted(args.exports.glob(f"*{MESH}")):
        name = mesh.name.removesuffix(MESH)
        facts = breakage.facts_of_corpus(args.corpus, name)
        if any(f.falls is not None for f in facts.values()):
            source = regions.load_exported_sources(args.exports, [name])[name]
            assert source.mesh is not None
            facts = breakage.with_door_links(source.sim, source.mesh, facts)
        breakage.write_facts(facts, mesh, out / f"{name}{breakage.SUFFIX}")
        walls = sum(f.falls is not None for f in facts.values())
        never = sum(f.health is None for f in facts.values()) - walls
        print(
            f"{name}: {len(facts)} breakables, {never} of them never break, {walls} go with an objective, which opens "
            f"{sum(len(f.links) for f in facts.values())} links"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
