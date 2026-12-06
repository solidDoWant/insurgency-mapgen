"""Regions of a stock map loaded from its exported derived files equal regions loaded from the corpus."""

from __future__ import annotations

from pathlib import Path

import pytest

from mapgen.sim.regions import STOCK_MAPS, Region, export_sources, load_exported_sources, load_sources, sample_regions

pytestmark = pytest.mark.corpus

GAME_SUFFIXES = (".bsp", ".nav", ".vpk", ".mdl", ".phy", ".vmt", ".vtf", ".vvd", ".vtx", ".txt")


def _signature(regions: tuple[Region, ...]) -> list[tuple[object, ...]]:
    return [(r.name, r.area_ids, r.centers.tobytes(), r.neighbors, r.visible.tobytes()) for r in regions]


def test_exported_stock_map_gives_the_same_regions(corpus_dir: Path, corpus_maps: list[str], tmp_path: Path) -> None:
    stock = [name for name in corpus_maps if name in STOCK_MAPS]
    if not stock:
        pytest.skip("no stock map among the corpus maps")
    name = stock[0]
    original = load_sources(corpus_dir, [name])
    written = export_sources(corpus_dir, tmp_path, [name])
    assert not [p for p in written if p.suffix.lower() in GAME_SUFFIXES]
    exported = load_exported_sources(tmp_path, [name])
    original_mesh, mesh = original[name].mesh, exported[name].mesh
    assert original_mesh is not None
    assert mesh is not None
    assert mesh.vertices.tobytes() == original_mesh.vertices.tobytes()
    assert mesh.faces.tobytes() == original_mesh.faces.tobytes()
    first = sample_regions(original, 8, 3, holdout=False, held_out=())
    second = sample_regions(exported, 8, 3, holdout=False, held_out=())
    assert _signature(second) == _signature(first)
