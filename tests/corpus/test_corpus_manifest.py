from pathlib import Path

import pytest

from mapgen.cli import main
from mapgen.corpus.manifest import read_manifest
from mapgen.sim.regions import STOCK_MAPS, WORKSHOP_MAPS

pytestmark = pytest.mark.corpus


def test_the_official_corpus_matches_its_manifest(corpus_dir: Path) -> None:
    assert main(["corpus", "verify", str(corpus_dir)]) == 0


def test_the_manifest_lists_all_thirteen_checkpoint_maps(corpus_dir: Path) -> None:
    maps = {item.map_name for item in read_manifest(corpus_dir)}
    stock = {name for name in maps if name in STOCK_MAPS}
    assert len(stock) == 13
    assert all(name.endswith("_coop") for name in stock)
    assert maps - stock <= set(WORKSHOP_MAPS)


def test_every_selected_map_has_its_bsp_and_map_script(corpus_dir: Path, corpus_maps: list[str]) -> None:
    for name in corpus_maps:
        assert (corpus_dir / name / f"{name}.bsp").is_file(), name
        assert (corpus_dir / name / f"{name}.txt").is_file(), name
