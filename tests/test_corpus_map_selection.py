import json
import shutil
import subprocess
from pathlib import Path

import pytest

from mapgen.corpus.roles import STOCK_MAPS, WORKSHOP_MAPS
from tests.conftest import select_corpus_maps

REPO = Path(__file__).resolve().parent.parent


def _corpus_listing(tmp_path: Path, names: list[str]) -> Path:
    entry = {"size": 1, "sha256": "0" * 64}
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"maps": {name: {"a.bsp": entry} for name in names}}))
    return tmp_path


def test_the_corpus_maps_default_to_the_stock_maps(tmp_path: Path) -> None:
    corpus = _corpus_listing(tmp_path, [*STOCK_MAPS, *WORKSHOP_MAPS])
    assert select_corpus_maps(corpus, []) == sorted(STOCK_MAPS)


def test_naming_a_workshop_map_selects_only_that_map(tmp_path: Path) -> None:
    corpus = _corpus_listing(tmp_path, [*STOCK_MAPS, *WORKSHOP_MAPS])
    assert select_corpus_maps(corpus, ["hard_rain", "market_coop"]) == ["hard_rain", "market_coop"]


def test_naming_a_map_the_corpus_lacks_fails(tmp_path: Path) -> None:
    corpus = _corpus_listing(tmp_path, list(STOCK_MAPS))
    with pytest.raises(pytest.fail.Exception, match="nowhere"):
        select_corpus_maps(corpus, ["nowhere"])


@pytest.mark.skipif(shutil.which("make") is None, reason="make is not installed")
def test_the_corpus_ranges_target_runs_on_the_thirteen_stock_maps() -> None:
    plan = subprocess.run(["make", "-n", "corpus-ranges"], cwd=REPO, capture_output=True, text=True, check=True).stdout
    line = next(row for row in plan.splitlines() if "mapgen corpus run" in row)
    assert line.split("--maps")[1].split() == list(STOCK_MAPS)
    assert len(STOCK_MAPS) == 13
