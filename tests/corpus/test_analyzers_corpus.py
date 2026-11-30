from pathlib import Path

import pytest

from mapgen.analyze import analyze, registered

from .passes import analyze_all, differing, run_per_map

pytestmark = pytest.mark.corpus


def test_every_analyzer_gives_byte_identical_json_on_two_runs(
    corpus_dir: Path, corpus_maps: list[str], corpus_documents: dict[str, dict[str, bytes]]
) -> None:
    second = run_per_map(analyze_all, corpus_dir, corpus_maps)
    drifted = {name: differing(corpus_documents[name], second[name]) for name in corpus_maps}
    assert {name: found for name, found in drifted.items() if found} == {}


def test_bsp_limits_report_every_lump_and_a_ten_entry_top_list(corpus_dir: Path, corpus_maps: list[str]) -> None:
    for map_name in corpus_maps:
        results = analyze(registered()["bsp-limits"], corpus_dir, map_name)["results"]
        assert isinstance(results, dict)
        names = {row["name"] for row in results["lumps"]}
        assert names == {
            "brushes", "brush_sides", "planes", "faces", "vertices", "leaves",
            "nodes", "texinfo", "lightmap_data", "entity_data",
        }  # fmt: skip
        assert results["edicts"]["limit"] == 2048
        assert "bots" in results["edicts"]["note"]
        assert len(results["top_entity_classes"]) == 10
        counts = [entry["count"] for entry in results["top_entity_classes"]]
        assert counts == sorted(counts, reverse=True)
