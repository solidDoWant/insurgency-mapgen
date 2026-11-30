from pathlib import Path

import pytest

from mapgen.analyze import analyze, registered, write

pytestmark = pytest.mark.corpus


def test_every_analyzer_gives_byte_identical_json_on_two_runs(
    corpus_dir: Path, corpus_maps: list[str], tmp_path: Path
) -> None:
    for analyzer in registered():
        for map_name in corpus_maps:
            first = write(analyzer, corpus_dir, map_name, tmp_path / "first").read_bytes()
            second = write(analyzer, corpus_dir, map_name, tmp_path / "second").read_bytes()
            assert first == second, f"{analyzer.name} on {map_name}"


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
