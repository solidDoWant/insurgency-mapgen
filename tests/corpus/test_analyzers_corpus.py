import os
from functools import partial
from pathlib import Path

import pytest

from mapgen.analyze import analyze, registered
from mapgen.corpus.manifest import read_manifest

from .passes import (
    FULL_PASS_ENV,
    analyze_from_scratch,
    current_code_keys,
    differing,
    read_record,
    record_path,
    run_per_map,
    stale_analyzers,
    write_record,
)

pytestmark = pytest.mark.corpus


def test_every_analyzer_gives_byte_identical_json_on_two_runs(
    corpus_dir: Path, corpus_maps: list[str], corpus_documents: dict[str, dict[str, bytes]]
) -> None:
    # The first pass may come from the cache. The second runs from scratch, with the cache off,
    # for the analyzers whose code changed since the last recorded pass (all of them with
    # MAPGEN_FULL_DETERMINISM=1).
    current = current_code_keys()
    stale = stale_analyzers(read_record(record_path()), current, full=os.environ.get(FULL_PASS_ENV) == "1")
    second = run_per_map(partial(analyze_from_scratch, names=stale), corpus_dir, corpus_maps)
    drifted = {
        name: differing({k: v for k, v in corpus_documents[name].items() if k in stale}, second[name])
        for name in corpus_maps
    }
    assert {name: found for name, found in drifted.items() if found} == {}
    if len(corpus_maps) == len({item.map_name for item in read_manifest(corpus_dir)}):
        write_record(record_path(), current)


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
