"""The objective profile on every corpus map."""

from pathlib import Path

import pytest

from mapgen.analyze import analyze, registered

pytestmark = pytest.mark.corpus


def test_every_corpus_objective_has_a_footprint_entrances_and_defender_positions(
    corpus_dir: Path, corpus_maps: list[str]
) -> None:
    for map_name in corpus_maps:
        results = analyze(registered()["objective-profile"], corpus_dir, map_name)["results"]
        assert isinstance(results, dict)
        for stage in results["stages"]:
            if stage["problems"]:
                continue
            where = (map_name, stage["stage"])
            assert stage["footprint"]["area"] > 0, where
            assert stage["entrances"] is not None, where
            assert stage["entrances"] >= 1, where
            view = stage["defender_view"]
            assert view["positions"] > 0, where
            assert 0 <= view["seeing"] <= view["positions"], where


def test_capture_zones_are_seen_by_defenders_even_when_the_control_point_is_inside_a_prop(
    corpus_dir: Path, corpus_maps: list[str]
) -> None:
    for map_name in corpus_maps:
        results = analyze(registered()["objective-profile"], corpus_dir, map_name)["results"]
        assert isinstance(results, dict)
        for stage in results["stages"]:
            if stage["problems"] or stage["kind"] != "capture_zone":
                continue
            assert stage["defender_view"]["seeing"] > 0, (map_name, stage["stage"])
