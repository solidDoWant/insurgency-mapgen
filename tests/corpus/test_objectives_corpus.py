"""The objective graph on every corpus map."""

import json
from pathlib import Path

import pytest

from mapgen.model.mapscript import read_map_script

pytestmark = pytest.mark.corpus


def test_every_corpus_stage_resolves_its_objective_and_spawn_zones_to_nav_areas(
    corpus_dir: Path, corpus_maps: list[str], corpus_documents: dict[str, dict[str, bytes]]
) -> None:
    problems = []
    for map_name in corpus_maps:
        script = read_map_script(corpus_dir / map_name / f"{map_name}.txt", map_name)
        results = json.loads(corpus_documents[map_name]["objectives"])["results"]
        assert isinstance(results, dict)
        stages = results["stages"]
        assert [s["stage"] for s in stages] == list(range(len(script.control_points))), map_name
        assert [s["objective"]["control_point"] for s in stages if s["objective"]] == list(script.control_points)
        for stage in stages:
            problems += [f"{map_name} stage {stage['stage']}: {p}" for p in stage["problems"]]
            if stage["problems"]:
                continue
            for part in (stage["objective"], stage["attacker_spawn"], stage["defender_spawn"]):
                assert part["nav_areas"], (map_name, stage["stage"])
            assert stage["attacker_spawn"]["team"] != stage["defender_spawn"]["team"]
    assert problems == []


def test_every_corpus_stage_has_spawn_safety_for_both_teams(
    corpus_dir: Path, corpus_maps: list[str], corpus_documents: dict[str, dict[str, bytes]]
) -> None:
    for map_name in corpus_maps:
        results = json.loads(corpus_documents[map_name]["spawn_safety"])["results"]
        assert isinstance(results, dict)
        for stage in results["stages"]:
            for side in ("attacker_spawn", "defender_spawn"):
                zone = stage[side]
                assert zone is not None, (map_name, stage["stage"], side)
                assert zone["walk"] is None or zone["walk"]["distance"] >= 0
                assert zone["seen_from_enemy_space"] == (zone["sightline"] is not None)


def test_every_corpus_map_has_sightline_samples_and_a_share_of_skipped_ones(
    corpus_dir: Path, corpus_maps: list[str], corpus_documents: dict[str, dict[str, bytes]]
) -> None:
    for map_name in corpus_maps:
        results = json.loads(corpus_documents[map_name]["sightlines"])["results"]
        assert isinstance(results, dict)
        samples = results["samples"]
        assert samples["used"] > 0, map_name
        assert samples["used"] + samples["skipped_inside_solid"] == samples["total"], map_name
        assert results["pairs"]["visible"] > 0, map_name


def test_every_corpus_approach_has_exposure_and_cover_shares(
    corpus_dir: Path, corpus_maps: list[str], corpus_documents: dict[str, dict[str, bytes]]
) -> None:
    for map_name in corpus_maps:
        results = json.loads(corpus_documents[map_name]["exposure"])["results"]
        assert isinstance(results, dict)
        for stage in results["stages"]:
            for approach in stage["approaches"]:
                assert approach["steps"] > 0, (map_name, stage["stage"])
                assert 0.0 <= approach["exposed_share"] <= 1.0, (map_name, stage["stage"])
                assert approach["full_cover_steps"] + approach["crouch_cover_steps"] <= approach["steps"]
