"""The door and breakable inventory on every corpus map."""

import json
from collections import Counter

import pytest

pytestmark = pytest.mark.corpus


def test_every_corpus_map_lists_doors_and_breakables_with_known_opening_modes(
    corpus_maps: list[str], corpus_documents: dict[str, dict[str, bytes]]
) -> None:
    table = []
    for map_name in corpus_maps:
        results = json.loads(corpus_documents[map_name]["doors"])["results"]
        ids = [i["id"] for i in results["doors"] + results["breakables"]]
        assert len(ids) == len(set(ids)), map_name
        modes = Counter("+".join(d["opening_modes"]) for d in results["doors"])
        kinds = Counter(b["kind"] for b in results["breakables"])
        table.append((map_name, len(results["doors"]), dict(sorted(modes.items())), dict(sorted(kinds.items()))))
        for door in results["doors"]:
            assert set(door["opening_modes"]) <= {"touch", "use", "none"}
    # Run with `-s` to print the summary table.
    for row in table:
        print(*row)


def test_every_corpus_map_lists_ladders_and_reachable_surfaces_within_jump_height(
    corpus_maps: list[str], corpus_documents: dict[str, dict[str, bytes]]
) -> None:
    for map_name in corpus_maps:
        results = json.loads(corpus_documents[map_name]["doors"])["results"]
        ladders = results["ladders"]
        surfaces = results["surfaces_outside_nav"]
        joined = sum(1 for ladder in ladders if ladder["joined_by_nav"])
        # Run with `-s` to print the summary table.
        print(map_name, "ladders", len(ladders), "joined", joined, "surfaces", len(surfaces))
        assert len({ladder["id"] for ladder in ladders}) == len(ladders), map_name
        for surface in surfaces:
            assert 0 < surface["height"] <= 48, map_name
            assert min(surface["size"]) >= 32, map_name
