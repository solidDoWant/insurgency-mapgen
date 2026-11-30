"""The nav reader on every shipped nav file in the official corpus."""

import struct
from pathlib import Path

import pytest

from mapgen.model.nav import load_nav, write_nav
from mapgen.model.navgraph import build_nav_graph

pytestmark = pytest.mark.corpus

_LADDER_SIZE = 60


def declared_area_count(data: bytes) -> int:
    """The area count the file states, found by skipping the header and the place names."""
    offset = 17
    (place_count,) = struct.unpack_from("<H", data, offset)
    offset += 2
    for _ in range(place_count):
        (length,) = struct.unpack_from("<H", data, offset)
        offset += 2 + length
    (count,) = struct.unpack_from("<I", data, offset + 1)
    return int(count)


def test_corpus_navs_match_their_declared_counts_and_link_existing_areas(
    corpus_dir: Path, corpus_maps: list[str]
) -> None:
    for name in corpus_maps:
        path = corpus_dir / name / f"{name}.nav"
        data = path.read_bytes()
        mesh = load_nav(path)
        assert len(mesh.areas) == declared_area_count(data), name
        ladder_table = len(data) - 4 - _LADDER_SIZE * len(mesh.ladders)
        assert struct.unpack_from("<I", data, ladder_table) == (len(mesh.ladders),), name
        area_ids = {area.id for area in mesh.areas}
        ladder_ids = {ladder.id for ladder in mesh.ladders}
        assert len(area_ids) == len(mesh.areas), name
        for area in mesh.areas:
            for targets in area.connections:
                assert set(targets) <= area_ids, (name, area.id)
            assert set(area.ladders_up) | set(area.ladders_down) <= ladder_ids, (name, area.id)


def test_corpus_navs_round_trip_byte_for_byte(corpus_dir: Path, corpus_maps: list[str]) -> None:
    for name in corpus_maps:
        path = corpus_dir / name / f"{name}.nav"
        assert write_nav(load_nav(path)) == path.read_bytes(), name


def test_corpus_navs_build_a_graph_with_every_area_and_a_positive_cost_on_every_edge(
    corpus_dir: Path, corpus_maps: list[str]
) -> None:
    for name in corpus_maps:
        mesh = load_nav(corpus_dir / name / f"{name}.nav")
        graph = build_nav_graph(mesh)
        assert graph.number_of_nodes() == len(mesh.areas), name
        assert all(d["distance"] > 0 and d["time"] > 0 for _, _, d in graph.edges(data=True)), name
