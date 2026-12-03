"""The director's leader goes on a nav area that the Security spawn can walk to."""

from __future__ import annotations

import logging
from pathlib import Path

import networkx as nx
import pytest
from srctools.vpk import VPK

from mapgen.build.leader_spots import LeaderSpot, choose_leader_area, leader_spots, spots_text, write_leader_spots


def _graph(positions: dict[int, tuple[float, float, float]], edges: list[tuple[int, int, float]]) -> nx.DiGraph[int]:
    graph: nx.DiGraph[int] = nx.DiGraph()
    for area, position in positions.items():
        graph.add_node(area, position=position)
    for a, b, distance in edges:
        graph.add_edge(a, b, distance=distance)
    return graph


# 1 is the spawn; 2 and 3 lie on the way out; 4 is next to the objective but cut off; 5 is far but linked.
POSITIONS = {
    1: (0.0, 0.0, 0.0),
    2: (500.0, 0.0, 0.0),
    3: (1000.0, 0.0, 0.0),
    4: (1990.0, 0.0, 0.0),
    5: (1500.0, 0.0, 0.0),
}
OBJECTIVE = (2000.0, 0.0, 0.0)


def test_leader_area_is_the_nearest_to_the_objective_that_the_spawn_reaches() -> None:
    graph = _graph(POSITIONS, [(1, 2, 500.0), (2, 3, 500.0), (3, 5, 500.0)])
    assert choose_leader_area(graph, OBJECTIVE, [1]) == (5, 1500.0)


def test_search_goes_outward_past_an_area_that_the_spawn_cannot_reach() -> None:
    # Area 4 is the nearest to the objective, but no walk leads to it; area 5 is the next one out.
    graph = _graph(POSITIONS, [(1, 2, 500.0), (2, 3, 500.0), (3, 5, 500.0)])
    area, _ = choose_leader_area(graph, OBJECTIVE, [1]) or (0, 0.0)
    assert area != 4


def test_nearest_area_is_taken_when_the_spawn_reaches_it() -> None:
    graph = _graph(POSITIONS, [(1, 2, 500.0), (2, 3, 500.0), (3, 5, 500.0), (5, 4, 490.0)])
    assert choose_leader_area(graph, OBJECTIVE, [1]) == (4, 1990.0)


def test_one_way_connection_towards_the_spawn_does_not_count() -> None:
    graph = _graph(POSITIONS, [(1, 2, 500.0), (4, 3, 990.0)])
    assert choose_leader_area(graph, OBJECTIVE, [1]) == (2, 500.0)


def test_equal_distances_go_to_the_lower_area_id() -> None:
    graph = _graph(
        {1: (0.0, 0.0, 0.0), 8: (100.0, 50.0, 0.0), 7: (100.0, -50.0, 0.0)},
        [(1, 8, 112.0), (1, 7, 112.0)],
    )
    area, _ = choose_leader_area(graph, (100.0, 0.0, 0.0), [1]) or (0, 0.0)
    assert area == 7


def test_same_inputs_give_the_same_area_and_file_bytes() -> None:
    graph = _graph(POSITIONS, [(1, 2, 500.0), (2, 3, 500.0), (3, 5, 500.0)])
    stages = [{"stage": 0, "objective": {"position": OBJECTIVE}, "security_spawn": {"nav_areas": [1]}}]
    first = spots_text(leader_spots(graph, stages))
    assert first == spots_text(leader_spots(graph, stages))
    assert first == "0 5 1500.0 0.0 0.0 1500.0\n"


def test_no_spawn_area_on_the_graph_gives_no_area() -> None:
    graph = _graph(POSITIONS, [(1, 2, 500.0)])
    assert choose_leader_area(graph, OBJECTIVE, []) is None
    assert choose_leader_area(graph, OBJECTIVE, [99]) is None


def test_stage_without_objective_or_spawn_has_no_spot() -> None:
    graph = _graph(POSITIONS, [(1, 2, 500.0)])
    stages: list[dict[str, object]] = [
        {"stage": 0, "objective": None, "security_spawn": {"nav_areas": [1]}},
        {"stage": 1, "objective": {"position": OBJECTIVE}, "security_spawn": None},
    ]
    assert leader_spots(graph, stages) == []


def test_file_lists_stages_in_order() -> None:
    spots = [LeaderSpot(1, 9, (1.0, 2.0, 3.0), 4.0), LeaderSpot(0, 8, (5.0, 6.0, 7.0), 8.0)]
    assert spots_text(spots) == "0 8 5.0 6.0 7.0 8.0\n1 9 1.0 2.0 3.0 4.0\n"


def test_missing_inputs_leave_an_empty_file(tmp_path: Path) -> None:
    stale = tmp_path / "insurgency" / "addons" / "sourcemod" / "data" / "mapgen_leader_spots.txt"
    stale.parent.mkdir(parents=True)
    stale.write_text("0 1 0.0 0.0 0.0 0.0\n", encoding="utf-8")
    missing = tmp_path / "none"
    assert write_leader_spots(tmp_path, missing, missing, missing, "m") == 0
    assert stale.read_text(encoding="utf-8") == ""


def test_unreadable_inputs_log_why_the_file_is_empty(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    missing = tmp_path / "none.nav"
    with caplog.at_level(logging.WARNING, logger="mapgen.build.leader_spots"):
        write_leader_spots(tmp_path, missing, missing, missing, "m")
    assert "wrote an empty file" in caplog.text
    assert "FileNotFoundError" in caplog.text


def test_stage_without_a_reachable_area_logs_the_reason(caplog: pytest.LogCaptureFixture) -> None:
    graph = _graph(POSITIONS, [])
    stages: list[dict[str, object]] = [
        {"stage": 0, "objective": None, "security_spawn": {"nav_areas": [1]}},
        {"stage": 1, "objective": {"position": OBJECTIVE}, "security_spawn": None},
        {"stage": 2, "objective": {"position": OBJECTIVE}, "security_spawn": {"nav_areas": [99]}},
    ]
    with caplog.at_level(logging.WARNING, logger="mapgen.build.leader_spots"):
        assert leader_spots(graph, stages) == []
    assert "stage 0 has no objective position" in caplog.text
    assert "stage 1 has no Security spawn" in caplog.text
    assert "stage 2 has no area that the Security spawn reaches" in caplog.text


def test_the_file_is_written_where_the_plugin_reads_it(tmp_path: Path) -> None:
    missing = tmp_path / "none"
    write_leader_spots(tmp_path, missing, missing, missing, "m")
    assert (tmp_path / "insurgency" / "addons" / "sourcemod" / "data" / "mapgen_leader_spots.txt").is_file()
    plugin = (Path(__file__).parents[2] / "images/builder/sourcemod/mapgen_director.sp").read_text()
    assert 'BuildPath(Path_SM, path, sizeof(path), "data/mapgen_leader_spots.txt")' in plugin


def test_the_plugin_names_each_reason_for_not_using_the_file() -> None:
    plugin = (Path(__file__).parents[2] / "images/builder/sourcemod/mapgen_director.sp").read_text()
    for reason in ("no_file", "empty_file", "no_stage_entry"):
        assert f'"{reason}"' in plugin


FIXTURE = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint"
NAME = "fixture_checkpoint"
SPOTS = Path("insurgency") / "addons" / "sourcemod" / "data" / "mapgen_leader_spots.txt"


def _stock_clone(tmp_path: Path, *, packed_script: bool) -> Path:
    """A server clone whose maps folder has the fixture's BSP and nav; the script is loose or in a VPK."""
    maps = tmp_path / "insurgency" / "maps"
    maps.mkdir(parents=True)
    for suffix in ("bsp", "nav"):
        (maps / f"{NAME}.{suffix}").write_bytes((FIXTURE / f"{NAME}.{suffix}").read_bytes())
    script = (FIXTURE / f"{NAME}.txt").read_bytes()
    if packed_script:
        vpk = VPK(tmp_path / "insurgency" / "insurgency_misc_dir.vpk", mode="w")
        vpk.add_file(f"maps/{NAME}.txt", script)
        vpk.write_dirfile()
    else:
        (maps / f"{NAME}.txt").write_bytes(script)
    return maps


def test_a_map_script_inside_a_vpk_gives_the_same_spots_as_a_loose_one(tmp_path: Path) -> None:
    loose_root, packed_root = tmp_path / "loose", tmp_path / "packed"
    loose = _stock_clone(loose_root, packed_script=False)
    packed = _stock_clone(packed_root, packed_script=True)
    count = write_leader_spots(loose_root, loose / f"{NAME}.nav", loose / f"{NAME}.bsp", loose / f"{NAME}.txt", NAME)
    assert count > 0
    assert (
        write_leader_spots(packed_root, packed / f"{NAME}.nav", packed / f"{NAME}.bsp", packed / f"{NAME}.txt", NAME)
        == count
    )
    assert (packed_root / SPOTS).read_text(encoding="utf-8") == (loose_root / SPOTS).read_text(encoding="utf-8")


def test_the_warning_names_the_input_that_cannot_be_found(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    maps = _stock_clone(tmp_path, packed_script=False)
    (maps / f"{NAME}.txt").unlink()
    with caplog.at_level(logging.WARNING, logger="mapgen.build.leader_spots"):
        assert write_leader_spots(tmp_path, maps / f"{NAME}.nav", maps / f"{NAME}.bsp", maps / f"{NAME}.txt", NAME) == 0
    assert f"map script {NAME}.txt" in caplog.text
