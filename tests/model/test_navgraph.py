"""The nav graph on small meshes built in code."""

import math

import numpy as np
import pytest

from mapgen.model.nav import VISIBLE_AREA_DTYPE, AreaAttribute, NavArea, NavLadder, NavMesh
from mapgen.model.navgraph import (
    CROUCH_SPEED,
    JUMP_HEIGHT,
    JUMP_PENALTY,
    LADDER_SPEED,
    SPRINT_SPEED,
    STAIRS_FACTOR,
    WALK_SPEED,
    build_nav_graph,
    unreachable_targets,
)

NORTH, EAST, SOUTH, WEST = range(4)


def area(
    area_id: int,
    x: float,
    z: float = 0.0,
    *,
    east: tuple[int, ...] = (),
    west: tuple[int, ...] = (),
    attributes: int = 0,
    ladders_up: tuple[int, ...] = (),
) -> NavArea:
    """A 100x100 area whose west edge is at x."""
    return NavArea(
        id=area_id,
        attributes=attributes,
        north_west=(x, 0.0, z),
        south_east=(x + 100.0, 100.0, z),
        north_east_z=z,
        south_west_z=z,
        connections=((), east, (), west),
        hiding_spots=(),
        encounter_paths=(),
        place_index=0,
        ladders_up=ladders_up,
        ladders_down=(),
        earliest_occupy_times=(0.0, 0.0),
        light_intensity=(0.0, 0.0, 0.0, 0.0),
        visible_areas=np.zeros(0, dtype=VISIBLE_AREA_DTYPE),
        inherit_visibility_from=0,
        insurgency_area_data=0,
    )


def mesh(areas: list[NavArea], ladders: tuple[NavLadder, ...] = ()) -> NavMesh:
    return NavMesh(16, 4, 0, True, (), False, tuple(areas), ladders)


def pair(a_attr: int = 0, b_attr: int = 0, dz: float = 0.0, back: bool = True) -> NavMesh:
    return mesh(
        [
            area(1, 0.0, 0.0, east=(2,), attributes=a_attr),
            area(2, 100.0, dz, west=(1,) if back else (), attributes=b_attr),
        ]
    )


def test_one_node_per_area_and_one_edge_per_connection() -> None:
    graph = build_nav_graph(pair())
    assert sorted(graph.nodes) == [1, 2]
    assert sorted(graph.edges) == [(1, 2), (2, 1)]


def test_edge_distance_runs_centre_to_centre_through_the_shared_edge() -> None:
    graph = build_nav_graph(pair())
    assert graph[1][2]["distance"] == pytest.approx(100.0)
    # Half-overlapping neighbours: the shared edge is y 50..100, so its middle is at y=75.
    offset = mesh([area(1, 0.0, east=(2,)), _shifted(area(2, 100.0), 50.0)])
    expected = math.hypot(50.0, 25.0) + math.hypot(50.0, 25.0)
    assert build_nav_graph(offset)[1][2]["distance"] == pytest.approx(expected)


def _shifted(base: NavArea, dy: float) -> NavArea:
    fields = {name: getattr(base, name) for name in NavArea.__slots__}
    nw, se = base.north_west, base.south_east
    fields["north_west"] = (nw[0], nw[1] + dy, nw[2])
    fields["south_east"] = (se[0], se[1] + dy, se[2])
    return NavArea(**fields)


def test_plain_walking_uses_the_sprint_speed() -> None:
    assert build_nav_graph(pair())[1][2]["time"] == pytest.approx(100.0 / SPRINT_SPEED)


def test_crouch_walk_precise_and_stairs_areas_slow_the_edge_by_their_factors() -> None:
    def seconds(attr: int) -> float:
        return float(build_nav_graph(pair(b_attr=attr))[1][2]["time"])

    half = 50.0
    assert seconds(AreaAttribute.CROUCH) == pytest.approx(half / SPRINT_SPEED + half / CROUCH_SPEED)
    assert seconds(AreaAttribute.WALK) == pytest.approx(half / SPRINT_SPEED + half / WALK_SPEED)
    assert seconds(AreaAttribute.PRECISE) == pytest.approx(half / SPRINT_SPEED + half / WALK_SPEED)
    assert seconds(AreaAttribute.STAIRS) == pytest.approx(half / SPRINT_SPEED + half / (SPRINT_SPEED * STAIRS_FACTOR))


def test_a_jump_area_adds_the_jump_penalty_and_no_jump_removes_it_for_a_rise() -> None:
    plain = build_nav_graph(pair())[1][2]["time"]
    jump = build_nav_graph(pair(b_attr=AreaAttribute.JUMP))[1][2]
    assert jump["kind"] == "jump"
    assert jump["time"] == pytest.approx(plain + JUMP_PENALTY)
    high_step = build_nav_graph(pair(dz=40.0))[1][2]
    assert high_step["kind"] == "jump"
    blocked = build_nav_graph(pair(b_attr=AreaAttribute.NO_JUMP, dz=40.0))[1][2]
    assert blocked["kind"] == "walk"


def test_a_drop_higher_than_a_jump_exists_downward_only() -> None:
    graph = build_nav_graph(pair(dz=-(JUMP_HEIGHT + 1)))
    assert sorted(graph.edges) == [(1, 2)]
    assert not graph.has_edge(2, 1)
    assert graph[1][2]["kind"] == "drop"


def test_a_rise_of_exactly_the_jump_height_can_still_be_climbed() -> None:
    graph = build_nav_graph(pair(dz=JUMP_HEIGHT))
    assert graph.has_edge(1, 2)
    assert graph.has_edge(2, 1)


@pytest.mark.parametrize(("rise", "climbable"), [(48.0, True), (52.0, False)])
def test_the_highest_climbable_rise_is_the_measured_ledge_height(rise: float, climbable: bool) -> None:
    graph = build_nav_graph(pair(dz=rise))
    assert graph.has_edge(1, 2) is climbable
    if climbable:
        assert graph[1][2]["kind"] == "jump"


def test_a_ladder_climbs_at_the_engine_ladder_speed() -> None:
    # The ladder starts and ends at the area centres, so the edge is the climb alone.
    ladder = NavLadder(1, 32.0, (550.0, 50.0, 240.0), (50.0, 50.0, 0.0), 240.0, 0, 2, 0, 0, 0, 1)
    graph = build_nav_graph(mesh([area(1, 0.0), area(2, 500.0, 240.0)], (ladder,)))
    assert graph[1][2]["time"] == pytest.approx(240.0 / 120.0)
    assert graph[2][1]["time"] == pytest.approx(240.0 / 120.0)


def test_ladders_link_bottom_and_top_areas_in_both_directions() -> None:
    ladder = NavLadder(1, 32.0, (0.0, 0.0, 200.0), (0.0, 0.0, 0.0), 200.0, 0, 2, 0, 0, 0, 1)
    graph = build_nav_graph(mesh([area(1, 0.0), area(2, 500.0, 200.0)], (ladder,)))
    assert graph[1][2]["kind"] == "ladder"
    assert graph[2][1]["kind"] == "ladder"
    assert graph[1][2]["time"] > 200.0 / LADDER_SPEED
    assert graph[1][2]["distance"] > 200.0


def test_a_connection_to_a_missing_area_is_an_error() -> None:
    with pytest.raises(ValueError, match="missing area 9"):
        build_nav_graph(mesh([area(1, 0.0, east=(9,))]))


def test_the_graph_is_the_same_whatever_the_area_order() -> None:
    areas = [area(1, 0.0, east=(2,)), area(2, 100.0, east=(3,), west=(1,)), area(3, 200.0, west=(2,))]
    one = build_nav_graph(mesh(areas))
    two = build_nav_graph(mesh(areas[::-1]))
    assert list(one.nodes) == list(two.nodes)
    assert list(one.edges(data=True)) == list(two.edges(data=True))


def test_unreachable_targets_lists_what_no_source_reaches() -> None:
    areas = [area(1, 0.0, east=(2,)), area(2, 100.0, west=(1,)), area(3, 500.0)]
    graph = build_nav_graph(mesh(areas))
    assert unreachable_targets(graph, [1], [2, 3]) == [3]
    assert unreachable_targets(graph, [1], [1, 2]) == []
