"""The simulator moves its players at the running speeds of the server's theater, which are the stock ones today."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from mapgen.model.nav import AreaAttribute, load_nav
from mapgen.model.navgraph import build_nav_graph
from mapgen.model.objectives import ObjectiveGraph
from mapgen.sim import limits, movement
from mapgen.sim.map import sim_map_from_parts
from mapgen.sim.movement import GAIT_SPEEDS

FIXTURES = Path(__file__).parents[1] / "fixtures"
NAME = "fixture_rooms"
# The stock theater's player_settings speeds (units per second), as the operator read them.
SPEED_RUN = 170.0
SPEED_CROUCH_RUN = 108.0


def test_the_players_run_and_crouch_run_at_the_stock_theater_speeds() -> None:
    assert (movement.RUN_SPEED, movement.CROUCH_RUN_SPEED) == (SPEED_RUN, SPEED_CROUCH_RUN)
    assert GAIT_SPEEDS["run"] == SPEED_RUN
    assert GAIT_SPEEDS["crouch"] == SPEED_CROUCH_RUN
    assert "sprint" not in GAIT_SPEEDS
    assert (limits.limit_speed(None), limits.MAX_CROUCH_SPEED) == (SPEED_RUN, SPEED_CROUCH_RUN)
    assert limits.MAX_SPEED == movement.SPRINT_SPEED == 288.0
    assert limits.limit_speed(1000.0) == 288.0
    assert limits.limit_speed(1000.0, crouched=True) == SPEED_CROUCH_RUN


@pytest.mark.parametrize(
    ("attributes", "speed"),
    [
        (0, SPEED_RUN),
        (AreaAttribute.WALK, SPEED_RUN),
        (AreaAttribute.PRECISE, SPEED_RUN),
        (AreaAttribute.CROUCH, SPEED_CROUCH_RUN),
        (AreaAttribute.CROUCH | AreaAttribute.WALK, SPEED_CROUCH_RUN),
    ],
)
def test_an_area_is_crossed_running_whatever_its_walk_attribute_and_crouched_in_a_crouch_only_area(
    attributes: int, speed: float
) -> None:
    area = replace(load_nav(FIXTURES / NAME / f"{NAME}.nav").areas[0], attributes=int(attributes))
    assert movement.area_speed(area) == speed


def test_the_simulator_map_times_its_edges_at_the_running_speed_and_the_layout_graph_keeps_its_speeds() -> None:
    nav = load_nav(FIXTURES / NAME / f"{NAME}.nav")
    walked = replace(nav, areas=tuple(replace(a, attributes=int(AreaAttribute.WALK)) for a in nav.areas))
    sim = sim_map_from_parts(NAME, walked, ObjectiveGraph(NAME, None, (), ()))
    flat = [e for e in sim.edges if e.kind == "walk"]
    assert flat
    for edge in flat:
        assert edge.seconds == pytest.approx(edge.distance / SPEED_RUN)
    layout = build_nav_graph(walked)
    for edge in flat:
        assert layout[edge.source][edge.target]["time"] > edge.seconds
