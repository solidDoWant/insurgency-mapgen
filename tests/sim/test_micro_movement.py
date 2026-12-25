"""Consolidated micro-tests: movement."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.geometry.displacement import Displacement
from mapgen.model.nav import AreaAttribute, load_nav
from mapgen.model.navgraph import build_nav_graph
from mapgen.model.objectives import ObjectiveGraph
from mapgen.sim import aimexam, floorcheck, limits, movement, positionalexam
from mapgen.sim.level0env import Level0Config
from mapgen.sim.level0exam import SETTINGS, exam_config
from mapgen.sim.map import sim_map_from_parts
from mapgen.sim.movement import GAIT_SPEEDS
from mapgen.sim.movementexam import scores, stopping_distances
from mapgen.sim.trainer import METRICS_NAME, TrainConfig, Trainer, write_log_line
from tests.sim.test_regions import _ladder_sources

# --- test_movement ---

FIXTURES = Path(__file__).parents[1] / "fixtures"

NAME = "fixture_rooms"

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


# --- test_movement_stop_distance ---


def _episode(kind: str, final: float, closest: float, goal: float = 100.0) -> dict[str, object]:
    return {
        "kind": kind,
        "reached": True,
        "time": 1.0,
        "fell": False,
        "fall_lost": 0.0,
        "start_distance": goal,
        "final_distance": final,
        "closest_distance": closest,
    }


def test_scores_give_final_and_closest_distance_per_kind() -> None:
    episodes = [_episode("flat", d, d / 2) for d in (10.0, 20.0, 30.0, 40.0, 50.0)]
    episodes.append(_episode("drop", 7.0, 3.0, goal=500.0))
    out = scores(episodes)
    assert out["final_distance_flat"] == 30.0
    assert out["final_distance_p90_flat"] == 46.0
    assert out["closest_distance_flat"] == 15.0
    assert out["final_distance_drop"] == 7.0
    assert out["final_distance"] == 25.0
    assert out["reach_radius"] == 64.0
    assert out["start_distance_p90_flat"] == 100.0
    assert out["start_distance_p90_drop"] == 500.0
    assert out["start_distance_p90"] == 300.0


def test_an_episode_that_passes_the_goal_and_moves_away_has_a_closest_distance_below_its_final() -> None:
    steps = np.array([[50.0, 30.0], [10.0, 30.0], [40.0, 30.0]])
    final, closest = stopping_distances(steps)
    assert final.tolist() == [40.0, 30.0]
    assert closest.tolist() == [10.0, 30.0]


# --- test_floorcheck ---


def _box(low: tuple[float, float, float], high: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """The closed box from `low` to `high`, its faces wound outward."""
    corners = np.array([[(low, high)[i >> axis & 1][axis] for axis in range(3)] for i in range(8)], dtype=float)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    return (corners, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]))


def _mesh() -> CollisionMesh:
    brushes = [
        _box((-200, -200, -16), (200, 200, 0)),
        _box((64, -200, 0), (200, 200, 8)),
        _box((-200, -200, 0), (-100, 200, 128)),
    ]
    grid = np.array([(x, y, (x - 1000) / 4) for y in (-64.0, 0.0, 64.0) for x in (1000.0, 1064.0, 1128.0)])
    slope = Displacement(0, grid[[0, 6, 8, 2]], grid, 3, 0.0)
    parts = [*brushes, (slope.vertices, slope.triangles())]
    offsets = np.cumsum([0, *(len(v) for v, _ in parts)])
    faces = np.concatenate([f + at for (_, f), at in zip(parts, offsets, strict=False)])
    sheets = np.arange(len(faces)) >= len(faces) - len(slope.triangles())
    return CollisionMesh(np.concatenate([v for v, _ in parts]), faces, sheet_faces=sheets)


def test_the_box_rests_on_the_highest_floor_under_it() -> None:
    feet = np.array(
        [
            (0.0, 0.0, 0.0),
            (56.0, 0.0, 8.0),
            (1040.0, 10.0, (40 + floorcheck.HALF) / 4),
            (1040.0, 10.0, 10.0),
            (-95.0, 0.0, 0.0),
            (600.0, 0.0, 0.0),
        ]
    )
    rest = floorcheck.Floors(_mesh()).rest(feet)
    diff = floorcheck.differences(feet, rest)
    assert np.allclose(diff[:4], [0.0, 0.0, 0.0, (40 + floorcheck.HALF) / 4 - 10.0], atol=1e-06)
    assert diff[4] == np.inf
    assert diff[5] == -np.inf
    names = [floorcheck.KINDS[k] for k in rest.kind[:5]]
    assert names == ["brush", "stairs/clip", "displacement", "displacement", "brush"]
    assert rest.flat.tolist() == [True, False, False, False, False, False]


def test_only_samples_that_stay_without_vertical_speed_count() -> None:
    rate, count = (4.0, 16)
    vz = np.zeros(count)
    stance = np.zeros(count, dtype=np.int64)
    vz[9] = -200.0
    stance[13] = 4
    mask = floorcheck.grounded(vz, stance, rate)
    assert np.flatnonzero(mask).tolist() == [4, 5, 6, 7, 11]


# --- test_ladder_metrics ---


def test_the_metrics_lines_carry_the_ladders_the_training_regions_hold_and_the_ladders_there_are(
    tmp_path: Path,
) -> None:
    config = TrainConfig(hidden=8, rollout_episodes=4, stage="movement", ladder_training=True)
    trainer = Trainer(tmp_path, config)
    trainer.sources = _ladder_sources()
    trainer.env = dataclasses.replace(
        trainer._env(4),
        region_sources=trainer.sources,
        held_out=("b_coop",),
        region_radius=300.0,
        region_max_areas=8,
        region_count=3,
    )
    assert trainer._ladder_cover() == {"ladders_available": 8, "ladders_distinct": 8}
    write_log_line(tmp_path, {"step": 1, **trainer._ladder_cover()})
    line = json.loads((tmp_path / METRICS_NAME).read_text(encoding="utf-8"))
    assert (line["ladders_distinct"], line["ladders_available"]) == (8, 8)


def test_a_run_without_ladder_training_has_no_ladder_counts(tmp_path: Path) -> None:
    trainer = Trainer(tmp_path, TrainConfig(hidden=8, rollout_episodes=4))
    assert trainer._ladder_cover() == {}


# --- test_exam_bot_collision ---

BUILDERS: dict[str, Callable[[Level0Config], Level0Config]] = {
    "aim": aimexam.aim_config,
    "shoot": lambda config: config,
    "positional": positionalexam.positional_config,
}


@pytest.mark.parametrize("exam", sorted(BUILDERS))
@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.parametrize("collision", [True, False])
def test_an_exam_environment_has_the_bot_collision_of_training(exam: str, setting: str, collision: bool) -> None:
    training = Level0Config(batch=16, bot_collision=collision)
    assert BUILDERS[exam](exam_config(training, setting, 16)).bot_collision == collision
