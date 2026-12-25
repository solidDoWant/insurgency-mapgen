"""Consolidated micro-tests: maps."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import mapkeys
from mapgen.sim.map import SimArea, SimMap, visibility_matrix
from mapgen.sim.regions import FLOOR_REACH_DOWN, SIGHT_GRID, RegionSource
from mapgen.sim.removedkeys import reject_removed_keys
from mapgen.sim.trainer import TrainConfig, _episode_end
from tests.sim.test_jax_stock import _hold_map

# --- test_region_floors ---


def _ramp() -> CollisionMesh:
    """A floor over x in [0, 100] that rises 1 unit per unit of x."""
    vertices = [(0, -50, 0), (100, -50, 100), (100, 50, 100), (0, 50, 0)]
    return CollisionMesh(vertices, [(0, 1, 2), (0, 2, 3)])


def _source(corners: tuple[float, float, float, float], centre_z: float, mesh: CollisionMesh) -> RegionSource:
    xy = ((0.0, -50.0), (100.0, -50.0), (100.0, 50.0), (0.0, 50.0))
    c = tuple(((x, y, z) for (x, y), z in zip(xy, corners, strict=True)))
    area = SimArea(1, (50.0, 0.0, centre_z), 0, (c[0], c[1], c[2], c[3]), None)
    sim = SimMap("t", None, (area,), (), visibility_matrix([1], {}), ())
    return RegionSource(sim, mesh)


def test_floor_below_finds_the_surface_under_each_point() -> None:
    found = _ramp().floor_below([(25, 0, 80), (75, 10, 200), (500, 0, 50)])
    assert found[0] == 25.0
    assert found[1] == 75.0
    assert np.isnan(found[2])


def test_the_floor_grid_follows_a_slope_that_rises_more_than_the_probe_reach() -> None:
    grid = _source((-10, 90, 90, -10), 40.0, _ramp()).floor_grid(1)
    assert grid.shape == (SIGHT_GRID, SIGHT_GRID)
    assert np.allclose(grid, np.linspace(0, 100, SIGHT_GRID)[:, None] * np.ones(SIGHT_GRID))


def test_the_floor_grid_keeps_the_area_height_where_the_mesh_has_no_floor_near() -> None:
    low = CollisionMesh([(0, -50, 0), (100, -50, 0), (100, 50, 0), (0, 50, 0)], [(0, 1, 2), (0, 2, 3)])
    height = FLOOR_REACH_DOWN + 1.0
    grid = _source((height, height, height, height), height, low).floor_grid(1)
    assert np.all(grid == height)


# --- test_mapkeys ---


@pytest.mark.parametrize(
    ("text", "night"),
    [
        ('"night_coop"\n{\n"NightLighting" "1"\n"checkpoint"\n{\n}\n}\n', True),
        ('"night_coop"\n{\n"nightlighting" "0"\n}\n', False),
        ('"night_coop"\n{\n"checkpoint"\n{\n"nightlighting" "1"\n}\n}\n', False),
        (None, False),
    ],
)
def test_the_key_goes_from_the_text_file_through_the_export_to_the_map(
    tmp_path: Path, text: str | None, night: bool
) -> None:
    script, keys = (tmp_path / "night_coop.txt", tmp_path / f"night_coop{mapkeys.SUFFIX}")
    if text is not None:
        script.write_text(text, encoding="utf-8")
    assert mapkeys.read_night_lighting(keys) is False
    sim = mapkeys.with_night_lighting(_hold_map(), mapkeys.script_night_lighting(script))
    mapkeys.write_keys(sim, keys)
    assert mapkeys.read_night_lighting(keys) is night
    assert mapkeys.night_lighting(replace(sim, map_name="other")) is night
    assert not mapkeys.night_lighting(_hold_map())


# --- test_removedkeys ---


class _Refused(Exception):
    pass


def test_a_removed_key_is_refused_and_named() -> None:
    with pytest.raises(_Refused, match="cfg: removed key warm_games: the warm start was removed"):
        reject_removed_keys(
            {"seed": 1, "warm_games": 3}, {"warm_games", "bc_groups"}, "the warm start was removed", _Refused, "cfg"
        )


def test_every_removed_key_is_named_in_sorted_order() -> None:
    with pytest.raises(_Refused, match="removed key bc_groups, warm_games:"):
        reject_removed_keys({"warm_games": 1, "bc_groups": 2}, {"warm_games", "bc_groups"}, "gone", _Refused)


def test_a_mapping_without_removed_keys_passes() -> None:
    reject_removed_keys({"seed": 1}, {"warm_games"}, "gone", _Refused)


# --- test_team_cap ---


def test_a_team_of_twenty_five_is_accepted_and_twenty_six_is_not() -> None:
    assert TrainConfig(level2_attackers=25, level2_exam_defenders=(25,)).max_team_bots == 25
    with pytest.raises(ValidationError, match="max_team_bots"):
        TrainConfig(level2_exam_defenders=(15, 26))
    with pytest.raises(ValidationError, match="max_team_bots"):
        TrainConfig(level2_defender_range=(5, 26))
    with pytest.raises(ValidationError):
        TrainConfig(max_team_bots=26)


def test_training_draws_5_to_25_defenders_and_the_exam_has_what_the_engine_sets_for_six() -> None:
    reads = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())["static_reads"]
    engine = dict(next(r["expected"] for r in reads if r["name"] == "round.defender_count"))
    config = TrainConfig()
    assert config.level2_attackers == 6
    assert config.level2_exam_defenders == (engine[6], 25)
    with pytest.raises(ValidationError, match="level2_exam_defenders"):
        TrainConfig(level2_exam_defenders=(25, 25))
    assert config.level2_defender_range == (engine[1], 25)
    assert config.level2_most_defenders_share == 0.5
    with pytest.raises(ValidationError, match="level2_most_defenders_share"):
        TrainConfig(level2_most_defenders_share=1.5)
    with pytest.raises(ValidationError, match="level2_defender_range"):
        TrainConfig(level2_defender_range=(0, 24))


def test_a_lower_cap_refuses_a_larger_team() -> None:
    with pytest.raises(ValidationError, match="max_team_bots"):
        TrainConfig(level2_attackers=25, level2_exam_defenders=(25,), max_team_bots=24)


# --- test_episode_end ---


def _done(ticks: int, first: int | None) -> np.ndarray:
    flags = np.zeros(ticks, bool)
    if first is not None:
        flags[first:] = True
    return flags


@pytest.mark.parametrize(
    ("first", "expected"),
    [
        (15, {"tick": 16, "kind": "goal"}),
        (0, {"tick": 1, "kind": "goal"}),
        (89, {"tick": 89, "kind": "goal"}),
        (None, {"tick": 89, "kind": "time"}),
    ],
)
def test_an_episode_ends_the_frame_after_its_goal_step_or_at_the_time_limit(
    first: int | None, expected: dict[str, object]
) -> None:
    assert _episode_end(_done(90, first)) == expected
