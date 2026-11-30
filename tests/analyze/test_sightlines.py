"""Sightline sampling, visibility counts, long lanes and the analyzer on the checkpoint fixture."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mapgen.analyze import registered, write
from mapgen.analyze.sightlines import find_lanes
from mapgen.geometry.collision import CollisionMesh
from mapgen.model.nav import load_nav
from mapgen.model.sightlines import Field, Samples, measure_field, sample_eyes, segments_cross_polyline

FIXTURES = Path(__file__).parents[1] / "fixtures"
EMPTY = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))


def box(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> CollisionMesh:
    """A closed box whose faces wind counter-clockwise seen from outside."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    vertices = [
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    ]
    faces = [
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
        (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
    ]  # fmt: skip
    return CollisionMesh(vertices, faces)


def line_of_samples(count: int, step: float = 100.0) -> Samples:
    eyes = np.array([(step * i, 0.0, 0.0) for i in range(count)])
    return Samples(eyes, np.arange(count, dtype=np.int64), np.ones(count), 0, count)


def test_points_inside_a_closed_box_are_inside_solid_and_points_outside_are_not() -> None:
    mesh = box((0, 0, 0), (100, 100, 100))
    points = [(50, 50, 50), (10, 90, 20), (150, 50, 50), (50, 50, 150), (-5, -5, -5)]
    assert mesh.inside_solid(points).tolist() == [True, True, False, False, False]


def test_eye_samples_inside_solid_are_skipped_and_counted_not_moved() -> None:
    nav = load_nav(FIXTURES / "fixture_checkpoint" / "fixture_checkpoint.nav")
    open_samples = sample_eyes(nav, EMPTY)
    assert open_samples.skipped_inside_solid == 0
    assert open_samples.total == len(open_samples.eyes)
    everything = box((-1e5, -1e5, -1e5), (1e5, 1e5, 1e5))
    walled = sample_eyes(nav, everything)
    assert walled.skipped_inside_solid == open_samples.total
    assert len(walled.eyes) == 0


def test_large_areas_get_a_grid_of_samples_and_the_weights_add_up_to_the_floor() -> None:
    nav = load_nav(FIXTURES / "fixture_checkpoint" / "fixture_checkpoint.nav")
    coarse = sample_eyes(nav, EMPTY, grid_spacing=1e9)
    fine = sample_eyes(nav, EMPTY, grid_spacing=64.0)
    assert len(coarse.eyes) == len(nav.areas)
    assert len(fine.eyes) > len(coarse.eyes)
    assert abs(fine.weights.sum() - coarse.weights.sum()) < 1e-6 * coarse.weights.sum()


def test_a_wall_blocks_the_pairs_it_stands_between() -> None:
    samples = line_of_samples(4)
    open_field = measure_field(EMPTY, samples)
    assert open_field.cast_pairs == 6
    assert len(open_field.lengths) == 6
    assert open_field.longest.tolist() == [300.0, 200.0, 200.0, 300.0]
    wall = CollisionMesh([(150, -50, -50), (150, 50, -50), (150, 50, 50), (150, -50, 50)], [(0, 1, 2), (0, 2, 3)])
    walled = measure_field(wall, samples)
    assert sorted(walled.lengths.tolist()) == [100.0, 100.0]
    assert walled.longest.tolist() == [100.0, 100.0, 100.0, 100.0]


def test_pairs_beyond_the_range_are_not_cast() -> None:
    field = measure_field(EMPTY, line_of_samples(4), max_range=250.0)
    assert sorted(field.lengths.tolist()) == [100.0, 100.0, 100.0, 200.0, 200.0]


def test_a_budget_below_the_pair_count_samples_by_seed_and_each_pair_counts_for_more() -> None:
    samples = line_of_samples(40)
    a = measure_field(EMPTY, samples, max_short_pairs=100, seed=3)
    b = measure_field(EMPTY, samples, max_short_pairs=100, seed=3)
    c = measure_field(EMPTY, samples, max_short_pairs=100, seed=4)
    assert a.cast_pairs < a.candidate_pairs == 780
    assert a.lengths.tolist() == b.lengths.tolist()
    assert a.lengths.tolist() != c.lengths.tolist()
    assert abs(a.pair_weights.sum() - 780) < 0.4 * 780


def test_segments_crossing_a_polyline_seen_from_above() -> None:
    polyline = np.array([(0.0, 0.0, 0.0), (100.0, 0.0, 50.0)])
    starts = np.array([(50.0, -10.0, 0.0), (50.0, 10.0, 0.0), (50.0, 0.0, 0.0), (150.0, -10.0, 0.0)])
    ends = np.array([(50.0, 10.0, 90.0), (50.0, 20.0, 0.0), (50.0, 30.0, 0.0), (150.0, 10.0, 0.0)])
    assert segments_cross_polyline(starts, ends, polyline).tolist() == [True, False, True, False]


def make_field(lengths: list[float]) -> Field:
    count = len(lengths)
    eyes = np.zeros((2 * count, 3))
    for k, length in enumerate(lengths):
        eyes[2 * k] = (0.0, 10.0 * k, 0.0)
        eyes[2 * k + 1] = (length, 10.0 * k, 0.0)
    samples = Samples(eyes, np.arange(2 * count), np.ones(2 * count), 0, 2 * count)
    ends = np.array([(2 * k, 2 * k + 1) for k in range(count)])
    return Field(
        samples, np.zeros(2 * count), np.zeros(2 * count), np.array(lengths), np.ones(count), ends, count, count
    )


def test_a_lane_needs_the_threshold_length_and_an_approach_crossing() -> None:
    approaches = [{"stage": 0, "approaches": [{"polyline": [(50.0, -100.0, 0.0), (50.0, 100.0, 0.0)]}]}]
    # Lengths 99 and 100 against a threshold of 100: only the second is a lane.
    count, lanes = find_lanes(make_field([99.0, 100.0]), approaches, 100.0)
    assert count == 1
    assert lanes[0]["length"] == 100.0
    assert lanes[0]["crosses"] == [{"stage": 0, "approach": 0}]
    # Lane of 200 that ends before the approach does not cross it.
    far = [{"stage": 0, "approaches": [{"polyline": [(500.0, -100.0, 0.0), (500.0, 100.0, 0.0)]}]}]
    assert find_lanes(make_field([200.0]), far, 100.0)[0] == 0


def test_checkpoint_fixture_document_has_the_distribution_and_is_deterministic(tmp_path: Path) -> None:
    analyzer = registered()["sightlines"]
    target = write(analyzer, FIXTURES, "fixture_checkpoint", tmp_path)
    document = json.loads(target.read_bytes())
    assert document["schema"] == {"name": "sightlines", "version": 1}
    results = document["results"]
    assert results["parameters"]["grid_spacing"] == 256.0
    assert results["samples"]["skipped_inside_solid"] == 0
    assert results["pairs"]["visible"] > 0
    assert len(results["per_sample"]) == results["samples"]["used"]
    assert sum(results["length_histogram"]["estimated_pairs"]) == results["pairs"]["visible"]
    assert target.read_bytes() == write(analyzer, FIXTURES, "fixture_checkpoint", tmp_path).read_bytes()
