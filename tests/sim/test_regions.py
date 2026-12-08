"""The region sampler and the level-0 environment on regions of maps built in code."""

from __future__ import annotations

from dataclasses import replace

import jax
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.level0env import Level0Config, reset, rollout, scores, scripted_policy
from mapgen.sim.level0exam import exam_config
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.regions import STOCK_MAPS, RegionError, RegionSource, held_out_maps, sample_regions

STEP = 96.0


def _area(i: int, x: float, y: float, z: float) -> SimArea:
    h = 40.0
    corners = ((x - h, y - h, z), (x + h, y - h, z), (x + h, y + h, z), (x - h, y + h, z))
    return SimArea(i, (x, y, z), 0, corners, None)


def _edge(a: int, b: int, kind: str = "walk") -> list[SimEdge]:
    return [SimEdge(a, b, STEP, 1.0, kind), SimEdge(b, a, STEP, 1.0, kind)]


def _line(name: str, count: int = 8, rise: float = 40.0) -> SimMap:
    """A row of areas along x that climbs `rise` units per area, joined by stairs, the last by a ladder."""
    areas = tuple(_area(i, i * STEP, 0.0, i * rise) for i in range(count))
    edges = tuple(e for i in range(count - 1) for e in _edge(i, i + 1, "ladder" if i == count - 2 else "walk"))
    everyone = {a.id: [b.id for b in areas] for a in areas}
    return SimMap(name, None, areas, edges, visibility_matrix([a.id for a in areas], everyone), ())


def _sources(*names: str, mesh: CollisionMesh | None = None) -> dict[str, RegionSource]:
    return {n: RegionSource(_line(n), mesh) for n in names}


NAMES = ("a_coop", "b_coop", "c_coop", "d_coop", "e_coop", "f_coop")
HELD = frozenset({"b_coop", "e_coop"})


def _signature(regions: tuple) -> list[tuple]:  # type: ignore[type-arg]
    return [(r.name, r.area_ids, r.centers.tobytes(), r.visible.tobytes()) for r in regions]


def test_the_same_seed_gives_the_same_regions() -> None:
    sources = _sources(*NAMES)
    first = sample_regions(sources, 6, 3, holdout=False, held_out=HELD)
    second = sample_regions(sources, 6, 3, holdout=False, held_out=HELD)
    assert _signature(first) == _signature(second)
    assert _signature(first) != _signature(sample_regions(sources, 6, 4, holdout=False, held_out=HELD))


def test_training_regions_never_come_from_a_held_out_map() -> None:
    sources = _sources(*NAMES)
    training = sample_regions(sources, 60, 1, holdout=False, held_out=HELD)
    held = sample_regions(sources, 60, 1, holdout=True, held_out=HELD)
    assert {r.map_name for r in training} == set(NAMES) - HELD
    assert {r.map_name for r in held} == HELD


def test_the_calibration_held_out_maps_are_four_of_the_stock_maps() -> None:
    held = held_out_maps()
    assert len(held) == 4
    assert held < set(STOCK_MAPS)
    assert held == held_out_maps(list(reversed(STOCK_MAPS)))


def test_a_region_has_height_differences_and_stairs() -> None:
    region = sample_regions(_sources("a_coop", "b_coop"), 1, 1, holdout=False, held_out={"b_coop"})[0]
    assert region.height_span >= 40.0
    assert max(len(n) for n in region.neighbors) >= 2


def test_a_height_requirement_that_no_region_meets_is_an_error() -> None:
    with pytest.raises(RegionError):
        sample_regions(_sources("a_coop"), 1, 1, holdout=False, held_out=(), min_height_span=10_000.0)


def _wall(x: float) -> CollisionMesh:
    """A thin tall wall across the row at `x`, in the plane x = const."""
    vertices = [(x, -500, -500), (x, 500, -500), (x, 500, 5000), (x, -500, 5000)]
    return CollisionMesh(vertices, [(0, 1, 2), (0, 2, 3)])


def test_a_target_behind_a_prop_is_out_of_sight() -> None:
    open_region = sample_regions(_sources("a_coop"), 1, 1, holdout=False, held_out=())[0]
    assert open_region.visible.all()
    walled = sample_regions(_sources("a_coop", mesh=_wall(2.5 * STEP)), 1, 1, holdout=False, held_out=())[0]
    behind = walled.centers[:, 0] > 2.5 * STEP
    assert behind.any()
    assert (~behind).any()
    assert not walled.visible[np.ix_(behind, ~behind)].any()
    assert walled.visible[np.ix_(behind, behind)].all()


SMALL = Level0Config(batch=8, episode_seconds=1.0)


def _config(**changes: object) -> Level0Config:
    return replace(SMALL, region_sources=_sources(*NAMES), region_count=4, held_out=tuple(HELD), **changes)  # type: ignore[arg-type]


def test_a_region_stage_plays_the_same_bytes_twice() -> None:
    def play() -> bytes:
        played = rollout(jax.random.key(5), _config(), scripted_policy)
        return b"".join(np.asarray(x).tobytes() for x in jax.tree.leaves(played))

    assert play() == play()


def test_the_learner_hits_only_a_target_in_sight() -> None:
    config = replace(SMALL, region_sources={"a_coop": RegionSource(_line("a_coop"), _wall(2.5 * STEP))}, region_count=1)
    config = replace(config, batch=32, episode_seconds=3.0)
    state, _ = reset(jax.random.key(2), replace(config, region_sources=config.region_sources))
    assert not np.asarray(state.visible).all()
    open_config = replace(config, region_sources=_sources("a_coop"))
    walled = scores(rollout(jax.random.key(2), config, scripted_policy))["hit_rate"]
    clear = scores(rollout(jax.random.key(2), open_config, scripted_policy))["hit_rate"]
    assert clear > walled


def test_the_exam_targets_stand_on_other_floors_of_held_out_regions() -> None:
    config = exam_config(_config(), "mixed", 16)
    assert config.holdout
    assert {m.name.split("@")[0] for m in config.maps()} <= HELD
    state, _ = reset(jax.random.key(1), config)
    learner = np.asarray(state.motors.position)[:, 0, 2]
    target = np.asarray(state.motors.position)[:, 1, 2]
    assert (np.abs(learner - target) >= 48.0).all()
