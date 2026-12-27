"""The region sampler and the level-0 environment on regions of maps built in code."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import replace
from pathlib import Path
from typing import Any, TypedDict, Unpack

import jax
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import regions as regions_module
from mapgen.sim.calibrate import HELD_OUT, SPLIT_SEED, split
from mapgen.sim.level0env import Level0Config, reset, rollout, scores, scripted_policy
from mapgen.sim.level0exam import exam_config
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.regions import (
    CALIBRATION_HELD_OUT_MAPS,
    REGION_HELD_OUT_MAPS,
    STOCK_MAPS,
    WORKSHOP_MAPS,
    Region,
    RegionError,
    RegionSource,
    held_out_maps,
    sample_long_regions,
    sample_regions,
)
from tests.sim.test_hullfield import _boxes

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


def _signature(regions: tuple[Any, ...]) -> list[tuple[Any, ...]]:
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
    assert held_out_maps(list(STOCK_MAPS)) == held_out_maps(list(reversed(STOCK_MAPS)))


def _seeded_four(names: list[str]) -> set[str]:
    # The seeded split the pinned sets replace: seed 1, four held out.
    return {str(n) for n in np.random.default_rng(1).permutation(sorted(names))[:4]}


def test_each_pinned_held_out_set_equals_the_seeded_split_it_replaces() -> None:
    twelve = [n for n in STOCK_MAPS if n != "buhriz_coop"]
    assert _seeded_four(list(STOCK_MAPS)) == REGION_HELD_OUT_MAPS
    assert _seeded_four(twelve) == CALIBRATION_HELD_OUT_MAPS
    assert held_out_maps() == REGION_HELD_OUT_MAPS


def test_adding_a_corpus_map_does_not_change_the_held_out_maps() -> None:
    grown = [*STOCK_MAPS, *WORKSHOP_MAPS]
    assert held_out_maps(grown) == held_out_maps(list(STOCK_MAPS)) == REGION_HELD_OUT_MAPS
    assert held_out_maps() == REGION_HELD_OUT_MAPS
    twelve = [n for n in STOCK_MAPS if n != "buhriz_coop"]
    assert split([*twelve, *WORKSHOP_MAPS], SPLIT_SEED, HELD_OUT)[1] == sorted(CALIBRATION_HELD_OUT_MAPS)
    assert not set(WORKSHOP_MAPS) & (set(STOCK_MAPS) | REGION_HELD_OUT_MAPS | CALIBRATION_HELD_OUT_MAPS)


def test_a_region_has_height_differences_and_stairs() -> None:
    region = sample_regions(_sources("a_coop", "b_coop"), 1, 1, holdout=False, held_out={"b_coop"})[0]
    assert region.height_span >= 40.0
    assert max(len(n) for n in region.neighbors) >= 2


def test_a_height_requirement_that_no_region_meets_is_an_error() -> None:
    with pytest.raises(RegionError):
        sample_regions(_sources("a_coop"), 1, 1, holdout=False, held_out=(), min_height_span=10_000.0)


def _wall(x: float) -> CollisionMesh:
    """A tall wall across the row at `x`, 16 units thick. It is a closed solid, as every wall of a real mesh is: the
    sight field holds no other face, so a bare plane would stop no view."""
    return _boxes((x - 8.0, -500.0, -500.0, x + 8.0, 500.0, 5000.0))


def test_a_target_behind_a_prop_is_out_of_sight() -> None:
    open_region = sample_regions(_sources("a_coop"), 1, 1, holdout=False, held_out=())[0]
    assert open_region.visible.all()
    walled = sample_regions(_sources("a_coop", mesh=_wall(2.5 * STEP)), 1, 1, holdout=False, held_out=())[0]
    behind = walled.centers[:, 0] > 2.5 * STEP
    assert behind.any()
    assert (~behind).any()
    assert not walled.visible[np.ix_(behind, ~behind)].any()
    assert walled.visible[np.ix_(behind, behind)].all()


# Each size of batch, map set and episode compiles a reset (about 8 s) and a step (about 6 s), so the tests share these.
SMALL = Level0Config(batch=8, episode_seconds=1.0)
EXAM_BATCH = 16


def _config(**changes: object) -> Level0Config:
    return replace(SMALL, region_sources=_sources(*NAMES), region_count=4, held_out=tuple(HELD), **changes)


def test_a_region_stage_plays_the_same_bytes_twice() -> None:
    def play() -> bytes:
        played = rollout(jax.random.key(5), _config(), scripted_policy)
        return b"".join(np.asarray(x).tobytes() for x in jax.tree.leaves(played))

    assert play() == play()


def test_the_learner_hits_only_a_target_in_sight() -> None:
    config = replace(SMALL, region_sources=_sources("a_coop", mesh=_wall(2.5 * STEP)), region_count=1)
    config = replace(config, batch=32, episode_seconds=3.0)
    state, _ = reset(jax.random.key(2), config)
    assert not np.asarray(state.visible).all()
    # The same wall, behind the end of the row. With no mesh at all the maps would compile a second reset.
    open_config = replace(config, region_sources=_sources("a_coop", mesh=_wall(9.0 * STEP)))
    (open_map,) = open_config.maps()
    assert isinstance(open_map, Region)
    assert open_map.visible.all()
    walled = scores(rollout(jax.random.key(2), config, scripted_policy))["hit_rate"]
    clear = scores(rollout(jax.random.key(2), open_config, scripted_policy))["hit_rate"]
    assert clear > walled


def test_the_exam_targets_stand_on_other_floors_of_held_out_regions() -> None:
    config = exam_config(_config(), "mixed", EXAM_BATCH)
    assert config.holdout
    assert {m.name.split("@")[0] for m in config.maps()} <= HELD
    state, _ = reset(jax.random.key(1), config)
    learner = np.asarray(state.motors.position)[:, 0, 2]
    target = np.asarray(state.motors.position)[:, 1, 2]
    assert (np.abs(learner - target) >= 48.0).all()


class _Sampling(TypedDict, total=False):
    min_height_span: float


def _fresh(tmp_path: Path, **kwargs: Unpack[_Sampling]) -> tuple[tuple[Any, ...], int]:
    """Sample as a new process would: nothing in memory, the sources built again, the folder kept."""
    regions_module.clear_memory()
    before = regions_module.builds
    regions = sample_regions(_sources(*NAMES), 6, 3, holdout=False, held_out=HELD, cache=tmp_path, **kwargs)
    return regions, regions_module.builds - before


def test_a_second_start_loads_the_saved_regions_and_gets_the_same_ones(tmp_path: Path) -> None:
    first, built = _fresh(tmp_path)
    assert built == 1
    second, built_again = _fresh(tmp_path)
    assert built_again == 0
    assert _signature(second) == _signature(first)
    assert [r.edge_kinds for r in second] == [r.edge_kinds for r in first]
    assert [r.neighbors for r in second] == [r.neighbors for r in first]
    assert len(list(tmp_path.glob("regions-*.json"))) == 1


def test_changed_inputs_sample_the_regions_again(tmp_path: Path) -> None:
    _fresh(tmp_path)
    _, built = _fresh(tmp_path, min_height_span=1.0)
    assert built == 1
    regions_module.clear_memory()
    before = regions_module.builds
    other = {n: RegionSource(_line(n, count=9), None) for n in NAMES}
    sample_regions(other, 6, 3, holdout=False, held_out=HELD, cache=tmp_path)
    assert regions_module.builds - before == 1
    assert len(list(tmp_path.glob("regions-*.json"))) == 3


def test_a_damaged_saved_file_is_sampled_again(tmp_path: Path) -> None:
    first, _ = _fresh(tmp_path)
    (saved,) = tmp_path.glob("regions-*.json")
    saved.write_bytes(b"{")
    second, built = _fresh(tmp_path)
    assert built == 1
    assert _signature(second) == _signature(first)


def test_a_restarted_region_stage_loads_its_scenarios_and_plays_the_same_bytes(tmp_path: Path) -> None:
    def play() -> tuple[bytes, int]:
        regions_module.clear_memory()
        before = regions_module.builds
        config = _config(region_cache=tmp_path)
        played = rollout(jax.random.key(5), config, scripted_policy)
        training = np.asarray(played.rewards).tobytes()
        exam = exam_config(config, "mixed", EXAM_BATCH)
        held_out = np.asarray(rollout(jax.random.key(6), exam, scripted_policy).rewards).tobytes()
        return training + held_out, regions_module.builds - before

    fresh, built = play()
    assert built == 2  # the training regions and the hold-out regions
    restarted, built_again = play()
    assert built_again == 0
    assert restarted == fresh


def test_a_share_of_the_regions_holds_a_ladder_wherever_the_maps_have_one() -> None:
    sources = {n: RegionSource(_line(n, count=40), None) for n in NAMES}
    regions = sample_regions(sources, 12, 5, holdout=False, held_out=HELD, radius=300.0, max_areas=8)
    with_ladder = sum("ladder" in r.edge_kinds.values() for r in regions)
    assert with_ladder >= 12 // regions_module.STRATUM_PERIOD


def _long_sources(*names: str) -> dict[str, RegionSource]:
    return {n: RegionSource(_line(n, count=400, rise=0.0), None) for n in names}


def test_a_long_range_region_spans_more_than_the_long_range() -> None:
    regions = sample_long_regions(_long_sources(*NAMES), 4, 2, holdout=False, held_out=HELD)
    assert max(r.farthest_pair for r in regions) > 3000.0
    default = sample_regions(_long_sources(*NAMES), 4, 2, holdout=False, held_out=HELD)
    assert max(r.farthest_pair for r in default) < 1300.0


def test_long_range_regions_are_byte_identical_across_samples() -> None:
    first = sample_long_regions(_long_sources(*NAMES), 4, 2, holdout=False, held_out=HELD)
    regions_module.clear_memory()
    second = sample_long_regions(_long_sources(*NAMES), 4, 2, holdout=False, held_out=HELD)
    assert _signature(first) == _signature(second)
    assert regions_module._encode(first, "k") == regions_module._encode(second, "k")


def test_a_saved_file_of_an_older_version_is_sampled_again(tmp_path: Path) -> None:
    _fresh(tmp_path)
    (path,) = tmp_path.glob("regions-*.json")
    old = path.read_bytes().replace(b'"version": %d' % regions_module.CACHE_VERSION, b'"version": 4')
    assert old != path.read_bytes()
    path.write_bytes(old)
    assert _fresh(tmp_path)[1] == 1


def test_a_saved_region_with_a_mesh_loads_identical_and_small(tmp_path: Path) -> None:
    sources = _sources("a_coop", mesh=_wall(2.5 * STEP))
    built = sample_regions(sources, 2, 1, holdout=False, held_out=(), cache=tmp_path)
    assert built[0].sight is not None
    assert built[0].floors is not None
    assert built[0].link_floors is not None
    regions_module.clear_memory()
    before = regions_module.builds
    loaded = sample_regions(sources, 2, 1, holdout=False, held_out=(), cache=tmp_path)
    assert regions_module.builds == before
    for a, b in zip(built, loaded, strict=True):
        assert a.sight is not None
        assert b.sight is not None
        assert (a.sight.shape, a.sight.dtype) == (b.sight.shape, b.sight.dtype)
        assert a.sight.tobytes() == b.sight.tobytes()
        assert a.floors is not None
        assert b.floors is not None
        assert a.floors.tobytes() == b.floors.tobytes()
        assert a.link_floors is not None
        assert b.link_floors is not None
        assert a.link_floors.tobytes() == b.link_floors.tobytes()  # NaN positions included
    (path,) = tmp_path.glob("regions-*.json")
    sight_bytes = sum(r.sight.size for r in built if r.sight is not None)
    assert path.stat().st_size < sight_bytes // 2 + 20000  # a text list of ints took 3 bytes per cell


def test_sight_cast_in_one_batch_equals_sight_cast_pair_by_pair() -> None:
    one = _sources("a_coop", mesh=_wall(2.5 * STEP))["a_coop"]
    two = _sources("a_coop", mesh=_wall(2.5 * STEP))["a_coop"]
    ids = [a.id for a in one.sim.areas][:8]
    keys = [(t, a) for t in ids for a in ids]
    one.grid_sees_many(keys)
    assert any(not one.grid_sees(*k).all() for k in keys)
    for key in keys:
        assert one.grid_sees(*key).tobytes() == two.grid_sees(*key).tobytes()


def test_sources_of_the_same_folder_are_read_once_per_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reads: list[Path] = []

    def reading(folder: Path, names: Collection[str] = regions_module.STOCK_MAPS) -> dict[str, Any]:
        reads.append(folder)
        return {name: object() for name in names}

    monkeypatch.setattr(regions_module, "load_sources", reading)
    regions_module.clear_memory()
    try:
        first = regions_module.shared_sources(tmp_path, ("a_coop", "b_coop"))
        second = regions_module.shared_sources(tmp_path, ("b_coop", "a_coop"))
        assert len(reads) == 1
        assert all(first[name] is second[name] for name in first)
        regions_module.shared_sources(tmp_path, ("a_coop",))
        assert len(reads) == 2
    finally:
        regions_module.clear_memory()


def test_level_two_holds_out_the_calibration_maps(tmp_path: Path) -> None:
    from mapgen.sim.level2stage import _stock_paths  # noqa: PLC0415

    training, held = _stock_paths(tmp_path)
    assert {Path(p).stem for p in held} == CALIBRATION_HELD_OUT_MAPS
    assert {Path(p).stem for p in training} == set(STOCK_MAPS) - CALIBRATION_HELD_OUT_MAPS - {"buhriz_coop"}


def _ladder_sources(spots: tuple[int, ...] = (5, 15, 25, 35)) -> dict[str, RegionSource]:
    """Two training maps (and a held-out one) of 40 areas in a row with ladders after the areas in `spots`."""
    out = {}
    for n in ("a_coop", "b_coop", "c_coop"):
        areas = tuple(_area(i, i * STEP, 0.0, i * 40.0) for i in range(40))
        edges = tuple(e for i in range(39) for e in _edge(i, i + 1, "ladder" if i in spots else "walk"))
        everyone = {a.id: [b.id for b in areas] for a in areas}
        out[n] = RegionSource(
            SimMap(n, None, areas, edges, visibility_matrix([a.id for a in areas], everyone), ()), None
        )
    return out


LADDER_DRAW: dict[str, Any] = {"held_out": frozenset({"b_coop"}), "radius": 300.0, "max_areas": 8}


def test_covering_ladders_gives_every_training_ladder_a_region() -> None:
    sources = _ladder_sources()
    plain = sample_regions(sources, 3, 5, holdout=False, **LADDER_DRAW)
    covered = sample_regions(sources, 3, 5, holdout=False, cover_ladders=True, **LADDER_DRAW)
    # Two training maps with four ladders each.
    assert regions_module.ladder_counts(plain)[0] < 8
    assert regions_module.ladder_counts(covered)[0] == 8
    assert _signature(covered[:3]) == _signature(plain)
    assert {r.map_name for r in covered} == {"a_coop", "c_coop"}


def test_covering_ladders_off_is_byte_identical_to_the_plain_draw() -> None:
    sources = _ladder_sources()
    first = sample_regions(sources, 6, 5, holdout=False, **LADDER_DRAW)
    again = sample_regions(sources, 6, 5, holdout=False, cover_ladders=False, **LADDER_DRAW)
    assert _signature(first) == _signature(again)


def test_covering_ladders_leaves_the_holdout_draw_alone() -> None:
    sources = _ladder_sources()
    plain = sample_regions(sources, 3, 5, holdout=True, **LADDER_DRAW)
    covered = sample_regions(sources, 3, 5, holdout=True, cover_ladders=True, **LADDER_DRAW)
    assert _signature(covered) == _signature(plain)


def test_covering_ladders_over_the_limit_is_an_error_that_names_the_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(regions_module, "MAX_LADDER_REGIONS", 3)
    with pytest.raises(RegionError, match=r"needs \d+ more regions"):
        sample_regions(_ladder_sources(), 1, 5, holdout=False, cover_ladders=True, **LADDER_DRAW)


def test_the_training_side_counts_its_ladders() -> None:
    sources = _ladder_sources()
    assert regions_module.training_ladder_total(sources, held_out={"b_coop"}, radius=300.0) == 8
    assert regions_module.training_ladder_total(sources, held_out=set(), radius=300.0) == 12


def test_reading_the_maps_says_so_once_on_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(regions_module, "load_sources", lambda _folder, names=(): {n: object() for n in names})
    regions_module.clear_memory()
    try:
        regions_module.shared_sources(tmp_path, ("a_coop", "b_coop"))
        regions_module.shared_sources(tmp_path, ("a_coop", "b_coop"))
    finally:
        regions_module.clear_memory()
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 2
    assert err[0].startswith("loading 2 map(s) from ")
    assert err[1].startswith("loaded the maps in ")
