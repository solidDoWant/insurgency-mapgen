"""The simulator map cut to one region."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch
from mapgen.sim.map import SimArea, SimDoor, SimEdge, SimMap, SimMapError, visibility_matrix, write_sim_map
from mapgen.sim.regionmap import region_sim_map
from mapgen.sim.regions import ExportedMap, Region, load_sources, sample_regions
from mapgen.sim.spawnpoints import HurtVolume
from tests.sim.support import with_rays_like_nav


def _area(i: int) -> SimArea:
    x = i * 100.0
    corners = ((x - 40, -40.0, 0.0), (x + 40, -40.0, 0.0), (x + 40, 40.0, 0.0), (x - 40, 40.0, 0.0))
    return SimArea(i, (x, 0.0, 0.0), 0, corners, None)


def _bits(n: int, i: int, j: int) -> bool:
    """Source sight: area i sees j when their ids differ by an odd number, or are equal."""
    return (i - j) % 2 == 1 or i == j


def _source() -> SimMap:
    ids = list(range(10, 20))
    areas = tuple(_area(i) for i in ids)
    edges = tuple(SimEdge(a, b, 100.0, 1.0, "walk") for a in ids for b in (a - 1, a + 1) if 10 <= b < 20)
    sees = {i: [j for j in ids if (i - j) % 2 == 1] for i in ids}
    door = SimDoor(1, "door", (0, 0, 0), (1, 1, 1), "touch", False, True, ((12, 13), (13, 14), (14, 15), (15, 16)))
    sim = SimMap("code_map", 3, areas, edges, visibility_matrix(ids, sees), (), doors=(door,))
    return with_rays_like_nav(sim)


def _region(ids: tuple[int, ...]) -> Region:
    n = len(ids)
    return Region("code_map", ids[0], ids, np.zeros((n, 3), np.float32), ((),) * n, np.eye(n, dtype=np.bool_))


IDS = (13, 14, 15, 17)


def test_the_cut_map_has_exactly_the_region_areas() -> None:
    cut = region_sim_map(_source(), _region(IDS))
    assert [a.id for a in cut.areas] == list(IDS)
    assert cut.stages == ()


def test_the_cut_map_keeps_only_edges_with_both_ends_inside() -> None:
    cut = region_sim_map(_source(), _region(IDS))
    assert {(e.source, e.target) for e in cut.edges} == {(13, 14), (14, 13), (14, 15), (15, 14)}


def test_sight_inside_equals_the_source_for_every_pair() -> None:
    source = _source()
    cut = region_sim_map(source, _region(IDS))
    for matrix, cut_matrix in ((source.visibility, cut.visibility), (source.ray_visibility, cut.ray_visibility)):
        assert matrix is not None
        assert cut_matrix is not None
        src = np.unpackbits(matrix, axis=1)
        out = np.unpackbits(cut_matrix, axis=1)
        for i, a in enumerate(IDS):
            for j, b in enumerate(IDS):
                assert out[i, j] == src[a - 10, b - 10]
    assert cut.visibility.shape == (4, 1)


def test_doors_keep_only_crossings_inside() -> None:
    cut = region_sim_map(_source(), _region(IDS))
    assert [d.crossings for d in cut.doors] == [((13, 14), (14, 15))]
    assert region_sim_map(_source(), _region((10, 11, 19, 18))).doors == ()


# What a region changes on purpose, by the fields of the map classes.
CUT = {
    *("map_name", "attacking_team", "areas", "edges", "visibility", "stages", "bsp_path", "nav_sha256"),
    *("ray_visibility", "doors", "climb_areas", "climb_edges", "blocked_links", "hull_field", "region", "water"),
}


def test_a_region_keeps_all_else_that_the_map_holds_in_its_class() -> None:
    plain = _source()
    held = {f.name: getattr(plain, f.name) for f in fields(SimMap)}
    hurts = (HurtVolume(15.0, (((1.0, 0.0, 0.0, 5.0),),)),)
    # Any value does for the fields that are only handed on; a new field of a class needs one here or a place in `CUT`.
    others = {"fog_controllers": ("fog",), "fog_volumes": ("volume",), "night_lighting": True, "hurts": hurts}
    others["mesh_path"] = Path("mesh")
    source = ExportedMap(**{**held, **others})  # ty: ignore[invalid-argument-type]
    assert {f.name for f in fields(source)} == CUT | set(others)
    cut = region_sim_map(source, _region(IDS))
    assert type(cut) is ExportedMap
    assert {name: getattr(cut, name) for name in others} == others


def test_a_region_with_an_unknown_area_is_refused() -> None:
    with pytest.raises(SimMapError):
        region_sim_map(_source(), _region((13, 99)))


def test_cutting_twice_gives_the_same_bytes(tmp_path: Path) -> None:
    first = write_sim_map(region_sim_map(_source(), _region(IDS)), tmp_path / "a")
    second = write_sim_map(region_sim_map(_source(), _region(IDS)), tmp_path / "b")
    assert first.read_bytes() == second.read_bytes()
    for name in ("simvis", "simray"):
        assert (tmp_path / "a" / f"code_map@13.{name}.npy").read_bytes() == (
            tmp_path / "b" / f"code_map@13.{name}.npy"
        ).read_bytes()


@pytest.mark.corpus
def test_sampled_stock_regions_build_a_jax_batch(corpus_dir: Path) -> None:
    sources = load_sources(corpus_dir, ["market_coop"])
    regions = sample_regions(sources, 3, 1, holdout=False, held_out=())
    for region in regions:
        cut = region_sim_map(sources[region.map_name].sim, region)
        assert len(cut.areas) == len(region.area_ids)
        spec = AgentSpec(team=2, routes=((cut.areas[0].id, cut.areas[-1].id),))
        JaxBatch(cut, [spec], seed=1, rounds=1, time_limit=5.0)
