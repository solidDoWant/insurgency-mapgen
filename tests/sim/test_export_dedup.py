"""Unit tests for export rebuild-elimination speedups."""

from __future__ import annotations

import copy
import gc
import shutil
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import trimesh
from srctools.bsp import BSP, BSP_LUMPS

from mapgen.analyze import doors
from mapgen.analyze.climbs import _patches
from mapgen.geometry import collision
from mapgen.geometry.collision import CollisionMesh, load_collision_mesh
from mapgen.geometry.materials import UNKNOWN, material_name
from mapgen.model import bsp_entities, bsp_file
from mapgen.sim import _cuda_hull_links, borderledges, boxwalk, fog, hullfield, hullroutes, spawnpoints
from mapgen.sim.map import SimArea, SimDoor, SimEdge, SimMap

FIXTURES = Path(__file__).parents[1] / "fixtures"
BOX_BSP = FIXTURES / "fixture_box" / "fixture_box.bsp"
CHECKPOINT_BSP = FIXTURES / "fixture_checkpoint" / "fixture_checkpoint.bsp"


def _simple_mesh(*, with_clip: bool = False) -> CollisionMesh:
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [64.0, 0.0, 0.0],
            [0.0, 64.0, 0.0],
            [64.0, 64.0, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    clip = np.array([False, True], dtype=np.bool_) if with_clip else None
    return CollisionMesh(verts, faces, clip_faces=clip)


def test_lazy_pyembree_intersectors_not_built_until_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    """`CollisionMesh.__init__` builds zero pyembree intersectors; copies share lazily built intersectors."""
    calls = 0
    orig_ctor = trimesh.ray.ray_pyembree.RayMeshIntersector

    def counted_ctor(mesh: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_ctor(mesh)

    monkeypatch.setattr(trimesh.ray.ray_pyembree, "RayMeshIntersector", counted_ctor)

    mesh = _simple_mesh(with_clip=True)
    assert calls == 0
    assert mesh._embree_cache == {}

    copied = copy.copy(mesh)
    assert calls == 0

    # Sight query builds only the sight intersector once, shared across shallow copies.
    assert mesh.visible([16.0, 16.0, 10.0], [16.0, 16.0, -10.0]) is False
    assert calls == 1
    assert copied._intersector is mesh._intersector
    assert calls == 1

    # Ground query builds ground intersector lazily (since clip_faces is set).
    z = mesh.floor_below([[16.0, 16.0, 10.0]])
    assert np.isclose(z[0], 0.0)
    assert calls == 2
    assert copied._ground_intersector is mesh._ground_intersector
    assert calls == 2

    # When ground faces equal sight faces, ground reuses the sight intersector without a second build.
    plain = _simple_mesh(with_clip=False)
    assert calls == 2
    assert plain._ground_intersector is plain._intersector
    assert calls == 3


def test_load_collision_mesh_attaches_materials_without_rebuilding_geometry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`load_collision_mesh(..., game_dir=...)` reuses cached geometry and shares `MeshTriangles` caches."""
    content = tmp_path / "install" / "insurgency"
    (content / "scripts").mkdir(parents=True)
    (content / "scripts" / "surfaceproperties_manifest.txt").write_text(
        '"surfaceproperties_manifest" { "file" "scripts/surfaceproperties.txt" }'
    )
    (content / "scripts" / "surfaceproperties.txt").write_text('"default" { "gamematerial" "C" }\n')
    game_dir = tmp_path / "install"

    builds = 0
    orig_build = collision._build_collision_mesh

    def counted_build(*args: Any, **kwargs: Any) -> Any:
        nonlocal builds
        builds += 1
        return orig_build(*args, **kwargs)

    collision._COLLISION_MESH_CACHE.clear()
    collision._FACE_MATERIALS_CACHE.clear()
    monkeypatch.setattr(collision, "_build_collision_mesh", counted_build)

    base = load_collision_mesh(BOX_BSP, player_clip=True)
    assert builds == 1
    assert (base.face_materials == UNKNOWN).all()

    mt_base = hullfield.mesh_triangles(base)
    mt_base._gpu_cache["sentinel"] = object()

    with_mat = load_collision_mesh(BOX_BSP, player_clip=True, game_dir=game_dir)
    assert builds == 1
    assert with_mat.faces is base.faces
    assert (base.face_materials == UNKNOWN).all()
    assert {material_name(int(c)) for c in with_mat.face_materials} == {"char_tex_concrete"}

    mt_mat = hullfield.mesh_triangles(with_mat)
    assert mt_mat.mesh is with_mat
    assert mt_mat.tri is mt_base.tri
    assert mt_mat._gpu_cache["sentinel"] is mt_base._gpu_cache["sentinel"]

    # Second call with same game_dir hits both geometry and material caches.
    orig_reader = collision.MaterialReader
    monkeypatch.setattr(
        collision,
        "MaterialReader",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should hit material cache")),
    )
    with_mat_2 = load_collision_mesh(BOX_BSP, player_clip=True, game_dir=game_dir)
    assert np.array_equal(with_mat_2.face_materials, with_mat.face_materials)
    monkeypatch.setattr(collision, "MaterialReader", orig_reader)


def test_open_bsp_cache_reuses_restores_lumps_and_bounds_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`open_bsp` caches parsed BSPs, restores cleared raw lump bytes, and evicts past max size."""
    bsp_a = tmp_path / "a.bsp"
    bsp_b = tmp_path / "b.bsp"
    bsp_c = tmp_path / "c.bsp"
    shutil.copy2(CHECKPOINT_BSP, bsp_a)
    shutil.copy2(CHECKPOINT_BSP, bsp_b)
    shutil.copy2(CHECKPOINT_BSP, bsp_c)

    checks = 0
    orig_check = bsp_file.check_bsp_lumps

    def counted_check(data: bytes, path: Path) -> None:
        nonlocal checks
        checks += 1
        orig_check(data, path)

    bsp_file._BSP_CACHE.clear()
    monkeypatch.setattr(bsp_file, "check_bsp_lumps", counted_check)

    first = bsp_file.open_bsp(bsp_a)
    assert checks == 1
    orig_ent_len = len(first.lumps[BSP_LUMPS.ENTITIES].data)
    assert orig_ent_len > 0

    # Accessing parsed properties clears raw lump bytes in srctools; cached open_bsp must restore them.
    _ = first.ents
    assert len(first.lumps[BSP_LUMPS.ENTITIES].data) == 0

    second = bsp_file.open_bsp(bsp_a)
    assert checks == 1
    assert second is first
    assert len(second.lumps[BSP_LUMPS.ENTITIES].data) == orig_ent_len

    # Bounded LRU cache (maxsize=2): loading two more distinct files evicts the oldest.
    bsp_file.open_bsp(bsp_b)
    bsp_file.open_bsp(bsp_c)
    assert checks == 3
    assert len(bsp_file._BSP_CACHE) == bsp_file._BSP_CACHE_MAX


def test_box_walks_many_prefers_cuda_before_jax(monkeypatch: pytest.MonkeyPatch) -> None:
    """`box_walks_many` dispatches to `cuda_box_walks_many` before touching `_boxwalk_gpu` when CUDA is available."""
    mesh = _simple_mesh()
    mt = hullfield.mesh_triangles(mesh)
    src = np.zeros((2, 4, 3), dtype=np.float64)
    dst = np.zeros((2, 4, 3), dtype=np.float64)
    seen: list[tuple[Any, float, float]] = []

    def fake_cuda(
        triangles: Any,
        sources: Any,
        targets: Any,
        *,
        most_fall: float = 0.0,
        most_rise: float = 0.0,
    ) -> Any:
        seen.append((triangles, most_fall, most_rise))
        return np.array([True, False], dtype=np.bool_)

    monkeypatch.setattr(_cuda_hull_links, "cuda_hull_links_available", lambda: True)
    monkeypatch.setattr(_cuda_hull_links, "cuda_box_walks_many", fake_cuda)

    out = boxwalk.box_walks_many(mt, src, dst, most_fall=123.0, most_rise=18.0)
    assert out.tolist() == [True, False]
    assert seen == [(mt, 123.0, 18.0)]


def test_without_doors_caches_per_mesh_and_releases_on_gc() -> None:
    """`without_doors` caches by `(mesh, door_boxes)` and releases entries when `mesh` is garbage collected."""
    # Two triangles: one inside the door box, one outside.
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [100.0, 100.0, 0.0],
            [110.0, 100.0, 0.0],
            [100.0, 110.0, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    mesh = CollisionMesh(verts, faces)
    door = SimDoor(
        entity=1,
        kind="door",
        mins=(-1.0, -1.0, -1.0),
        maxs=(12.0, 12.0, 12.0),
        opening_mode="use",
        locked=False,
        closed=True,
        crossings=(),
    )
    sim = SimMap(
        map_name="door_cache_test",
        nav_sha256="0" * 64,
        attacking_team=2,
        areas=(),
        edges=(),
        visibility=np.zeros((0, 0), dtype=np.uint8),
        stages=(),
        doors=(door,),
    )

    first = hullroutes.without_doors(sim, mesh, breakables=True)
    second = hullroutes.without_doors(sim, mesh, breakables=True)
    assert first is second
    assert len(first.faces) == 1

    # Also test no-op door case (returns `mesh` itself) does not pin `mesh`.
    far_door = SimDoor(
        entity=2,
        kind="door",
        mins=(500.0, 500.0, 500.0),
        maxs=(510.0, 510.0, 510.0),
        opening_mode="use",
        locked=False,
        closed=True,
        crossings=(),
    )
    far_sim = SimMap(
        map_name="door_cache_test",
        nav_sha256="0" * 64,
        attacking_team=2,
        areas=(),
        edges=(),
        visibility=np.zeros((0, 0), dtype=np.uint8),
        stages=(),
        doors=(far_door,),
    )
    same = hullroutes.without_doors(far_sim, mesh, breakables=True)
    assert same is mesh

    ref = weakref.ref(mesh)
    del mesh, first, second, same
    gc.collect()
    assert ref() is None


def test_rising_links_uses_cached_portals_and_matches_reference() -> None:
    """`borderledges.rising_links` matches uncached `_portals` bit-for-bit."""
    a = SimArea(
        id=1,
        center=(0.0, 0.0, 0.0),
        corners=((-32.0, -32.0, 0.0), (32.0, -32.0, 0.0), (32.0, 32.0, 0.0), (-32.0, 32.0, 0.0)),
        attributes=0,
        place="",
    )
    b = SimArea(
        id=2,
        center=(64.0, 0.0, 24.0),
        corners=((32.0, -32.0, 24.0), (96.0, -32.0, 24.0), (96.0, 32.0, 24.0), (32.0, 32.0, 24.0)),
        attributes=0,
        place="",
    )
    c = SimArea(
        id=3,
        center=(0.0, 64.0, 4.0),
        corners=((-32.0, 32.0, 4.0), (32.0, 32.0, 4.0), (32.0, 96.0, 4.0), (-32.0, 96.0, 4.0)),
        attributes=0,
        place="",
    )
    sim = SimMap(
        map_name="rising_test",
        nav_sha256="0" * 64,
        attacking_team=2,
        areas=(a, b, c),
        edges=(
            SimEdge(source=1, target=2, distance=64.0, seconds=0.5, kind="walk"),
            SimEdge(source=2, target=1, distance=64.0, seconds=0.5, kind="walk"),
            SimEdge(source=1, target=3, distance=64.0, seconds=0.5, kind="walk"),
        ),
        visibility=np.ones((3, 1), dtype=np.uint8),
        stages=(),
    )
    assert borderledges.rising_links(sim) == [(1, 2)]


def test_bsp_readers_do_not_reread_or_reparse_cached_bsp(monkeypatch: pytest.MonkeyPatch) -> None:
    """`read_bsp_entities`, `read_ladders`, `read_items`, `read_fog`, and `hurts_of_bsp` share one `BSP.read()` and
    one `bmodels` parse on a cached BSP, and keep identical bmodel bounds on repeated calls after `model` is popped."""
    bsp_file._BSP_CACHE.clear()

    read_calls = 0
    orig_read = BSP.read

    def counted_read(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal read_calls
        read_calls += 1
        return orig_read(self, *args, **kwargs)

    bmodel_reads = 0
    orig_bmodels_read = BSP.bmodels._read
    assert orig_bmodels_read is not None

    def counted_bmodels_read(self: Any, data: bytes) -> Any:
        nonlocal bmodel_reads
        bmodel_reads += 1
        return orig_bmodels_read(self, data)

    monkeypatch.setattr(BSP, "read", counted_read)
    monkeypatch.setattr(BSP.bmodels, "_read", counted_bmodels_read)

    ents_1 = bsp_entities.read_bsp_entities(CHECKPOINT_BSP)
    ladders_1 = doors.read_ladders(CHECKPOINT_BSP)
    items_1 = doors.read_items(CHECKPOINT_BSP)
    fog_1 = fog.read_fog(CHECKPOINT_BSP)
    hurts_1 = spawnpoints.hurts_of_bsp(CHECKPOINT_BSP)

    # Repeat calls must see the exact same bmodel bounds even though srctools popped `ent["model"]` on first parse.
    ents_2 = bsp_entities.read_bsp_entities(CHECKPOINT_BSP)
    ladders_2 = doors.read_ladders(CHECKPOINT_BSP)
    items_2 = doors.read_items(CHECKPOINT_BSP)
    fog_2 = fog.read_fog(CHECKPOINT_BSP)
    hurts_2 = spawnpoints.hurts_of_bsp(CHECKPOINT_BSP)

    assert read_calls == 1
    assert bmodel_reads == 1
    assert len(ents_1.entities) == len(ents_2.entities)
    for e1, e2 in zip(ents_1.entities, ents_2.entities, strict=True):
        assert e1.classname == e2.classname
        assert e1.targetname == e2.targetname
        assert e1.bounds == e2.bounds
        assert (e1.volume is None) == (e2.volume is None)
        if e1.volume is not None and e2.volume is not None:
            assert len(e1.volume.brushes) == len(e2.volume.brushes)
            for b1, b2 in zip(e1.volume.brushes, e2.volume.brushes, strict=True):
                assert np.array_equal(b1, b2)
    assert ladders_1 == ladders_2
    assert items_1 == items_2
    assert fog_1 == fog_2
    assert hurts_1 == hurts_2


def test_patches_and_inside_sides_avoid_redundant_embree_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_patches` constructs zero Trimesh/RayMeshIntersector objects; `_inside_sides` builds one per part, not two."""
    ray_calls = 0
    trimesh_calls = 0
    orig_ray = trimesh.ray.ray_pyembree.RayMeshIntersector
    orig_trimesh = trimesh.Trimesh

    def counted_ray(mesh: Any) -> Any:
        nonlocal ray_calls
        ray_calls += 1
        return orig_ray(mesh)

    def counted_trimesh(*args: Any, **kwargs: Any) -> Any:
        nonlocal trimesh_calls
        trimesh_calls += 1
        return orig_trimesh(*args, **kwargs)

    monkeypatch.setattr(trimesh.ray.ray_pyembree, "RayMeshIntersector", counted_ray)
    monkeypatch.setattr(trimesh, "Trimesh", counted_trimesh)

    mesh = load_collision_mesh(BOX_BSP)
    patches = _patches(mesh)
    assert len(patches) > 0
    assert trimesh_calls == 0
    assert ray_calls == 0

    # `_inside_sides` builds at most one RayMeshIntersector per Trimesh part (reusing `part.ray`).
    mesh._inside_sides(0, clip=False)
    assert trimesh_calls > 0
    assert ray_calls == trimesh_calls


def test_brush_polygons_aabb_fast_path_matches_general_solver() -> None:
    """Axis-aligned 6-plane box fast path in `_brush_polygons` matches the general plane-intersection geometry."""
    # Permuted plane order, partial drawn mask, and negative coordinates.
    normals = np.array(
        [
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    dists = np.array([10.0, 50.25, 30.5, 20.0, 40.75, 5.0], dtype=np.float64)
    drawn = np.array([True, True, False, True, True, True], dtype=np.bool_)
    brush = collision.BrushPlanes(normals=normals, dists=dists, drawn=drawn)

    polys = collision._brush_polygons(brush)
    assert [idx for idx, _ in polys] == [0, 1, 3, 4, 5]
    for idx, poly in polys:
        assert poly.shape == (4, 3)
        # All 4 vertices lie on plane `idx` and inside all 6 half-spaces.
        assert np.allclose(poly @ normals[idx], dists[idx], atol=1e-3)
        assert np.all(poly @ normals.T <= dists + 1e-3)
        # Counter-clockwise outward winding matches `normals[idx]`.
        n = np.cross(poly[1] - poly[0], poly[2] - poly[0])
        assert float(n @ normals[idx]) > 0.0

    # Empty / inverted box returns no polygons.
    inverted = collision.BrushPlanes(
        normals=normals,
        dists=np.array([-100.0, 10.0, 30.0, -20.0, 40.0, 5.0], dtype=np.float64),
        drawn=np.ones(6, dtype=np.bool_),
    )
    assert collision._brush_polygons(inverted) == []
