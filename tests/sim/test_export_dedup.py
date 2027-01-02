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
from srctools.bsp import BSP_LUMPS

from mapgen.geometry import collision
from mapgen.geometry.collision import CollisionMesh, load_collision_mesh
from mapgen.geometry.materials import UNKNOWN, material_name
from mapgen.model import bsp_file
from mapgen.sim import _cuda_hull_links, borderledges, boxwalk, hullfield, hullroutes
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
