"""The collision mesh on the official maps: build and ray-cast time, determinism, and
in-game facts about walls and doorways (tests/corpus/expected.json)."""

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from srctools.bsp import BSP

from mapgen.corpus.manifest import read_manifest
from mapgen.geometry import load_collision_mesh, read_displacements
from tests.geometry.sight_facts import assert_walls_block_and_doorways_do_not

pytestmark = pytest.mark.corpus

EXPECTED = Path(__file__).parent / "expected.json"
TIME_BUDGET_SECONDS = 30.0
RAY_COUNT = 1_000_000


def largest_map(corpus_dir: Path) -> str:
    """The map whose BSP is the largest file in the corpus."""
    bsps = [item for item in read_manifest(corpus_dir) if item.name.endswith(".bsp")]
    return max(bsps, key=lambda item: (item.size, item.map_name)).map_name


def bsp_path(corpus_dir: Path, map_name: str) -> Path:
    return corpus_dir / map_name / f"{map_name}.bsp"


def test_the_largest_map_builds_and_casts_a_million_rays_in_time(corpus_dir: Path) -> None:
    path = bsp_path(corpus_dir, largest_map(corpus_dir))
    started = time.perf_counter()
    mesh = load_collision_mesh(path, corpus_dir)
    build_seconds = time.perf_counter() - started
    assert len(mesh.faces) > 0
    low, high = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
    segments = np.random.default_rng(0).uniform(low, high, size=(RAY_COUNT, 2, 3))
    started = time.perf_counter()
    visible = mesh.visible_many(segments)
    cast_seconds = time.perf_counter() - started
    assert visible.shape == (RAY_COUNT,)
    assert build_seconds < TIME_BUDGET_SECONDS, f"building the mesh of {path.name} took {build_seconds:.1f} s"
    assert cast_seconds < TIME_BUDGET_SECONDS, f"{RAY_COUNT} ray casts took {cast_seconds:.1f} s"


def test_the_mesh_is_the_same_on_every_build(corpus_dir: Path, corpus_maps: list[str]) -> None:
    for map_name in corpus_maps:
        first = load_collision_mesh(bsp_path(corpus_dir, map_name), corpus_dir)
        second = load_collision_mesh(bsp_path(corpus_dir, map_name), corpus_dir)
        assert first.vertices.tobytes() == second.vertices.tobytes(), map_name
        assert first.faces.tobytes() == second.faces.tobytes(), map_name


def ray_facts() -> dict[str, Any]:
    if not EXPECTED.is_file():
        return {}
    facts = json.loads(EXPECTED.read_text(encoding="utf-8")).get("rays", {})
    return facts if isinstance(facts, dict) else {}


def test_known_walls_block_and_known_doorways_do_not(corpus_dir: Path, corpus_maps: list[str]) -> None:
    facts = {name: entry for name, entry in sorted(ray_facts().items()) if name in corpus_maps}
    if not facts:
        pytest.skip(f"no confirmed wall and doorway points in {EXPECTED.name} for these maps")
    for map_name, entry in facts.items():
        mesh = load_collision_mesh(bsp_path(corpus_dir, map_name), corpus_dir)
        assert_walls_block_and_doorways_do_not(mesh, map_name, entry)


def test_every_displacement_reads_and_stays_within_its_face_bounds(corpus_dir: Path, corpus_maps: list[str]) -> None:
    for map_name in corpus_maps:
        bsp = BSP(bsp_path(corpus_dir, map_name))
        displacements = read_displacements(bsp)
        assert len(displacements) == sum(1 for face in bsp.faces if face._dispinfo_ind >= 0), map_name
        for disp in displacements:
            low = disp.corners.min(axis=0) - disp.max_offset - 0.01
            high = disp.corners.max(axis=0) + disp.max_offset + 0.01
            assert np.all((disp.vertices >= low) & (disp.vertices <= high)), f"{map_name}: face {disp.face}"
