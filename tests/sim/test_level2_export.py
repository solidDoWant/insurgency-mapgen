"""A level-2 run plays the maps of an export (`region_files`) as it plays the compiled maps, with no game file there."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.model import bsp_file
from mapgen.sim import level2stage
from mapgen.sim.level2stage import LEVEL2, Level2Environment
from mapgen.sim.map import SimMap, sim_map_document
from mapgen.sim.regions import RegionError, export_sources, without_player_clip
from mapgen.sim.trainer import TrainConfig, TrainerError, read_config

pytestmark = pytest.mark.xdist_group("level2_export")

FIXTURE = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint"
CONFIG = Path(__file__).parents[2] / "trainer" / "level2.yaml"
NAME = "fixture_checkpoint"
OTHER = "holdout_copy"
GAME_FILES = (".bsp", ".nav", ".txt")


@pytest.fixture(scope="module")
def folders(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A corpus with the fixture map under two names, and its export."""
    root = tmp_path_factory.mktemp("level2_export")
    corpus, out = root / "corpus", root / "export"
    for name in (NAME, OTHER):
        (corpus / name).mkdir(parents=True)
        for suffix in GAME_FILES:
            shutil.copy(FIXTURE / f"{NAME}{suffix}", corpus / name / f"{name}{suffix}")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MAPGEN_SIM_CACHE", str(root / "cache"))
        export_sources(corpus, out, [NAME, OTHER])
    return corpus, out


@pytest.fixture
def no_game(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A host without the game: no map cache, and reading any compiled map fails."""

    def refuse(*_: object, **__: object) -> None:
        raise AssertionError("a compiled map was read")

    monkeypatch.setenv("MAPGEN_SIM_CACHE", str(tmp_path / "empty_cache"))
    monkeypatch.setattr(bsp_file, "open_bsp", refuse)
    monkeypatch.setattr("mapgen.sim.map.open_bsp", refuse)
    monkeypatch.setattr("mapgen.sim.map.load_collision_mesh", refuse)
    monkeypatch.setattr("mapgen.sim.screen.load_sim_map", refuse)


def _same_array(a: object, b: object) -> bool:
    return (a is None and b is None) or np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


def _same_mesh(a: CollisionMesh, b: CollisionMesh) -> bool:
    marks = ("clip_faces", "prop_faces", "sheet_faces", "no_floor_faces", "glass_faces", "grate_faces", "pane_faces")
    return np.array_equal(a.vertices[a.faces], b.vertices[b.faces]) and all(
        np.array_equal(getattr(a, m), getattr(b, m)) for m in marks
    )


def test_a_map_from_the_export_is_the_map_from_the_game_files(folders: tuple[Path, Path]) -> None:
    corpus, out = folders
    built: SimMap = level2stage._load((str(corpus / NAME / f"{NAME}.bsp"),))[NAME]
    read: SimMap = level2stage._load((NAME,), out)[NAME]
    # A map file rounds every float, so both are compared as a file holds them.
    assert dumps(sim_map_document(read)) == dumps(sim_map_document(built))
    assert (read.blocked_links, read.nav_sha256) == (built.blocked_links, built.nav_sha256)
    assert _same_array(read.visibility, built.visibility)
    assert _same_array(read.ray_visibility, built.ray_visibility)
    assert read.hull_field is not None
    assert built.hull_field is not None
    for field in ("origin", "floors", "free"):
        assert _same_array(getattr(read.hull_field, field), getattr(built.hull_field, field)), field
    for player_clip in (True, False):
        assert _same_mesh(
            read.collision_mesh(player_clip=player_clip), built.collision_mesh(player_clip=player_clip)
        ), player_clip


@pytest.mark.usefixtures("no_game")
def test_a_run_trains_and_sits_its_exam_from_the_export_alone(folders: tuple[Path, Path], tmp_path: Path) -> None:
    small = {
        **{"region_files": str(folders[1]), "level2_train_maps": (NAME,), "level2_holdout_maps": (OTHER,)},
        **{"level2_attackers": 2, "level2_exam_defenders": (2,), "level2_rounds": 1, "level2_seconds": 4.0},
        **{"level2_exam_rounds": 1, "level2_exam_seconds": 4.0},
        **{"rollout_episodes": 2, "ppo_epochs": 1, "hidden": 16},
    }
    stage = Level2Environment(read_config(CONFIG).model_copy(update=small), tmp_path, len(LEVEL2) - 1)
    # The last stage throws, so its map needs the throw tables, which are built from the exported mesh.
    assert stage.stage.features.explosives.frag
    state = stage.step(stage.start(None), 0)
    assert json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8"))["epochs"] == 1
    assert "policy" in stage.exam(state)["holdout"]


def _config(**changes: object) -> TrainConfig:
    return TrainConfig.model_validate({"curriculum": "level2", **changes})


def test_an_export_without_the_map_is_refused_by_name(folders: tuple[Path, Path], tmp_path: Path) -> None:
    config = _config(region_files=str(folders[1]), level2_train_maps=(NAME,), level2_holdout_maps=("absent_map",))
    with pytest.raises(RegionError, match=r"absent_map.*missing from the exported region files"):
        Level2Environment(config, tmp_path, 0).maps()


def test_a_map_file_is_refused_with_an_export(tmp_path: Path) -> None:
    config = _config(region_files=str(tmp_path), level2_train_maps=("/maps/a.bsp",), level2_holdout_maps=("b",))
    with pytest.raises(TrainerError, match=r"names of the export.*a\.bsp"):
        Level2Environment(config, tmp_path, 0)


def test_the_export_gives_the_same_split_of_the_stock_maps_as_the_corpus(tmp_path: Path) -> None:
    exported = Level2Environment(_config(region_files=str(tmp_path)), tmp_path, 0)._paths
    corpus = Level2Environment(_config(corpus=str(tmp_path)), tmp_path, 0)._paths
    assert exported == tuple(tuple(Path(p).stem for p in paths) for paths in corpus)


def test_a_mesh_without_player_clip_keeps_every_other_face() -> None:
    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    mesh = CollisionMesh(corners, [[0, 1, 2], [0, 1, 3], [0, 2, 3]], None, [False, True, False], glass_faces=[1, 0, 0])
    plain = without_player_clip(mesh)
    assert plain.faces.tolist() == [[0, 1, 2], [0, 2, 3]]
    assert plain.glass_faces.tolist() == [True, False]
    assert not plain.clip_faces.any()
    assert without_player_clip(plain) is plain
