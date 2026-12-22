"""The curriculum's hand-over from movement to aim with rehearsal on, after movement passed, on the real gun model:
the path the full run takes and a run whose movement fails never reaches. Only these two stages are built, which
keeps the memory of the test small."""

from __future__ import annotations

import gc
import itertools
import json
from collections.abc import Iterator
from pathlib import Path

import jax
import pytest

from mapgen.sim import curriculum_run, level0tables
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.curriculum import LEVEL0_AIM, LEVEL0_MOVEMENT
from mapgen.sim.curriculum_run import train_curriculum
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.regions import RegionSource
from mapgen.sim.rehearsal import mix_episodes
from mapgen.sim.trainer import TrainConfig
from tests.conftest import trim_heap
from tests.sim.support import stamp_export
from tests.sim.test_curriculum_run import CONFIG, _release_compiled_programs  # noqa: F401  (autouse fixture)
from tests.sim.test_rehearsal import AIM_WEIGHTS, MOVEMENT_WEIGHTS, Source, _config

# Nav area centres along each axis of the yard: close together near one corner and far apart at the other, so a
# region holds a setup of every range bucket.
YARD_AXIS = (0.0, 120.0, 250.0, 700.0, 1400.0, 2100.0)
YARD_SIDE = len(YARD_AXIS)
YARD_HALF = 50.0
# The floor rises by one step of the hull for each area along either axis, so a region has a height span.
YARD_RISE = 18.0
SMALL = (
    CONFIG.replace("ppo_iterations: 2", "ppo_iterations: 1")
    .replace("aim_iterations: 4", "aim_iterations: 1")
    .replace("exam_episodes: 8", "exam_episodes: 4")
    .replace("checkpoint_every: 3", "checkpoint_every: 1")
    + "force_pass: true\nrehearsal_share: 0.5\n"
)


def _stepped_yard(name: str) -> RegionSource:
    """A `YARD_SIDE` x `YARD_SIDE` grid of nav areas joined to their four neighbours, rising in steps and wide
    enough that a region holds a setup of every range."""
    from tests.sim.test_hull_clip import _box_mesh  # noqa: PLC0415 - a test helper this project wrote

    half = YARD_HALF
    areas = []
    for i, (x, y) in enumerate(itertools.product(range(YARD_SIDE), range(YARD_SIDE))):
        cx, cy = YARD_AXIS[x], YARD_AXIS[y]
        rise = YARD_RISE * (x + y)
        corners = (
            (cx - half, cy - half, rise),
            (cx + half, cy - half, rise),
            (cx + half, cy + half, rise),
            (cx - half, cy + half, rise),
        )
        areas.append(SimArea(i, (cx, cy, rise), 0, corners, None))
    edges = []
    for x, y in itertools.product(range(YARD_SIDE), range(YARD_SIDE)):
        for dx, dy in ((1, 0), (0, 1)):
            if x + dx < YARD_SIDE and y + dy < YARD_SIDE:
                a, b = x * YARD_SIDE + y, (x + dx) * YARD_SIDE + y + dy
                gap = YARD_AXIS[x + dx] - YARD_AXIS[x] + YARD_AXIS[y + dy] - YARD_AXIS[y]
                edges += [SimEdge(a, b, gap, 1.0, "walk"), SimEdge(b, a, gap, 1.0, "walk")]
    everyone = {a.id: [b.id for b in areas] for a in areas}
    nav = SimMap(name, None, tuple(areas), tuple(edges), visibility_matrix([a.id for a in areas], everyone), ())
    cuts = [-200.0, *((a + b) / 2 for a, b in itertools.pairwise(YARD_AXIS)), YARD_AXIS[-1] + 100.0]
    floor: list[tuple[float, ...]] = [
        (cuts[x], cuts[y], -20.0, cuts[x + 1], cuts[y + 1], YARD_RISE * (x + y))
        for x, y in itertools.product(range(YARD_SIDE), range(YARD_SIDE))
    ]
    return RegionSource(nav, _box_mesh(floor))


def _two_stages(config: TrainConfig, run_dir: Path) -> dict[str, object]:
    return {LEVEL0_MOVEMENT.name: MovementEnvironment(config, run_dir), LEVEL0_AIM.name: AimEnvironment(config)}


@pytest.fixture(scope="module")
def hand_over_run(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """One movement-then-aim run with rehearsal on the real gun model, shared by the tests of this file: each
    play compiles both stages and takes minutes, and every test here reads the same finished run. Movement and
    aim each build their own hull fields for their own regions, which differ in their areas while they share a
    name, and aim runs in its own gun mode; the mixed batch must still stack. The regions come from exported
    region files through the loading and cache code of a run."""
    from mapgen.sim.map import write_sim_map  # noqa: PLC0415
    from mapgen.sim.regions import STOCK_MAPS, write_mesh  # noqa: PLC0415

    tmp_path = tmp_path_factory.mktemp("hand_over")
    files = tmp_path / "regions"
    for name in STOCK_MAPS:
        source = _stepped_yard(name)
        assert source.mesh is not None
        write_sim_map(source.sim, files)
        write_mesh(files / f"{name}.simmesh.npz", source.mesh)
        stamp_export(files, name)
    run = tmp_path / "run"
    run.mkdir()
    (run / "source.yaml").write_text(
        SMALL.replace("aim_iterations: 1", "aim_iterations: 2") + f"region_files: {files}\nregion_count: 2\nrays: 0\n",
        encoding="utf-8",
    )
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(curriculum_run, "environments", _two_stages)
        train_curriculum(run, config=run / "source.yaml")
    yield run
    jax.clear_caches()  # type: ignore[no-untyped-call]
    gc.collect()
    trim_heap()


def test_aim_rehearses_movement_with_the_gun_tables_of_its_own_gun_mode(hand_over_run: Path) -> None:
    stages = json.loads((hand_over_run / "stages.json").read_text())["stages"]
    assert stages[LEVEL0_AIM.name]["rehearsal"]["stages"] == [LEVEL0_MOVEMENT.name]
    assert stages[LEVEL0_AIM.name]["checkpoints"]


def test_aim_rehearses_movement_on_regions_loaded_as_a_run_loads_them(hand_over_run: Path) -> None:
    stages = json.loads((hand_over_run / "stages.json").read_text())["stages"]
    assert stages[LEVEL0_AIM.name]["rehearsal"]["stages"] == [LEVEL0_MOVEMENT.name]
    assert max(stages[LEVEL0_AIM.name]["checkpoints"]) >= 2  # aim took two training steps
    exams = json.loads((hand_over_run / "exams.json").read_text())
    assert any(r["stage"] == LEVEL0_MOVEMENT.name and r["during"] == LEVEL0_AIM.name for r in exams["retention"])


def test_stages_whose_regions_have_hull_fields_of_different_sizes_stack_in_one_mixed_batch() -> None:
    from tests.sim.test_hull_clip import _yard  # noqa: PLC0415 - a test map this project wrote

    sources = {"yard_coop": _yard("yard_coop")}

    def stage(weights: dict[str, float], areas: int) -> Source:
        return Source(
            _config(weights, region_sources=sources, region_count=1, held_out=(), region_max_areas=areas, rays=0)
        )

    own, movement = stage(AIM_WEIGHTS, 4), stage(MOVEMENT_WEIGHTS, 20)
    assert level0tables.hull_cells(own.config) != level0tables.hull_cells(movement.config)
    for first, second in ((own, movement), (movement, own)):
        state, obs, _ = mix_episodes(first, [second], 0.25, jax.random.key(3))
        assert state.step.shape[0] == obs.time.shape[0] == 8
