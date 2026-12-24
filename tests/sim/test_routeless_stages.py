"""A level-2 run refuses a map with a stage whose objective no attacker can walk to, unless it names the stage."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from mapgen.sim import screen
from mapgen.sim.curriculum_run import environments
from mapgen.sim.level2stage import LEVEL2, Level2Environment
from mapgen.sim.map import SimArea, SimDoor, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.reach import stages_without_route
from mapgen.sim.trainer import TrainConfig, TrainerError

FIXTURE = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint"
TRAIN, HOLDOUT = "fixture_checkpoint", "holdout_copy"


@pytest.fixture(autouse=True)
def _own_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The cut maps of these tests never go into the simulator cache of the machine."""
    monkeypatch.setenv("MAPGEN_SIM_CACHE", str(tmp_path / "sim-cache"))


def _line_map(**stage: Any) -> SimMap:
    """Areas 1 to 4 in a row, linked from left to right; the attackers spawn in 1 and take a zone in 4."""
    areas = tuple(
        SimArea(i, (x, 0.0, 0.0), 0, ((x - 50, -50, 0), (x + 50, -50, 0), (x + 50, 50, 0), (x - 50, 50, 0)), None)
        for i, x in ((i, 100.0 * i) for i in range(1, 5))
    )
    edges = tuple(SimEdge(i, i + 1, 100.0, 1.0, "walk") for i in range(1, 4))
    zone = SimObjective("capture_zone", (400.0, 0.0, 0.0), (4,))
    first = SimStage(0, zone, SimZone("attackers", 2, ((100.0, 0.0, 0.0),), (1,)), None)
    stages = (first, replace(first, index=1, **stage))
    return SimMap("line", 2, areas, edges, visibility_matrix([1, 2, 3, 4], {}), stages)


def test_a_stage_has_a_route_when_a_walk_leads_from_the_spawn_to_the_objective() -> None:
    assert stages_without_route(_line_map()) == ()


def test_links_only_away_from_the_objective_are_no_route() -> None:
    behind = SimZone("attackers", 2, ((400.0, 0.0, 0.0),), (4,))
    first_area = SimObjective("capture_zone", (100.0, 0.0, 0.0), (1,))
    assert stages_without_route(_line_map(attacker_spawn=behind, objective=first_area)) == (1,)


def test_a_link_the_hull_cannot_pass_is_no_route() -> None:
    assert stages_without_route(replace(_line_map(), blocked_links=frozenset({(2, 3)}))) == (0, 1)


def test_an_area_lost_before_the_stage_is_no_route() -> None:
    assert stages_without_route(_line_map(broken_areas=(3,))) == (1,)


def test_an_area_that_stands_in_for_the_objective_is_a_route() -> None:
    assert stages_without_route(_line_map(broken_areas=(3,), stand_in_area=2)) == ()


def test_a_stage_without_an_objective_needs_no_route() -> None:
    assert stages_without_route(_line_map(objective=None)) == ()


def _run(tmp_path: Path, **extra: Any) -> Level2Environment:
    hold = tmp_path / HOLDOUT / f"{HOLDOUT}.bsp"
    hold.parent.mkdir()
    for suffix in (".bsp", ".nav", ".txt"):
        shutil.copy(FIXTURE / f"{TRAIN}{suffix}", hold.with_suffix(suffix))
    config = TrainConfig(
        curriculum="level2",
        level2_train_maps=(str(FIXTURE / f"{TRAIN}.bsp"),),
        level2_holdout_maps=(str(hold),),
        level2_attackers=3,
        level2_exam_defenders=(3,),
        hidden=16,
        **extra,
    )
    found = environments(config, tmp_path / "run")[LEVEL2[0].name]
    assert isinstance(found, Level2Environment)
    return found


def _cut_last_objective(monkeypatch: pytest.MonkeyPatch, name: str) -> int:
    """Make the map `name` load with no link into the objective of its last stage; the stage's index."""
    real = screen.load_sim_map
    stage = real(FIXTURE / f"{TRAIN}.bsp").stages[-1]
    assert stage.objective is not None
    zone = set(stage.objective.nav_areas)

    def load(bsp: Path) -> SimMap:
        sim = real(bsp)
        if bsp.stem != name:
            return sim
        return replace(sim, edges=tuple(e for e in sim.edges if e.target not in zone or e.source in zone))

    monkeypatch.setattr(screen, "load_sim_map", load)
    return stage.index


@pytest.mark.parametrize("name", [TRAIN, HOLDOUT])
def test_a_run_refuses_a_training_or_exam_map_with_a_stage_without_a_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    index = _cut_last_objective(monkeypatch, name)
    with pytest.raises(TrainerError, match=rf"no route .*: {name} stage {index}\."):
        _run(tmp_path).maps()


def test_a_run_plays_a_stage_without_a_route_that_it_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = _cut_last_objective(monkeypatch, HOLDOUT)
    train, hold = _run(tmp_path, level2_routeless_stages={HOLDOUT: (index,)}).maps()
    assert (list(train), list(hold)) == ([TRAIN], [HOLDOUT])


def test_naming_another_stage_does_not_accept_the_one_without_a_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = _cut_last_objective(monkeypatch, HOLDOUT)
    accepted = {HOLDOUT: (index + 1,), TRAIN: (index,)}
    with pytest.raises(TrainerError, match=rf"{HOLDOUT} stage {index}\."):
        _run(tmp_path, level2_routeless_stages=accepted).maps()


def test_a_run_refuses_a_map_whose_only_way_to_an_objective_goes_through_a_pane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = screen.load_sim_map
    stage = real(FIXTURE / f"{TRAIN}.bsp").stages[-1]
    assert stage.objective is not None
    zone = set(stage.objective.nav_areas)

    def load(bsp: Path) -> SimMap:
        sim = real(bsp)
        ways = tuple((e.source, e.target) for e in sim.edges if (e.target in zone) != (e.source in zone))
        pane = SimDoor(1, "breakable", (9000.0, 0.0, 0.0), (9001.0, 1.0, 1.0), "none", False, True, ways)
        return replace(sim, doors=(pane,))

    monkeypatch.setattr(screen, "load_sim_map", load)
    with pytest.raises(TrainerError, match=rf"{TRAIN} stage {stage.index}"):
        _run(tmp_path).maps()
