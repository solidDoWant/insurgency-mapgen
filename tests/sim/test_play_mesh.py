"""`mapgen sim play` on a map's collision mesh: the bots fall and pay for it, and without a mesh the command warns."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mapgen.cli import main
from mapgen.sim import play
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix, write_sim_map
from mapgen.sim.regions import write_mesh
from mapgen.sim.screen import load_sim_map
from mapgen.sim.settings import Level0Knobs
from mapgen.sim.workload import Scenario, objective_scenario
from tests.sim.support import stamp_export, with_rays_like_nav
from tests.sim.test_hullfield import _boxes

FIXTURE_BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
ATTACK, DEFEND = 2, 3
WARNING = "has no collision mesh"
# The attackers spawn on a ledge this high and go to an objective on the ground beside it. By the engine's rule
# (no loss up to 560 units a second, all health at 720, gravity 800) the landing costs 45 of 100 health.
LEDGE = 250.0
LANDING_COST = 45.3
SIZE = 100.0
ON_LEDGE = 3  # the areas on the ledge, from the west; the rest are on the ground
AREAS = 10


def _ledge_map() -> SimMap:
    areas = []
    for i in range(AREAS):
        x0, z = i * SIZE, LEDGE if i < ON_LEDGE else 0.0
        corners = ((x0, 0.0, z), (x0 + SIZE, 0.0, z), (x0 + SIZE, SIZE, z), (x0, SIZE, z))
        areas.append(SimArea(i + 1, (x0 + SIZE / 2, SIZE / 2, z), 0, corners, None))
    edges = tuple(SimEdge(i, i + 1, SIZE, SIZE / 220, "walk") for i in range(1, AREAS))

    def zone(name: str, team: int, area: int) -> SimZone:
        return SimZone(name, team, (areas[area - 1].center,), (area,))

    objective = SimObjective("capture_zone", areas[5].center, (6,))
    stage = SimStage(0, objective, zone("a", ATTACK, 1), zone("d", DEFEND, AREAS))
    sees = visibility_matrix([a.id for a in areas], {})
    return with_rays_like_nav(SimMap("ledge_map", ATTACK, tuple(areas), edges, sees, (stage,)))


LEDGE_MESH = _boxes(
    (-100.0, -100.0, -20.0, AREAS * SIZE + 100.0, SIZE + 100.0, 0.0),
    (-100.0, -100.0, 0.0, ON_LEDGE * SIZE, SIZE + 100.0, LEDGE),
    # A wall on the last link, taller than an eye on the ledge: no attacker sees a defender and stops to fight.
    (880.0, -100.0, 0.0, 890.0, SIZE + 100.0, LEDGE + 200.0),
)


def _attackers_after(scenario: Scenario) -> tuple[np.ndarray, np.ndarray]:
    """The attackers' positions and health at the end of a round in which no bot fires."""
    slow = replace(scenario, level0=(Level0Knobs(reaction_time=1000.0),) * len(scenario.teams))
    batch = play._Play(slow, seed=1, rounds=2, first_round=0).batch
    batch.run()
    attackers = batch.team == ATTACK
    return np.asarray(batch.positions)[:, attackers], np.asarray(batch.health)[:, attackers]


def test_a_bot_that_drops_off_a_ledge_pays_for_the_landing_on_a_mesh_and_not_without_one() -> None:
    plain = objective_scenario(_ledge_map(), 2, 2, time_limit=8.0)
    places, health = _attackers_after(play.with_mesh(plain, LEDGE_MESH))
    assert (places[..., 0] > ON_LEDGE * SIZE).all()
    np.testing.assert_allclose(places[..., 2], 0.0, atol=1.0)
    np.testing.assert_allclose(health, 100.0 - LANDING_COST, atol=1.0)
    places, health = _attackers_after(plain)
    assert (places[..., 0] > ON_LEDGE * SIZE).all()
    assert (health == 100.0).all()


def test_the_routes_on_a_mesh_leave_out_the_links_the_hull_cannot_pass() -> None:
    sim = _ledge_map()
    up = SimEdge(ON_LEDGE + 1, ON_LEDGE, SIZE, SIZE / 220, "walk")
    scenario = objective_scenario(replace(sim, edges=(*sim.edges, up)), 1, 1)
    assert play.with_mesh(scenario, LEDGE_MESH).sim_map.blocked_links == {(ON_LEDGE + 1, ON_LEDGE), (AREAS - 1, AREAS)}


def _command(target: Path, *more: str, command: str = "play") -> tuple[int, bytes, bytes]:
    out = target.parent / "out.json"
    args = ["sim", command, str(target), "--rounds", "2", "--agents", "2", "--time-limit", "8", "--seed", "3"]
    code = main([*args, "--out", str(out), *more])
    rounds = out.with_suffix(".npz")
    return code, out.read_bytes(), rounds.read_bytes() if rounds.exists() else b""


def test_the_command_plays_on_the_mesh_saved_beside_the_map_and_warns_without_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = write_sim_map(_ledge_map(), tmp_path)
    links = tmp_path / "ledge_map.simhull.json"  # what the command keeps of the links the hull cannot pass
    assert _command(target)[0] == 0
    assert WARNING in capsys.readouterr().err
    assert not links.exists()
    write_mesh(tmp_path / "ledge_map.simmesh.npz", LEDGE_MESH)
    stamp_export(tmp_path, "ledge_map", "other code")
    assert _command(target)[0] == 1
    assert "other code built the export of ledge_map" in capsys.readouterr().err
    assert _command(target, "--allow-stale-export")[0] == 0
    stamp_export(tmp_path, "ledge_map")
    first = _command(target)
    assert first[0] == 0
    assert WARNING not in capsys.readouterr().err
    assert links.is_file()
    assert _command(target) == first


def test_the_command_plays_on_the_mesh_of_the_bsp(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = write_sim_map(load_sim_map(FIXTURE_BSP), tmp_path)
    code, summary, _ = _command(target, "--bsp", str(FIXTURE_BSP))
    assert code == 0
    assert json.loads(summary)["rounds"] == 2
    assert WARNING not in capsys.readouterr().err
    assert (tmp_path / "fixture_checkpoint.simhull.json").is_file()


@pytest.mark.parametrize(("policies", "warns"), [("scripted", True), ("none", False)])
def test_the_bench_warns_without_a_mesh_only_when_it_plays_the_rounds_of_play(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], policies: str, warns: bool
) -> None:
    target = write_sim_map(_ledge_map(), tmp_path)
    assert _command(target, "--policies", policies, "--batch-size", "2", command="bench")[0] == 0
    assert (WARNING in capsys.readouterr().err) is warns


def test_a_bot_between_two_nav_areas_that_do_not_touch_is_not_in_an_impossible_place() -> None:
    # Each area ends 20 units short of its square, so a bot on its way crosses gaps that no area covers.
    sim = _ledge_map()

    def inset(area: SimArea) -> SimArea:
        (x0, y0, z), _, (x1, y1, _), _ = area.corners
        west, south, east, north = x0 + 20, y0 + 20, x1 - 20, y1 - 20
        return replace(area, corners=((west, south, z), (east, south, z), (east, north, z), (west, north, z)))

    areas = tuple(inset(area) for area in sim.areas)
    document, arrays, _ = play.play(
        objective_scenario(replace(sim, areas=areas), 2, 2, time_limit=8.0), seed=1, rounds=2
    )
    assert (arrays["positions_at_end"][:, arrays["team"] == ATTACK, 0] > ON_LEDGE * SIZE).all()
    assert document["flags"]["impossible"]["rounds"] == 0


def test_the_record_holds_the_yaw_of_each_bots_view() -> None:
    # The attackers walk east (yaw 0) all the way, and no bot fires, so they look where they go or at an enemy ahead.
    scenario = objective_scenario(_ledge_map(), 2, 2, time_limit=8.0)
    record = play.play(scenario, seed=1, rounds=1, record=(0,))[2][0]
    yaw = record["facing"].astype(float) * (360.0 / 65536)
    attackers = record["team"] == ATTACK
    off = np.abs((yaw[:, attackers] + 180.0) % 360.0 - 180.0)
    assert off.max() < 5.0
    assert (record["facing"][0] == record["facing"][1]).all()
