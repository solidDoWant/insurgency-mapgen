"""Which links only a jump passes: ledges, gaps and obstacles on a mesh built in code."""

from __future__ import annotations

import functools
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.nav import AreaAttribute, Vec3
from mapgen.model.navgraph import JUMP_PENALTY
from mapgen.sim import jumping, jumplinks, regions
from mapgen.sim.hullroutes import with_hull_links
from mapgen.sim.jumplinks import JumpEdge, with_jump_links, without_jumps
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.movement import RUN_SPEED
from tests.sim.test_hull_clip import _box_mesh
from tests.sim.test_jump_routes import gap_yard

GOLDEN = {
    v["name"]: v["expected"]
    for v in json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text("utf-8"))["values"]
    if "expected" in v
}
LANE = 400.0
SIDE = 200.0
# Each lane: how high the far floor lies, how wide the hole before it is, the height of a wall on the border, and the
# height of a roof over the near floor.
LANES = {
    "flat": (0.0, 0.0, 0.0, 0.0),
    "step": (16.0, 0.0, 0.0, 0.0),
    "ledge_24": (24.0, 0.0, 0.0, 0.0),
    "ledge_48": (48.0, 0.0, 0.0, 0.0),
    "ledge_52": (52.0, 0.0, 0.0, 0.0),
    "gap_100": (0.0, 100.0, 0.0, 0.0),
    "gap_170": (0.0, 170.0, 0.0, 0.0),
    "fence_40": (0.0, 0.0, 40.0, 0.0),
    "fence_56": (0.0, 0.0, 56.0, 0.0),
    "ledge_40_low_roof": (40.0, 0.0, 0.0, 88.0),
}
UP = {name: (2 * i, 2 * i + 1) for i, name in enumerate(LANES)}
DOWN = {name: (b, a) for name, (a, b) in UP.items()}


def _corners(x0: float, x1: float, y0: float, z: float) -> tuple[Vec3, Vec3, Vec3, Vec3]:
    return ((x0, y0, z), (x1, y0, z), (x1, y0 + SIDE, z), (x0, y0 + SIDE, z))


@functools.cache
def lanes() -> tuple[SimMap, CollisionMesh]:
    """Two areas in each lane, linked both ways as the nav links them, and the blocks they lie on."""
    areas, edges, boxes = [], [], []
    for i, (rise, gap, fence, roof) in enumerate(LANES.values()):
        y0 = i * LANE
        near, far = SIDE, SIDE + gap
        areas.append(SimArea(2 * i, (SIDE / 2, y0 + SIDE / 2, 0.0), 0, _corners(0.0, near, y0, 0.0), None))
        areas.append(
            SimArea(2 * i + 1, (far + SIDE / 2, y0 + SIDE / 2, rise), 0, _corners(far, far + SIDE, y0, rise), None)
        )
        boxes.append((0.0, y0, -300.0, near, y0 + SIDE, 0.0))
        boxes.append((far, y0, -300.0, far + SIDE, y0 + SIDE, rise))
        if gap:
            boxes.append((near, y0, -220.0, far, y0 + SIDE, -200.0))
        if fence:
            boxes.append((near - 4.0, y0, 0.0, near + 4.0, y0 + SIDE, fence))
        if roof:
            boxes.append((0.0, y0, roof, near - 20.0, y0 + SIDE, roof + 16.0))
        length = math.dist(areas[-1].center, areas[-2].center)
        kind = "jump" if rise > 18.0 else "walk"
        seconds = length / 220.0
        edges.append(SimEdge(2 * i, 2 * i + 1, length, seconds + (JUMP_PENALTY if kind == "jump" else 0.0), kind))
        edges.append(SimEdge(2 * i + 1, 2 * i, length, seconds, "drop" if rise > 18.0 else "walk"))
    ids = [a.id for a in areas]
    seen = visibility_matrix(ids, {a: [] for a in ids})
    return SimMap("jump_lanes", 2, tuple(areas), tuple(edges), seen, ()), _box_mesh(boxes)


@functools.cache
def walked() -> SimMap:
    return with_hull_links(*lanes())


@functools.cache
def jumped() -> SimMap:
    return with_jump_links(walked(), lanes()[1])


def _edge(sim: SimMap, link: tuple[int, int]) -> SimEdge:
    return next(e for e in sim.edges if (e.source, e.target) == link)


@pytest.mark.parametrize("name", ["ledge_24", "ledge_48", "gap_100", "fence_40"])
def test_a_jump_opens_a_link_that_a_walk_cannot_pass(name: str) -> None:
    assert UP[name] in walked().blocked_links
    assert UP[name] not in jumped().blocked_links
    assert _edge(jumped(), UP[name]).kind == "jump"


@pytest.mark.parametrize("name", ["ledge_52", "gap_170", "fence_56", "ledge_40_low_roof"])
def test_a_jump_that_is_too_high_too_far_or_under_a_roof_stays_blocked(name: str) -> None:
    assert UP[name] in walked().blocked_links
    assert UP[name] in jumped().blocked_links


def test_the_ledges_that_open_are_those_that_a_player_cleared_in_the_game() -> None:
    assert pytest.approx(GOLDEN["jump_apex"], abs=0.05) == jumping.APEX
    opened = [height for height in (24.0, 48.0, 52.0) if UP[f"ledge_{height:.0f}"] not in jumped().blocked_links]
    assert max(opened) == GOLDEN["mantle.hold.highest_cleared"]


@pytest.mark.parametrize("link", [UP["flat"], UP["step"], DOWN["step"], DOWN["ledge_24"], DOWN["ledge_48"]])
def test_a_link_that_a_walk_passes_is_no_jump(link: tuple[int, int]) -> None:
    assert link not in jumped().blocked_links
    assert _edge(jumped(), link).kind != "jump"


def test_a_gap_and_a_fence_are_jumped_both_ways() -> None:
    for name in ("gap_100", "fence_40"):
        assert _edge(jumped(), DOWN[name]).kind == "jump"


def test_a_jump_leaves_the_ground_before_the_edge_and_lands_behind_it() -> None:
    for name in ("ledge_48", "gap_100", "fence_40"):
        rise, gap, fence, _ = LANES[name]
        edge = _edge(jumped(), UP[name])
        assert isinstance(edge, JumpEdge)
        foot, top = np.array(edge.foot), np.array(edge.top)
        # The body is 32 units wide: its centre may stand half of that past the edge.
        assert SIDE - 80.0 <= foot[0] <= SIDE + 17.0, name
        assert foot[2] == pytest.approx(0.0, abs=0.25)
        assert top[0] >= SIDE + gap - 17.0, name
        # A jump over the fence comes down on it first, and the walk goes on from there.
        assert top[2] == pytest.approx(max(rise, fence), abs=0.25)


def test_a_jump_link_takes_the_measured_time_in_the_air_and_not_the_guess_of_the_nav() -> None:
    before, after = _edge(walked(), UP["ledge_48"]), _edge(jumped(), UP["ledge_48"])
    air = float(jumping.air_seconds(48.0))
    ground = before.seconds - JUMP_PENALTY
    assert after.seconds == pytest.approx(ground * (1 - air * RUN_SPEED / before.distance) + air)
    # A run at the speed of the nav graph is faster than a flight, so a jump costs time, but less than the guess.
    assert ground < after.seconds < before.seconds


def test_with_jumping_off_every_jump_link_is_closed() -> None:
    off = without_jumps(jumped())
    assert off.blocked_links == walked().blocked_links


def test_a_map_without_a_mesh_keeps_the_jump_links_of_its_nav() -> None:
    plain = with_jump_links(lanes()[0], None)
    edge = _edge(plain, UP["ledge_48"])
    assert isinstance(edge, JumpEdge)
    assert edge.foot[0] == SIDE
    assert edge.foot[2] == 0.0
    assert edge.top[2] == 48.0
    assert UP["ledge_48"] in without_jumps(plain).blocked_links


def _links(sim: SimMap) -> tuple[object, ...]:
    return sim.edges, sim.blocked_links


def test_the_games_bots_jump_up_a_nav_link_of_less_than_48_units_without_stairs() -> None:
    assert _edge(jumped(), UP["ledge_24"]).stock_bots
    assert not _edge(jumped(), UP["ledge_48"]).stock_bots
    assert not _edge(jumped(), UP["gap_100"]).stock_bots
    sim, link = lanes()[0], UP["ledge_24"]
    stairs = tuple(replace(a, attributes=AreaAttribute.STAIRS) if a.id == link[1] else a for a in sim.areas)
    assert _edge(with_jump_links(sim, None), link).stock_bots
    assert not _edge(with_jump_links(replace(sim, areas=stairs), None), link).stock_bots


def test_the_jump_links_are_kept_beside_the_map(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sim, mesh = walked(), lanes()[1]
    built = with_jump_links(sim, mesh, tmp_path)
    assert _links(built) == _links(jumped())
    with monkeypatch.context() as patch:
        patch.setattr(jumplinks, "find_jumps", lambda *_: pytest.fail("the kept links were built again"))
        assert _links(with_jump_links(sim, mesh, tmp_path)) == _links(built)
    # Other hull links do not match the stamp.
    fewer = replace(sim, blocked_links=sim.blocked_links - {UP["ledge_48"]})
    assert _edge(with_jump_links(fewer, mesh, tmp_path), UP["ledge_48"]).kind == "walk"


def test_a_map_with_its_climbs_and_one_with_them_aside_share_the_kept_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Level 1 loads a map with the climbs in it and level 2 with them aside."""
    whole, mesh = walked(), lanes()[1]
    aside = replace(
        whole,
        areas=whole.areas[:-2],
        climb_areas=whole.areas[-2:],
        edges=whole.edges[:-2],
        climb_edges=whole.edges[-2:],
    )
    built = with_jump_links(whole, mesh, tmp_path)
    monkeypatch.setattr(jumplinks, "find_jumps", lambda *_: pytest.fail("the kept links were built again"))
    assert with_jump_links(aside, mesh, tmp_path).blocked_links == built.blocked_links


def test_the_command_keeps_the_links_that_a_run_reads_and_builds_them_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sim, mesh = walked(), lanes()[1]
    source = regions.RegionSource(sim, mesh)
    jumped()  # built before the build of the links is forbidden below, also when this case runs alone
    monkeypatch.setattr(regions, "load_exported_sources", lambda _, names, **__: dict.fromkeys(names, source))
    (tmp_path / f"{sim.map_name}.simmesh.npz").touch()
    first = jumplinks.build_jump_links(tmp_path, sim.map_name)
    assert f"now in {tmp_path}" in first
    assert not caplog.records
    with monkeypatch.context() as patch:
        patch.setattr(jumplinks, "find_jumps", lambda *_: pytest.fail("the kept links were built again"))
        assert jumplinks.build_jump_links(tmp_path, sim.map_name) == first.replace("now in", "already in")
        assert _links(with_jump_links(sim, mesh, tmp_path)) == _links(jumped())
    # Without the file a run names the command, and builds the links itself.
    jumplinks.jump_links_path(tmp_path, sim.map_name).unlink()
    assert _links(with_jump_links(sim, mesh, tmp_path)) == _links(jumped())
    assert f"mapgen sim jump-links {tmp_path} --maps {sim.map_name}" in caplog.text


def test_a_hole_closed_for_lack_of_a_run_up_is_counted() -> None:
    yard = gap_yard(40.0)
    assert yard.mesh is not None
    assert jumplinks.find_jumps(yard.sim, yard.mesh, [(0, 1)]) == ({}, [(0, 1)])
