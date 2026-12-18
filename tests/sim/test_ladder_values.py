"""The simulator's ladder and crouch values are the game's measured ones, and a climb takes the measured time."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from mapgen.model.exposure import CROUCH_EYE_HEIGHT
from mapgen.model.navgraph import LADDER_SPEED
from mapgen.sim import ladders
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.movement import RUN_SPEED
from tests.sim.support import BACKENDS, new_batch, with_rays_like_nav

GOLDEN = Path(__file__).parent.parent / "fixtures" / "engine_golden.json"


def _golden() -> dict[str, tuple[float, float]]:
    values = json.loads(GOLDEN.read_text())["values"]
    return {v["name"]: (v["expected"], v["tolerance"]) for v in values if isinstance(v.get("expected"), float | int)}


def _close(name: str, value: float) -> bool:
    expected, tolerance = _golden()[name]
    return abs(value - expected) <= tolerance


def test_crouch_eye_height_is_the_measured_one() -> None:
    assert _close("crouch_eye", CROUCH_EYE_HEIGHT)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("ladder.up.mount", ladders.MOUNT_UP_SECONDS),
        ("ladder.down.mount", ladders.MOUNT_DOWN_SECONDS),
        ("ladder.up.dismount", ladders.DISMOUNT_UP_SECONDS),
        ("ladder.down.dismount", ladders.DISMOUNT_DOWN_SECONDS),
        ("ladder.up.speed", LADDER_SPEED),
        ("ladder.down.speed", LADDER_SPEED),
    ],
)
def test_ladder_values_are_the_measured_ones(name: str, value: float) -> None:
    assert _close(name, value)


def _area(area_id: int, y0: float, y1: float, z: float) -> SimArea:
    corners = ((0.0, y0, z), (100.0, y0, z), (100.0, y1, z), (0.0, y1, z))
    return SimArea(area_id, (50.0, (y0 + y1) / 2, z), 0, corners, None)


def _climb(backend: str, height: float, up: bool) -> list[float]:
    """The height of the climber's sight at each tick of a climb up or down a ladder."""
    low, high = _area(1, 0, 100, 0.0), _area(2, 100, 200, height)
    areas = (low, high)
    edges = tuple(SimEdge(s, t, 500.0, 1.0, "ladder") for s, t in ((1, 2), (2, 1)))
    sim = with_rays_like_nav(SimMap("m", 2, areas, edges, visibility_matrix([1, 2], {1: [2]}), ()))
    start, goal = (1, 2) if up else (2, 1)
    batch = new_batch(backend, sim, [AgentSpec(team=2, routes=((start, goal),))], seed=0, rounds=1, time_limit=60.0)
    zs = []
    while not batch.finished:
        batch.step()
        zs.append(float(batch.sight_positions[0, 0, 2]))
    return zs


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("up", [True, False])
def test_a_climb_rises_at_the_measured_ladder_speed(backend: str, up: bool) -> None:
    height = 240.0
    zs = _climb(backend, height, up)
    heights = zs if up else [height - z for z in zs]
    # Between 25% and 75% of the way, the climber has only the ladder speed to go by.
    rising = [(i * 0.1, z) for i, z in enumerate(heights) if 0.25 * height <= z <= 0.75 * height]
    (t0, z0), (t1, z1) = rising[0], rising[-1]
    speed = (z1 - z0) / (t1 - t0)
    assert speed == pytest.approx(LADDER_SPEED, rel=0.1)
    assert speed > 100.0, "the old edge timing gave about half the measured speed"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("up", [True, False])
def test_a_climb_waits_for_the_measured_mount_time(backend: str, up: bool) -> None:
    zs = _climb(backend, 240.0, up)
    start = 0.0 if up else 240.0
    # The agent stands at the foot of a ladder 50 units from the area's middle, then mounts before it rises.
    still = sum(1 for z in zs if math.isclose(z, start, abs_tol=1e-3)) * 0.1
    walk = 50.0 / RUN_SPEED
    mount = ladders.MOUNT_UP_SECONDS if up else ladders.MOUNT_DOWN_SECONDS
    assert still == pytest.approx(walk + mount, abs=0.15)
