"""A thrown grenade slides after it lands as far as the engine check measured, and stops at a wall and over an edge."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.geometry.materials import NAMES
from mapgen.sim import grenadeenv
from mapgen.sim.grenadeenv import ENTITIES, OPEN, Action, Episode
from tests.sim.test_grenadeexam import _box, _mesh

GOLDEN_FILE = Path(__file__).parents[1] / "fixtures" / "engine_golden.json"
GOLDEN = {row["name"]: row for row in json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))["values"]}
KINDS = {"m67": "frag", "m18": "smoke", "m84": "flash", "anm14": "incendiary", "molotov": "molotov"}
FLOOR = _box((-5000.0, -5000.0, -20.0), (5000.0, 5000.0, 0.0))
EYE = 64.0


def _material(name: str) -> int:
    return next(code for code, text in NAMES.items() if text == f"char_tex_{name}")


def _floor(name: str) -> CollisionMesh:
    vertices, faces = FLOOR
    return CollisionMesh(vertices, faces, face_materials=np.full(len(faces), _material(name), np.uint8))


def _blast(
    kind: str, mesh: CollisionMesh, *, seconds: float | None = None, yaw: float = 0.0, cook: float = 0.0
) -> np.ndarray:
    """Where a level overhand throw along +x (turned by `yaw`) from the eye at the origin goes off. `seconds` is the
    time from the release (by default that of a throw cooked for `cook` seconds)."""
    index = list(ENTITIES).index(kind)
    ep = Episode(
        grenade=np.array([index]),
        geometry=np.array([OPEN]),
        map_id=np.array([0]),
        origin=np.array([[0.0, 0.0, EYE]]),
        target=np.array([[1000.0, 0.0, 8.0]]),
        bearing=np.zeros(1),
        distance=np.array([1000.0]),
        rise=np.array([8.0 - EYE]),
    )
    if seconds is not None:
        cook = grenadeenv.FUSE_STARTS[index][0] + grenadeenv.ALL_FUSES[index] - seconds - grenadeenv.DELAYS[index][0]
    action = Action(np.array([yaw]), np.zeros(1), np.zeros(1, np.bool_), np.array([cook]))
    return np.asarray(grenadeenv.fly(ep, action, {0: mesh}).blast[0])


@pytest.mark.parametrize("floor", ["concrete", "dirt", "wood", "metal"])
@pytest.mark.parametrize("weapon", ["m67", "m18"])
def test_a_grenade_travels_as_far_as_measured_on_each_floor(
    weapon: str, floor: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = GOLDEN[f"grenade_bounce.weapon_{weapon}.{floor}.x_travel"]
    kind = KINDS[weapon]
    # The check watched the m67 for 244 ticks and the m18 to its rest, longer than its fuse: a long fuse shows it.
    index = list(ENTITIES).index(kind)
    seconds = 244 / 64 if weapon == "m67" else 10.0
    monkeypatch.setattr(grenadeenv, "MAX_FLIGHT", 10.0)
    fuses = list(grenadeenv.ALL_FUSES)
    fuses[index] = grenadeenv.RELEASE[0] - grenadeenv.FUSE_START[0] + seconds
    monkeypatch.setattr(grenadeenv, "ALL_FUSES", tuple(fuses))
    # The travel counts from where the grenade starts, ahead of the eye.
    travel = float(_blast(kind, _floor(floor))[0]) - grenadeenv.START_FORWARD
    assert travel == pytest.approx(row["expected"], abs=row["tolerance"])


HELD = [(weapon, held) for weapon in ("m67", "m18", "m84", "anm14") for held in (0.0, 2.5)] + [("molotov", 0.0)]


@pytest.mark.parametrize(("weapon", "held"), HELD)
def test_a_grenade_goes_off_as_far_away_as_measured(weapon: str, held: float) -> None:
    """From the thrower to the explosion of an overhand throw, not cooked and held for 2.5 s. The fuse runs in the hand,
    so a wrong release moves the explosion. The throws held for 2.5 s show a wrong delay (`DELAYS`).
    The engine rounds each contact, so the same throw elsewhere on a map moved by up to 6 %."""
    assert _off(weapon, held) <= (0.04 if held else 0.06)


def _off(weapon: str, held: float) -> float:
    """How far the distance of the explosion is off the measured one, as a share of it."""
    measured = GOLDEN[f"grenade.weapon_{weapon}.overhand.{held}.distance"]["expected"]
    where = _blast(KINDS[weapon], _floor("concrete"), cook=held)
    return abs(float(np.hypot(where[0], where[1])) / measured - 1.0)


@pytest.mark.parametrize("late", [-0.2, 0.2])
def test_a_wrong_release_shows_in_the_distance(late: float, monkeypatch: pytest.MonkeyPatch) -> None:
    """All grenades share one release, so the check above sees a wrong one when any of them leaves its tolerance. The
    two with the shortest fuse can: they are still under way when they go off. The AN-M14 alone does not show a release
    that is 0.2 s early (5 % off)."""
    short = ("m84", "anm14")
    monkeypatch.setattr(grenadeenv, "RELEASES", tuple((over + late, under) for over, under in grenadeenv.RELEASES))
    assert max(_off(weapon, 0.0) for weapon in short) > 0.06
    monkeypatch.setattr(grenadeenv, "DELAYS", tuple((over + late, under) for over, under in grenadeenv.DELAYS))
    assert max(_off(weapon, 2.5) for weapon in short) > 0.04


@pytest.mark.parametrize("yaw", [0.0, 0.6])
def test_a_wall_drops_a_grenade_at_its_foot(yaw: float) -> None:
    wall = _box((260.0, -4000.0, 0.0), (300.0, 4000.0, 400.0))
    x, y, z = _blast("frag", _mesh(FLOOR, wall), yaw=yaw)
    assert 250.0 < x < 260.0
    assert 0.0 <= z < 1.0
    # Straight on nothing is left. At an angle it goes on along the wall, slower than without the wall.
    free = float(_blast("frag", _mesh(FLOOR), yaw=yaw)[1])
    assert abs(y) < 1.0 if yaw == 0.0 else 260.0 * np.tan(yaw) < y < free


def test_a_grenade_that_slides_over_an_edge_falls_to_the_floor_below() -> None:
    low = _box((-5000.0, -5000.0, -220.0), (5000.0, 5000.0, -200.0))
    ledge = _box((-100.0, -500.0, -200.0), (700.0, 500.0, 0.0))
    x, _, z = _blast("frag", _mesh(low, ledge))
    assert x > 700.0
    assert -200.0 <= z < -199.0


def test_a_molotov_does_not_slide() -> None:
    x = float(_blast("molotov", _floor("concrete"))[0])
    assert x == pytest.approx(GOLDEN["grenade_bounce.weapon_molotov.concrete.x_travel"]["expected"] + 18.0, abs=20.0)


def test_a_short_fuse_goes_off_in_the_air_on_the_arc() -> None:
    # 0.3 s after the release a level throw is still in the air, on its arc.
    x, _, z = _blast("frag", _floor("concrete"), seconds=0.3)
    assert x == pytest.approx(18.0 + 300.0, abs=1.0)
    assert z == pytest.approx(EYE - 0.5 * 680.0 * 0.09, abs=0.1)
