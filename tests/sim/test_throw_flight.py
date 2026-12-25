"""How a thrown grenade starts, flies and falls: replays of recorded throws, and the numbers the game's rules give.

The numbers of the server library and the theater (the 18 units ahead of the eye, the 8 to the right, the speeds, the
gravity factor) are written out here, so a changed constant in the code fails."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, grenadeenv, grenadetable, thrown
from mapgen.sim.explosives import Fact
from mapgen.sim.grenadebounce import FLOOR_OF, FLOORS
from mapgen.sim.grenadeenv import Action, Episode, Flight
from mapgen.sim.map import SimMapError
from tests.sim.test_grenadeexam import _box, _mesh

GOLDEN = {row["name"]: row for row in json.loads(Path("tests/fixtures/engine_golden.json").read_text())["values"]}
KINDS = list(grenadeenv.ENTITIES)
FRAG, MOLOTOV = KINDS.index("frag"), KINDS.index("molotov")
EYE = 69.0
FALL = 680.0
NOTHING = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))


def _floor(top: float) -> Any:
    return _box((-5000.0, -5000.0, top - 20.0), (5000.0, 5000.0, top))


def _fly(
    mesh: CollisionMesh,
    pitch: float = 0.0,
    *,
    kind: int = FRAG,
    eye: float = EYE,
    underhand: bool = False,
    prone: bool = False,
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Flight:
    """One throw from (0, 0, `eye`) toward +x."""
    ep = Episode(
        grenade=np.array([kind]),
        geometry=np.array([grenadeenv.OPEN]),
        map_id=np.array([0]),
        origin=np.array([[0.0, 0.0, eye]]),
        target=np.array([[500.0, 0.0, 0.0]]),
        bearing=np.array([0.0]),
        distance=np.array([500.0]),
        rise=np.array([-eye]),
        prone=np.array([prone]),
        velocity=np.array([velocity]),
    )
    return grenadeenv.fly(
        ep, Action(np.array([0.0]), np.array([pitch]), np.array([underhand]), np.array([0.0])), {0: mesh}
    )


def test_the_recorded_molotov_throw_touches_the_floor_at_the_recorded_tick_and_distance() -> None:
    # A level throw from a standing player. A resting grenade's origin lies 2 units over the floor, so its origin
    # touches a floor that much higher.
    flown = _fly(_mesh(_floor(2.03)), kind=MOLOTOV)
    tick, travel = (GOLDEN[f"grenade_bounce.weapon_molotov.concrete.{name}"] for name in ("first_contact", "x_travel"))
    assert abs(int(flown.hit[0]) - tick["expected"]) <= tick["tolerance"]
    # The log's travel starts at the grenade's first place, 18 units from the eye.
    assert float(flown.blast[0, 0]) - 18.0 == pytest.approx(travel["expected"], abs=travel["tolerance"])


def test_a_level_frag_falls_at_the_recorded_speed_after_27_ticks() -> None:
    # The log of the engine's m67: 290 units a second downward at the first touch, tick 27.
    before, after = (0.5 * FALL * ((27 + step) / 64) ** 2 for step in (-0.5, 0.5))
    high, low = (float(_fly(_mesh(_floor(EYE - drop))).air[0]) for drop in (before, after))
    assert (after - before) / (low - high) == pytest.approx(290.0, abs=10.0)


@pytest.mark.parametrize(("way", "speed"), [("still", 0.0), ("ahead", 170.0), ("back", -110.0)])
def test_a_throw_on_the_move_leaves_at_the_measured_speed(way: str, speed: float) -> None:
    golden = GOLDEN[f"throw_velocity.{way}.ahead"]
    flown = _fly(_mesh(_floor(0.0)), velocity=(speed, 0.0, 0.0))
    # It starts 18 units from the eye.
    assert (float(flown.touch[0, 0]) - 18.0) / float(flown.air[0]) == pytest.approx(
        golden["expected"], abs=golden["tolerance"]
    )


@pytest.mark.parametrize(("way", "speed"), [("still", 0.0), ("right", 102.0)])
def test_a_throw_leaves_with_the_measured_speed_to_the_side(way: str, speed: float) -> None:
    golden = GOLDEN[f"throw_velocity.{way}.side"]
    flown = _fly(_mesh(_floor(0.0)), velocity=(0.0, -speed, 0.0))
    assert -float(flown.touch[0, 1]) / float(flown.air[0]) == pytest.approx(golden["expected"], abs=golden["tolerance"])


def test_a_level_throw_leaves_without_an_upward_part_as_measured() -> None:
    golden = GOLDEN["throw_velocity.still.up"]
    flown = _fly(_mesh(_floor(0.0)))
    seconds = float(flown.air[0])
    upward = (float(flown.touch[0, 2]) - EYE + 0.5 * FALL * seconds**2) / seconds
    assert upward == pytest.approx(golden["expected"], abs=golden["tolerance"])


def test_each_explosive_falls_at_the_theaters_factor_of_the_maps_gravity_and_at_085_without_one() -> None:
    assert explosives.fall_gravity({}) == pytest.approx(680.0)
    assert explosives.fall_gravity({"gravity": Fact(0.5, "f", "k")}) == pytest.approx(400.0)
    assert pytest.approx([680.0] * len(KINDS)) == grenadeenv.GRAVITIES


def test_a_theater_with_two_factors_for_thrown_explosives_has_no_single_throw_matrix() -> None:
    assert explosives.thrown_gravity(explosives.explosive_facts()) == pytest.approx(680.0)
    usual = thrown.default_definitions()
    facts = {usual["frag"]: {"gravity": Fact(1.0, "f", "k")}, usual["smoke"]: {}}
    with pytest.raises(SimMapError, match="one gravity"):
        explosives.thrown_gravity(facts)


@pytest.mark.parametrize("kind", [FRAG, MOLOTOV])
def test_a_thrower_who_moves_sideways_lands_the_grenade_sideways(kind: int) -> None:
    still = _fly(_mesh(_floor(0.0)), kind=kind)
    moving = _fly(_mesh(_floor(0.0)), kind=kind, velocity=(0.0, 200.0, 0.0))
    seconds = math.sqrt(2 * EYE / FALL)
    assert float(still.blast[0, 1]) == pytest.approx(0.0, abs=1e-9)
    np.testing.assert_allclose(moving.touch[0] - still.touch[0], [0.0, 200.0 * seconds, 0.0], atol=0.1)


@pytest.mark.parametrize("velocity", [(200.0, 0.0, 0.0), (-150.0, 0.0, 0.0), (100.0, 170.0, 0.0), (0.0, -200.0, -80.0)])
@pytest.mark.parametrize("distance", [60.0, 900.0])
def test_a_thrower_on_the_run_leads_so_the_grenade_lands_at_the_target(
    distance: float, velocity: tuple[float, float, float]
) -> None:
    bearing = 0.6
    target = np.array([[distance * math.cos(bearing), distance * math.sin(bearing), 0.0]])
    ep = Episode(
        grenade=np.array([MOLOTOV]),
        geometry=np.array([grenadeenv.OPEN]),
        map_id=np.array([0]),
        origin=np.array([[0.0, 0.0, EYE]]),
        target=target,
        bearing=np.array([bearing]),
        distance=np.array([distance]),
        rise=np.array([-EYE]),
        prone=np.array([False]),
        velocity=np.array([velocity]),
    )
    flown = grenadeenv.fly(ep, grenadeenv.aimed(ep, 0), {0: _mesh(_floor(0.0))})
    np.testing.assert_allclose(flown.blast[0, :2], target[0, :2], atol=1.0)


def test_a_thrower_who_falls_throws_the_grenade_down_with_it() -> None:
    falling = _fly(_mesh(_floor(0.0)), velocity=(0.0, 0.0, -300.0))
    seconds = (math.sqrt(300.0**2 + 2 * FALL * EYE) - 300.0) / FALL
    assert float(falling.air[0]) == pytest.approx(seconds, abs=1e-3)


@pytest.mark.parametrize(
    ("prone", "underhand", "along", "up"),
    [(False, False, 1000.0, 0.0), (False, True, 425.0, 250.0), (True, False, 620.0, 0.0), (True, True, 350.0, 200.0)],
)
def test_a_throw_leaves_at_the_theaters_speed_for_the_stance_and_the_mode(
    prone: bool, underhand: bool, along: float, up: float
) -> None:
    eye = 16.0 if prone else EYE
    flown = _fly(_mesh(_floor(0.0)), eye=eye, prone=prone, underhand=underhand)
    seconds = (up + math.sqrt(up**2 + 2 * FALL * eye)) / FALL
    side = -8.0 if underhand else 0.0  # +y is the thrower's left
    np.testing.assert_allclose(flown.touch[0], [18.0 + along * seconds, side, 0.0], atol=0.2)


def test_a_wall_in_front_of_the_eye_stops_the_start_of_the_throw() -> None:
    # A wall 2 units thick, 10 units ahead: a start on its far side would let the grenade fly away.
    wall = _box((10.0, -100.0, -100.0), (12.0, 100.0, 300.0))
    flown = _fly(_mesh(_floor(0.0), wall))
    # The ray casts count a point up to 0.02 units past a surface as on it.
    assert 0.0 <= float(flown.blast[0, 0]) <= 10.02


def _height(distance: float, pitch: float, speed: float) -> float:
    """The height over the eye of a throw at `pitch` when it is `distance` ahead of the eye."""
    seconds = (distance / math.cos(pitch) - 18.0) / speed
    return (18.0 + speed * seconds) * math.sin(pitch) - 0.5 * FALL * seconds**2


@given(
    distance=st.floats(30.0, 1600.0),
    rise=st.floats(-400.0, 400.0),
    speed=st.sampled_from([1000.0, 620.0]),
    high=st.booleans(),
)
def test_an_aimed_throw_passes_through_its_target_and_a_target_out_of_range_has_no_pitch(
    distance: float, rise: float, speed: float, high: bool
) -> None:
    pitch = float(explosives.launch_pitch(np.array([distance]), np.array([rise]), speed, FALL, high)[0])
    heights = [_height(distance, math.radians(a / 4), speed) for a in range(-352, 353)]
    if math.isnan(pitch):
        assert max(heights) < rise + 1.0
    else:
        assert _height(distance, pitch, speed) == pytest.approx(rise, abs=0.01)
        # The low arc is still rising toward its best height at this distance, the high arc is past it.
        best = math.radians(-88 + 0.25 * int(np.argmax(heights)))
        assert pitch >= best - 0.005 if high else pitch <= best + 0.005


def test_a_prone_table_holds_the_throws_of_a_prone_player() -> None:
    centers = np.array([[0.0, 0.0, 0.0], [400.0, 0.0, 0.0], [900.0, 0.0, 0.0]])
    standing, prone = (grenadetable.build(centers, _mesh(_floor(0.0)), prone=p) for p in (False, True))
    # At 620 units a second a level throw goes at most 565 units, and 18 more for the start.
    assert standing.valid[0, 2, FRAG]
    assert not prone.valid[0, 2, FRAG]
    assert prone.valid[0, 1, FRAG]
    pitch = float(explosives.launch_pitch(np.array([400.0]), np.array([8.0 - 16.0]), 620.0, FALL, False)[0])
    seconds = (400.0 / math.cos(pitch) - 18.0) / 620.0
    assert float(prone.air[0, 1, FRAG]) == pytest.approx(seconds, abs=0.05)
    assert float(standing.air[0, 1, FRAG]) < float(prone.air[0, 1, FRAG]) - 0.1
    assert prone.to_bytes() == grenadetable.build(centers, _mesh(_floor(0.0)), prone=True).to_bytes()


def test_the_table_of_a_throw_in_the_air_ends_at_the_blast() -> None:
    # Over a hole the grenade meets nothing: it is in the air until its fuse ends.
    flown = _fly(NOTHING)
    assert float(flown.air[0]) == float(flown.flight[0])


def _with_wall(mark: str, *others: Any) -> CollisionMesh:
    """A wall 4 units thick at x 300, before `others` in the list of faces, with the faces of the wall marked `mark`."""
    solid = _mesh(_box((300.0, -3000.0, -9000.0), (304.0, 3000.0, 9000.0)), *others)
    marked = np.arange(len(solid.faces)) < 12
    marks: dict[str, dict[str, Any]] = {
        "solid": {},
        "pane": {"glass_faces": marked, "pane_faces": marked},
        "glass": {"glass_faces": marked},
        "grate": {"grate_faces": marked},
    }
    return CollisionMesh(solid.vertices, solid.faces, **marks[mark])


@pytest.mark.parametrize("mark", ["glass", "grate"])
def test_glass_that_does_not_break_and_a_fence_stop_a_grenade_as_a_wall_does(mark: str) -> None:
    wall, other = (_fly(_with_wall(m, _floor(0.0))).blast[0] for m in ("solid", mark))
    assert wall[0] < 300.0
    assert other == pytest.approx(wall)


def test_a_grenade_breaks_a_pane_and_flies_on_with_half_of_its_speed() -> None:
    # The share is the engine check's, see `grenadebounce`. Nothing but the pane: the grenade falls until its fuse ends.
    free, slowed = _fly(NOTHING), _fly(_with_wall("pane"))
    seconds = float(free.flight[0])
    speed = float(free.blast[0][0] - 18.0) / seconds
    to_pane = (300.0 - 18.0) / speed
    assert slowed.blast[0][0] == pytest.approx(300.0 + 0.5 * speed * (seconds - to_pane), rel=0.01)


def test_the_floor_behind_a_pane_in_the_list_of_faces_keeps_its_own_material() -> None:
    metal = int(np.flatnonzero(FLOORS.index("metal") == FLOOR_OF)[0])
    floor = _mesh(_floor(0.0))
    pane = _box((-300.0, -100.0, 0.0), (-296.0, 100.0, 200.0))
    both = _mesh(pane, _floor(0.0))
    first = np.arange(len(both.faces)) < 12
    alone = CollisionMesh(floor.vertices, floor.faces, face_materials=np.full(12, metal, np.uint8))
    behind = CollisionMesh(
        both.vertices, both.faces, glass_faces=first, face_materials=np.where(first, 0, metal).astype(np.uint8)
    )
    stops = [float(_fly(m).blast[0][0]) for m in (alone, behind, floor)]
    assert stops[1] == stops[0]
    assert stops[2] > stops[0] + 1.0


class _CountedMesh:
    """A mesh that counts the ray-cast calls made on it."""

    def __init__(self, mesh: CollisionMesh) -> None:
        self.mesh = mesh
        self.calls = 0

    def open_many(self, segments: Any, what: Any) -> Any:
        self.calls += 1
        return self.mesh.open_many(segments, what)


def _starts(walls: tuple[float, float], throws: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """How far each of `throws` level throws along x starts from its eye, how far its wall is, and the calls on each of
    two meshes. The throws take the two maps in turn, each with a wall at that x; the eyes stand at x 0 to 4, and
    every third one far behind."""
    meshes = {
        key: _CountedMesh(_mesh(_box((x, -100.0, -100.0), (x + 2.0, 100.0, 300.0)))) for key, x in enumerate(walls)
    }
    eyes = np.zeros((throws, 3))
    eyes[:, 0] = np.arange(throws) % 5
    eyes[::3, 0] = -500.0
    zeros = np.zeros(throws)
    ep = Episode(
        grenade=np.zeros(throws, np.int64),
        geometry=np.full(throws, grenadeenv.OPEN),
        map_id=np.arange(throws) % 2,
        origin=eyes,
        target=np.full((throws, 3), 500.0),
        bearing=zeros,
        distance=np.full(throws, 500.0),
        rise=zeros,
        prone=np.zeros(throws, np.bool_),
        velocity=np.zeros((throws, 3)),
    )
    points = grenadeenv.start_points(ep, Action(zeros, zeros, np.zeros(throws, np.bool_), zeros), meshes)  # ty: ignore[invalid-argument-type]
    gap = np.array(walls)[ep.map_id] - eyes[:, 0]
    return points[:, 0] - eyes[:, 0], gap, [mesh.calls for mesh in meshes.values()]


def test_each_throw_of_a_batch_stops_at_the_wall_of_its_own_map() -> None:
    ahead, gap, _ = _starts((10.0, 7.0), 30)
    far = gap > 18.0
    assert ahead[far] == pytest.approx(18.0)
    # A stopped start is at most a step of a unit and the clearance of 2 units short of its wall.
    assert np.all(ahead[~far] <= gap[~far] + 0.02)
    assert np.all(ahead[~far] >= gap[~far] - 3.0)


def test_more_stopped_throws_take_no_more_ray_cast_calls() -> None:
    few, many = _starts((10.0, 7.0), 6)[2], _starts((10.0, 7.0), 600)[2]
    assert min(few) >= 1
    assert many == few
