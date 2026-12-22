"""The fixture VMFs are sealed, use only stock content and match their generator."""

from __future__ import annotations

import importlib.util
import itertools
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import trimesh
from srctools import Keyvalues, Vec
from srctools.vmf import VMF, Entity, Side, Solid

SRC = Path(__file__).parent / "fixtures" / "src"
NAMES = ["fixture_box", "fixture_rooms", "fixture_checkpoint", "fixture_ladder", "fixture_slope", "fixture_measure"]
STOCK_PREFIXES = ("tools/", "dev/")
STOCK_ENTITIES = {
    "light", "info_player_start", "ins_spawnzone", "ins_spawnpoint", "ins_blockzone",
    "point_controlpoint", "trigger_capture_zone", "ins_viewpoint", "func_ladder", "info_target",
    "func_breakable", "func_breakable_surf", "func_door", "func_door_rotating", "trigger_multiple",
    "point_template",
}  # fmt: skip
# The glass of the official maps' func_breakable_surf windows, and the floor materials of the bounce pads,
# materials that the game ships.
STOCK_MATERIALS = {
    "glass/ins_glass_02",
    "dev/dev_measuregeneric01",
    "dev/dev_sand",
    "maps/floor/ir_floor_wood_dm",
    "maps/metal/metalgrate01",
}


def load_vmf(name: str) -> VMF:
    return VMF.parse(Keyvalues.parse((SRC / f"{name}.vmf").read_text(encoding="utf-8")))


def load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_fixtures", SRC / "build_fixtures.py")
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name", NAMES)
def test_fixture_uses_only_stock_textures_and_entities(name: str) -> None:
    vmf = load_vmf(name)
    solids = list(vmf.brushes) + [s for e in vmf.entities for s in e.solids]
    assert solids
    for solid in solids:
        for side in solid.sides:
            assert side.mat.lower().startswith(STOCK_PREFIXES) or side.mat.lower() in STOCK_MATERIALS, side.mat
    assert {e["classname"] for e in vmf.entities} <= STOCK_ENTITIES


@pytest.mark.parametrize("name", NAMES)
def test_fixture_hull_has_no_gap_in_its_outer_surface(name: str) -> None:
    """Every sample point just outside the interior lies inside a world brush."""
    boxes = [b.get_bbox() for b in load_vmf(name).brushes]
    lo = Vec(min(b[0].x for b in boxes), min(b[0].y for b in boxes), min(b[0].z for b in boxes))
    hi = Vec(max(b[1].x for b in boxes), max(b[1].y for b in boxes), max(b[1].z for b in boxes))

    def covered(p: Vec) -> bool:
        return any(all(a[i] <= p[i] <= b[i] for i in range(3)) for a, b in boxes)

    step = 16
    xs = [lo.x + 1 + i * step for i in range(int((hi.x - lo.x) // step))]
    ys = [lo.y + 1 + i * step for i in range(int((hi.y - lo.y) // step))]
    zs = [lo.z + 1 + i * step for i in range(int((hi.z - lo.z) // step))]
    for x, y in itertools.product(xs, ys):
        assert covered(Vec(x, y, lo.z + 1))
        assert covered(Vec(x, y, hi.z - 1))
    for x, z in itertools.product(xs, zs):
        assert covered(Vec(x, lo.y + 1, z))
        assert covered(Vec(x, hi.y - 1, z))
    for y, z in itertools.product(ys, zs):
        assert covered(Vec(lo.x + 1, y, z))
        assert covered(Vec(hi.x - 1, y, z))


@pytest.mark.parametrize("name", NAMES)
def test_committed_fixtures_match_the_generator_byte_for_byte(name: str, tmp_path: Path) -> None:
    gen = load_generator()
    gen.main(tmp_path)
    for ext in ("vmf", "txt"):
        assert (tmp_path / f"{name}.{ext}").read_bytes() == (SRC / f"{name}.{ext}").read_bytes()


def classes(name: str) -> list[str]:
    return [e["classname"] for e in load_vmf(name).entities]


def test_every_fixture_has_a_spawn_zone_and_a_map_script() -> None:
    for name in NAMES:
        assert "ins_spawnzone" in classes(name)
        assert '"spawnzones"' in (SRC / f"{name}.txt").read_text()


def test_checkpoint_fixture_has_two_stages_with_both_teams_and_a_block_zone() -> None:
    vmf = load_vmf("fixture_checkpoint")
    ents = list(vmf.entities)
    assert sum(e["classname"] == "point_controlpoint" for e in ents) == 2
    assert sum(e["classname"] == "trigger_capture_zone" for e in ents) == 2
    assert any(e["classname"] == "ins_blockzone" for e in ents)
    zones = {(e["targetname"], e["TeamNum"]) for e in ents if e["classname"] == "ins_spawnzone"}
    assert zones == {(z, t) for z in ("spawnzone_1", "spawnzone_2") for t in ("2", "3")}


def test_ladder_fixture_has_a_ladder_brush() -> None:
    ladders = [e for e in load_vmf("fixture_ladder").entities if e["classname"] == "func_ladder"]
    assert len(ladders) == 1
    assert ladders[0].solids


def test_slope_fixture_has_a_displacement_that_rises() -> None:
    sides = [s for b in load_vmf("fixture_slope").brushes for s in b.sides if s.is_disp]
    assert len(sides) == 1
    side = sides[0]
    heights = {side[x, y].distance for x in range(side.disp_size) for y in range(side.disp_size)}
    assert min(heights) == 0
    assert max(heights) == 64


def test_measure_fixture_has_one_station_for_each_ledge_height_in_front_of_a_ledge_of_that_height() -> None:
    vmf = load_vmf("fixture_measure")
    stations = {e["targetname"]: e for e in vmf.entities if e["classname"] == "info_target"}
    heights = list(range(32, 129, 4))
    fire = ["measure_fire_shooter", "measure_fire_teammate", "measure_fire_target", "measure_fire_aside"]
    slide = ["measure_slide", "measure_slide_up", "measure_slide_down"]
    doors = ["door_rotating_use", "door_rotating_touch", "door_sliding_touch", "door_sliding_near"]
    door_points = [f"measure_door_{d}{end}" for d in doors for end in ("", "_far")]
    breaks = [f"measure_breakable_{kind}_{n}" for kind in ("crate", "window") for n in range(1, 5)]
    assert sorted(stations) == sorted(
        [
            "measure_jump",
            "measure_reload",
            "measure_aim_range",
            *fire,
            *slide,
            *door_points,
            *breaks,
            "measure_damage_target",
            "measure_damage_300",
            "measure_damage_3000",
            *(f"measure_damage_wall_{thickness}" for thickness in (0, 4, 12)),
            *(f"measure_mantle_{h}" for h in heights),
            "measure_ladder_foot",
            "measure_ladder_top",
            *(f"measure_gap_{h}{end}" for h in range(24, 77, 4) for end in ("", "_far")),
            *(
                f"measure_light_{area}{end}"
                for area in ("dark", "medium", "bright")
                for end in ("", "_bot", "_bot_far")
            ),
            "measure_flash_bang",
            *(f"measure_flash_{d}{end}" for d in (200, 600, 1200) for end in ("", "_blocked")),
            "measure_drop_flat",
            *(f"measure_drop_{angle}_{way}" for angle in (30, 40) for way in ("up", "down")),
            *(f"measure_bounce_{surface}" for surface in ("concrete", "dirt", "wood", "metal", "wall")),
        ]
    )
    boxes = [b.get_bbox() for b in vmf.brushes]
    for height in heights:
        origin = stations[f"measure_mantle_{height}"].get_origin()
        ahead = [b for b in boxes if b[0].y < origin.y < b[1].y and b[0].x > origin.x and b[1].z < 200]
        assert [b[1].z for b in ahead] == [height]
        assert min(b[0].x for b in ahead) - origin.x == 64


def test_measure_fixture_puts_the_teammate_between_the_shooter_and_the_target_and_its_aside_station_off_that_line() -> (
    None
):
    vmf = load_vmf("fixture_measure")
    stations = {e["targetname"]: e.get_origin() for e in vmf.entities if e["classname"] == "info_target"}
    shooter, teammate = stations["measure_fire_shooter"], stations["measure_fire_teammate"]
    target, aside = stations["measure_fire_target"], stations["measure_fire_aside"]
    assert shooter.y == teammate.y == target.y
    assert shooter.x < teammate.x < target.x
    # A player hull is 32 units wide: the aside station leaves the line by far more than that.
    assert aside.x == teammate.x
    assert abs(aside.y - teammate.y) >= 96
    # Nothing solid stands on the line, so only the teammate can block the shot.
    for low, high in (b.get_bbox() for b in vmf.brushes):
        crosses = low.x < target.x and high.x > shooter.x and low.y < shooter.y < high.y
        assert not (crosses and high.z > 0 and low.z < 72)


def test_measure_fixture_puts_the_fire_control_target_on_the_face_of_a_wall_the_shooter_sees() -> None:
    vmf = load_vmf("fixture_measure")
    stations = {e["targetname"]: e.get_origin() for e in vmf.entities if e["classname"] == "info_target"}
    shooter, target = stations["measure_fire_shooter"], stations["measure_fire_target"]
    # The target point lies on the west face of a solid brush, the face that looks at the shooter.
    walls = [
        (low, high)
        for low, high in (b.get_bbox() for b in vmf.brushes)
        if low.x == target.x and low.y < target.y < high.y and low.z < target.z < high.z
    ]
    assert len(walls) == 1
    assert shooter.x < target.x
    # Chest height above the floor, where a standing shooter's view meets the wall.
    assert 32 <= target.z <= 72


# The views of the engine check's aim test, (pitch, yaw) in Source's convention: a negative pitch looks up.
AIM_VIEWS = [(pitch, yaw) for pitch in (0.0, -20.0) for yaw in (0.0, 90.0, 180.0, 270.0)]


def _boxes(solids: list[Solid]) -> trimesh.Trimesh:
    meshes = []
    for solid in solids:
        low, high = solid.get_bbox()
        meshes.append(trimesh.creation.box(bounds=[tuple(low), tuple(high)]))
    combined = trimesh.util.concatenate(meshes)
    assert isinstance(combined, trimesh.Trimesh)
    return combined


def _first_hit(mesh: trimesh.Trimesh, eye: np.ndarray, direction: np.ndarray) -> float:
    hits, _, _ = mesh.ray.intersects_location([eye], [direction])
    return min((float(np.linalg.norm(hit - eye)) for hit in hits), default=math.inf)


def test_every_aim_view_from_the_wall_test_station_strikes_the_damageable_aim_wall_first() -> None:
    vmf = load_vmf("fixture_measure")
    station = next(e for e in vmf.entities if e["targetname"] == "measure_reload").get_origin()
    walls = [e for e in vmf.entities if e["targetname"] == "measure_aim_wall"]
    assert len(walls) == 1
    wall = walls[0]
    # A breakable that takes damage (no "only break on trigger" flag) and that the bullets of a run
    # cannot break.
    assert wall["classname"] == "func_breakable"
    assert int(wall["spawnflags"]) & 1 == 0
    assert int(wall["health"]) >= 1_000_000
    aim = _boxes(wall.solids)
    world = _boxes(list(vmf.brushes))
    eye = np.array([station.x, station.y, station.z + 64.0])
    for pitch, yaw in AIM_VIEWS:
        p, y = math.radians(pitch), math.radians(yaw)
        direction = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])
        to_wall = _first_hit(aim, eye, direction)
        # Far enough that a few units between the eye and the muzzle shift the angle little.
        assert 120.0 <= to_wall < _first_hit(world, eye, direction), (pitch, yaw)


def test_the_aim_range_pedestal_holds_a_strafe_across_the_line_of_fire() -> None:
    vmf = load_vmf("fixture_measure")
    station = next(e for e in vmf.entities if e["targetname"] == "measure_aim_range").get_origin()
    # The plugin turns a moving try back 128 units to either side; the player is 16 units wide each side.
    reach = 128 + 16
    under = [
        b.get_bbox()
        for b in vmf.brushes
        if (box := b.get_bbox())[0].x <= station.x <= box[1].x
        and box[0].y <= station.y <= box[1].y
        and box[1].z <= station.z
    ]
    top = max(under, key=lambda bbox: bbox[1].z)
    assert top[1].z == pytest.approx(station.z - 8, abs=8)
    assert top[0].x <= station.x - reach
    assert top[1].x >= station.x + reach


def test_aim_range_walls_take_damage_at_five_distances_and_cover_the_spread_there() -> None:
    vmf = load_vmf("fixture_measure")
    station = next(e for e in vmf.entities if e["targetname"] == "measure_aim_range").get_origin()
    eye = np.array([station.x, station.y, station.z + 64.0])
    world = _boxes(list(vmf.brushes) + [s for e in vmf.entities for s in e.solids])
    # The 1.5 degree spread cap plus 1 degree of weapon spread, as a half-size in units.
    spread = math.tan(math.radians(2.5))
    for distance in (250, 500, 1000, 2000, 3000):
        walls = [e for e in vmf.entities if e["targetname"] == f"measure_aim_range_{distance}"]
        assert len(walls) == 1, distance
        wall = walls[0]
        assert wall["classname"] == "func_breakable"
        assert int(wall["spawnflags"]) & 1 == 0
        assert int(wall["health"]) >= 1_000_000
        low, high = wall.solids[0].get_bbox()
        centre = np.array([(low.x + high.x) / 2, low.y, eye[2]])
        direction = (centre - eye) / np.linalg.norm(centre - eye)
        assert _first_hit(world, eye, direction) == pytest.approx(distance, abs=1.0)
        need = distance * spread
        assert (high.x - low.x) / 2 >= need
        assert low.z <= eye[2] - need
        assert high.z >= eye[2] + need


def test_measure_fixture_has_a_clear_slide_lane_and_a_ramp_to_slide_up_and_down() -> None:
    vmf = load_vmf("fixture_measure")
    stations = {e["targetname"]: e for e in vmf.entities if e["classname"] == "info_target"}
    flat = stations["measure_slide"].get_origin()
    # Two sprints and two slides fit: 1600 units east of the station with nothing standing in a player's
    # path (32 units wide, 72 high).
    for low, high in (b.get_bbox() for b in vmf.brushes):
        crosses = low.x < flat.x + 1600 and high.x > flat.x and low.y < flat.y + 16 and high.y > flat.y - 16
        assert not (crosses and high.z > 0 and low.z < 72)
    sides = [s for b in vmf.brushes for s in b.sides if s.is_disp]
    (ramp,) = sides
    heights = [ramp[x, 0].distance for x in range(ramp.disp_size)]
    assert heights[0] == 0
    assert heights[-1] == 160
    assert heights == sorted(heights)
    up, down = stations["measure_slide_up"], stations["measure_slide_down"]
    assert up.get_origin().y == down.get_origin().y
    assert down["angles"] == "0 180 0"
    # The down station stands on the platform at the ramp's top: 16 units of slab under the 160 of rise.
    assert down.get_origin().z == 16 + 160 + 8


def test_measure_fixture_keeps_the_outer_size_that_the_golden_throw_distances_were_measured_in() -> None:
    """The engine rounds contacts relative to the centre of the map's outer box, so a grenade that bounces and
    rolls stops elsewhere in every lane when the box changes."""
    boxes = [b.get_bbox() for b in load_vmf("fixture_measure").brushes]
    low = tuple(min(b[0][i] for b in boxes) for i in range(3))
    high = tuple(max(b[1][i] for b in boxes) for i in range(3))
    assert (low, high) == ((-2064, -1264, -16), (784, 9140, 416))


@pytest.mark.parametrize("surface", ["concrete", "dirt", "wood", "metal"])
def test_measure_fixture_has_a_clear_pad_longer_than_the_longest_roll_for_each_bounce_surface(surface: str) -> None:
    vmf = load_vmf("fixture_measure")
    origin = _station(vmf, f"measure_bounce_{surface}")
    # The farthest grenade of the golden bounce rows travels 1677 units along x.
    end = origin.x + 1700
    solids = [*vmf.brushes, *(s for e in vmf.entities for s in e.solids)]
    near = [
        (low, high)
        for low, high in (s.get_bbox() for s in solids)
        if low.x < end and high.x > origin.x - 16 and low.y < origin.y + 80 and high.y > origin.y - 80
    ]
    pads = [(low, high) for low, high in near if high.z == origin.z - 8]
    assert len(pads) == 1
    assert pads[0][0].x <= origin.x - 16
    assert pads[0][1].x >= end
    assert [low.z for low, high in near if high.z > origin.z] == [MEASURE_CEILING]


def _slope_degrees(side: Side) -> float:
    normal = side.normal()
    return math.degrees(math.acos(abs(normal.z) / normal.mag()))


def _in_lane(solid: Solid, y: float) -> bool:
    """`solid` crosses the line along x at `y` between the floor and the ceiling."""
    low, high = solid.get_bbox()
    return low.y < y < high.y and high.z > 0 and low.z < MEASURE_CEILING


@pytest.mark.parametrize("angle", [30, 40])
def test_measure_fixture_has_a_drop_ramp_of_each_angle_with_flat_floor_before_and_after_it(angle: int) -> None:
    vmf = load_vmf("fixture_measure")
    up, down = _station(vmf, f"measure_drop_{angle}_up"), _station(vmf, f"measure_drop_{angle}_down")
    assert up.y == down.y
    lane = [b for b in vmf.brushes if _in_lane(b, up.y)]
    sloped = [(b, s) for b in lane for s in b.sides if 0.1 < _slope_degrees(s) < 89.9]
    assert len(sloped) == 1, "one sloped face crosses the lane"
    ramp, face = sloped[0]
    assert abs(_slope_degrees(face) - angle) < 0.01
    low, high = ramp.get_bbox()
    platform = [b for b in lane if b.get_bbox()[0].x == high.x]
    assert len(platform) == 1
    p_low, p_high = platform[0].get_bbox()
    assert p_high.z == high.z, "the platform is level with the ramp's top"
    assert p_high.x - p_low.x >= 512, "an item thrown up the ramp has flat ground to settle on"
    assert up.x < low.x
    assert up.z == 8
    assert p_low.x < down.x < p_high.x
    assert down.z == p_high.z + 8
    # The floor west of the ramp's foot is clear for an item thrown or rolling down the ramp.
    clear = [b for b in lane if b.get_bbox()[1].x > low.x - 768 and b.get_bbox()[0].x < low.x]
    assert not clear


def test_measure_fixture_has_a_flat_drop_lane_clear_both_ways() -> None:
    vmf = load_vmf("fixture_measure")
    flat = _station(vmf, "measure_drop_flat")
    assert flat.z == 8
    for low, high in (b.get_bbox() for b in vmf.brushes):
        crosses = low.x < flat.x + 768 and high.x > flat.x - 768 and low.y < flat.y + 128 and high.y > flat.y - 128
        assert not (crosses and high.z > 0 and low.z < 128)


MEASURE_CEILING = 400
DOOR_SPAWNFLAGS = {"use": 256, "touch": 1024}


def _station(vmf: VMF, name: str) -> Vec:
    (station,) = [e for e in vmf.entities if e["classname"] == "info_target" and e["targetname"] == name]
    return station.get_origin()


def test_measure_fixture_has_a_door_of_each_kind_in_a_doorway_between_its_station_and_far_point() -> None:
    vmf = load_vmf("fixture_measure")
    doors = {e["targetname"]: e for e in vmf.entities if e["classname"] in {"func_door", "func_door_rotating"}}
    kinds = {name: (door["classname"], int(door["spawnflags"])) for name, door in doors.items()}
    assert kinds == {
        "door_rotating_use": ("func_door_rotating", DOOR_SPAWNFLAGS["use"]),
        "door_rotating_touch": ("func_door_rotating", DOOR_SPAWNFLAGS["touch"]),
        "door_sliding_touch": ("func_door", DOOR_SPAWNFLAGS["touch"]),
        "door_sliding_near": ("func_door", 0),
    }
    mesh = _boxes(list(vmf.brushes))
    for name, door in doors.items():
        assert float(door["wait"]) > 0, "every door closes again by itself"
        station, far = _station(vmf, f"measure_door_{name}"), _station(vmf, f"measure_door_{name}_far")
        low, high = door.solids[0].get_bbox()
        assert station.x < low.x < high.x < far.x
        assert low.y < station.y < high.y
        assert low.y < far.y < high.y
        assert high.z - low.z >= 72, "a standing player fits through the doorway"
        # The world leaves the doorway open: the line from the station to the far point at chest height
        # meets no world brush.
        eye = np.array([station.x, station.y, 48.0])
        assert _first_hit(mesh, eye, np.array([1.0, 0.0, 0.0])) > far.x - station.x
        # And beside the doorway the wall stands between the two sides.
        beside = np.array([station.x, high.y + 32, 48.0])
        assert _first_hit(mesh, beside, np.array([1.0, 0.0, 0.0])) < far.x - station.x


def test_the_proximity_door_opens_from_a_trigger_in_front_of_it() -> None:
    vmf = load_vmf("fixture_measure")
    (near,) = [e for e in vmf.entities if e["classname"] == "trigger_multiple"]
    outputs = [(o.output, o.target, o.input) for o in near.outputs]
    assert outputs == [("OnStartTouch", "door_sliding_near", "Open")]
    station = _station(vmf, "measure_door_door_sliding_near")
    low, high = near.solids[0].get_bbox()
    assert all(low[i] < station[i] < high[i] for i in range(3))


def test_measure_fixture_has_a_wooden_and_a_glass_breakable_with_one_copy_for_each_try() -> None:
    vmf = load_vmf("fixture_measure")
    crates = [e for e in vmf.entities if e["targetname"] == "breakable_crate"]
    windows = [e for e in vmf.entities if e["targetname"] == "breakable_window"]
    # Two bullet tries and two blast tries; a try breaks its copy, and nothing spawns one again.
    assert len(crates) == len(windows) == 4
    assert not [e for e in vmf.entities if e["classname"] == "point_template"]
    for crate in crates:
        assert (crate["classname"], crate["material"]) == ("func_breakable", "1")
    for n, window in enumerate(windows, start=1):
        assert (window["classname"], window["surfacetype"]) == ("func_breakable_surf", "0")
        faces = [side.mat for side in window.solids[0].sides]
        assert faces.count("glass/ins_glass_02") == 1
        # The glass face looks at the copy's station.
        glass = next(s for s in window.solids[0].sides if s.mat == "glass/ins_glass_02")
        east = window.solids[0].get_bbox()[1].x
        assert {point.x for point in glass.planes} == {east}
        assert _station(vmf, f"measure_breakable_window_{n}").x > east
    for name, copies in (("breakable_crate", crates), ("breakable_window", windows)):
        centres = [sum(c.solids[0].get_bbox(), Vec()) / 2 for c in copies]
        for n in range(1, 5):
            station = _station(vmf, f"measure_{name}_{n}")
            # The station's own copy is the copy of the name nearest it, which is the one the try breaks.
            nearest = min(range(4), key=lambda i: (centres[i] - station).mag())
            assert nearest == n - 1


def _yaw(vmf: VMF, name: str) -> float:
    (station,) = [e for e in vmf.entities if e["classname"] == "info_target" and e["targetname"] == name]
    return float(station["angles"].split()[1]) % 360


def test_measure_fixture_has_a_damage_target_with_a_clear_shooter_station_at_300_and_3000_units() -> None:
    vmf = load_vmf("fixture_measure")
    target = _station(vmf, "measure_damage_target")
    solids = list(vmf.brushes) + [s for e in vmf.entities for s in e.solids]
    for distance in (300, 3000):
        shooter = _station(vmf, f"measure_damage_{distance}")
        assert (target - shooter).len() == pytest.approx(distance)
        assert shooter.z == target.z
        # The shooter station faces the target, and the target faces the shooter.
        yaw = math.degrees(math.atan2(target.y - shooter.y, target.x - shooter.x)) % 360
        assert _yaw(vmf, f"measure_damage_{distance}") == pytest.approx(yaw)
        assert _yaw(vmf, "measure_damage_target") == pytest.approx((yaw + 180) % 360)
        # Nothing stands in a player-wide (64 units) corridor from the floor to above a standing head
        # (80 units) between the station and the target, so every hit group can be aimed at.
        low_x, high_x = min(shooter.x, target.x) - 32, max(shooter.x, target.x) + 32
        low_y, high_y = min(shooter.y, target.y) - 32, max(shooter.y, target.y) + 32
        for low, high in (s.get_bbox() for s in solids):
            crosses = low.x < high_x and high.x > low_x and low.y < high_y and high.y > low_y
            assert not (crosses and high.z > 0 and low.z < 88), (distance, low, high)


def test_measure_fixture_has_a_wood_wall_of_4_and_of_12_units_and_an_open_lane_to_shoot_at() -> None:
    vmf = load_vmf("fixture_measure")
    solids = list(vmf.brushes) + [s for e in vmf.entities for s in e.solids]
    for thickness in (0, 4, 12):
        name = f"measure_damage_wall_{thickness}"
        station = _station(vmf, name)
        assert _yaw(vmf, name) == 90
        # The lane, as wide as a player, from the shooter to behind a target 200 units north of it.
        in_lane = [
            s
            for s in solids
            for low, high in [s.get_bbox()]
            if low.x < station.x + 32
            and high.x > station.x - 32
            and low.y < station.y + 232
            and high.y > station.y - 32
            if high.z > 0 and low.z < 88
        ]
        if thickness == 0:
            assert in_lane == []
            continue
        (wall,) = in_lane
        low, high = wall.get_bbox()
        assert high.y - low.y == thickness
        # Every face is the wood material, so the bullet enters and leaves through wood.
        assert {side.mat.lower() for side in wall.sides} == {"maps/floor/ir_floor_wood_dm"}
        # It stands on the floor and is higher and wider than the two players.
        assert low.z == 0
        assert high.z >= 88
        assert low.x <= station.x - 32
        assert high.x >= station.x + 32


def test_measure_fixture_has_a_ladder_from_a_foot_station_up_to_a_platform_with_a_top_station() -> None:
    vmf = load_vmf("fixture_measure")
    (ladder,) = [e for e in vmf.entities if e["classname"] == "func_ladder"]
    low, high = ladder.solids[0].get_bbox()
    top = high.z
    assert low.z == 0
    assert top >= 128, "the climb is long enough to time"
    foot, upper = _station(vmf, "measure_ladder_foot"), _station(vmf, "measure_ladder_top")
    # The foot station stands on the floor east of the ladder and faces it (west).
    assert foot.z == 8
    assert foot.x > high.x
    assert low.y < foot.y < high.y
    assert _yaw(vmf, "measure_ladder_foot") == 180
    # The top station stands on the platform behind the ladder and faces it (east).
    assert upper.z == top + 8
    assert upper.x < low.x
    assert low.y < upper.y < high.y
    assert _yaw(vmf, "measure_ladder_top") == 0
    platform = [
        b.get_bbox()
        for b in vmf.brushes
        if b.get_bbox()[1].z == top and b.get_bbox()[0].x <= upper.x <= b.get_bbox()[1].x
    ]
    assert any(p_low.y <= upper.y <= p_high.y and p_high.x == low.x for p_low, p_high in platform)
    # A standing player fits on the platform under the ceiling.
    mesh = _boxes(list(vmf.brushes))
    assert _first_hit(mesh, np.array([upper.x, upper.y, top + 1.0]), np.array([0.0, 0.0, 1.0])) > 80
    # Nothing stands between the foot station and the ladder.
    assert _first_hit(mesh, np.array([foot.x, foot.y, 36.0]), np.array([-1.0, 0.0, 0.0])) > foot.x - high.x


def test_measure_fixture_has_a_row_of_low_gaps_each_open_below_its_height_and_closed_above() -> None:
    vmf = load_vmf("fixture_measure")
    mesh = _boxes(list(vmf.brushes))
    east = np.array([1.0, 0.0, 0.0])
    for height in range(24, 77, 4):
        station, far = _station(vmf, f"measure_gap_{height}"), _station(vmf, f"measure_gap_{height}_far")
        assert station.z == far.z == 8
        assert station.y == far.y
        assert _yaw(vmf, f"measure_gap_{height}") == 0
        reach = far.x - station.x
        # The gap is open from the floor up to its height and closed just above it, along the lane and a
        # half-hull (16 units) to each side of it.
        for side in (-16.0, 0.0, 16.0):
            assert _first_hit(mesh, np.array([station.x, station.y + side, height - 0.5]), east) > reach
            assert _first_hit(mesh, np.array([station.x, station.y + side, height + 0.5]), east) < reach
        # On both sides of the gap a wall stands between the two sides from the floor up.
        for side in (-48.0, 48.0):
            assert _first_hit(mesh, np.array([station.x, station.y + side, 1.0]), east) < reach


def _brightness(light: Entity) -> float:
    return float(light["_light"].split()[3])


def _clear(mesh: trimesh.Trimesh, start: np.ndarray, end: np.ndarray) -> bool:
    gap = float(np.linalg.norm(end - start))
    return _first_hit(mesh, start, (end - start) / gap) > gap


def test_measure_fixture_has_a_dark_a_medium_and_a_bright_room_each_with_a_bot_in_clear_view_of_the_puppet() -> None:
    vmf = load_vmf("fixture_measure")
    mesh = _boxes(list(vmf.brushes) + [s for e in vmf.entities for s in e.solids])
    lights = [e for e in vmf.entities if e["classname"] == "light"]
    reaching: dict[str, list[tuple[Entity, np.ndarray]]] = {}
    for area in ("dark", "medium", "bright"):
        puppet, bot = _station(vmf, f"measure_light_{area}"), _station(vmf, f"measure_light_{area}_bot")
        assert puppet.z == bot.z == 8
        assert (puppet - bot).len() == pytest.approx(768)
        # Each station faces the other, and nothing stands between their eyes.
        yaw = math.degrees(math.atan2(puppet.y - bot.y, puppet.x - bot.x)) % 360
        assert _yaw(vmf, f"measure_light_{area}_bot") == pytest.approx(yaw)
        assert _yaw(vmf, f"measure_light_{area}") == pytest.approx((yaw + 180) % 360)
        eye, bot_eye = np.array([puppet.x, puppet.y, 72.0]), np.array([bot.x, bot.y, 72.0])
        assert _clear(mesh, bot_eye, eye)
        # The far station is at least 2000 units from the puppet, beyond the bot's close silhouette range,
        # on the same line, facing the puppet, with nothing between their eyes.
        far = _station(vmf, f"measure_light_{area}_bot_far")
        assert far.z == 8
        assert (puppet - far).len() >= 2000
        far_yaw = math.degrees(math.atan2(puppet.y - far.y, puppet.x - far.x)) % 360
        assert far_yaw == pytest.approx(yaw)
        assert _yaw(vmf, f"measure_light_{area}_bot_far") == pytest.approx(far_yaw)
        assert _clear(mesh, np.array([far.x, far.y, 72.0]), eye)
        # The lights with a direct line to the puppet's eye light its area.
        reaching[area] = []
        for light in lights:
            origin = light.get_origin()
            spot = np.array([origin.x, origin.y, origin.z])
            if _clear(mesh, spot, eye):
                reaching[area].append((light, spot - eye))
        # A doorway from the hall (west) leads in at the south end of the room, so a bot can walk in, and
        # a baffle stops every straight line through it before the bot's station, so the light of the hall
        # does not shine in.
        east = np.array([1.0, 0.0, 0.0])
        hall = far.x - 300
        entries = []
        for y in np.arange(far.y - 96, far.y + 1, 8.0):
            reach = _first_hit(mesh, np.array([hall, y, 56.0]), east)
            if reach > far.x - 248 - hall:
                entries.append(reach)
        assert entries, area
        assert all(reach < far.x - 64 - hall for reach in entries), area
    # No light reaches the dark area, not even the light of the hall.
    assert reaching["dark"] == []
    # The medium room's lights are all of one brightness, so its light is the same along the line.
    (medium,) = {_brightness(light) for light, _ in reaching["medium"]}
    bright, behind = max(reaching["bright"], key=lambda pair: _brightness(pair[0]))
    assert _brightness(bright) >= 4 * medium
    # The bright light stands just behind the puppet, so a bot that looks at the puppet faces it.
    puppet, bot = _station(vmf, "measure_light_bright"), _station(vmf, "measure_light_bright_bot")
    view = np.array([puppet.x - bot.x, puppet.y - bot.y, 0.0])
    assert float(np.dot(behind, view)) > 0
    assert float(np.linalg.norm(behind)) <= 128


def test_measure_fixture_has_a_flashbang_point_with_stations_in_sight_and_behind_a_wall() -> None:
    vmf = load_vmf("fixture_measure")
    mesh = _boxes(list(vmf.brushes) + [s for e in vmf.entities for s in e.solids])
    bang = _station(vmf, "measure_flash_bang")
    point = np.array([bang.x, bang.y, bang.z])
    for distance in (200, 600, 1200):
        for suffix, sight in (("", True), ("_blocked", False)):
            name = f"measure_flash_{distance}{suffix}"
            station = _station(vmf, name)
            assert station.z == 8
            # The eye of a standing puppet (64 units above the station) is `distance` units from the point.
            eye = np.array([station.x, station.y, station.z + 64.0])
            assert float(np.linalg.norm(eye - point)) == pytest.approx(distance), name
            assert _clear(mesh, point, eye) is sight, name
            # The station faces the point, so the puppet turns from there to each view angle.
            yaw = math.degrees(math.atan2(bang.y - station.y, bang.x - station.x)) % 360
            assert _yaw(vmf, name) == pytest.approx(yaw), name
