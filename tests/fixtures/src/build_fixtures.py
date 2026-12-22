"""Write the fixture maps (VMFs and map scripts) that CI tests use.

Every map is this project's own content. It uses only stock tool, dev and
floor textures and stock entities, and every map is a sealed hull: the floor,
ceiling and outer walls are solid slabs that overlap at the corners, so
vbsp cannot find a leak. Run it from anywhere:

    uv run python tests/fixtures/src/build_fixtures.py

It rewrites `<name>.vmf` and `<name>.txt` next to itself. The output is
deterministic: the same script gives byte-identical files. The operator
compiles the VMFs; see the admin docs.
"""

from __future__ import annotations

import itertools
import math
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

from srctools import Vec
from srctools.vmf import VMF, Entity, Output, Side

WALL = "dev/dev_measuregeneric01"
FLOOR = "dev/dev_measuregeneric01"
NODRAW = "tools/toolsnodraw"
TRIGGER = "tools/toolstrigger"
LADDER = "tools/toolsinvisibleladder"
THICK = 16
SECURITY = 2
INSURGENTS = 3
SPAWN_MODEL = "models/characters/insurgent_light.mdl"

Box = tuple[tuple[float, float, float], tuple[float, float, float]]


def box(
    vmf: VMF,
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    mat: str = WALL,
    ent: Entity | None = None,
) -> None:
    """Add an axis-aligned brush to the world, or to `ent` when given."""
    prism = vmf.make_prism(Vec(lo), Vec(hi), mat=mat)
    if ent is None:
        vmf.add_brush(prism.solid)
    else:
        ent.solids.append(prism.solid)


def hull(vmf: VMF, lo: tuple[float, float, float], hi: tuple[float, float, float], ceiling: str = NODRAW) -> None:
    """Six slabs around the interior `lo`..`hi`. They overlap, so no gaps."""
    t = THICK
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    box(vmf, (x0 - t, y0 - t, z0 - t), (x1 + t, y1 + t, z0), FLOOR)
    box(vmf, (x0 - t, y0 - t, z1), (x1 + t, y1 + t, z1 + t), ceiling)
    box(vmf, (x0 - t, y0 - t, z0 - t), (x0, y1 + t, z1 + t))
    box(vmf, (x1, y0 - t, z0 - t), (x1 + t, y1 + t, z1 + t))
    box(vmf, (x0 - t, y0 - t, z0 - t), (x1 + t, y0, z1 + t))
    box(vmf, (x0 - t, y1, z0 - t), (x1 + t, y1 + t, z1 + t))


def new_map(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> VMF:
    """A map with a sealed hull, one light and a player start."""
    vmf = VMF()
    vmf.spawn["skyname"] = "sky_day01_01"
    hull(vmf, lo, hi)
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    vmf.create_ent("light", origin=f"{cx} {cy} {hi[2] - 32}", _light="255 255 255 300")
    vmf.create_ent("info_player_start", origin=f"{lo[0] + 64} {lo[1] + 64} {lo[2] + 8}")
    return vmf


def trigger(
    vmf: VMF, classname: str, lo: tuple[float, float, float], hi: tuple[float, float, float], **kv: str
) -> Entity:
    ent = vmf.create_ent(classname, **kv)
    box(vmf, lo, hi, TRIGGER, ent)
    return ent


def spawn_zone(  # noqa: PLR0917
    vmf: VMF,
    name: str,
    team: int,
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
    blockzone: str = "",
) -> None:
    """A disabled spawn zone with a 2 by 2 grid of spawn points inside it."""
    kv = {"targetname": name, "TeamNum": str(team), "StartDisabled": "1"}
    kv["spawnflags"] = "4" if team == SECURITY else "2"
    if blockzone:
        kv["blockzone"] = blockzone
    trigger(vmf, "ins_spawnzone", lo, hi, **kv)
    for fx in (0.33, 0.66):
        for fy in (0.33, 0.66):
            x = lo[0] + (hi[0] - lo[0]) * fx
            y = lo[1] + (hi[1] - lo[1]) * fy
            vmf.create_ent(
                "ins_spawnpoint",
                origin=f"{x:g} {y:g} {lo[2] + 8:g}",
                angles="0 0 0",
                TeamNum=str(team),
                StartDisabled="0",
                spawnflags="1",
                model=SPAWN_MODEL,
            )


def script(attacker: str, controlpoints: Iterable[str], zones: Iterable[str], entities: str = "") -> str:
    """A map script in the game's `cpsetup.txt` layout."""
    lines = ['"cpsetup.txt"', "{", '\t"checkpoint"', "\t{", f'\t\t"AttackingTeam"\t\t"{attacker}"']
    lines += [f'\t\t"controlpoint"\t\t"{cp}"' for cp in controlpoints]
    lines += ['\t\t"spawnzones"', "\t\t{", '\t\t\t"disablespawns" "1"']
    lines += [f'\t\t\t"{i}"  "{z}"' for i, z in enumerate(zones)]
    lines += ["\t\t}", *([entities] if entities else []), "\t}", "}", ""]
    return "\n".join(lines)


def sealed_box() -> tuple[VMF, str]:
    vmf = new_map((-256, -256, 0), (256, 256, 192))
    spawn_zone(vmf, "spawnzone_1", INSURGENTS, (-224, -224, 0), (-64, 224, 128))
    return vmf, script("security", [], ["spawnzone_1"])


def two_rooms() -> tuple[VMF, str]:
    """Two rooms joined by a corridor 128 wide and 384 long."""
    vmf = new_map((-640, -256, 0), (640, 256, 192))
    for y0, y1 in ((64, 256), (-256, -64)):
        box(vmf, (-256, y0, 0), (256, y1, 192))
    spawn_zone(vmf, "spawnzone_1", INSURGENTS, (-608, -224, 0), (-320, 224, 128))
    return vmf, script("security", [], ["spawnzone_1"])


def checkpoint() -> tuple[VMF, str]:
    """Three rooms in a row. Stage 1 captures cp1, stage 2 captures cp2."""
    vmf = new_map((-768, -256, 0), (768, 256, 192))
    for x in (-272, 256):
        for y0, y1 in ((64, 256), (-256, -64)):
            box(vmf, (x, y0, 0), (x + 16, y1, 192))
    # Room A (west) holds the security spawn for stage 1. Room B (middle)
    # holds cp1, the stage 2 security spawn and the stage 1 insurgent spawn.
    # Room C (east) holds cp2 and the stage 2 insurgent spawn.
    spawn_zone(vmf, "spawnzone_1", SECURITY, (-736, -224, 0), (-300, 224, 128))
    spawn_zone(vmf, "spawnzone_1", INSURGENTS, (-240, -224, 0), (-100, 224, 128), "bz_ins_1")
    spawn_zone(vmf, "spawnzone_2", SECURITY, (-240, -224, 0), (-100, 224, 128))
    spawn_zone(vmf, "spawnzone_2", INSURGENTS, (300, -224, 0), (736, 224, 128), "bz_ins_2")
    trigger(
        vmf,
        "ins_blockzone",
        (-296, -64, 0),
        (-272, 64, 128),
        targetname="bz_ins_1",
        TeamNum="3",
        StartDisabled="1",
        spawnflags="2",
    )
    trigger(
        vmf,
        "ins_blockzone",
        (272, -64, 0),
        (296, 64, 128),
        targetname="bz_ins_2",
        TeamNum="3",
        StartDisabled="1",
        spawnflags="2",
    )
    vmf.create_ent("point_controlpoint", origin="0 0 72", targetname="cp1", default_owner="0")
    trigger(
        vmf,
        "trigger_capture_zone",
        (-64, -64, 0),
        (64, 64, 96),
        targetname="cap1",
        controlpoint="cp1",
        StartDisabled="0",
        spawnflags="4097",
    )
    vmf.create_ent("point_controlpoint", origin="512 0 72", targetname="cp2", default_owner="0")
    trigger(
        vmf,
        "trigger_capture_zone",
        (448, -64, 0),
        (576, 64, 96),
        targetname="cap2",
        controlpoint="cp2",
        StartDisabled="0",
        spawnflags="4097",
    )
    vmf.create_ent("ins_viewpoint", origin="-700 0 128", angles="0 0 0")
    return vmf, script("security", ["cp1", "cp2"], ["spawnzone_1", "spawnzone_2"])


def ladder_room() -> tuple[VMF, str]:
    """A room with a ledge 128 up, reached by a ladder on the ledge's face."""
    vmf = new_map((-384, -256, 0), (384, 256, 320))
    box(vmf, (128, -256, 0), (384, 256, 128))
    lad = vmf.create_ent("func_ladder")
    box(vmf, (112, -32, 0), (128, 32, 128), LADDER, lad)
    spawn_zone(vmf, "spawnzone_1", INSURGENTS, (-352, -224, 0), (-64, 224, 128))
    return vmf, script("security", [], ["spawnzone_1"])


def displacement_room() -> tuple[VMF, str]:
    """A room whose east half is a ramp: a power 2 displacement rising 64 units."""
    vmf = new_map((-384, -256, 0), (384, 256, 320))
    prism = vmf.make_prism(Vec(0, -256, 0), Vec(384, 256, 32), mat=WALL)
    flat = prism.top
    side = Side(vmf, flat.planes, mat=WALL, uaxis=flat.uaxis, vaxis=flat.vaxis, disp_power=2)
    prism.solid.sides[prism.solid.sides.index(flat)] = side
    side.disp_pos = Vec(0, -256, 32)
    # The height grows by 16 units per column, so the far edge is 64 up.
    for x in range(side.disp_size):
        for y in range(side.disp_size):
            vert = side[x, y]
            vert.normal = Vec(0, 0, 1)
            vert.distance = 16 * x
    vmf.add_brush(prism.solid)
    spawn_zone(vmf, "spawnzone_1", INSURGENTS, (-352, -224, 0), (-64, 224, 128))
    return vmf, script("security", [], ["spawnzone_1"])


MEASURE_LEDGES = range(32, 129, 4)
FIRE_CONTROL_STATIONS = (
    ("measure_fire_shooter", -480, -700, 8),
    ("measure_fire_teammate", -384, -700, 8),
    ("measure_fire_target", -256, -700, 56),
    ("measure_fire_aside", -384, -572, 8),
)
# The wall the fire-control shooter aims at: its west face holds measure_fire_target.
FIRE_CONTROL_WALL = ((-256, -732, 0), (-240, -668, 128))
# The wall-test station, and the aim wall around it: four floor-to-ceiling slabs whose inner faces stand
# AIM_WALL_DISTANCE from the station on every side, so the bullets of every view strike it.
AIM_STATION = (-368, 300, 8)
AIM_WALL_DISTANCE = 128
# Too much health for the bullets of a run to break the wall, which must keep taking their damage.
AIM_WALL_HEALTH = 1000000

# The aim-distance station and its five walls. The station stands on a pedestal so a shot that spreads
# downward still meets the wall before the floor. Each wall is a slab facing south, centred on the point
# AIM_RANGE_STATION + AIM_RANGE_EYE units up that lies exactly `distance` units from the eye on the given
# bearing (degrees from north, positive to the east). The bearings keep the walls from hiding one another.
MEASURE_CEILING = 400
MEASURE_SOUTH_Y0 = -1248
AIM_RANGE_STATION = (-900, 1400, 136)
AIM_RANGE_EYE = 64
AIM_RANGE_PEDESTAL = 128
# The pedestal's half-width east and west, across the line of fire: a moving aim-distance try strafes up
# to 128 units to either side of the station, and the player is 16 units wide on each side of its origin.
AIM_RANGE_PEDESTAL_HALF_WIDTH = 176
AIM_RANGE_WALLS = ((250, 50), (500, -50), (1000, 20), (2000, -20), (3000, 0))
# A wall's half-size: the tangent of the 1.5 degree spread cap plus 1 degree of weapon spread, with a
# 96 unit minimum for the near walls, which a slanted view meets at an angle.
AIM_RANGE_SPREAD_DEGREES = 2.5
AIM_RANGE_MIN_HALF = 96

# The damage lane, east of the aim range and north of the ledges and spawn zones: a stationary target
# stands at measure_damage_target, facing south, and the shooter stands DAMAGE_DISTANCES units south of
# it, facing north, with nothing between them.
DAMAGE_TARGET = (0, 4400, 8)
DAMAGE_DISTANCES = (300, 3000)

# The wall lanes, west of the damage lane: the shooter stands at measure_damage_wall_<thickness>, facing
# north, and the plugin puts the target 200 units north of it. A wall of that many units of wood stands
# DAMAGE_WALL_GAP units north of the station: a player is 32 units wide, so its body is 10 units from the
# wall. The lane of thickness 0 has no wall. The wood is the material of the wood bounce pad.
DAMAGE_WALL_X = -240
DAMAGE_WALLS = ((0, 2600), (4, 3100), (12, 3600))
DAMAGE_WALL_GAP = 26
DAMAGE_WALL_HALF_WIDTH = 64
DAMAGE_WALL_HEIGHT = 128
WOOD = "maps/floor/ir_floor_wood_dm"


# The slide lanes, west of the other stations, along +x. measure_slide starts a flat lane long enough for
# a sprint, a slide, a pause and a second sprint and slide. The slope lane runs flat to SLIDE_RAMP_X0,
# then up a ramp of SLIDE_RAMP_RISE over SLIDE_RAMP_X1 - SLIDE_RAMP_X0 units (15 degrees) to a platform;
# measure_slide_up sprints up the ramp from the west end and measure_slide_down sprints down it from
# the platform, facing west.
SLIDE_LANE_Y = -400
SLIDE_RAMP_Y = -1000
SLIDE_RAMP_HALF_WIDTH = 64
SLIDE_RAMP_X0 = -1600
SLIDE_RAMP_X1 = -1000
SLIDE_PLATFORM_X1 = -700
SLIDE_RAMP_RISE = 160
SLIDE_STATIONS = (
    ("measure_slide", -2000, SLIDE_LANE_Y, 8, 0),
    ("measure_slide_up", -2000, SLIDE_RAMP_Y, 8, 0),
    ("measure_slide_down", SLIDE_PLATFORM_X1 - 32, SLIDE_RAMP_Y, 16 + SLIDE_RAMP_RISE + 8, 180),
)


def slide_ramp(vmf: VMF) -> None:
    """The ramp of the slope lane: a displacement on a 16-unit slab, and the platform at its top."""
    y0, y1 = SLIDE_RAMP_Y - SLIDE_RAMP_HALF_WIDTH, SLIDE_RAMP_Y + SLIDE_RAMP_HALF_WIDTH
    prism = vmf.make_prism(Vec(SLIDE_RAMP_X0, y0, 0), Vec(SLIDE_RAMP_X1, y1, 16), mat=WALL)
    flat = prism.top
    side = Side(vmf, flat.planes, mat=WALL, uaxis=flat.uaxis, vaxis=flat.vaxis, disp_power=2)
    prism.solid.sides[prism.solid.sides.index(flat)] = side
    side.disp_pos = Vec(SLIDE_RAMP_X0, y0, 16)
    for x in range(side.disp_size):
        for y in range(side.disp_size):
            vert = side[x, y]
            vert.normal = Vec(0, 0, 1)
            vert.distance = SLIDE_RAMP_RISE * x / (side.disp_size - 1)
    vmf.add_brush(prism.solid)
    box(vmf, (SLIDE_RAMP_X1, y0, 0), (SLIDE_PLATFORM_X1, y1, 16 + SLIDE_RAMP_RISE))


def aim_wall(vmf: VMF) -> None:
    """A `func_breakable` named `measure_aim_wall` around the wall-test station, which takes bullet damage."""
    ent = vmf.create_ent(
        "func_breakable",
        targetname="measure_aim_wall",
        health=str(AIM_WALL_HEALTH),
        material="4",
        spawnflags="0",
        minhealthdmg="0",
        physdamagescale="0",
        nodamageforces="1",
    )
    x, y, _ = AIM_STATION
    d, t = AIM_WALL_DISTANCE, THICK
    lo_x, hi_x, lo_y, hi_y = x - d - t, x + d + t, y - d - t, y + d + t
    box(vmf, (lo_x, lo_y, 0), (x - d, hi_y, MEASURE_CEILING), ent=ent)
    box(vmf, (x + d, lo_y, 0), (hi_x, hi_y, MEASURE_CEILING), ent=ent)
    box(vmf, (lo_x, lo_y, 0), (hi_x, y - d, MEASURE_CEILING), ent=ent)
    box(vmf, (lo_x, y + d, 0), (hi_x, hi_y, MEASURE_CEILING), ent=ent)


def aim_range(vmf: VMF) -> None:
    """The aim-distance station, its pedestal, wide enough to strafe on, and five `func_breakable` walls
    named `measure_aim_range_<n>`."""
    sx, sy, sz = AIM_RANGE_STATION
    vmf.create_ent("info_target", origin=f"{sx} {sy} {sz}", angles="0 90 0", targetname="measure_aim_range")
    half = AIM_RANGE_PEDESTAL_HALF_WIDTH
    box(vmf, (sx - half, sy - 32, 0), (sx + half, sy + 32, AIM_RANGE_PEDESTAL))
    eye_z = sz + AIM_RANGE_EYE
    for distance, bearing in AIM_RANGE_WALLS:
        half = max(AIM_RANGE_MIN_HALF, math.ceil(distance * math.tan(math.radians(AIM_RANGE_SPREAD_DEGREES))))
        dx = round(distance * math.sin(math.radians(bearing)))
        dy = round(math.sqrt(distance**2 - dx**2))
        cx, wall_y = sx + dx, sy + dy
        ent = vmf.create_ent(
            "func_breakable",
            targetname=f"measure_aim_range_{distance}",
            health=str(AIM_WALL_HEALTH),
            material="4",
            spawnflags="0",
            minhealthdmg="0",
            physdamagescale="0",
            nodamageforces="1",
        )
        low_z = max(0, eye_z - half)
        box(vmf, (cx - half, wall_y, low_z), (cx + half, wall_y + THICK, eye_z + half), ent=ent)


# The door lanes, east of the slide stations. A floor-to-ceiling wall along y at DOOR_WALL_X holds one
# doorway per door, DOOR_WIDTH wide and DOOR_HEIGHT high, centred on the door's lane. Each door has a
# station `measure_door_<name>` DOOR_STAND units west of the wall, facing it, and a point
# `measure_door_<name>_far` the same distance east of it, where a puppet stands once it passed the door
# and where the shots of a closed-door test aim. A func_breakable target `measure_door_<name>_target`, too
# strong to break, stands DOOR_TARGET_GAP units east of the far point, out of the way of a puppet standing
# there, and takes the shots that pass the closed door. A door closes by itself DOOR_WAIT seconds after it
# opened.
# The proximity door opens on neither touch nor use: a trigger in front of it opens it when a player
# comes near.
DOOR_WALL_X = -1300
DOOR_WALL_Y = (-150, 1250)
DOOR_WIDTH = 64
DOOR_HEIGHT = 112
DOOR_THICK = 8
DOOR_STAND = 96
DOOR_WAIT = 3
DOOR_SPEED = 100
DOOR_NEAR = 160
DOOR_TARGET_GAP = 32
# func_door and func_door_rotating spawnflags (Source SDK FGD): opened by use, opened by touch.
USE_OPENS = 256
TOUCH_OPENS = 1024
# (name, class, spawnflags, lane y). A func_door slides north (+y); a func_door_rotating swings 90
# degrees about a hinge on the doorway's south edge.
DOORS = (
    ("door_rotating_use", "func_door_rotating", USE_OPENS, 0),
    ("door_rotating_touch", "func_door_rotating", TOUCH_OPENS, 300),
    ("door_sliding_touch", "func_door", TOUCH_OPENS, 600),
    ("door_sliding_near", "func_door", 0, 900),
)

# The breakables, west of the door lanes. Each breakable has BREAK_COPIES copies of the same name in a row
# along +y, BREAK_GAP units apart, one for each try, because a try breaks its copy and the game's server
# exits when a point_template spawns a breakable again. Copy n has a station `measure_<name>_<n>`
# BREAK_STAND units east of it, facing it. The window is glass of the stock material that the official
# maps use for their func_breakable_surf windows, with the same health and surface type; its other faces
# are nodraw.
BREAK_STAND = 200
# Two tries of each cause, bullets and blast.
BREAK_COPIES = 4
BREAK_GAP = 120
GLASS = "glass/ins_glass_02"
BREAKABLE_CRATE = ((-1916, 84, 0), (-1884, 116, 32))
BREAKABLE_WINDOW = ((-1902, 748, 32), (-1898, 812, 96))
# func_breakable material 1 is wood; func_breakable_surf surfacetype 0 is glass.
CRATE_HEALTH = 50
WINDOW_HEALTH = 5


# The ladder, in the north-west corner of the hall, clear of the aim-range lines: a platform LADDER_HEIGHT
# high against the west wall, and a func_ladder on its east face as tall as the platform. The station
# `measure_ladder_foot` stands on the floor east of the ladder, facing it (west); `measure_ladder_top`
# stands on the platform behind the ladder's top, facing it (east).
LADDER_PLATFORM = ((-2048, 1600, 0), (-1920, 1728))
LADDER_HEIGHT = 192
LADDER_WIDTH = 64
LADDER_STAND = 48

# The low gaps, north of the ladder: one lane along +x per gap height, LOW_GAP_SPACING apart in y. A block
# from LOW_GAP_X0 to LOW_GAP_X1 stands across the lanes from the floor to the ceiling; each lane cuts an
# opening LOW_GAP_WIDTH wide through it, from the floor up to the gap's height. The heights go from below
# a prone player to above a standing one (72 units). The station `measure_gap_<height>` stands
# LOW_GAP_STAND units west of the block, facing east, and `measure_gap_<height>_far` the same distance
# east of it.
LOW_GAP_HEIGHTS = range(24, 77, 4)
LOW_GAP_Y0 = 1900
LOW_GAP_SPACING = 112
LOW_GAP_WIDTH = 64
LOW_GAP_X0 = -1904
LOW_GAP_X1 = -1840
LOW_GAP_STAND = 48


# The east strip of the hall, from MEASURE_EAST_X0 to the east wall, holds the light rooms and the flashbang
# lane, clear of the other stations.
MEASURE_EAST_X0 = 256
MEASURE_EAST_X1 = 768

# The light rooms, along +y in the east strip: one closed room per light level, LIGHT_ROOM_LENGTH long, with
# a wall of its own on the west and the hall's east wall on the east. The puppet stands at
# `measure_light_<area>` near the north end, facing south. A stock bot stands on the line south of it, facing
# north: at `measure_light_<area>_bot`, LIGHT_DISTANCE units away (inside the bot's close silhouette range
# of 1200 units), or at `measure_light_<area>_bot_far`, LIGHT_FAR_DISTANCE units away near the south end
# (beyond that range and inside its far range of 3000 units). A player comes in through a doorway in the
# west wall at the south end; a baffle inside the doorway keeps the light of the hall from shining in. The
# dark room has no light. The medium room has LIGHT_LINE_LIGHTS lights of LIGHT_MEDIUM over the line, evenly
# spaced from the far station to the puppet, so the light is the same along it. The bright room has the
# same lights and one of LIGHT_BRIGHT just behind the puppet at eye height, so a bot that looks at the
# puppet faces it. The bot reads the light of the nav mesh, not of the lightmap.
LIGHT_AREAS = ("dark", "medium", "bright")
LIGHT_ROOM_X0 = 336
LIGHT_ROOM_Y0 = 1300
LIGHT_DISTANCE = 768
LIGHT_FAR_DISTANCE = 2400
LIGHT_LINE_LIGHTS = 4
LIGHT_STATION_X = 584
LIGHT_BOT_GAP = 96
LIGHT_ROOM_LENGTH = LIGHT_BOT_GAP + LIGHT_FAR_DISTANCE + LIGHT_BOT_GAP
LIGHT_ROOMS_END = LIGHT_ROOM_Y0 + (LIGHT_ROOM_LENGTH + THICK) * len(LIGHT_AREAS)
LIGHT_DOOR_WIDTH = 64
LIGHT_DOOR_HEIGHT = 112
LIGHT_BAFFLE_X = 400
LIGHT_BAFFLE_LENGTH = 192
LIGHT_MEDIUM = 300
LIGHT_MEDIUM_HEIGHT = 256
LIGHT_BRIGHT = 3000
LIGHT_BRIGHT_BEHIND = 72
EYE_HEIGHT = 72

# The flashbang lane, south of the light rooms in the east strip. A flashbang goes off at
# `measure_flash_bang`, at the eye height of a standing puppet. The stations `measure_flash_<distance>`
# stand north of it with nothing in between, and `measure_flash_<distance>_blocked` stand south of it,
# behind a floor-to-ceiling wall across the strip; each station's eye is `distance` units from the point and
# each station faces it.
FLASH_BANG = (544, 0, EYE_HEIGHT)
FLASH_DISTANCES = (200, 600, 1200)
FLASH_WALL_Y = (-48, -32)


def light_rooms(vmf: VMF) -> None:
    """The three light rooms, their doorways, baffles and lights, and the two stations of each room."""
    x0, x1 = LIGHT_ROOM_X0, MEASURE_EAST_X1
    for i, area in enumerate(LIGHT_AREAS):
        y0 = LIGHT_ROOM_Y0 + (LIGHT_ROOM_LENGTH + THICK) * i
        y1 = y0 + LIGHT_ROOM_LENGTH
        box(vmf, (x0 - THICK, y0 - THICK, 0), (x1, y0, MEASURE_CEILING))
        door_lo, door_hi = y0 + THICK, y0 + THICK + LIGHT_DOOR_WIDTH
        box(vmf, (x0 - THICK, y0, 0), (x0, door_lo, MEASURE_CEILING))
        box(vmf, (x0 - THICK, door_lo, LIGHT_DOOR_HEIGHT), (x0, door_hi, MEASURE_CEILING))
        box(vmf, (x0 - THICK, door_hi, 0), (x0, y1, MEASURE_CEILING))
        box(vmf, (LIGHT_BAFFLE_X, y0, 0), (LIGHT_BAFFLE_X + THICK, y0 + LIGHT_BAFFLE_LENGTH, MEASURE_CEILING))
        far_y = y0 + LIGHT_BOT_GAP
        puppet_y = far_y + LIGHT_FAR_DISTANCE
        bot_y = puppet_y - LIGHT_DISTANCE
        for name, y in ((f"measure_light_{area}_bot_far", far_y), (f"measure_light_{area}_bot", bot_y)):
            vmf.create_ent("info_target", origin=f"{LIGHT_STATION_X} {y} 8", angles="0 90 0", targetname=name)
        puppet = f"{LIGHT_STATION_X} {puppet_y} 8"
        vmf.create_ent("info_target", origin=puppet, angles="0 270 0", targetname=f"measure_light_{area}")
        if area != "dark":
            step = LIGHT_FAR_DISTANCE // LIGHT_LINE_LIGHTS
            for k in range(LIGHT_LINE_LIGHTS):
                over = f"{LIGHT_STATION_X} {far_y + step // 2 + step * k} {LIGHT_MEDIUM_HEIGHT}"
                vmf.create_ent("light", origin=over, _light=f"255 255 255 {LIGHT_MEDIUM}")
        if area == "bright":
            behind = f"{LIGHT_STATION_X} {puppet_y + LIGHT_BRIGHT_BEHIND} {EYE_HEIGHT}"
            vmf.create_ent("light", origin=behind, _light=f"255 255 255 {LIGHT_BRIGHT}")
    last = LIGHT_ROOM_Y0 + (LIGHT_ROOM_LENGTH + THICK) * len(LIGHT_AREAS) - THICK
    box(vmf, (x0 - THICK, last, 0), (x1, last + THICK, MEASURE_CEILING))


def flash_lane(vmf: VMF) -> None:
    """The flashbang point, the wall south of it and the stations in sight of it and behind the wall."""
    x, y, z = FLASH_BANG
    vmf.create_ent("info_target", origin=f"{x} {y} {z}", angles="0 0 0", targetname="measure_flash_bang")
    box(vmf, (MEASURE_EAST_X0, FLASH_WALL_Y[0], 0), (MEASURE_EAST_X1, FLASH_WALL_Y[1], MEASURE_CEILING))
    for distance in FLASH_DISTANCES:
        north = f"{x} {y + distance} 8"
        vmf.create_ent("info_target", origin=north, angles="0 270 0", targetname=f"measure_flash_{distance}")
        south = f"{x} {y - distance} 8"
        vmf.create_ent("info_target", origin=south, angles="0 90 0", targetname=f"measure_flash_{distance}_blocked")


def ladder(vmf: VMF) -> None:
    """The ladder's platform, the func_ladder on its east face and its two stations."""
    (x0, y0, z0), (x1, y1) = LADDER_PLATFORM
    box(vmf, (x0, y0, z0), (x1, y1, LADDER_HEIGHT))
    mid = (y0 + y1) / 2
    lad = vmf.create_ent("func_ladder")
    box(vmf, (x1, mid - LADDER_WIDTH / 2, 0), (x1 + THICK, mid + LADDER_WIDTH / 2, LADDER_HEIGHT), LADDER, lad)
    foot = f"{x1 + THICK + LADDER_STAND:g} {mid:g} 8"
    vmf.create_ent("info_target", origin=foot, angles="0 180 0", targetname="measure_ladder_foot")
    top = f"{(x0 + x1) / 2:g} {mid:g} {LADDER_HEIGHT + 8}"
    vmf.create_ent("info_target", origin=top, angles="0 0 0", targetname="measure_ladder_top")


def low_gaps(vmf: VMF) -> None:
    """The block of the low gaps, an opening per height, and the two stations of each lane."""
    half = LOW_GAP_WIDTH / 2
    lanes = [(height, LOW_GAP_Y0 + LOW_GAP_SPACING * i) for i, height in enumerate(LOW_GAP_HEIGHTS)]
    edges: list[float] = [LOW_GAP_Y0 - LOW_GAP_SPACING / 2]
    for height, y in lanes:
        edges += [y - half, y + half]
        box(vmf, (LOW_GAP_X0, y - half, height), (LOW_GAP_X1, y + half, MEASURE_CEILING))
        station = f"{LOW_GAP_X0 - LOW_GAP_STAND} {y} 8"
        vmf.create_ent("info_target", origin=station, angles="0 0 0", targetname=f"measure_gap_{height}")
        far = f"{LOW_GAP_X1 + LOW_GAP_STAND} {y} 8"
        vmf.create_ent("info_target", origin=far, angles="0 180 0", targetname=f"measure_gap_{height}_far")
    edges.append(lanes[-1][1] + LOW_GAP_SPACING / 2)
    for low, high in itertools.batched(edges, 2):
        box(vmf, (LOW_GAP_X0, low, 0), (LOW_GAP_X1, high, MEASURE_CEILING))


def door_wall(vmf: VMF) -> None:
    """The wall of the door lanes, with a doorway in each lane and the wall above each doorway."""
    x0, x1 = DOOR_WALL_X - THICK / 2, DOOR_WALL_X + THICK / 2
    half = DOOR_WIDTH / 2
    edges: list[float] = [DOOR_WALL_Y[0]]
    for _, _, _, y in DOORS:
        edges += [y - half, y + half]
        box(vmf, (x0, y - half, DOOR_HEIGHT), (x1, y + half, MEASURE_CEILING))
    edges.append(DOOR_WALL_Y[1])
    for low, high in itertools.batched(edges, 2):
        box(vmf, (x0, low, 0), (x1, high, MEASURE_CEILING))


def door(vmf: VMF, name: str, classname: str, spawnflags: int, y: float) -> None:
    """One door in its doorway, its station and far point, and the trigger of a proximity door."""
    half = DOOR_WIDTH / 2
    kv = {"targetname": name, "spawnflags": str(spawnflags), "speed": str(DOOR_SPEED), "wait": str(DOOR_WAIT)}
    if classname == "func_door_rotating":
        # The origin is the hinge: the door swings about the vertical line through it.
        kv |= {"origin": f"{DOOR_WALL_X} {y - half} 0", "distance": "90", "angles": "0 0 0"}
    else:
        kv |= {"movedir": "0 90 0", "lip": "2"}
    ent = vmf.create_ent(classname, **kv)
    lo = (DOOR_WALL_X - DOOR_THICK / 2, y - half, 0)
    box(vmf, lo, (DOOR_WALL_X + DOOR_THICK / 2, y + half, DOOR_HEIGHT), ent=ent)
    station = f"{DOOR_WALL_X - DOOR_STAND} {y} 8"
    vmf.create_ent("info_target", origin=station, angles="0 0 0", targetname=f"measure_door_{name}")
    far = f"{DOOR_WALL_X + DOOR_STAND} {y} 8"
    vmf.create_ent("info_target", origin=far, angles="0 180 0", targetname=f"measure_door_{name}_far")
    target = vmf.create_ent(
        "func_breakable",
        targetname=f"measure_door_{name}_target",
        health=str(AIM_WALL_HEALTH),
        material="4",
        spawnflags="0",
        minhealthdmg="0",
        physdamagescale="0",
        nodamageforces="1",
    )
    target_x = DOOR_WALL_X + DOOR_STAND + DOOR_TARGET_GAP
    box(vmf, (target_x, y - DOOR_WIDTH, 0), (target_x + THICK, y + DOOR_WIDTH, DOOR_HEIGHT), ent=target)
    if spawnflags & (USE_OPENS | TOUCH_OPENS):
        return
    near = trigger(
        vmf,
        "trigger_multiple",
        (DOOR_WALL_X - DOOR_NEAR, y - DOOR_NEAR, 0),
        (DOOR_WALL_X - THICK / 2, y + DOOR_NEAR, DOOR_HEIGHT),
        targetname=f"{name}_trigger",
        spawnflags="1",
        wait="1",
    )
    near.add_out(Output("OnStartTouch", name, "Open", comma_sep=True))


# The drop lanes, in the free north-west part of the hall beyond the damage line: one flat lane and one
# lane per ramp angle, all along +x. A drop ramp is a wedge from DROP_RAMP_X0 up DROP_RAMP_RISE over
# DROP_RAMP_RUN units to a platform DROP_PLATFORM long; the rise and the run are whole units whose slope
# is within 0.01 degrees of the angle. The floor west of the ramp's foot and the platform give an item
# room to settle. `measure_drop_flat` stands on the flat lane facing east; `measure_drop_<angle>_up` stands
# on the floor DROP_STAND units west of the foot, facing east (up the ramp), and `measure_drop_<angle>_down`
# on the platform DROP_STAND units east of the top, facing west (down the ramp).
DROP_FLAT = (-1000, 5200)
DROP_RAMPS = ((30, 5700, 194, 336), (40, 6200, 198, 236))
DROP_RAMP_X0 = -1000
DROP_RAMP_HALF_WIDTH = 128
DROP_PLATFORM = 512
DROP_STAND = 64


def drop_lanes(vmf: VMF) -> None:
    """The drop stations, and each drop ramp (a wedge on a 16-unit slab) with the platform at its top."""
    x, y = DROP_FLAT
    vmf.create_ent("info_target", origin=f"{x} {y} 8", angles="0 0 0", targetname="measure_drop_flat")
    for angle, y, rise, run in DROP_RAMPS:
        y0, y1 = y - DROP_RAMP_HALF_WIDTH, y + DROP_RAMP_HALF_WIDTH
        x0, x1 = DROP_RAMP_X0, DROP_RAMP_X0 + run
        top = 16 + rise
        prism = vmf.make_prism(Vec(x0, y0, 0), Vec(x1, y1, top), mat=WALL)
        prism.top.planes = [Vec(p.x, p.y, 16 + rise * (p.x - x0) / run) for p in prism.top.planes]
        vmf.add_brush(prism.solid)
        box(vmf, (x1, y0, 0), (x1 + DROP_PLATFORM, y1, top))
        up = f"{x0 - DROP_STAND} {y} 8"
        vmf.create_ent("info_target", origin=up, angles="0 0 0", targetname=f"measure_drop_{angle}_up")
        down = f"{x1 + DROP_STAND} {y} {top + 8}"
        vmf.create_ent("info_target", origin=down, angles="0 180 0", targetname=f"measure_drop_{angle}_down")


# The bounce lanes, in the free north-west part of the hall beyond the drop lanes, all along +x. A new lane
# goes inside the hall, never outside it (`measure_room` says why). Each floor lane is a pad 8 units high of
# its own floor material (the surface the grenade lands on); the wall lane has the plain floor and a wall
# BOUNCE_WALL_DISTANCE units ahead of its station. A station, `measure_bounce_<surface>`, stands at the west
# end of its lane facing east, on the pad, with room for a grenade to roll to the east end.
# The material names are the stock game's; each is the floor of one surface type.
BOUNCE_X0 = -1900
BOUNCE_X1 = 300
BOUNCE_PAD_HALF_WIDTH = 80
BOUNCE_PAD_HEIGHT = 8
BOUNCE_WALL_DISTANCE = 260
BOUNCE_WALL_HALF_WIDTH = 80
BOUNCE_LANES = (
    ("concrete", 7000, "dev/dev_measuregeneric01"),
    ("dirt", 7200, "dev/dev_sand"),
    ("wood", 7400, WOOD),
    ("metal", 7600, "maps/metal/metalgrate01"),
    ("wall", 7800, ""),
)


def bounce_lanes(vmf: VMF) -> None:
    """The floor pads and the wall of the bounce lanes, and the station of each."""
    for surface, y, material in BOUNCE_LANES:
        height = 0
        if material:
            height = BOUNCE_PAD_HEIGHT
            box(
                vmf,
                (BOUNCE_X0 - 64, y - BOUNCE_PAD_HALF_WIDTH, 0),
                (BOUNCE_X1, y + BOUNCE_PAD_HALF_WIDTH, height),
                material,
            )
        else:
            wall_x = BOUNCE_X0 + BOUNCE_WALL_DISTANCE
            box(
                vmf,
                (wall_x, y - BOUNCE_WALL_HALF_WIDTH, 0),
                (wall_x + THICK, y + BOUNCE_WALL_HALF_WIDTH, MEASURE_CEILING),
            )
        origin = f"{BOUNCE_X0} {y} {height + 8}"
        vmf.create_ent("info_target", origin=origin, angles="0 0 0", targetname=f"measure_bounce_{surface}")


def breakables(vmf: VMF) -> None:
    """The copies of the wooden crate (`func_breakable`) and of the glass window (`func_breakable_surf`),
    and the station `measure_<name>_<n>` of each copy."""
    for n in range(1, BREAK_COPIES + 1):
        shift = Vec(0, BREAK_GAP * (n - 1), 0)
        crate = vmf.create_ent(
            "func_breakable", targetname="breakable_crate", health=str(CRATE_HEALTH), material="1", spawnflags="0"
        )
        crate_lo, crate_hi = Vec(BREAKABLE_CRATE[0]) + shift, Vec(BREAKABLE_CRATE[1]) + shift
        box(vmf, (crate_lo.x, crate_lo.y, crate_lo.z), (crate_hi.x, crate_hi.y, crate_hi.z), ent=crate)
        window = vmf.create_ent(
            "func_breakable_surf",
            targetname="breakable_window",
            health=str(WINDOW_HEALTH),
            surfacetype="0",
            fragility="100",
            spawnflags="0",
        )
        window_lo, window_hi = Vec(BREAKABLE_WINDOW[0]) + shift, Vec(BREAKABLE_WINDOW[1]) + shift
        prism = vmf.make_prism(window_lo, window_hi, mat=NODRAW)
        prism.east.mat = GLASS
        window.solids.append(prism.solid)
        for name, lo, hi in (("breakable_crate", crate_lo, crate_hi), ("breakable_window", window_lo, window_hi)):
            x, y = (lo.x + hi.x) / 2, (lo.y + hi.y) / 2
            station = f"{x + BREAK_STAND:g} {y:g} 8"
            vmf.create_ent("info_target", origin=station, angles="0 180 0", targetname=f"measure_{name}_{n}")


def damage_walls(vmf: VMF) -> None:
    """The stations of the wall lanes and the wood wall of each lane that has one."""
    x, half = DAMAGE_WALL_X, DAMAGE_WALL_HALF_WIDTH
    for thickness, y in DAMAGE_WALLS:
        name = f"measure_damage_wall_{thickness}"
        vmf.create_ent("info_target", origin=f"{x} {y} 8", angles="0 90 0", targetname=name)
        if thickness:
            face = y + DAMAGE_WALL_GAP
            box(vmf, (x - half, face, 0), (x + half, face + thickness, DAMAGE_WALL_HEIGHT), WOOD)


def measure_room() -> tuple[VMF, str]:
    """A hall for the engine measurements: a flat jump station, a reload station and a row of ledges.

    Stations are `info_target` entities named `measure_jump`, `measure_reload` and `measure_mantle_<height>`.
    Each mantle station stands 64 units west of a ledge that is `<height>` units high, and faces east.
    The wall test fires from `measure_reload` at the aim wall around it (`aim_wall`).
    The fire-control stations stand on one line along +x, clear of the ledges: `measure_fire_shooter`,
    `measure_fire_teammate` 96 units ahead of it and `measure_fire_target` 224 units ahead, a point at chest
    height on the west face of a small wall; the teammate steps aside to `measure_fire_aside`, 128 units
    north of its station.
    The damage target `measure_damage_target` and its shooter stations `measure_damage_<distance>`
    (`DAMAGE_DISTANCES`) stand on a clear line in the north-east of the hall, with the wall lanes
    (`damage_walls`) west of that line.
    The slide stations (`SLIDE_STATIONS`) stand in the west part of the hall, with the ramp of the slope lane.
    The door lanes (`DOORS`) and the breakables (`breakables`) stand north of the slide lanes.
    The ladder (`ladder`) and the low gaps (`low_gaps`) stand in the north-west corner of the hall.
    The light rooms (`light_rooms`) and the flashbang lane (`flash_lane`) stand in the east strip of the hall.
    The drop lanes (`drop_lanes`) stand in the north-west part of the hall, beyond the damage line.
    The bounce lanes (`bounce_lanes`) stand north of the drop lanes.

    Never change the outer size of this map: put a new lane inside the hall. The compiler stores the collision
    shape of the world relative to the centre of its outer box, so another size rounds every contact differently.
    A grenade that bounces and rolls then stops up to 50 units away from its golden distance, in any lane.
    """
    vmf = new_map((-2048, MEASURE_SOUTH_Y0, 0), (MEASURE_EAST_X1, LIGHT_ROOMS_END, MEASURE_CEILING))
    vmf.create_ent("info_target", origin="-448 0 8", angles="0 0 0", targetname="measure_jump")
    x, y, z = AIM_STATION
    vmf.create_ent("info_target", origin=f"{x} {y} {z}", angles="0 0 0", targetname="measure_reload")
    aim_wall(vmf)
    aim_range(vmf)
    x, y, z = DAMAGE_TARGET
    vmf.create_ent("info_target", origin=f"{x} {y} {z}", angles="0 270 0", targetname="measure_damage_target")
    for distance in DAMAGE_DISTANCES:
        station = f"{x} {y - distance} {z}"
        vmf.create_ent("info_target", origin=station, angles="0 90 0", targetname=f"measure_damage_{distance}")
    for name, x, y, z in FIRE_CONTROL_STATIONS:
        vmf.create_ent("info_target", origin=f"{x} {y} {z}", angles="0 0 0", targetname=name)
    box(vmf, *FIRE_CONTROL_WALL)
    for name, x, y, z, yaw in SLIDE_STATIONS:
        vmf.create_ent("info_target", origin=f"{x} {y} {z}", angles=f"0 {yaw} 0", targetname=name)
    slide_ramp(vmf)
    door_wall(vmf)
    for name, classname, spawnflags, y in DOORS:
        door(vmf, name, classname, spawnflags, y)
    breakables(vmf)
    ladder(vmf)
    low_gaps(vmf)
    light_rooms(vmf)
    flash_lane(vmf)
    drop_lanes(vmf)
    for i, height in enumerate(MEASURE_LEDGES):
        y = -1200 + 96 * i
        box(vmf, (-128, y - 32, 0), (0, y + 32, height))
        vmf.create_ent("info_target", origin=f"-192 {y} 8", angles="0 0 0", targetname=f"measure_mantle_{height}")
    spawn_zone(vmf, "spawnzone_1", SECURITY, (-496, 600, 0), (-300, 1216, 128))
    spawn_zone(vmf, "spawnzone_1", INSURGENTS, (32, -1216, 0), (224, 1216, 128))
    vmf.create_ent("point_controlpoint", origin="128 0 72", targetname="cp1", default_owner="0")
    trigger(
        vmf,
        "trigger_capture_zone",
        (64, -64, 0),
        (192, 64, 96),
        targetname="cap1",
        controlpoint="cp1",
        StartDisabled="0",
        spawnflags="4097",
    )
    # Last, so that the brushes and entities before it keep their ids in the VMF.
    damage_walls(vmf)
    bounce_lanes(vmf)
    return vmf, script("security", ["cp1"], ["spawnzone_1"])


MAPS: dict[str, Callable[[], tuple[VMF, str]]] = {
    "fixture_box": sealed_box,
    "fixture_rooms": two_rooms,
    "fixture_checkpoint": checkpoint,
    "fixture_ladder": ladder_room,
    "fixture_slope": displacement_room,
    "fixture_measure": measure_room,
}


def main(out: Path) -> None:
    for name, build in MAPS.items():
        vmf, text = build()
        (out / f"{name}.vmf").write_text(vmf.export(inc_version=False) or "", encoding="utf-8")
        (out / f"{name}.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
