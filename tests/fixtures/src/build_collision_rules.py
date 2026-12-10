"""Write the VMF of the collision-rules fixture: one small case for every rule of the region export.

The map is this project's own content: stock tool and dev textures, stock entities, and the models and
water material of the game's own files (named, not copied). The operator compiles it and checks each case
in game. Every case has an `info_target` named `collision_rules_<case>` at the spot to stand, and
`CASES` says what the exporter assumes will happen there. Run it from anywhere:

    uv run python tests/fixtures/src/build_collision_rules.py

It rewrites `tests/fixtures/collision_rules/collision_rules.vmf` and `.txt`. The output is deterministic.
Compile it with the `compile` image (`compile-map collision_rules.vmf OUT_DIR`, see `images/compile/README.md`).
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

from srctools import Vec
from srctools.vmf import VMF, DispFlag, Side

_HERE = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("build_fixtures", _HERE / "build_fixtures.py")
assert _spec is not None
assert _spec.loader is not None
_fixtures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixtures)

OUT = _HERE.parent / "collision_rules"
WALL = _fixtures.WALL
NODRAW = _fixtures.NODRAW
SKY = "tools/toolsskybox"
# The game's water material; the exporter reads only the water contents that vbsp derives from it.
WATER = "nature/water_dx70"
CLIP = "tools/toolsclip"
PLAYER_CLIP = "tools/toolsplayerclip"
NPC_CLIP = "tools/toolsnpcclip"
LADDER = "tools/toolsinvisibleladder"
CRATE = "models/static_junk/crate_02_50x50.mdl"
# A model with a physics (.phy) file that the stock maps place as a prop_physics, so the game keeps it.
PHYSICS_BOX = "models/physics_props/boxes/box_appliancelg01.mdl"
LO = (-1024.0, -512.0, -128.0)
HI = (1024.0, 512.0, 256.0)
# The 3D skybox room is a sealed box far from the hall; its camera stands at its centre.
SKY_LO = (3000.0, 0.0, 0.0)
SKY_HI = (3256.0, 256.0, 256.0)
# The hall's ground is a slab up to z = 0; the displacement lane has a pit under it.
PIT_FLOOR = -64.0
SOLID_VPHYSICS = 6
SOLID_BBOX = 2
STAND_GAP = 96.0
PAD = 128.0


@dataclass(frozen=True)
class Case:
    """One check: the name, the spot to stand (x y z), what the exporter assumes, and what to look for."""

    name: str
    spot: tuple[float, float, float]
    assumed: str
    check: str


def _lane_x(index: int) -> float:
    return -768.0 + 256.0 * index


def _pad_cases() -> list[Case]:
    rows = (
        ("disp_control", "solid ground", "walk onto the pad: you stand on it; shoot it: the bullet stops"),
        (
            "disp_no_physics",
            "solid ground",
            "walk onto the pad: do you stand on it? drop a prop_physics: does it fall through?",
        ),
        (
            "disp_no_hull",
            "open (a player falls through)",
            "walk onto the pad: do you stand on it or fall into the pit?",
        ),
        (
            "disp_no_ray",
            "solid for players, open for bullets",
            "stand on the pad, then shoot it from the side: does the bullet pass?",
        ),
    )
    return [Case(n, (_lane_x(i), -384.0, 8.0), a, c) for i, (n, a, c) in enumerate(rows)]


ROW_DOORS = 224.0
ROW_CLIPS = 336.0
DOOR = "models/doorswindows/door02a_peri.mdl"


def _wall_cases() -> list[Case]:
    """One wall per rule that still needs an in-game check; two rows, one wall per lane, each walked into from
    `STAND_GAP` units to its left."""
    doors = (
        ("door_closed", "solid (closed at the start)", "func_door, closed: blocked?"),
        ("door_start_open", "open (open at the start)", "func_door, spawnflag Starts Open: walk through the block?"),
        ("door_rotating", "solid (closed at the start)", "prop_door_rotating, closed: blocked?"),
        ("breakable", "solid until broken", "func_breakable: blocked? does a shot or melee break it?"),
        ("breakable_surf", "solid until broken", "func_breakable_surf (glass): blocked? does a shot break it?"),
    )
    clips = (
        (
            "brush_angles",
            "solid where it was compiled",
            "func_wall_toggle (visible at the start) with angles 0 90 0: is the bar across x, as compiled, or turned?",
        ),
        ("clip_vphysics", "open for players", "func_clip_vphysics: walk through the block? does a shot pass?"),
        ("player_clip", "solid for players, open for bullets", "player clip: blocked? does a shot pass?"),
        ("npc_clip", "open for players", "NPC clip: walk through the block?"),
        ("ladder", "climbable (not in the mesh)", "func_ladder: can you climb it? is it blocked from the side?"),
    )
    rows = ((ROW_DOORS, doors), (ROW_CLIPS, clips))
    return [Case(n, (_lane_x(i) - STAND_GAP, y, 8.0), a, c) for y, row in rows for i, (n, a, c) in enumerate(row)]


CASES: tuple[Case, ...] = (
    *_pad_cases(),
    Case(
        "brush_toggle_disabled",
        (_lane_x(0) - STAND_GAP, -192.0, 8.0),
        "open",
        "func_brush Solidity 0, StartDisabled 1: walk through the block?",
    ),
    Case(
        "brush_toggle_enabled",
        (_lane_x(1) - STAND_GAP, -192.0, 8.0),
        "solid",
        "func_brush Solidity 0, StartDisabled 0: blocked?",
    ),
    Case(
        "brush_never_solid",
        (_lane_x(2) - STAND_GAP, -192.0, 8.0),
        "open",
        "func_brush Solidity 1: walk through the block?",
    ),
    Case(
        "brush_always_solid",
        (_lane_x(3) - STAND_GAP, -192.0, 8.0),
        "solid",
        "func_brush Solidity 2, StartDisabled 1: blocked?",
    ),
    Case(
        "wall_toggle_invisible",
        (_lane_x(4) - STAND_GAP, -192.0, 8.0),
        "open",
        "func_wall_toggle, starts invisible: walk through the block?",
    ),
    Case("prop_static_solid", (_lane_x(0) - STAND_GAP, 64.0, 8.0), "solid", "prop_static, solid type 6: blocked?"),
    Case("prop_dynamic_solid", (_lane_x(1) - STAND_GAP, 64.0, 8.0), "solid", "prop_dynamic, solid type 6: blocked?"),
    Case(
        "prop_dynamic_bbox",
        (_lane_x(2) - STAND_GAP, 64.0, 8.0),
        "solid",
        "prop_dynamic, solid type 2 (bounding box): blocked?",
    ),
    Case(
        "prop_physics_solid",
        (_lane_x(3) - STAND_GAP, 64.0, 8.0),
        "solid at spawn, movable",
        "prop_physics: blocked at first? does it move when pushed or shot?",
    ),
    Case(
        "prop_dynamic_not_solid",
        (_lane_x(4) - STAND_GAP, 64.0, 8.0),
        "open",
        "prop_dynamic, solid type 0: walk through?",
    ),
    *_wall_cases(),
    Case(
        "water",
        (0.0, 320.0, 8.0),
        "open (water volume)",
        "walk into the pool: you wade or swim? the water is 48 units deep",
    ),
    Case(
        "sky_camera",
        (3128.0, 128.0, 8.0),
        "dropped (not playable)",
        "the 3D skybox room cannot be reached; check only that it compiles and the sky shows",
    ),
)


def _prop(vmf: VMF, classname: str, x: float, y: float, *, solid: int, name: str, model: str = CRATE) -> None:
    vmf.create_ent(classname, targetname=name, origin=f"{x:g} {y:g} 25", model=model, solid=str(solid), angles="0 0 0")


def _brush_block(vmf: VMF, classname: str, x: float, name: str, **kv: str) -> None:
    ent = vmf.create_ent(classname, targetname=name, **kv)
    _fixtures.box(vmf, (x - 32, -256, 0), (x + 32, -128, 128), ent=ent)


def _wall(vmf: VMF, classname: str | None, x: float, y: float, name: str, *, mat: str = WALL, **kv: str) -> None:
    """A wall 64 wide, 64 deep and 128 high centred on (x, y): a brush entity of `classname`, or world geometry
    when it is None."""
    ent = vmf.create_ent(classname, targetname=name, **kv) if classname else None
    _fixtures.box(vmf, (x - 32, y - 32, 0), (x + 32, y + 32, 128), mat=mat, ent=ent)


def _displacement_pad(vmf: VMF, x: float, flags: DispFlag) -> None:
    prism = vmf.make_prism(Vec(x - PAD / 2, -448, -16), Vec(x + PAD / 2, -320, 0), mat=WALL)
    top = prism.top
    side = Side(vmf, top.planes, mat=WALL, uaxis=top.uaxis, vaxis=top.vaxis, disp_power=2)
    prism.solid.sides[prism.solid.sides.index(top)] = side
    side.disp_pos = Vec(x - PAD / 2, -448, 0)
    side.disp_flags = flags
    for i in range(side.disp_size):
        for j in range(side.disp_size):
            side[i, j].normal = Vec(0, 0, 1)
            side[i, j].distance = 0
    vmf.add_brush(prism.solid)


def _ground(vmf: VMF) -> None:
    """The ground at z = 0 for the whole hall, except the pit of the displacement lane (y -448 to -320)."""
    x0, x1 = LO[0], HI[0]
    _fixtures.box(vmf, (x0, -512, -128), (x1, -448, 0))
    _fixtures.box(vmf, (x0, -320, -128), (x1, 512, 0))
    _fixtures.box(vmf, (x0, -448, -128), (x1, -320, PIT_FLOOR))
    # Between the pads the lane has ground; the pads themselves are the displacements.
    edges = [x0] + [e for i in range(4) for e in (_lane_x(i) - PAD / 2, _lane_x(i) + PAD / 2)] + [x1]
    for lo, hi in zip(edges[::2], edges[1::2], strict=True):
        _fixtures.box(vmf, (lo, -448, PIT_FLOOR), (hi, -320, 0))


def collision_rules() -> tuple[VMF, str]:
    vmf = VMF()
    vmf.spawn["skyname"] = "sky_insurgency04"
    _fixtures.hull(vmf, LO, HI, ceiling=SKY)
    _fixtures.hull(vmf, SKY_LO, SKY_HI)
    _ground(vmf)
    vmf.create_ent("light", origin="0 0 224", _light="255 255 255 300")
    vmf.create_ent("light", origin="3128 128 224", _light="255 255 255 300")
    vmf.create_ent("info_player_start", origin="-960 -64 8")
    flags = (
        DispFlag.COLL_ALL,
        DispFlag.COLL_ALL & ~DispFlag.COLL_PHYSICS,
        DispFlag.COLL_ALL & ~DispFlag.COLL_PLAYER_NPC,
        DispFlag.COLL_ALL & ~DispFlag.COLL_BULLET,
    )
    for i, flag in enumerate(flags):
        _displacement_pad(vmf, _lane_x(i), flag)
    _brush_block(vmf, "func_brush", _lane_x(0), "brush_toggle_disabled", solidity="0", StartDisabled="1")
    _brush_block(vmf, "func_brush", _lane_x(1), "brush_toggle_enabled", solidity="0", StartDisabled="0")
    _brush_block(vmf, "func_brush", _lane_x(2), "brush_never_solid", solidity="1", StartDisabled="0")
    _brush_block(vmf, "func_brush", _lane_x(3), "brush_always_solid", solidity="2", StartDisabled="1")
    _brush_block(vmf, "func_wall_toggle", _lane_x(4), "wall_toggle_invisible", spawnflags="1")
    _prop(vmf, "prop_static", _lane_x(0), 64, solid=SOLID_VPHYSICS, name="prop_static_solid")
    _prop(vmf, "prop_dynamic", _lane_x(1), 64, solid=SOLID_VPHYSICS, name="prop_dynamic_solid")
    _prop(vmf, "prop_dynamic", _lane_x(2), 64, solid=SOLID_BBOX, name="prop_dynamic_bbox")
    _prop(vmf, "prop_physics", _lane_x(3), 64, solid=SOLID_VPHYSICS, name="prop_physics_solid", model=PHYSICS_BOX)
    _prop(vmf, "prop_dynamic", _lane_x(4), 64, solid=0, name="prop_dynamic_not_solid")
    _wall(vmf, "func_door", _lane_x(0), ROW_DOORS, "door_closed", movedir="0 0 1", speed="100", lip="0")
    _wall(
        vmf,
        "func_door",
        _lane_x(1),
        ROW_DOORS,
        "door_start_open",
        movedir="0 0 1",
        speed="100",
        lip="0",
        spawnflags="1",
    )
    vmf.create_ent(
        "prop_door_rotating",
        targetname="door_rotating",
        origin=f"{_lane_x(2):g} {ROW_DOORS:g} 0",
        model=DOOR,
        angles="0 0 0",
        distance="90",
        speed="100",
    )
    _wall(vmf, "func_breakable", _lane_x(3), ROW_DOORS, "breakable", material="0", health="50")
    _wall(vmf, "func_breakable_surf", _lane_x(4), ROW_DOORS, "breakable_surf", health="1")
    ent = vmf.create_ent("func_wall_toggle", targetname="brush_angles", angles="0 90 0")
    _fixtures.box(vmf, (_lane_x(0) - 96, ROW_CLIPS - 16, 0), (_lane_x(0) + 96, ROW_CLIPS + 16, 128), ent=ent)
    _wall(vmf, "func_clip_vphysics", _lane_x(1), ROW_CLIPS, "clip_vphysics", mat=CLIP)
    _wall(vmf, None, _lane_x(2), ROW_CLIPS, "player_clip", mat=PLAYER_CLIP)
    _wall(vmf, None, _lane_x(3), ROW_CLIPS, "npc_clip", mat=NPC_CLIP)
    _wall(vmf, "func_ladder", _lane_x(4), ROW_CLIPS, "ladder", mat=LADDER)
    # A pool on the ground: water on top, nodraw on the other sides.
    pool = vmf.make_prism(Vec(-128, 384, 0), Vec(128, 480, 48), mat=NODRAW)
    pool.top.mat = WATER
    vmf.add_brush(pool.solid)
    vmf.create_ent("sky_camera", origin="3128 128 128", scale="16", angles="0 0 0")
    _fixtures.box(vmf, (3192, 192, 0), (3248, 248, 64))
    for case in CASES:
        x, y, z = case.spot
        vmf.create_ent("info_target", origin=f"{x:g} {y:g} {z:g}", targetname=f"collision_rules_{case.name}")
    return vmf, _fixtures.script("security", [], [])


def main(out: Path = OUT) -> None:
    vmf, text = collision_rules()
    out.mkdir(parents=True, exist_ok=True)
    (out / "collision_rules.vmf").write_text(vmf.export(inc_version=False) or "", encoding="utf-8")
    (out / "collision_rules.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
