"""Glass and boards that break: which ones a map has, what breaks them, and what is open after that.

The rule is a static read of the game's server library (`CBreakable`, `CBreakableSurface`) and
of the entity lists of the 13 stock maps:

- **Window** (`func_breakable_surf`): any bullet, melee hit, thrown grenade or blast damage opens the whole window,
  whatever its health (`CBreakableSurface::TraceAttack` and `OnTakeDamage` call `Die`). `Die` makes it not solid.
- **Breakable** (`func_breakable`): it loses the damage times a factor of the cause (`FACTORS`) and breaks at 0. One
  with health 0 takes no damage at all, and neither does one that only a trigger breaks or one of unbreakable glass.
- A wall that only a trigger breaks (`func_breakable` with spawnflag 1) takes no damage. On three stock maps the output
  of an objective sends it `Break` when the attackers take that objective: 8 walls (buhriz 1, revolt 5, sinjar 2). It
  is gone from then on (`Fact.falls`, `fallen_at`).
- A door that the output of an objective sends `Open` (`func_door` that no player opens) goes in the same way: the five
  shop doors of siege. In the game such a door slides up some time after the capture.
- A sliding player breaks what it runs into (`slid_into`). A running one breaks nothing here: no breakable of the stock
  maps has the flag for it.
- A broken one stays broken until the round is reset, which makes every entity new (`CINSRules::CleanUpMap`).

Each of the 624 breakables that break goes at the first bullet: the most health is 10, and no round does less than 20.

`Breakables` holds the D breakables of a map that something breaks. The state of a round is the damage that each has
taken (`taken`, D); `broken` reads it. The hull field of the map stays as it was built, with all of them whole, and is
shared by all rounds. `open_patch` cuts the small part of it round one bot and puts in the columns of the broken ones,
so the normal hull functions work on it. `on_line` gives which ones a line crosses, and how far it goes through each."""

from __future__ import annotations

import functools
import hashlib
import heapq
import json
import logging
import weakref
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mapgen.analyze.doors import GLASS_SURFACE_CLASSES, read_items
from mapgen.geometry.collision import CollisionMesh
from mapgen.model.bsp_entities import merge_script_entities, read_bsp_entities
from mapgen.model.bsp_file import open_bsp
from mapgen.model.mapscript import read_map_script
from mapgen.model.nav import read_nav
from mapgen.model.objectives import build_objective_graph
from mapgen.sim import foliage, hullfield, jumping, settings, wallslide, weightmotion
from mapgen.sim.breaks import BREAKABLE_CLASS, broken_by
from mapgen.sim.hullfield import CELL, HULL_HALF_WIDTH, LAYERS, HullField, MeshTriangles
from mapgen.sim.joined import join_tables
from mapgen.sim.map import SimDoor, SimMap, SimStage, Vec3
from mapgen.sim.motorconstants import SLIDE_IMPACT_SPEED
from mapgen.sim.roundfield import FieldWithRounds
from mapgen.sim.sightfield import RISE, ViewGrid, line_clear, lines_clear, samples_of
from mapgen.sim.somerows import for_some
from mapgen.sim.stepperception import played_range

if TYPE_CHECKING:
    from srctools.vmf import VMF

    from mapgen.sim.regions import RegionSource

logger = logging.getLogger(__name__)


def factors(values: settings.PlayValues = settings.GAME_VALUES) -> dict[str, Any]:
    """The factor of each kind of damage on a server with `values`."""
    blast = values.breakdmg_explosive / settings.GAME_VALUES.breakdmg_explosive
    return {"bullet": values.breakdmg_bullet, "club": values.breakdmg_club, "blast": blast, "slide": 1.0}


# What a breakable loses for each point of damage: `func_breakdmg_bullet` and `func_breakdmg_club` (a
# melee hit and a thrown grenade). The engine check agrees for bullets: a breakable of health 50 stands after one round
# of the m4a1 (98 damage) and breaks at the second. `func_breakdmg_explosive` is 1.25, but the same breakable broke at
# 50 points of blast damage and not at 40, so the measured 1 is played, times a server's value over 1.25.
FACTORS: Final[Mapping[str, float]] = factors()

# How loud the breaking of a window is: level (dB) and volume of the sound script `Glass.Break`. A `func_breakable` of
# glass plays `Breakable.Glass`, whose volume is 0. What a board plays is not known, so it makes no sound here.
BREAK_DB: Final = 75.0
BREAK_VOLUME: Final = 0.7
# The damage that a thrown grenade does to what it touches: enough for every pane, as each throw of the engine check
# at a whole pane broke it. (The game takes it from the weights of the two and the speed.)
GRENADE_DAMAGE: Final = 10.0
# The least damage of any round of the weapon table, taken for each round that meets a breakable: it breaks all of them.
ONE_ROUND: Final = 20.0
# The damage that a sliding player does to a breakable, for each unit a second of its speed
# (`CINSGameMovement::HandleCustomCollision`).
SLIDE_DAMAGE: Final = 0.35
# The furthest a round looks for a breakable on its way (units), further than any line on a map is open.
FAR: Final = 8192.0
# The file with the health of each breakable, beside the mesh of an export.
SUFFIX: Final = ".simbreaks.json"
_VERSION: Final = 4
# The health of a door that slides. Nobody damages it: what its `taken` holds over this value is how far its bottom has
# risen (`opening`), and under it what is left of its delay (`slid`).
_SLIDE_HEALTH: Final = 1000.0
# The `movedir` of a door that slides up.
_UPWARDS: Final = -90.0
# The `SimDoor.opening_mode` of a wall that goes when an objective is taken.
BY_OBJECTIVE: Final = "objective"
# The input of an objective's output that opens a door for good, and the class of door that it opens here.
_OPEN_INPUT: Final = "open"
_DOOR_CLASS: Final = "func_door"
# How far outside the box of an entity its faces may lie (units): the export rounds them.
_SLACK: Final = 1.5
# How near (units) to a door the two areas of a link that it shuts reach: half a player's width and a step.
_BESIDE: Final = 32.0
# A bot moves at most this far in a step (units, sideways), so its patch reaches that far past its hull.
_MOVE: Final = 48.0
_REACH: Final = int(np.ceil((_MOVE + HULL_HALF_WIDTH) / CELL)) + 1
# A bot is near a broken one when its hull, moved by a step, can touch it: up and down, the most of a jump and a fall.
_UP: Final = hullfield.STANCE_HEIGHTS[0] + 32.0
_DOWN: Final = 80.0
# The thinnest box that a line can cross (units): a sheet of glass can have no thickness in the mesh.
_THIN: Final = 0.5
# A stacked table is padded to multiples of these, so that the maps of two draws share the compiled step.
_BREAKABLES: Final = 32
_COLUMNS: Final = 1024
_BOARDS: Final = 4
# The most breakables whose changed columns share a cell.
_SHEETS: Final = 4
# How far (units) a moving hull reaches below its feet and above its head: a step.
_STEP: Final = hullfield.STEP_HEIGHT
# Columns that differ by less than this (units) are the same with and without the breakable.
_EQUAL: Final = 0.05


class BreakageError(ValueError):
    """The facts of a map's breakables are missing or belong to another mesh."""


@dataclass(frozen=True)
class Fact:
    """What the entity says of one breakable: its health (None: nothing that a player does breaks it) and whether it is
    a window, which the first hit opens."""

    health: float | None
    window: bool
    # The stage of the map (from 0) whose objective breaks it when the attackers take it; None: no objective does.
    falls: int | None = None
    # The links (area ids) that the hull walks once a door that an objective opens is gone, and not before.
    links: tuple[tuple[int, int], ...] = ()
    # A door that slides up once its objective is taken: the seconds until it starts, its speed in units a second and
    # its lip, the units of it that stay in the doorway. None: the objective takes it away at once and whole.
    slide: tuple[float, float, float] | None = None


class Breakables(NamedTuple):
    """The D breakables of a map (all of one map, or a leading M). A row past a map's own has health inf and lies
    nowhere."""

    centre: Any  # D x 3
    axes: Any  # D x 3 x 3: the unit vectors of the box, one a row; the first goes through the pane
    half: Any  # D x 3: half the size of the box along each axis
    low: Any  # D x 3: the corners of the box along the map's axes, as low as half a cell outside
    high: Any  # D x 3
    health: Any  # D
    window: Any  # D: the first hit opens it
    glass: Any  # D: people see through it while it is whole
    cost: Any  # D: the material code, for the power that it takes from a round
    falls: Any  # D: the stage of the map whose objective breaks it, and nothing else does (-1: damage breaks it)
    # The field where one is gone: for each cell and each of G sheets the row of `floors` and `free` (-1: none), and for
    # each row the breakable it belongs to. Two in one column (windows one over the other) are on two sheets.
    rows: Any  # X x Y x G
    owner: Any  # C
    floors: Any  # C x LAYERS
    free: Any  # C x LAYERS
    # B: the rows of those that hide what is behind them while they are whole (-1: none).
    boards: Any
    # D x 3: the delay in seconds, the speed and the travel of a door that slides up (`Fact.slide`); zeros for the rest.
    slide: Any


# The facts of the meshes read in this process, by entity index.
_FACTS: weakref.WeakKeyDictionary[CollisionMesh, Mapping[int, Fact]] = weakref.WeakKeyDictionary()


def facts_of_bsp(bsp_path: Path) -> dict[int, Fact]:
    """The facts of every breakable brush of the BSP, by entity index."""
    every = read_items(bsp_path)
    items = [i for i in every if i["group"] == "breakables" and i["kind"] != "prop"]
    # A door that a player opens, or that is open, waits for no objective.
    shut = {int(i["id"]) for i in every if i["group"] == "doors" and _waits(i)}
    opened = shut or any("trigger" in i["broken_by"] for i in items)
    falls, slides = _objective_walls(bsp_path) if opened else ({}, {})
    found = {index: Fact(None, False, falls[index], slide=slides.get(index)) for index in shut if index in falls}
    for item in items:
        window = item["classname"].lower() in GLASS_SURFACE_CLASSES
        breaks = "bullets" in item["broken_by"]
        # A window opens at the first hit. Its health only says whether a blast reaches it: with 0 it takes no damage.
        index = int(item["id"])
        found[index] = Fact(float(item["health"]) if breaks else None, window, None if breaks else falls.get(index))
    return found


def _waits(door: Mapping[str, Any]) -> bool:
    """Whether only an output can open the `door`, an item of `read_items`."""
    return door["classname"].lower() == _DOOR_CLASS and door["opening_modes"] == ["none"] and not door["starts_open"]


def _objective_walls(bsp_path: Path) -> tuple[dict[int, int], dict[int, tuple[float, float, float]]]:
    """`walls_of_objectives` and `door_slides` of a compiled map, with its nav and script beside it (`load_sim_map`)."""
    script = read_map_script(bsp_path.with_suffix(".txt"), bsp_path.stem)
    entities = merge_script_entities(read_bsp_entities(bsp_path, bsp_path.stem), script)
    graph = build_objective_graph(entities, script, read_nav(bsp_path.with_suffix(".nav").read_bytes()))
    taken = [s.objective for s in graph.stages]
    names = [() if o is None else (o.control_point, *(e.targetname for e in o.entities if e.targetname)) for o in taken]
    ents = open_bsp(bsp_path).ents
    return walls_of_objectives(ents, names), door_slides(ents, names)


def walls_of_objectives(ents: VMF, stage_names: Sequence[Sequence[str]]) -> dict[int, int]:
    """The `func_breakable` entities, by entity index, that the taking of an objective breaks, and the `func_door`
    entities that it opens, each with the first stage that does. `stage_names` holds the names of the objective's
    entities for each stage. An output reaches every entity of the name that it gives."""
    found: dict[int, int] = {}
    for stage, names in enumerate(stage_names):
        hit = {e["targetname", ""].strip().lower() for e in broken_by(ents, names)}
        opened = _opened_by(ents, names)
        for index, ent in enumerate(ents.entities):
            wanted = {BREAKABLE_CLASS: hit, _DOOR_CLASS: opened}.get(ent["classname"].lower(), set())
            if ent["targetname", ""].strip().lower() in wanted:
                found.setdefault(index, stage)
    return found


def door_slides(ents: VMF, stage_names: Sequence[Sequence[str]]) -> dict[int, tuple[float, float, float]]:
    """The delay, speed and lip (`Fact.slide`) of each `func_door` that an objective opens and that slides up, by entity
    index. The delay is that of the output of the first stage that opens it."""
    found: dict[int, tuple[float, float, float]] = {}
    for names in stage_names:
        opened = _opened_by(ents, names)
        for index, ent in enumerate(ents.entities):
            if ent["classname"].lower() != _DOOR_CLASS or (name := ent["targetname", ""].strip().lower()) not in opened:
                continue
            turn = ent["movedir", "0 0 0"].split()
            speed = float(ent["speed", "0"] or 0.0)
            if turn and float(turn[0]) == _UPWARDS and speed > 0.0:
                found.setdefault(index, (opened[name], speed, float(ent["lip", "0"] or 0.0)))
    return found


def _opened_by(ents: VMF, objective_names: Sequence[str]) -> dict[str, float]:
    """The names of the doors that an output of the named entities opens, each with the shortest delay of such an output
    in seconds. A target that ends in `*` names all that start
    with the rest."""
    names = {n.strip().lower() for n in objective_names if n.strip()}
    doors = {e["targetname", ""].strip().lower() for e in ents.by_class[_DOOR_CLASS]} - {""}
    found: dict[str, float] = {}
    for ent in ents.entities:
        if ent["targetname", ""].strip().lower() in names:
            for output in ent.outputs:
                if output.input.strip().lower() == _OPEN_INPUT:
                    target = output.target.strip().lower()
                    for door in doors:
                        if door == target or (target[-1:] == "*" and door.startswith(target[:-1])):
                            found[door] = min(output.delay, found.get(door, output.delay))
    return found


def mesh_digest(mesh_path: Path) -> str:
    return hashlib.sha256(mesh_path.read_bytes()).hexdigest()


def write_facts(facts: Mapping[int, Fact], mesh_path: Path, out: Path) -> None:
    """The file of a map's breakables (`SUFFIX`), bound to the mesh of its export."""
    rows = {
        str(k): [f.health, f.window, f.falls, [list(p) for p in f.links], None if f.slide is None else list(f.slide)]
        for k, f in sorted(facts.items())
    }
    out.write_text(json.dumps({"version": _VERSION, "mesh_sha256": mesh_digest(mesh_path), "breakables": rows}) + "\n")


def read_facts(path: Path, mesh_path: Path, *, allow_stale: bool = False) -> dict[int, Fact]:
    """The facts in the file `path`, refused when they are of another mesh than `mesh_path`, and a file of an older
    version unless `allow_stale` (for a measurement or a picture; training and exams never set it)."""
    if not path.is_file():
        raise BreakageError(f"{path}: missing; build it with scripts/sim/export-breakables.py")
    doc = json.loads(path.read_text())
    if doc.get("version") not in (1, 2, 3, _VERSION) or doc.get("mesh_sha256") != mesh_digest(mesh_path):
        raise BreakageError(f"{path}: made for another mesh than {mesh_path}")
    if doc["version"] != _VERSION:
        older = (
            f"{path}: of version {doc['version']}, not {_VERSION}; build it again with scripts/sim/export-breakables.py"
        )
        if not allow_stale:
            raise BreakageError(older)
        logger.warning("%s. A door that an objective opens stays shut or goes at once", older)

    def fact(
        health: float | None,
        window: bool,
        falls: int | None = None,
        links: Sequence[Sequence[int]] = (),
        slide: Sequence[float] | None = None,
    ) -> Fact:
        pairs = tuple((int(a), int(b)) for a, b in links)
        return Fact(health, bool(window), falls, pairs, None if slide is None else (slide[0], slide[1], slide[2]))

    return {int(k): fact(*row) for k, row in doc["breakables"].items()}


def keep_facts(mesh: CollisionMesh, facts: Mapping[int, Fact]) -> None:
    """From now on the breakables of `mesh` have these facts."""
    _FACTS[mesh] = dict(facts)


def facts_key(mesh: CollisionMesh) -> tuple[Any, ...] | None:
    """What sets the facts of `mesh` apart from those of an equal mesh, for the key of a cache."""
    known = _FACTS.get(mesh)
    return None if known is None else tuple((k, f.health, f.window, f.falls, f.links) for k, f in sorted(known.items()))


def _breaks(sim: SimMap) -> bool:
    return any(d.kind != "door" or _may_open(d) for d in sim.doors)


def _may_open(door: SimDoor) -> bool:
    """Whether only an output can open `door`, so an objective may."""
    return door.kind == "door" and door.closed and door.opening_mode in {"none", BY_OBJECTIVE}


def with_door_links(sim: SimMap, mesh: CollisionMesh, facts: Mapping[int, Fact]) -> dict[int, Fact]:
    """`facts` with the links that the doors which an objective opens keep shut (`Fact.links`): those of
    `sim.blocked_links` beside such a door that a hull walks on `mesh` without the doors of its stage."""
    from mapgen.sim.hullroutes import blocked_links, with_faces  # noqa: PLC0415 - only an export walks links

    found = dict(facts)
    doors = [d for d in sim.doors if d.kind == "door" and d.entity in facts and facts[d.entity].falls is not None]
    corners = {a.id: np.array(a.corners, np.float64) for a in sim.areas}
    for falls in sorted({facts[d.entity].falls or 0 for d in doors}):
        gone = [d for d in doors if facts[d.entity].falls == falls]
        beside: dict[tuple[int, int], int] = {}
        for edge in sim.edges:
            pair = edge.source, edge.target
            if edge.kind != "ladder" and pair in sim.blocked_links:
                both = np.concatenate([corners[a] for a in pair])
                low, high = both.min(axis=0) - _BESIDE, both.max(axis=0) + _BESIDE
                near = [d.entity for d in gone if (low <= d.maxs).all() and (high >= d.mins).all()]
                if near:
                    beside[pair] = near[0]
        if not beside:
            continue
        open_mesh = with_faces(mesh, ~np.logical_or.reduce([_faces_of(mesh, d) for d in gone]))
        edges = tuple(e for e in sim.edges if (e.source, e.target) in beside)
        still = blocked_links(replace(sim, edges=edges, doors=()), open_mesh)
        for door in gone:
            links = tuple(sorted(p for p, entity in beside.items() if entity == door.entity and p not in still))
            found[door.entity] = replace(found[door.entity], links=links)
    return found


def faults(sim: SimMap, mesh: CollisionMesh, facts: Mapping[int, Fact]) -> list[str]:
    """Why the `facts` (with `with_door_links`) do not fit the map, one line per reason; empty when they do. Each door,
    board and window must have faces of `mesh` in its box. Where a nav link crosses a door that an objective opens, the
    doors of the map must open at least one link: else the doorway was never shut, and the capture changes nothing."""
    corners = np.asarray(mesh.vertices, np.float64)[mesh.faces]
    own = ~np.asarray(mesh.prop_faces | mesh.clip_faces, np.bool_)
    reasons = []
    for door in sim.doors:
        if door.entity in facts:
            low, high = np.array(door.mins) - _SLACK, np.array(door.maxs) + _SLACK
            if not (own & ((corners >= low) & (corners <= high)).all(axis=(1, 2))).any():
                reasons.append(f"{sim.map_name}: the mesh has no face of the {door.kind} {door.entity} where it stands")
    crossed = [
        d.entity
        for d in sim.doors
        if d.kind == "door" and d.crossings and d.entity in facts and facts[d.entity].falls is not None
    ]
    if crossed and not any(f.links for f in facts.values()):
        reasons.append(f"{sim.map_name}: objectives open the doors {crossed}, and that opens no link")
    return reasons


def facts_of_corpus(corpus: Path, name: str) -> dict[int, Fact]:
    """The facts of the map `name` of a corpus folder."""
    return facts_of_bsp(corpus / name / f"{name}.bsp")


def attached(sources: dict[str, RegionSource], folder: Path, *, exported: bool = False) -> dict[str, RegionSource]:
    """`sources` (`regions.shared_sources` of `folder`) with the facts of their breakables: from the BSP of a corpus
    folder, or from the file beside the mesh of an export (`SUFFIX`). A map without that file
    plays with all of them whole (`with_exported_facts`)."""
    for name, source in sources.items():
        if source.mesh is None or source.mesh in _FACTS or not _breaks(source.sim):
            continue
        if exported:
            source.mesh = with_exported_facts(source.sim, source.mesh, folder, name)
        else:
            source.mesh = with_facts(source.sim, source.mesh, facts_of_corpus(folder, name))
    return sources


def with_facts(sim: SimMap, mesh: CollisionMesh, facts: Mapping[int, Fact]) -> CollisionMesh:
    """`mesh` with the `facts` of its breakables kept, and the glass that never breaks out of its panes."""
    keep_facts(mesh, facts)
    return fixed_panes(sim, mesh)


def with_exported_facts(
    sim: SimMap, mesh: CollisionMesh, folder: Path, name: str, *, allow_stale: bool = False
) -> CollisionMesh:
    """`with_facts` of the map `name` of an export, from the file beside its mesh. A missing file, one of an older
    version or one of another mesh is refused. With `allow_stale` (`read_facts`) the first two pass: without a file
    nothing on the map breaks, and its panes still cost a round nothing."""
    if not _breaks(sim):
        return mesh
    path = folder / f"{name}{SUFFIX}"
    if path.is_file():
        return with_facts(sim, mesh, read_facts(path, folder / f"{name}.simmesh.npz", allow_stale=allow_stale))
    if not allow_stale:
        raise BreakageError(f"{path}: missing; build it with scripts/sim/export-breakables.py")
    _warn_whole(path)
    keep_facts(mesh, {d.entity: Fact(None, d.glass) for d in sim.doors if d.kind != "door"})
    return mesh


@functools.cache
def _warn_whole(path: Path) -> None:
    logger.warning("%s: missing, so nothing on this map breaks; build it with scripts/sim/export-breakables.py", path)


def _goes(mesh: CollisionMesh, door: SimDoor) -> bool:
    """Whether `door` can be a breakable of the map: a door only where an objective opens it."""
    return door.kind != "door" or door.entity in _FACTS.get(mesh, {})


def _fact(mesh: CollisionMesh, door: SimDoor) -> Fact:
    """The fact of a breakable. A mesh without facts (a map made in a test) has windows that one hit opens."""
    known = _FACTS.get(mesh)
    if known is None:
        return Fact(1.0, door.glass)
    if door.entity not in known:
        raise BreakageError(f"no facts of the breakable with entity index {door.entity}")
    return known[door.entity]


def _faces_of(mesh: CollisionMesh, door: SimDoor) -> npt.NDArray[np.bool_]:
    """The faces of `mesh` that belong to the breakable `door`: those in its box, for glass only faces of glass. A face
    of the frame that lies on the box looks at the breakable, and the faces of the breakable look out of the box."""
    corners = np.asarray(mesh.vertices, np.float64)[mesh.faces]
    low, high = np.array(door.mins) - _SLACK, np.array(door.maxs) + _SLACK
    inside: npt.NDArray[np.bool_] = ((corners >= low) & (corners <= high)).all(axis=(1, 2))
    inside &= ~np.asarray(mesh.prop_faces, np.bool_) & ~np.asarray(mesh.clip_faces, np.bool_)
    if door.glass:
        return inside & np.asarray(mesh.glass_faces, np.bool_)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    flat = np.abs(normals) > 0.99 * np.linalg.norm(normals, axis=1, keepdims=True)
    centre = (low + high) / 2
    outward = np.where(corners.mean(axis=1) > centre, normals, -normals) > 0
    side = (np.abs(corners - low) <= 2 * _SLACK).all(axis=1) | (np.abs(corners - high) <= 2 * _SLACK).all(axis=1)
    frame = (flat & side & ~outward).any(axis=1)
    return inside & ~frame & ~np.asarray(mesh.see_through_faces, np.bool_)


def _box_of(corners: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], ...]:
    """The centre, axes and half sizes of the box round the faces `corners` (F x 3 x 3): its first axis is the normal
    of the largest side, its second one lies level."""
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    first = normals[np.argmax(np.linalg.norm(normals, axis=1))]
    first = first / np.linalg.norm(first)
    level = np.cross([0.0, 0.0, 1.0], first)
    size = np.linalg.norm(level)
    second = level / size if size > 1e-3 else np.array([1.0, 0.0, 0.0])
    axes = np.stack([first, second, np.cross(first, second)])
    along = corners.reshape(-1, 3) @ axes.T
    low, high = along.min(axis=0), along.max(axis=0)
    return (low + high) / 2 @ axes, axes, np.maximum((high - low) / 2, _THIN / 2)


def _marked(mesh: CollisionMesh, pane: npt.NDArray[np.bool_]) -> CollisionMesh:
    """`mesh` with these `pane_faces`."""
    marked = CollisionMesh(
        mesh.vertices,
        mesh.faces,
        mesh.prop_faces,
        mesh.clip_faces,
        mesh.sheet_faces,
        no_floor_faces=mesh.no_floor_faces,
        glass_faces=mesh.glass_faces,
        grate_faces=mesh.grate_faces,
        pane_faces=pane,
        face_materials=mesh.face_materials,
    )
    marked.openings, marked.walked = mesh.openings, mesh.walked
    foliage.carry(mesh, marked)
    return marked


def fixed_panes(sim: SimMap, mesh: CollisionMesh) -> CollisionMesh:
    """`mesh` with the glass that never breaks (health 0, a car's windows) taken out of its `pane_faces`: every round
    pays for it."""
    never = [d for d in sim.doors if d.kind != "door" and d.glass and _fact(mesh, d).health is None]
    if not never:
        return mesh
    pane = np.array(mesh.pane_faces, np.bool_)
    for door in never:
        pane &= ~_faces_of(mesh, door)
    out = _marked(mesh, pane)
    known = _FACTS.get(mesh)
    if known is not None:
        _FACTS[out] = known
    return out


def _without(triangles: MeshTriangles, corners: npt.NDArray[np.float64], box: npt.NDArray[np.float64]) -> MeshTriangles:
    """The triangles that reach into `box` (x and y), less those with the `corners` of a breakable."""
    near = (triangles.hi[:, 0] >= box[0] - CELL) & (triangles.lo[:, 0] <= box[2] + CELL)
    near &= (triangles.hi[:, 1] >= box[1] - CELL) & (triangles.lo[:, 1] <= box[3] + CELL)
    ids = np.flatnonzero(near)
    own = {c.tobytes() for c in corners}
    ids = ids[[t.tobytes() not in own for t in triangles.tri[ids]]] if len(ids) else ids
    return replace(
        triangles,
        tri=triangles.tri[ids],
        lo=triangles.lo[ids],
        hi=triangles.hi[ids],
        sheet=triangles.sheet[ids],
        material=None if triangles.material is None else triangles.material[ids],
        width=None if triangles.width is None else triangles.width[ids],
        sight=None,
        # The indices are those of the whole mesh: without them they are found again.
        nz=None,
        non_wall_ids=None,
        non_wall_lo=None,
        non_wall_hi=None,
        sheet_ids=None,
    )


def breakables_of(  # noqa: PLR0915
    sim: SimMap, mesh: CollisionMesh, triangles: MeshTriangles, field: HullField, z_span: tuple[float, float]
) -> Breakables | None:
    """The breakables of `sim` that reach into `field`, a field that a hull moves on, built from `triangles` (of `mesh`)
    over the heights `z_span`; None when nothing on it breaks."""
    nx, ny = field.floors.shape[:2]
    first, last = field.origin, field.origin + (np.array([nx, ny]) - 1) * CELL
    boxes: list[tuple[npt.NDArray[np.float64], ...]] = []
    facts: list[Fact] = []
    glass: list[bool] = []
    codes: list[int] = []
    rows = np.full((nx, ny, _SHEETS), -1, np.int16)
    taken = np.zeros((nx, ny), np.int64)
    owner: list[npt.NDArray[np.int32]] = []
    floors: list[npt.NDArray[np.float32]] = []
    free: list[npt.NDArray[np.float32]] = []
    count = 0
    for door in sim.doors:
        if not _goes(mesh, door) or not (np.array(door.mins[:2]) <= last).all() or not (door.maxs[:2] >= first).all():
            continue
        fact = _fact(mesh, door)
        if fact.health is None and fact.falls is None:
            continue
        faces = np.flatnonzero(_faces_of(mesh, door))
        if len(faces) == 0:
            logger.warning("%s: no face of the breakable %d is in the mesh", sim.map_name, door.entity)
            continue
        corners = np.asarray(mesh.vertices, np.float64)[mesh.faces[faces]]
        low, high = corners.min(axis=(0, 1)), corners.max(axis=(0, 1))
        at = np.maximum(np.floor((low[:2] - first) / CELL).astype(int) - 1, 0)
        to = np.minimum(np.ceil((high[:2] - first) / CELL).astype(int) + 1, [nx - 1, ny - 1])
        if (to < at).any():
            continue
        # `hullfield` puts the grid of a box half a unit before its corner, so these are cells of the field. It has one
        # more cell on each side: a thin face that begins outside the box is not seen in the outermost ones.
        box = np.concatenate([first + 0.5 + (at - 1) * CELL, first + (to + 1) * CELL])
        part = hullfield.fields_from_hits([hullfield.field_hits(_without(triangles, corners, box), box, z_span)])[0]
        new = part.floors[1:-1, 1:-1], part.free[1:-1, 1:-1]
        here = (slice(at[0], to[0] + 1), slice(at[1], to[1] + 1))
        same = _same(field.floors[here], new[0]) & _same(field.free[here], new[1])
        cells = np.argwhere(~same.all(axis=-1))
        number = len(boxes)
        boxes.append((*_box_of(corners), low - CELL / 2, high + CELL / 2))
        facts.append(fact)
        glass.append(door.glass)
        codes.append(int(np.bincount(np.asarray(mesh.face_materials)[faces]).argmax()))
        if len(cells) == 0:
            continue
        i, j = (cells + at).T
        # Each cell takes its own next free sheet: breakables beside one another need no sheet each.
        if taken[i, j].max() >= _SHEETS:
            raise BreakageError(f"{sim.map_name}: more than {_SHEETS} breakables over one another")
        rows[i, j, taken[i, j]] = count + np.arange(len(cells))
        taken[i, j] += 1
        count += len(cells)
        owner.append(np.full(len(cells), number, np.int32))
        floors.append(new[0][tuple(cells.T)])
        free.append(new[1][tuple(cells.T)])
    if not boxes:
        return None
    centre, axes, half, low_, high_ = (np.stack(leaf).astype(np.float32) for leaf in zip(*boxes, strict=True))
    nothing = np.zeros((1, LAYERS), np.float32)
    return Breakables(
        centre=centre,
        axes=axes,
        half=half,
        low=low_,
        high=high_,
        # The health of a wall that an objective breaks is never used up: no damage counts (`hurt`).
        health=np.array(
            [_SLIDE_HEALTH if f.slide else 1.0 if f.health is None else f.health for f in facts], np.float32
        ),
        window=np.array([f.window for f in facts], np.bool_),
        glass=np.array(glass, np.bool_),
        cost=np.array(codes, np.int32),
        falls=np.array([-1 if f.falls is None else f.falls for f in facts], np.int32),
        rows=rows,
        owner=np.concatenate(owner or [np.zeros(1, np.int32)]),
        floors=np.concatenate(floors or [nothing]),
        free=np.concatenate(free or [nothing]),
        boards=np.flatnonzero(~np.array(glass, np.bool_)).astype(np.int32),
        slide=np.array(
            [
                (0.0, 0.0, 0.0) if f.slide is None else (f.slide[0], f.slide[1], max(2.0 * box[2][2] - f.slide[2], 0.0))
                for f, box in zip(facts, boxes, strict=True)
            ],
            np.float32,
        ),
    )


def rows_at(table: Breakables, points: npt.NDArray[Any]) -> npt.NDArray[np.int32]:
    """The breakable of the only map of `table` that each of `points` (..., 3) lies on: -1 for none, and for NaN."""
    axes, half, centre, health = (
        np.asarray(a[0], np.float64) for a in (table.axes, table.half, table.centre, table.health)
    )
    flat = np.asarray(points, np.float64).reshape(-1, 1, 3) - centre
    out = (np.abs(np.einsum("dij,pdj->pdi", axes, flat)) - half).max(axis=-1)
    out = np.where(np.isfinite(health) & np.isfinite(out), out, np.inf)
    row = np.where(out.min(axis=1) <= _SLACK, out.argmin(axis=1), -1)
    return row.reshape(np.shape(points)[:-1]).astype(np.int32)


def breaking_panes(mesh: CollisionMesh, table: Breakables | None) -> CollisionMesh:
    """`mesh` with only the panes of `table` (one map) marked as such: glass that nothing breaks is a wall."""
    middles = np.asarray(mesh.vertices, np.float64)[mesh.faces[mesh.pane_faces]].mean(axis=1)
    stays = np.zeros(len(middles), np.bool_)
    if table is not None and len(middles):
        stays = rows_at(jax.tree.map(lambda a: np.asarray(a)[None], table), middles) >= 0
    if stays.all():
        return mesh
    pane = np.array(mesh.pane_faces, np.bool_)
    pane[np.flatnonzero(pane)[~stays]] = False
    return _marked(mesh, pane)


def of_field(field: HullField | None) -> Breakables | None:
    """The breakables of `field` alone, stacked as the only map; None when nothing on it breaks."""
    table = breakables_in(field)
    if table is None:
        return None
    walked = field if field is None or field.passage is None else field.passage
    assert walked is not None
    size = _padded(len(table.health), len(table.owner), len(table.boards))
    nx, ny = walked.floors.shape[:2]
    return stacked([table], (nx, ny), size)


def of_fields(fields: Sequence[HullField]) -> list[Breakables | None]:
    """`of_field` of the maps of a group (`mapgen.sim.mapshare.join_maps`) on the device, all of one size but for the
    grids, which are joined. A map on which nothing breaks gets an empty table when something breaks on another."""
    tables = [breakables_in(f) for f in fields]
    some = [t for t in tables if t is not None]
    if not some:
        return [None] * len(fields)
    size = _padded(*(max(len(getattr(t, name)) for t in some) for name in ("health", "owner", "boards")))
    cells = [(f if f.passage is None else f.passage).floors.shape[:2] for f in fields]
    whole = [stacked([t], (nx, ny), size) for t, (nx, ny) in zip(tables, cells, strict=True)]
    rows = join_tables([t.rows for t in whole if t is not None], 3)
    return [
        jax.tree.map(jnp.asarray, t._replace(rows=None))._replace(rows=r)
        for t, r in zip((t for t in whole if t is not None), rows, strict=True)
    ]


def _nothing() -> Breakables:
    """The breakables of a map without any."""
    return Breakables(
        centre=np.zeros((0, 3), np.float32),
        axes=np.zeros((0, 3, 3), np.float32),
        half=np.zeros((0, 3), np.float32),
        low=np.zeros((0, 3), np.float32),
        high=np.zeros((0, 3), np.float32),
        health=np.zeros(0, np.float32),
        window=np.zeros(0, np.bool_),
        glass=np.zeros(0, np.bool_),
        cost=np.zeros(0, np.int32),
        falls=np.zeros(0, np.int32),
        rows=np.zeros((0, 0, _SHEETS), np.int16),
        owner=np.zeros(0, np.int32),
        floors=np.zeros((0, LAYERS), np.float32),
        free=np.zeros((0, LAYERS), np.float32),
        boards=np.zeros(0, np.int32),
        slide=np.zeros((0, 3), np.float32),
    )


def _same(a: npt.NDArray[np.float32], b: npt.NDArray[np.float32]) -> npt.NDArray[np.bool_]:
    with np.errstate(invalid="ignore"):
        return np.asarray((a == b) | (np.abs(a - b) <= _EQUAL), np.bool_)


# What fills each leaf past a map's own rows. A box from inf to -inf touches nothing.
_FILL: Final[Mapping[str, float]] = {
    "low": np.inf,
    "high": -np.inf,
    "health": np.inf,
    "rows": -1,
    "centre": np.inf,
    "boards": -1,
    "falls": -1,
}


def _padded(most: int, columns: int, boards: int) -> tuple[int, int, int]:
    return (
        -(-most // _BREAKABLES) * _BREAKABLES,
        -(-columns // _COLUMNS) * _COLUMNS,
        -(-boards // _BOARDS) * _BOARDS,
    )


def table_size(sims: Sequence[SimMap]) -> tuple[int, int, int]:
    """The breakables, the changed columns and the boards that a stacked table has room for: what no part of any of
    `sims` exceeds. Two stages on the same maps so have tables of one shape. Zeros where nothing breaks."""
    most, columns, boards = 0, 0, 0
    for sim in sims:
        some = [d for d in sim.doors if d.kind != "door" or _may_open(d)]
        size = np.array([np.subtract(d.maxs, d.mins)[:2] for d in some]).reshape(-1, 2)
        most = max(most, len(size))
        columns = max(columns, int(np.prod(np.ceil((size + 2 * _SLACK) / CELL) + 3, axis=1).sum()))
        boards = max(boards, sum(not d.glass for d in some))
    return _padded(most, columns, boards)


def stacked(
    tables: Sequence[Breakables | None], cells: tuple[int, int], size: tuple[int, int, int]
) -> Breakables | None:
    """The breakables of several maps in one table (map first), each padded to `size` (`table_size`) and the grid to
    `cells`; None for a size of 0."""
    if size[0] == 0:
        return None
    some = [t for t in tables if t is not None] or [_nothing()]
    leaves = {}
    for name in Breakables._fields:
        parts = [np.asarray(getattr(t, name)) for t in some]
        if name == "rows":
            shape: tuple[int, ...] = (*cells, _SHEETS)
        elif name == "boards":
            shape = (size[2],)
        else:
            shape = (size[1] if name in {"owner", "floors", "free"} else size[0], *parts[0].shape[1:])
        whole = np.full((len(tables), *shape), _FILL.get(name, 0), parts[0].dtype)
        for m, t in enumerate(tables):
            if t is not None:
                part = np.asarray(getattr(t, name))
                whole[(m, *(slice(n) for n in part.shape))] = part
        leaves[name] = whole
    return Breakables(**leaves)


def opening(table: Breakables, m: Any, taken: Any) -> Any:
    """How far each breakable (D) of map `m` is out of the way after `taken` (D): 0 while it is whole, inf once it is
    broken, and for a door that slides the units that its bottom has risen."""
    travel = table.slide[m, :, 2]
    risen = jnp.clip(taken - table.health[m], 0.0, travel)
    return jnp.where(travel > 0.0, risen, jnp.where(taken >= table.health[m], jnp.inf, 0.0))


def broken(table: Breakables, m: Any, taken: Any) -> Any:
    """Which of the breakables (D) of map `m` are out of the way, or a part of them, after `taken` (D)."""
    return opening(table, m, taken) > 0.0


def slid(table: Breakables, m: Any, taken: Any, gone: Any, seconds: float) -> Any:
    """`taken` (D) `seconds` later, with the walls and doors of `gone` (D) taken away by their objectives: a wall at
    once, a door that slides after its delay and at its speed."""
    delay, speed, travel = table.slide[m, :, 0], table.slide[m, :, 1], table.slide[m, :, 2]
    moved = jnp.where(
        taken > 0.0,
        jnp.minimum(taken + speed * seconds, table.health[m] + travel),
        table.health[m] - delay * speed,
    )
    return jnp.where(gone, jnp.where(travel > 0.0, moved, jnp.inf), taken)


def _left(table: Breakables, m: Any, taken: Any) -> tuple[Any, Any, Any, Any]:
    """Where each breakable (D) of map `m` leaves a way open: the axes, the half size and the middle of that box, and
    whether there is one. It is the box of the breakable, and of a door that slides the part under its bottom edge."""
    lift = opening(table, m, taken)
    half, centre = table.half[m], table.centre[m]
    # The third axis of a door's box points up (`_box_of`).
    under = jnp.where(table.slide[m, :, 2] > 0.0, jnp.minimum(lift / 2, half[:, 2]), half[:, 2])
    half = half.at[:, 2].set(under)
    centre = centre.at[:, 2].add(under - table.half[m][:, 2])
    return table.axes[m], half, centre, lift > 0.0


def _breakable(table: Breakables, m: Any, taken: Any) -> Any:
    """D: what damage can still break. A wall that waits for its objective is a wall like any other: the fields hold it,
    and its box may have open space in it (a roof on posts)."""
    return ~broken(table, m, taken) & (table.falls[m] < 0)


def hurt(
    table: Breakables,
    m: Any,
    taken: Any,
    damage: Any,
    cause: str,
    *,
    values: settings.PlayValues = settings.GAME_VALUES,
) -> Any:
    """The damage taken after each breakable of map `m` has met `damage` (D, 0: none) of `cause` (a key of
    `FACTORS`). What only an objective breaks takes none."""
    lost = jnp.where(table.window[m], jnp.where(damage > 0.0, jnp.inf, 0.0), damage * factors(values)[cause])
    return taken + jnp.where(jnp.isfinite(table.health[m]) & (table.falls[m] < 0), lost, 0.0)


def ways_into_walls(sim: SimMap, falls: Mapping[int, int]) -> dict[int, tuple[int, int]]:
    """For each stage of `sim` with an objective: from how many areas the shortest way to it leads over a link across a
    wall that still stands, and how many of those have another way. A bot on such a way stops at the wall, so the second
    number has to be 0. `falls` gives the stage whose objective breaks each wall, by entity index."""
    out: dict[int, tuple[int, int]] = {}
    for stage in (s for s in sim.stages if s.objective is not None):
        walls = [d for d in sim.doors if falls.get(d.entity, -1) >= stage.index]
        shut = {pair for d in walls for a, b in d.crossings for pair in ((a, b), (b, a))}
        goals = stage.objective_areas
        into: dict[int, list[tuple[int, float]]] = {}
        blocked = sim.blocked_links - stage.opened_links
        for edge in sim.edges:
            if edge.kind == "ladder" or (edge.source, edge.target) not in blocked:
                into.setdefault(edge.target, []).append((edge.source, edge.seconds))
        crosses = _ways(into, goals, shut, frozenset())
        around = _ways(into, goals, shut, shut)
        meets = [area for area, over in crosses.items() if over]
        out[stage.index] = len(meets), sum(area in around for area in meets)
    return out


def _ways(
    into: Mapping[int, list[tuple[int, float]]],
    goals: Sequence[int],
    marked: Set[tuple[int, int]],
    left_out: Set[tuple[int, int]],
) -> dict[int, bool]:
    """For each area with a way to one of `goals` without the links `left_out`: whether its shortest one has a `marked`
    link. `into` holds the links by the area that they lead to."""
    seconds, over = dict.fromkeys(goals, 0.0), dict.fromkeys(goals, False)
    queue = [(0.0, goal) for goal in goals]
    while queue:
        spent, area = heapq.heappop(queue)
        if spent > seconds[area]:
            continue
        for source, more in into.get(area, []):
            if (source, area) not in left_out and spent + more < seconds.get(source, np.inf):
                seconds[source], over[source] = spent + more, over[area] or (source, area) in marked
                heapq.heappush(queue, (spent + more, source))
    return over


@functools.cache
def break_range() -> float:
    """The distance (units) at which a window that breaks is last heard, about 975: the rule of footsteps."""
    return played_range(BREAK_VOLUME, BREAK_DB)


def fallen_at(
    falls: npt.NDArray[np.int32], places: Sequence[tuple[str, Vec3] | None], played: Sequence[SimStage]
) -> npt.NDArray[np.bool_]:
    """S x 2 x D: which walls the objectives have broken in each of the `played` stages, before its own objective is
    taken and after. `falls` are the stages of the map that break them (D, `Breakables.falls`) and `places` the
    objectives of those stages (`places_of`). A round may play a part of them: a stage that it leaves out counts as
    taken once a later one is played."""
    out = np.zeros((len(played), 2, len(falls)), np.bool_)
    for i, stage in enumerate(played):
        own = _place(stage)
        at = places.index(own) if own is not None and own in places else stage.index
        out[i] = (falls >= 0) & (falls < np.array([[at], [at + 1]]))
    return out


def _place(stage: SimStage) -> tuple[str, Vec3] | None:
    return None if stage.objective is None else (stage.objective.kind, stage.objective.position)


def places_of(sim: SimMap) -> tuple[tuple[str, Vec3] | None, ...]:
    """The kind and the position of the objective of each stage of `sim`."""
    return tuple(_place(s) for s in sim.stages)


def with_objective_walls(sim: SimMap, mesh: CollisionMesh) -> SimMap:
    """`sim`, the map of `mesh`, with the walls marked that an objective takes away (`BY_OBJECTIVE`), and with the links
    across them open in the stages after it (`SimStage.opened_links`). `Features.play_map` shuts them before."""
    known = _FACTS.get(mesh, {})
    walls = {k for k, f in known.items() if f.falls is not None}
    if not walls:
        return sim
    doors = (replace(d, opening_mode=BY_OBJECTIVE) if d.entity in walls else d for d in sim.doors)
    crossed = {d.entity: {p for a, b in d.crossings for p in ((a, b), (b, a))} for d in sim.doors if d.kind != "door"}
    opens = [(f.falls, {*f.links, *crossed.get(k, ())}) for k, f in known.items() if f.falls is not None]
    stages = (
        replace(s, opened_links=frozenset().union(*(links for falls, links in opens if falls < s.index)))
        for s in sim.stages
    )
    return replace(sim, doors=tuple(doors), stages=tuple(stages))


def on_line(table: Breakables, m: Any, start: Any, end: Any) -> tuple[Any, Any]:
    """For each breakable (D) of map `m` how far the line from `start` to `end` (3) goes through its box, and how far
    from `start` it enters. The way is 0 where the line misses it."""
    way, enter = _through(table.axes[m], table.half[m], table.centre[m], start, end)
    return jnp.where(jnp.isfinite(table.health[m]), way, 0.0), enter


def _through(axes: Any, half: Any, centre: Any, start: Any, end: Any) -> tuple[Any, Any]:
    """`on_line` for boxes (D) given by their `axes`, `half` size and `centre`."""
    along = end - start
    size = jnp.linalg.norm(along)
    here = jnp.einsum("dij,dj->di", axes, start - centre)
    step = jnp.einsum("dij,j->di", axes, along)
    flat = jnp.abs(step) < 1e-6
    safe = jnp.where(flat, 1.0, step)
    one, two = (-half - here) / safe, (half - here) / safe
    enter = jnp.where(flat, -jnp.inf, jnp.minimum(one, two)).max(axis=-1)
    leave = jnp.where(flat, jnp.inf, jnp.maximum(one, two)).min(axis=-1)
    misses = (flat & (jnp.abs(here) > half)).any(axis=-1)
    enter, leave = jnp.maximum(enter, 0.0), jnp.minimum(leave, 1.0)
    way = jnp.where(misses | (leave <= enter), 0.0, (leave - enter) * size)
    return way, enter * size


def opened(table: Breakables, m: Any, taken: Any) -> Callable[[Any], Any]:
    """Which points (..., 3) lie where something that is broken on map `m` stood in a sight field with cells of
    `CELL`."""
    all_of = _left(table, m, taken)
    return lambda points: _in_boards(all_of, points, CELL)


def _boards_of(table: Breakables, m: Any, taken: Any) -> tuple[Any, Any, Any, Any]:
    """The boards (B) of map `m`: the axes, the half size and the middle of each, and whether it is broken."""
    row = jnp.maximum(table.boards[m], 0)
    axes, half, centre, gone = _left(table, m, taken)
    return axes[row], half[row], centre[row], (table.boards[m] >= 0) & gone[row]


def _in_boards(boards: tuple[Any, Any, Any, Any], points: Any, cell: Any) -> Any:
    """Which of `points` (..., 3) lie where the broken ones of `boards` stood in a sight field with cells `cell` wide.
    A board fills the cells that it touches, so it can stand out of its own box there: a cell through it, half a cell
    along it, and half a box up."""
    axes, half, centre, gone = boards
    away = jnp.abs(jnp.einsum("bij,...bj->...bi", axes, points[..., None, :] - jnp.where(gone[:, None], centre, 0.0)))
    within = away <= half + jnp.asarray([cell, cell / 2, RISE / 2], jnp.float32)
    return (within & gone[:, None]).all(axis=-1).any(axis=-1)


def _grid_of_map(solid: Any, origin: Any, m: Any, samples: int | None) -> tuple[Any, ...]:
    """The grid of `sightfield.lines_clear` for map `m`, from the sight field of all maps or of the one map, the origin
    of this one and the samples that it asks for (`sightfield.samples_of`)."""
    if samples is not None:
        return ViewGrid(solid, origin, samples)
    return (solid, origin) if solid.ndim == 3 else (solid, origin, m)


def _past_boards(  # noqa: PLR0917
    m: Any, taken: Any, start: Any, end: Any, origin: Any, shared: Any, samples: int | None
) -> Any:
    table, solid = shared
    boards, grid = _boards_of(table, m, taken), _grid_of_map(solid, origin, m, samples)
    return lines_clear(grid, start, end[None], passed=lambda points: _in_boards(boards, points, origin[3]))[0]


@functools.cache
def _past_of(samples: int | None) -> Callable[..., Any]:
    # Few lines go through a broken board, and only these are read a second time.
    return for_some(functools.partial(_past_boards, samples=samples), False)


def past_boards(  # noqa: PLR0917
    table: Breakables | None, m: Any, taken: Any, start: Any, end: Any, field: tuple[Any, ...], needed: Any = True
) -> Any:
    """Whether the line from `start` to `end` goes through a broken board of map `m` and meets nothing else that is
    solid in `field`: the sight field of all maps (or of the one map) and the origin of this one. The field holds the
    boards as if they were whole, so such a line is open although the field says that it is not."""
    if table is None or table.boards.shape[-1] == 0:
        return jnp.zeros((), jnp.bool_)
    axes, half, centre, gone = _boards_of(table, m, taken)
    health = jnp.where(gone, 0.0, jnp.inf)
    few = table._replace(axes=axes[None], half=half[None], centre=centre[None], health=health[None])
    through = (on_line(few, 0, start, end)[0] > 0.0).any()
    past = _past_of(samples_of(field))
    return past(needed & through, (m, taken, start, end, field[1]), (table, field[0]))


def pane_use(table: Breakables, m: Any, taken: Any, start: Any, end: Any, costs: Any) -> Any:  # noqa: PLR0917
    """The power that the whole panes from `start` to `end` take from the round that breaks them: their thickness along
    the line times the cost of their material, from the power that a unit of each code takes (`costs`,
    `roundfield.costs` for a shut line). The field for rounds leaves these panes out, and holds the boards."""
    way, _ = on_line(table, m, start, end)
    pays = table.glass[m] & ~broken(table, m, taken)
    return jnp.where(pays, way * jnp.asarray(costs, jnp.float32)[table.cost[m]], 0.0).sum()


# The most whole breakables that the rounds of one shooter break in a step. The nearest go first.
STRUCK: Final = 4


def struck(  # noqa: PLR0917
    table: Breakables,
    m: Any,
    taken: Any,
    start: Any,
    direction: Any,
    reach: Any,
    clear: Callable[[Any, Any], Any],
    cell: Any = CELL,
) -> Any:
    """Which of the whole breakables (D) of map `m` something that flies from `start` along the unit vector `direction`
    for `reach` units meets. `clear(start, end)` says whether no wall is on a line, in a field with cells `cell` wide:
    what lies behind a wall is not met."""
    way, enter = on_line(table, m, start, start + direction * reach)
    met = (way > 0.0) & _breakable(table, m, taken)
    most = min(STRUCK, met.shape[-1])
    far, at = jax.lax.top_k(jnp.where(met, -enter, -jnp.inf), most)
    # The line ends a cell before the breakable: a board stops the view itself.
    ends = start + direction * jnp.maximum(jnp.where(met[at], -far, 0.0) - cell, 0.0)[:, None]
    open_ = jax.vmap(lambda end: clear(start, end))(ends)
    return jnp.zeros(met.shape, jnp.bool_).at[at].set(met[at] & open_)


def _struck_by(  # noqa: PLR0917
    m: Any, taken: Any, start: Any, direction: Any, reach: Any, origin: Any, shared: Any, samples: int | None
) -> Any:
    table, solid = shared
    grid = _grid_of_map(solid, origin, m, samples)
    return struck(table, m, taken, start, direction, reach, lambda a, b: line_clear(grid, a, b), origin[3])


@functools.cache
def _struck_of(samples: int | None) -> Callable[..., Any]:
    # Few shooters fire in a step, and only these look for a breakable on their way.
    return for_some(functools.partial(_struck_by, samples=samples), False)


def shot(  # noqa: PLR0917
    table: Breakables, m: Any, taken: Any, fires: Any, start: Any, direction: Any, reach: Any, sight: tuple[Any, ...]
) -> Any:
    """`struck` for the rounds or the melee hit of a shooter that `fires`. `sight` is the sight field of all maps (or
    of the one map) and the origin of this one."""
    return _struck_of(samples_of(sight))(fires, (m, taken, start, direction, reach, sight[1]), (table, sight[0]))


def crossed(table: Breakables, m: Any, taken: Any, start: Any, ends: Any) -> tuple[Any, Any]:
    """For each line from `start` to one of `ends` (k x 3): whether it goes through a whole window, and whether it goes
    through anything whole that damage breaks. The blast that breaks a window does not reach what is behind it."""
    whole = _breakable(table, m, taken)
    through = jax.vmap(lambda end: on_line(table, m, start, end)[0] > 0.0)(ends) & whole
    return (through & table.window[m]).any(axis=-1), through.any(axis=-1)


# The most breakables that a player can plant a charge on from one place: the nearest ones.
IN_REACH: Final = 6


def surfaces(  # noqa: PLR0917
    table: Breakables, m: Any, taken: Any, start: Any, ways: Any, points: Any, reach: float
) -> tuple[Any, Any, Any]:
    """What breaks on map `m`, as a surface within `reach` of `start` along each of `ways` (W x 3, unit): how far away
    the nearest whole one is (inf: none), which one it is (-1), and which of `points` (..., 3) lie where a broken one
    stood in the sight field. Only the `IN_REACH` nearest ones are looked at."""
    axes, half, centre, gone = _left(table, m, taken)
    real = jnp.isfinite(table.health[m])
    whole = _breakable(table, m, taken) & real
    box, middle = table.half[m], jnp.where(real[:, None], table.centre[m], 0.0)
    away = jnp.maximum(jnp.abs(jnp.einsum("dij,dj->di", table.axes[m], start - middle)) - box, 0.0)
    _, near = jax.lax.top_k(jnp.where(real, -jnp.linalg.norm(away, axis=-1), -jnp.inf), min(IN_REACH, len(real)))
    through, enters = jax.vmap(
        lambda way: _through(table.axes[m][near], box[near], middle[near], start, start + way * reach)
    )(ways)
    far = jnp.where((through > 0.0) & whole[near], enters, jnp.inf)
    which = jnp.where(jnp.isfinite(far).any(axis=-1), near[jnp.argmin(far, axis=-1)], -1)
    boards = (axes[near], half[near], centre[near], gone[near] & real[near])
    return far.min(axis=-1), which, _in_boards(boards, points, CELL)


def drops(table: Breakables, m: Any, taken: Any, on: Any) -> Any:
    """Whether what is attached to each breakable of `on` (its row, -1: none) is gone with it: the game removes a
    broken `func_breakable` and all that is attached to it, but the pane of a `func_breakable_surf` stays, broken."""
    lost = broken(table, m, taken) & ~table.window[m] & (table.slide[m, :, 2] <= 0.0)
    return (on >= 0) & lost[jnp.maximum(on, 0)]


# The most breakables that one blast reaches: the nearest ones.
BLASTED: Final = 16


def _blasted(  # noqa: PLR0917
    m: Any, taken: Any, start: Any, radius: Any, damage: Any, reach: Any, shared: Any
) -> Any:
    table, grid, view = shared
    whole = _breakable(table, m, taken)
    axes, half, centre = table.axes[m], table.half[m], table.centre[m]
    real = jnp.isfinite(table.health[m])
    centre = jnp.where(real[:, None], centre, 0.0)
    away = jnp.linalg.norm(jnp.maximum(jnp.abs(jnp.einsum("dij,dj->di", axes, start - centre)) - half, 0.0), axis=-1)
    met = whole & real & (away < radius)
    most = min(BLASTED, met.shape[-1])
    far, at = jax.lax.top_k(jnp.where(met, -away, -jnp.inf), most)
    del far
    # The game traces to the middle of the breakable, and what else is whole stands in the way.
    ways, enters = jax.vmap(lambda end: on_line(table, m, start, end))(centre[at])
    own = enters[jnp.arange(most), at]
    behind = ((ways > 0.0) & whole & (enters < own[:, None] - _THIN)).any(axis=-1)
    line = centre[at] - start
    size = jnp.maximum(jnp.linalg.norm(line, axis=-1), 1e-6)
    ends = start + line * (jnp.maximum(own - CELL, 0.0) / size)[:, None]
    clear = hullfield.blast_lines(grid, view, start, ends, reach)
    lost = jnp.maximum(damage * (1.0 - own / jnp.maximum(radius, 1.0)), 0.0)
    return jnp.zeros(met.shape, jnp.float32).at[at].add(jnp.where(met[at] & clear & ~behind, lost, 0.0))


def blasted(  # noqa: PLR0917
    table: Breakables, taken: Any, goes_off: Any, start: Any, radius: Any, damage: Any, reach: float, field: Any
) -> Any:
    """D: the damage that a blast at `start` of `radius` and `damage` does to each breakable of the only map of `table`,
    0 unless it `goes_off`. `field` holds the hull field and the sight field of the map. A line longer than `reach`
    counts as closed."""
    # `reach` sets how many places a line is read at, so it is no array.
    few = _blast_of(reach)
    return few(goes_off, (0, taken, start, radius, damage), (table, *field))


@functools.cache
def _blast_of(reach: float) -> Callable[..., Any]:
    def one(m: Any, taken: Any, start: Any, radius: Any, damage: Any, shared: Any) -> Any:  # noqa: PLR0917
        return _blasted(m, taken, start, radius, damage, reach, shared)

    return for_some(one, 0.0)


def slid_into(  # noqa: PLR0917
    table: Breakables, m: Any, taken: Any, start: Any, wanted: Any, reached: Any, height: Any, dt: Any
) -> Any:
    """What each breakable (D) of map `m` takes from a hull of `height` that slides from `start` to `wanted` in `dt`
    seconds and gets to `reached`: a share of its speed where it is held up at the breakable, 0 elsewhere. The place is
    looked for in the box round the breakable along the map's axes, up to a cell ahead of the hull."""
    way = (wanted - start)[:2]
    length = jnp.linalg.norm(way)
    held = jnp.linalg.norm((wanted - reached)[:2]) > weightmotion.BLOCKED
    ahead = way / jnp.maximum(length, 1e-6) * CELL
    low = jnp.append(reached[:2] - HULL_HALF_WIDTH + jnp.minimum(ahead, 0.0), reached[2] + _STEP)
    high = jnp.append(reached[:2] + HULL_HALF_WIDTH + jnp.maximum(ahead, 0.0), reached[2] + height)
    touched = (table.low[m] <= high).all(axis=-1) & (table.high[m] >= low).all(axis=-1)
    fast = length > SLIDE_IMPACT_SPEED * dt
    return jnp.where(fast & held & touched & _breakable(table, m, taken), SLIDE_DAMAGE * length / dt, 0.0)


def near(table: Breakables, m: Any, gone: Any, at: Any) -> Any:
    """Whether a bot with its feet at `at` (3) can touch the place of one that is `gone` (D) in a step."""
    side = _MOVE + HULL_HALF_WIDTH
    low, high = jnp.array([-side, -side, -_DOWN]), jnp.array([side, side, _UP])
    touched = (table.low[m] <= at + high).all(axis=-1) & (table.high[m] >= at + low).all(axis=-1)
    return ((gone > 0) & touched).any()


def open_patch(table: Breakables, m: Any, gone: Any, grid: tuple[Any, ...], at: Any) -> tuple[Any, Any, Any]:
    """The part of the field `grid` (as `hullfield._fits` takes it) of map `m` round a bot with its feet at `at` (3),
    with the columns of the breakables that are `gone` (D) and near its height put in: floors, free heights and
    origin."""
    packed, free, origin = grid[:3]
    nx, ny = hullfield._extent(packed)
    middle = jnp.round((at[:2] - origin[:2]) / CELL).astype(jnp.int32)
    steps = jnp.arange(-_REACH, _REACH + 1)
    i, j = middle[0] + steps, middle[1] + steps
    inside = ((i >= 0) & (i < nx))[:, None] & ((j >= 0) & (j < ny))[None, :]
    cells = (jnp.clip(i, 0, nx - 1)[:, None], jnp.clip(j, 0, ny - 1)[None, :])
    floors, room = hullfield._heights(packed, free, cells if len(grid) == 3 else (grid[3], *cells), origin)
    # A column that two of them changed (windows of two storeys) has each one's place open in its own row only. The one
    # at the height of the body goes before one that a jump or a fall may reach.
    rows = table.rows[(m, *cells)].astype(jnp.int32)
    owner = table.owner[m, rows]
    low, high = table.low[m, :, 2], table.high[m, :, 2]
    level = (gone > 0) & (low <= at[2] + _UP) & (high >= at[2] - _DOWN)
    beside = level & (low <= at[2] + hullfield.STANCE_HEIGHTS[0] + _STEP) & (high >= at[2] - _STEP)
    rank = jnp.where(rows >= 0, level[owner].astype(jnp.int32) + beside[owner], 0)
    best = jnp.argmax(rank, axis=-1)[..., None]
    row = jnp.take_along_axis(rows, best, axis=-1)[..., 0]
    use = jnp.take_along_axis(rank, best, axis=-1) > 0
    floors = jnp.where(use, table.floors[m, row], floors)
    room = jnp.where(use, table.free[m, row], room)
    # Under a door that slides there is room up to its bottom edge only, which never reaches the top of the doorway.
    door = table.owner[m, row]
    lift = jnp.minimum(jnp.asarray(gone, jnp.float32)[door], table.slide[m, door, 2])
    edge = (table.low[m, door, 2] + CELL / 2 + lift)[..., None]
    under = use & (table.slide[m, door, 2] > 0.0)[..., None]
    under &= floors < (table.high[m, door, 2] - CELL / 2)[..., None]
    room = jnp.where(under, jnp.clip(edge - floors, 0.0, room), room)
    corner = origin[:2] + (middle - _REACH) * CELL
    return jnp.where(inside[..., None], floors, -jnp.inf), room, corner


def _grid(heights: Any, origin: Any, m: Any) -> tuple[Any, ...]:
    """The grid of `hullfield._fits`: `heights` is the packed table of all maps, or the floors and free heights of
    one."""
    return (*heights, origin) if isinstance(heights, tuple) else (heights, None, origin, m)


def _moved(m: Any, gone: Any, origin: Any, start: Any, end: Any, height: Any, shared: Any) -> Any:  # noqa: PLR0917
    table, heights = shared
    patch = open_patch(table, m, gone, _grid(heights, origin, m), start)
    return wallslide.move(patch, start, end, height)


def _stances(m: Any, gone: Any, origin: Any, at: Any, shared: Any) -> Any:
    table, heights = shared
    return hullfield.body_fits(open_patch(table, m, gone, _grid(heights, origin, m), at), at)


# Few bots stand near a broken window, and only these move on a patch.
_MOVED: Final = for_some(_moved, 0.0)
_STANCES: Final = for_some(_stances, False)


def move(  # noqa: PLR0917
    table: Breakables, m: Any, gone: Any, field: tuple[Any, Any], start: Any, end: Any, height: Any, otherwise: Any
) -> Any:
    """Where a hull ends its move (`wallslide.move`) on map `m` with the breakables `gone` (D) out of the
    way. `field` is the packed field of all maps (or the floors and free heights of the one map) and the origin of
    this one; `otherwise` is where the hull ends on the
    field with every breakable whole, which is the answer for a bot that is not near a broken one."""
    needs = near(table, m, gone, start)
    return jnp.where(needs, _MOVED(needs, (m, gone, field[1], start, end, height), (table, field[0])), otherwise)


def _flown(m: Any, gone: Any, origin: Any, way: tuple[Any, ...], shared: Any) -> Any:
    table, heights = shared
    start, end, speed, takes_off, height, dt, head = way
    grid = open_patch(table, m, gone, _grid(heights, origin, m), start)
    flight = jumping.fly(grid, start, end, speed, takes_off, height, dt, head=head)
    return jnp.concatenate([flight.position, jnp.stack([flight.speed, flight.landed, flight.floor])])


_FLOWN: Final = for_some(_flown, 0.0)


def fly(  # noqa: PLR0917
    table: Breakables, m: Any, gone: Any, field: tuple[Any, Any], way: tuple[Any, ...], otherwise: jumping.Flight
) -> jumping.Flight:
    """`jumping.fly` for a bot in the air, as `move` does it for one on the ground. `way` holds the arguments of
    `jumping.fly` after the grid, `head` last."""
    needs = near(table, m, gone, way[0])
    found = _FLOWN(needs, (m, gone, field[1], way), (table, field[0]))
    opened = jumping.Flight(found[:3], found[3], found[4], found[5])
    return jax.tree.map(lambda new, old: jnp.where(needs, new, old), opened, otherwise)


def stances(  # noqa: PLR0917
    table: Breakables, m: Any, gone: Any, field: tuple[Any, Any], at: Any, otherwise: Any
) -> Any:
    """`hullfield.body_fits` at `at`, as `move` does it for a move."""
    needs = near(table, m, gone, at)
    return jnp.where(needs, _STANCES(needs, (m, gone, field[1], at), (table, field[0])), otherwise)


@dataclass(frozen=True)
class BreakingField(FieldWithRounds):
    """A hull field with the breakables that reach into it, and with what a bullet meets."""

    breakables: Breakables | None = None
    # The objectives of the map's stages (`places_of`).
    places: tuple[tuple[str, Vec3] | None, ...] = ()


def with_breakables(
    field: HullField, table: Breakables | None, places: tuple[tuple[str, Vec3] | None, ...] = ()
) -> HullField:
    """`field` with its breakables, of a map with the objectives `places` (`places_of`)."""
    if table is None:
        return field
    return BreakingField(**{f.name: getattr(field, f.name) for f in fields(field)}, breakables=table, places=places)


def breakables_in(field: HullField | None) -> Breakables | None:
    return getattr(field, "breakables", None)


__all__ = [
    "BLASTED",
    "BREAK_DB",
    "BREAK_VOLUME",
    "BY_OBJECTIVE",
    "FACTORS",
    "FAR",
    "GRENADE_DAMAGE",
    "ONE_ROUND",
    "STRUCK",
    "SUFFIX",
    "Breakables",
    "BreakageError",
    "BreakingField",
    "Fact",
    "attached",
    "blasted",
    "break_range",
    "breakables_in",
    "breakables_of",
    "breaking_panes",
    "broken",
    "crossed",
    "door_slides",
    "facts_key",
    "facts_of_bsp",
    "facts_of_corpus",
    "fixed_panes",
    "fly",
    "hurt",
    "keep_facts",
    "mesh_digest",
    "move",
    "near",
    "of_field",
    "on_line",
    "open_patch",
    "opened",
    "opening",
    "pane_use",
    "past_boards",
    "read_facts",
    "shot",
    "slid",
    "stacked",
    "stances",
    "struck",
    "table_size",
    "ways_into_walls",
    "with_breakables",
    "with_exported_facts",
    "with_facts",
    "write_facts",
]
