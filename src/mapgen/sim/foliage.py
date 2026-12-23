"""What hides a player from the game's own bots and stops nothing else: plants, and brushes that block only a view.

Both are a static read of the game's server library (`CINSBotVision::IsLineOfSightClear` and the trace filter
`INSVisionTraceFilterIgnorePlayers`):

- **Plants** (`ins_foliage`): a bot looks through them at a place nearer than `BOT_RANGE` to where it stands. From that
  range on (the default of `bot_vis_foliage_threshold`), a plant on the line hides the place. Players, bullets and
  grenades pass a plant at every range (`CINSFoliage::ShouldCollide`).
- **View brushes** (the contents bit 0x40): they stop a bot's look at every range, and nothing else. People see
  through them: they are not drawn.

Our bots look into plants as they look into smoke, by the depth of the line in them (`mapgen.sim.concealment`), and view
brushes do nothing to them.

A plant is a ball that covers as much from the side as its physics model (a wide and flat plant is up to
`MOST_BALLS`), a view brush its planes. The map export has neither. They are in a file of their own beside it
(`SUFFIX`, written by scripts/sim/export-foliage.py), bound to the map by the digest of its BSP. `attach` gives them
to a map's collision mesh, `in_field` puts those near a hull field into its sight field, and the match simulator hands
them to `mapgen.sim.sight`."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from scipy.spatial import ConvexHull
from srctools.bsp import BSP, StaticProp
from srctools.const import BSPContents
from srctools.math import Angle, Vec

from mapgen.geometry.collision import (
    BLOCKING_CONTENTS,
    BrushPlanes,
    CollisionMesh,
    collision_brushes,
    mesh_from_brushes,
    open_bsp,
    place_prop,
    sky_areas,
)
from mapgen.geometry.phy import ConvexPiece, read_phy
from mapgen.sim.concealment import depth_through

if TYPE_CHECKING:
    from mapgen.sim.hullfield import HullField

logger = logging.getLogger(__name__)

# From this range on (units, from where the bot stands to the place it looks at) a plant hides a place from the game's
# bots: the default of `bot_vis_foliage_threshold`. At exactly this range it hides.
BOT_RANGE: Final = 250.0
# The file of a map's plants and view brushes, beside its export.
SUFFIX: Final = ".simfoliage.json"
_VERSION: Final = 1
PLANT_CLASSES: Final = frozenset({"ins_foliage", "prop_foliage"})
VIEW_CONTENTS: Final = BSPContents(0x40)
# The most balls of one plant.
MOST_BALLS: Final = 4
# Points along the longest side of a plant when its volume is measured.
_SAMPLES: Final = 24
# Cells along the longest side of a view when an area is measured.
_CELLS: Final = 100
# The sizes a table is padded to, so that regions with about as many plants share the compiled step.
_BUCKETS: Final = (16, 64, 256, 512, 1024, 2048, 4096)
_FAR: Final = 1e9


class FoliageError(ValueError):
    """A file of plants that does not fit its map."""


@dataclass(frozen=True)
class Foliage:
    """The plants of a map as `balls` (N x 5: x, y, z, radius, density), and its view brushes: brush b holds the
    points x with `normals[b] @ x <= dists[b]` (B x P x 3 and B x P; a row of zeros and inf is no plane), inside the box
    `low[b]` to `high[b]` (B x 3 each)."""

    balls: npt.NDArray[np.float32]
    normals: npt.NDArray[np.float32]
    dists: npt.NDArray[np.float32]
    low: npt.NDArray[np.float32]
    high: npt.NDArray[np.float32]


class Veils(NamedTuple):
    """The `Foliage` near a world as the step reads it. A padded ball has density 0, a padded brush holds no point."""

    balls: Any
    normals: Any
    dists: Any


def foliage_of(balls: npt.ArrayLike = (), brushes: Sequence[BrushPlanes] = ()) -> Foliage:
    """The table of these balls (x, y, z, radius, density) and view brushes."""
    most = max((len(b.dists) for b in brushes), default=1)
    normals = np.zeros((len(brushes), most, 3), np.float32)
    dists = np.full((len(brushes), most), np.inf, np.float32)
    low, high = np.zeros((len(brushes), 3), np.float32), np.zeros((len(brushes), 3), np.float32)
    for i, brush in enumerate(brushes):
        normals[i, : len(brush.dists)], dists[i, : len(brush.dists)] = brush.normals, brush.dists
        corners = mesh_from_brushes([replace(brush, drawn=np.ones(len(brush.dists), np.bool_))]).vertices
        low[i], high[i] = corners.min(axis=0), corners.max(axis=0)
    return Foliage(np.asarray(balls, np.float32).reshape(-1, 5), normals, dists, low, high)


# -- from the map file ------------------------------------------------


class Shape(NamedTuple):
    """The solid of a plant: points (N x 3, in the model's axes) that fill it, the volume that each stands for, the area
    that it covers seen along x plus the area seen along y, and the middle (x, y, z) of these views. Thin leaves cover
    much and fill little, so the points say little about where a line meets them."""

    points: Any
    volume: float
    area: float
    middle: Any


def shape_of(pieces: Sequence[ConvexPiece]) -> Shape:
    """The shape of a plant of these convex pieces."""
    corners = np.concatenate([p.points[np.unique(p.triangles)] for p in pieces])
    low, high = corners.min(axis=0), corners.max(axis=0)
    step = float((high - low).max()) / _SAMPLES
    ends = list(zip(low, high, strict=True))
    axes = [np.arange(a + step / 2, b, step) if b - a > step else np.array([(a + b) / 2]) for a, b in ends]
    points = np.array(np.meshgrid(*axes, indexing="ij"), np.float64).reshape(3, -1).T
    inside = np.zeros(len(points), np.bool_)
    for piece in pieces:
        tri = piece.points[piece.triangles]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        inside |= (points @ normals.T <= (normals * tri[:, 0]).sum(axis=1) + 1e-6).all(axis=1)
    along_y, along_x = (_side(pieces, side) for side in (0, 1))
    area = along_y[0] + along_x[0]
    height = (along_y[0] * along_y[1][1] + along_x[0] * along_x[1][1]) / area
    return Shape(points[inside], step**3, area, np.array([along_y[1][0], along_x[1][0], height]))


def _view(low: npt.NDArray[np.float64], high: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], float]:
    """The middles of small cells from `low` to `high` (2 each), and the area of a cell."""
    fine = float((high - low).max()) / _CELLS
    axes = [np.arange(float(a) + fine / 2, float(b), fine) for a, b in zip(low, high, strict=True)]
    return np.array(np.meshgrid(*axes, indexing="ij"), np.float64).reshape(2, -1).T, fine**2


def _side(pieces: Sequence[ConvexPiece], side: int) -> tuple[float, npt.NDArray[np.float64]]:
    """The area that the pieces cover together, seen along the other horizontal axis than `side` (0 for x, 1 for y), and
    the middle of that area (its place on `side` and its height)."""
    flats = [p.points[np.unique(p.triangles)][:, [side, 2]] for p in pieces]
    corners = np.concatenate(flats)
    cells, area = _view(corners.min(axis=0), corners.max(axis=0))
    covered = np.zeros(len(cells), np.bool_)
    for flat in flats:
        planes = ConvexHull(flat).equations
        covered |= (cells @ planes[:, :2].T + planes[:, 2] <= 0.0).all(axis=1)
    return float(covered.sum()) * area, cells[covered].mean(axis=0)


def fitted_balls(shape: Shape, count: int | None = None) -> npt.NDArray[np.float64]:
    """The balls (x, y, z, radius, density) that stand for a plant: at most `count`, by default one for each time that
    its height fits into its width. Its points in groups round their own middles give a ball for each. From the side the
    balls together cover as much as the plant, so as many lines meet them, and the density keeps the mean depth of a
    line."""
    pts, volume = np.asarray(shape.points, np.float64).reshape(-1, 3), shape.volume
    if len(pts) == 0:
        return np.zeros((0, 5))
    if count is None:
        size = np.ptp(pts, axis=0)
        count = int(np.clip(size[:2].max() // max(float(size[2]), 1.0), 1, MOST_BALLS))
    middles = [pts[np.argmax(((pts - pts.mean(axis=0)) ** 2).sum(axis=1))]]
    while len(middles) < min(count, len(pts)):
        away = np.min([((pts - m) ** 2).sum(axis=1) for m in middles], axis=0)
        middles.append(pts[np.argmax(away)])
    at = np.array(middles)
    for _ in range(20):
        group = ((pts[:, None] - at[None]) ** 2).sum(axis=-1).argmin(axis=1)
        at = np.array([pts[group == k].mean(axis=0) if (group == k).any() else at[k] for k in range(len(at))])
    group = ((pts[:, None] - at[None]) ** 2).sum(axis=-1).argmin(axis=1)
    sizes = np.bincount(group, minlength=len(at)) * volume
    at, sizes = at[sizes > 0], sizes[sizes > 0]
    radii = np.cbrt(3.0 * sizes / (4.0 * np.pi))
    # Without overlap the balls would cover twice pi times the sum of their squares, seen from two sides.
    radii = radii * np.sqrt(shape.area / (2.0 * np.pi * (radii**2).sum()))
    at = at + np.asarray(shape.middle) - np.average(at, axis=0, weights=radii**2)
    radii = radii * _side_scale(at, radii, shape.area)
    density = float(sizes.sum() / (4.0 / 3.0 * np.pi * radii**3).sum())
    return np.column_stack([at, radii, np.full(len(at), density)])


def _side_scale(at: npt.NDArray[np.float64], radii: npt.NDArray[np.float64], area: float) -> float:
    """The factor for `radii` with which the balls at `at` cover `area`, seen along x and along y together."""
    least, most = 0.5, 2.0
    views = []
    for side in (0, 1):
        flat, reach = at[:, [side, 2]], most * radii[:, None]
        cells, cell = _view((flat - reach).min(axis=0), (flat + reach).max(axis=0))
        views.append((((cells[:, None] - flat[None]) ** 2).sum(axis=-1), cell))
    for _ in range(25):
        scale = (least + most) / 2
        covered = sum(float((away <= (scale * radii) ** 2).any(axis=1).sum()) * cell for away, cell in views)
        least, most = (least, scale) if covered > area else (scale, most)
    return (least + most) / 2


def _number(text: str, default: float) -> float:
    try:
        value = float(text)
    except ValueError:
        return default
    return value if np.isfinite(value) and value > 0 else default


def read_foliage(
    bsp_path: Path, models_root: Path | None, shapes: Mapping[str, Shape] | None = None
) -> tuple[Foliage, dict[str, int]]:
    """The plants and view brushes of a compiled map, and how many plants of each model have no known shape and are left
    out. A shape is the model's `.phy` under `models_root`, else its entry in `shapes`."""
    bsp: BSP = open_bsp(bsp_path)
    sky = sky_areas(bsp)
    known: dict[str, npt.NDArray[np.float64]] = {}
    missing: dict[str, int] = {}
    balls = []
    for entity in bsp.ents.entities:
        if entity["classname", ""].lower() not in PLANT_CLASSES:
            continue
        origin = Vec.from_str(entity["origin", "0 0 0"])
        if sky.holds_point(origin):
            continue
        model = entity["model", ""].replace("\\", "/").lower()
        if model not in known:
            known[model] = _model_balls(model, models_root, shapes or {})
        fit = known[model]
        if len(fit) == 0:
            missing[model] = missing.get(model, 0) + 1
            continue
        scale = _number(entity["modelscale", "1"], 1.0)
        prop = StaticProp(model, origin, Angle.from_str(entity["angles", "0 0 0"]), scaling=scale)
        at = place_prop(prop, fit[:, :3])
        balls.append(np.column_stack([at, fit[:, 3] * scale, fit[:, 4]]))
    brushes = list(collision_brushes(bsp, VIEW_CONTENTS, BLOCKING_CONTENTS))
    return foliage_of(np.concatenate(balls) if balls else (), brushes), missing


def _model_balls(model: str, models_root: Path | None, shapes: Mapping[str, Shape]) -> npt.NDArray[np.float64]:
    path = None if models_root is None or ".." in Path(model).parts else (models_root / model).with_suffix(".phy")
    if path is not None and path.is_file():
        return fitted_balls(shape_of(read_phy(path.read_bytes())))
    return fitted_balls(shapes[model]) if model in shapes else np.zeros((0, 5))


# -- the file beside an export -----------------------------------------


def bsp_digest(bsp_path: Path) -> str:
    return hashlib.sha256(bsp_path.read_bytes()).hexdigest()


def write_foliage(foliage: Foliage, digest: str, out: Path) -> None:
    """Write `foliage` of the map whose BSP has this `digest`."""
    planes = np.concatenate([foliage.normals, foliage.dists[..., None]], axis=-1)
    brushes = [
        {
            "planes": planes[i][np.isfinite(foliage.dists[i])].tolist(),
            "low": foliage.low[i].tolist(),
            "high": foliage.high[i].tolist(),
        }
        for i in range(len(planes))
    ]
    doc = {"version": _VERSION, "bsp_sha256": digest, "balls": foliage.balls.round(3).tolist(), "brushes": brushes}
    out.write_text(json.dumps(doc) + "\n")


def load_foliage(path: Path, digest: str) -> Foliage:
    """The table in the file `path`, refused when it is of another map than the one whose BSP has this `digest`."""
    doc = json.loads(path.read_text())
    if doc.get("version") != _VERSION or doc.get("bsp_sha256") != digest:
        raise FoliageError(f"{path}: made for another map file; build it again with scripts/sim/export-foliage.py")
    brushes = doc["brushes"]
    most = max((len(b["planes"]) for b in brushes), default=1)
    planes = np.tile(np.array([0.0, 0.0, 0.0, np.inf], np.float32), (len(brushes), most, 1))
    for i, brush in enumerate(brushes):
        planes[i, : len(brush["planes"])] = brush["planes"]
    low, high = (np.array([b[k] for b in brushes], np.float32).reshape(-1, 3) for k in ("low", "high"))
    return Foliage(np.array(doc["balls"], np.float32).reshape(-1, 5), planes[..., :3], planes[..., 3], low, high)


@functools.cache
def _warn_missing(path: Path) -> None:
    logger.warning("%s: missing, so no plant hides anybody on this map; scripts/sim/export-foliage.py writes it", path)


# The plants of each mesh that has them.
_KNOWN: weakref.WeakKeyDictionary[CollisionMesh, Foliage] = weakref.WeakKeyDictionary()


def attach(mesh: CollisionMesh | None, foliage: Foliage) -> None:
    """From now on worlds built from `mesh` have these plants and view brushes."""
    if mesh is not None:
        _KNOWN[mesh] = foliage


def carry(mesh: CollisionMesh, to: CollisionMesh) -> None:
    """Give `to` the plants of `mesh`, of which it is another version."""
    if mesh in _KNOWN:
        _KNOWN[to] = _KNOWN[mesh]


def attach_exported(meshes: Mapping[str, CollisionMesh | None], folder: Path) -> None:
    """Give the meshes of an export (by map name) what the files beside them hold. A map without that file
    plays without, and a line in the log says so."""
    for name, mesh in meshes.items():
        if mesh is None or mesh in _KNOWN:
            continue
        path = folder / f"{name}{SUFFIX}"
        if not path.is_file():
            _warn_missing(path)
            continue
        source = json.loads((folder / f"{name}.simmap.simsrc.json").read_text())
        attach(mesh, load_foliage(path, source["bsp_sha256"]))


def attach_compiled(meshes: Mapping[str, CollisionMesh | None], bsps: Mapping[str, Path], models: Path | None) -> None:
    """Give the meshes of compiled maps (by name) what their map files hold."""
    for name, mesh in meshes.items():
        if mesh is None or mesh in _KNOWN:
            continue
        foliage, missing = read_foliage(bsps[name], models)
        if missing:
            logger.warning("%s: plants without a known shape hide nobody: %s", name, missing)
        attach(mesh, foliage)


# -- in a world ---------------------------------------------------------


def key_of(mesh: CollisionMesh) -> int | None:
    """What sets the plants of `mesh` apart from those of an equal mesh, for the key of a cache."""
    known = _KNOWN.get(mesh)
    return None if known is None else id(known)


def _padded(rows: int) -> int:
    return next(size for size in (0, *_BUCKETS) if size >= rows)


def cut(foliage: Foliage, box: npt.ArrayLike) -> Veils | None:
    """What of `foliage` reaches into `box` (min x, min y, max x, max y); None when nothing does."""
    x0, y0, x1, y1 = np.asarray(box, np.float64)
    at, radius = foliage.balls[:, :2], foliage.balls[:, 3:4]
    balls = foliage.balls[((at + radius >= [x0, y0]) & (at - radius <= [x1, y1])).all(axis=1)]
    near = ((foliage.high[:, :2] >= [x0, y0]) & (foliage.low[:, :2] <= [x1, y1])).all(axis=1)
    if not len(balls) and not near.any():
        return None
    held = np.zeros((_padded(len(balls)), 5), np.float32)
    held[:, 3] = 1.0
    held[: len(balls)] = balls
    # A padded brush has planes at -1 without a normal, so it holds no point. A padded plane at `_FAR` cuts nothing.
    count = _padded(int(near.sum()))
    planes = -(-foliage.dists.shape[1] // 8) * 8
    normals = np.zeros((count, planes, 3), np.float32)
    dists = np.full((count, planes), _FAR, np.float32)
    dists[near.sum() :] = -1.0
    some = foliage.dists[near]
    normals[: len(some), : some.shape[1]], dists[: len(some), : some.shape[1]] = (
        foliage.normals[near],
        np.minimum(some, _FAR),
    )
    return Veils(held, normals, dists)


def in_field(field: HullField, mesh: CollisionMesh, box: npt.ArrayLike) -> HullField:
    """`field` over `box`, with the plants and view brushes of `mesh` that reach into it in its sight field."""
    known = _KNOWN.get(mesh)
    veils = None if known is None else cut(known, box)
    if veils is None or field.sight is None:
        return field
    return replace(field, sight=replace(field.sight, veils=veils))


def veils_of(field: HullField | None) -> Veils | None:
    """The plants and view brushes of a hull field, on the device."""
    veils = None if field is None or field.sight is None else field.sight.veils
    return None if veils is None else Veils(*(jnp.asarray(x) for x in veils))


def depth_in(veils: Veils, eyes: Any, targets: Any) -> Any:
    """P x C: how deep the line from each eye (P x 3) to each target (C x 3) runs through plants."""
    balls = veils.balls
    return depth_through(jnp, eyes, targets, centers=balls[:, :3], radii=balls[:, 3], density=balls[:, 4])


def _through_brush(veils: Veils, eyes: Any, targets: Any) -> jax.Array:
    """P x C: whether the line from each eye to each target meets a view brush."""
    start = jnp.einsum("bnk,pk->pbn", veils.normals, eyes) - veils.dists
    end = jnp.einsum("bnk,ck->cbn", veils.normals, targets) - veils.dists
    a, b = start[:, None], end[None]
    change = b - a
    at = -a / jnp.where(change == 0.0, 1.0, change)
    enters = jnp.where(change < 0.0, at, 0.0).max(axis=-1)
    leaves = jnp.where(change > 0.0, at, 1.0).min(axis=-1)
    outside = ((a > 0.0) & (b > 0.0)).any(axis=-1)
    return (~outside & (jnp.maximum(enters, 0.0) < jnp.minimum(leaves, 1.0))).any(axis=-1)


def hides_from_stock(veils: Veils, feet: Any, eyes: Any, targets: Any, depth: Any) -> jax.Array:
    """P x C: whether a plant or a view brush hides each target from one of the game's bots that stands at `feet`
    (P x 3) and looks from `eyes` (P x 3). `depth` is `depth_in` of the same eyes and targets."""
    away = ((targets[None] - feet[:, None]) ** 2).sum(-1)
    hidden: jax.Array = (depth > 0.0) & (away >= BOT_RANGE**2) | _through_brush(veils, eyes, targets)
    return hidden


__all__ = [
    "BOT_RANGE",
    "MOST_BALLS",
    "SUFFIX",
    "Foliage",
    "FoliageError",
    "Shape",
    "Veils",
    "attach",
    "attach_compiled",
    "attach_exported",
    "bsp_digest",
    "carry",
    "cut",
    "depth_in",
    "fitted_balls",
    "foliage_of",
    "hides_from_stock",
    "in_field",
    "key_of",
    "load_foliage",
    "read_foliage",
    "shape_of",
    "veils_of",
    "write_foliage",
]
