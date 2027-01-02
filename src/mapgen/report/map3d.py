"""The 3D map viewer: the space the simulator plays, drawn in the browser with three.js.

`write_viewer` reads a folder that `mapgen.sim.regions.export_sources` wrote and writes a page (`map3d.html`),
its script, a copy of three.js (MIT licence, header kept in the file) and, for each map, one script file under
`map3d-data/` that registers the map's data; the page adds a map's script when the
map is picked. A script file is used instead of a fetch because a page opened as a
plain file cannot fetch. The map files are derived from game content: write the viewer to a local folder, never
to a published place or into git.

The mesh is the exact collision mesh the rays use. For the browser it is reduced: vertices are merged at
`MERGE_UNITS`, degenerate and repeated faces go, and past `MAX_FACES` only the largest faces stay. Sight is
the ray matrix of the map when it has one, else the nav matrix.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Sequence
from html import escape
from pathlib import Path
from typing import Final, NamedTuple

import numpy as np
import numpy.typing as npt

from mapgen.report import assets
from mapgen.report import copy as texts
from mapgen.report.icons import ICON_LINKS, write_icons
from mapgen.sim.map import MAX_RANGE, SimMap
from mapgen.sim.regions import (
    MAP_SUFFIX,
    MESH_SUFFIX,
    RegionError,
    RegionSource,
    load_drawn_map,
    load_exported_sources,
    region_around,
)

SCHEMA: Final = "map3d/2"
PAGE: Final = "map3d.html"
SCRIPT: Final = "map3d.js"
UI: Final = "ui.js"
THREE: Final = "three.min.js"
DATA_FOLDER: Final = "map3d-data"
MERGE_UNITS: Final = 0.5
MAX_FACES: Final = 400_000
_TEMPLATES: Final = Path(__file__).parent / "templates" / "site"
KINDS: Final = ("walk", "stairs", "drop", "jump", "ladder")


class RegionRequest(NamedTuple):
    """An episode's region to outline: its level (0 or 1), the map and the anchor area id."""

    level: int
    map_name: str
    anchor: int


def parse_region(text: str) -> RegionRequest:
    """Read `[LEVEL:]MAP@ANCHOR` (the level is 0 when left out), the name an episode gives its region."""
    level_text, colon, rest = text.rpartition(":")
    name, at, anchor_text = (rest if colon else text).rpartition("@")
    try:
        level = int(level_text) if colon else 0
        anchor = int(anchor_text)
    except ValueError:
        level, anchor = -1, -1
    if not at or not name or level not in (0, 1) or anchor < 0:
        raise RegionError(f"{text!r} is not a region: write [LEVEL:]MAP@ANCHOR, with LEVEL 0 or 1")
    return RegionRequest(level, name, anchor)


def region_documents(source: RegionSource, requests: Sequence[RegionRequest]) -> list[dict[str, object]]:
    """The regions to outline on one map: level, anchor and the area ids, sorted by level then anchor."""
    found: list[dict[str, object]] = []
    for request in sorted(set(requests)):
        region = region_around(source, request.anchor)
        if region is None:
            raise RegionError(f"{request.map_name}@{request.anchor}: too few areas around the anchor for a region")
        found.append({"level": request.level, "anchor": request.anchor, "area_ids": sorted(region.area_ids)})
    return found


def exported_maps(folder: Path) -> list[str]:
    """The names of the maps `export_sources` wrote into `folder`, sorted."""
    return sorted(p.name.removesuffix(MAP_SUFFIX) for p in folder.glob(f"*{MAP_SUFFIX}"))


def reduce_mesh(
    vertices: npt.NDArray[np.float64], faces: npt.NDArray[np.int64], max_faces: int = MAX_FACES
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.uint32]]:
    """`reduce_marked_mesh` for a mesh with no marked faces."""
    positions, indices, _ = reduce_marked_mesh(vertices, faces, np.zeros(len(faces), np.bool_), max_faces)
    return positions, indices


def reduce_marked_mesh(
    vertices: npt.NDArray[np.float64],
    faces: npt.NDArray[np.int64],
    marks: npt.NDArray[np.bool_],
    max_faces: int = MAX_FACES,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.uint32], npt.NDArray[np.bool_]]:
    """Merge vertices closer than `MERGE_UNITS`, drop degenerate and repeated faces, keep the `max_faces` largest.

    `marks` has one flag per face; the third result is the flag of each kept face. When two faces repeat, the
    first one and its flag stay. The result is a function of the input only, so the same mesh gives the same bytes."""
    if len(faces) == 0:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32), np.zeros(0, np.bool_)
    snapped = np.round(vertices / MERGE_UNITS).astype(np.int64)
    unique, inverse = np.unique(snapped, axis=0, return_inverse=True)
    merged = faces.astype(np.int64)
    merged = inverse.reshape(-1)[merged]
    keep = (merged[:, 0] != merged[:, 1]) & (merged[:, 1] != merged[:, 2]) & (merged[:, 0] != merged[:, 2])
    merged, marks = merged[keep], marks[keep]
    if len(merged):  # a repeated face has the same vertices in any order; keep the first, with its winding
        _, first = np.unique(np.sort(merged, axis=1), axis=0, return_index=True)
        merged, marks = merged[np.sort(first)], marks[np.sort(first)]
    points = unique.astype(np.float64) * MERGE_UNITS
    a, b, c = (points[merged[:, i]] for i in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    merged, marks = merged[area > 0], marks[area > 0]
    area = area[area > 0]
    if len(merged) > max_faces:
        order = np.lexsort((np.arange(len(merged)), -area))[:max_faces]
        merged, marks = merged[np.sort(order)], marks[np.sort(order)]
    used, remap = np.unique(merged, return_inverse=True)
    return points[used].astype(np.float32), remap.reshape(-1, 3).astype(np.uint32), marks


def _b64(array: npt.NDArray[np.generic]) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def map_document(
    sim: SimMap,
    vertices: npt.NDArray[np.float64],
    faces: npt.NDArray[np.int64],
    prop_faces: npt.NDArray[np.bool_] | None = None,
    regions: Sequence[dict[str, object]] = (),
) -> dict[str, object]:
    """The data of one map for the page. Numbers are plain JSON or little-endian arrays in base64.

    `indices` holds the faces of the world and `prop_indices` those that come from static props; both index
    `positions`."""
    marks = np.zeros(len(faces), np.bool_) if prop_faces is None else prop_faces
    positions, indices, kept = reduce_marked_mesh(vertices, faces, marks)
    index = {a.id: i for i, a in enumerate(sim.areas)}
    matrix = sim.ray_visibility if sim.ray_visibility is not None else sim.visibility
    edges = sorted(
        {(index[e.source], index[e.target], e.kind) for e in sim.edges if e.source in index and e.target in index}
    )
    return {
        "schema": SCHEMA,
        "map": sim.map_name,
        "sight_source": "ray" if sim.ray_visibility is not None else "nav",
        "positions": _b64(positions.astype("<f4")),
        "indices": _b64(indices[~kept].astype("<u4")),
        "prop_indices": _b64(indices[kept].astype("<u4")),
        "areas": [
            {"id": a.id, "center": [float(v) for v in a.center], "corners": [[float(v) for v in c] for c in a.corners]}
            for a in sim.areas
        ],
        "max_range": MAX_RANGE,
        "eye_heights": [float(h) for h in sim.eye_heights],
        "edges": [list(e) for e in edges],
        "regions": list(regions),
        "sight_row_bytes": int(matrix.shape[1]) if matrix.ndim == 2 else 0,
        "sight": _b64(matrix.astype(np.uint8)),
    }


def _data_script(document: dict[str, object]) -> str:
    body = json.dumps(document, sort_keys=True, separators=(",", ":"))
    return f"MAP3D.register({json.dumps(document['map'])},{body});\n"


def page_html(maps: Sequence[str], dashboard: bool = False) -> str:
    words, layer = texts.MAP3D, texts.MAP3D_LAYERS
    options = "".join(f'<option value="{escape(m, quote=True)}">{escape(m)}</option>' for m in maps)
    kinds = "".join(f'<label><input type="checkbox" data-kind="{k}" checked> {k}</label> ' for k in KINDS)
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{words["title"]}</title>'
        f"{ICON_LINKS}{assets.THEME_SCRIPT}"
        '<link rel="stylesheet" href="site.css">'
        "<style>html,body{height:100%}body{display:flex;flex-direction:column;margin:0}"
        "#view{position:relative;flex:1 1 0;min-height:200px;width:100%;background:#14161a}"
        "#view canvas{width:100%;height:100%;display:block}"
        "#eye-hud{position:absolute;inset:0;pointer-events:none;color:#fff;font-size:.8rem}"
        "#eye-hud [hidden]{display:none}"
        "#eye-hud[hidden]{display:none}#eye-circle,#eye-cross{position:absolute;left:50%;top:50%;"
        "transform:translate(-50%,-50%)}#eye-circle{border:2px solid #19e6ff;border-radius:50%;"
        "box-shadow:0 0 0 1px black}"
        "#eye-cross{--cross:#fff;width:34px;height:34px;"
        "background:linear-gradient(var(--cross),var(--cross)) 0 50%/11px 2px no-repeat,"
        "linear-gradient(var(--cross),var(--cross)) 100% 50%/11px 2px no-repeat,"
        "linear-gradient(var(--cross),var(--cross)) 50% 0/2px 11px no-repeat,"
        "linear-gradient(var(--cross),var(--cross)) 50% 100%/2px 11px no-repeat;"
        "filter:drop-shadow(0 0 1px black)}#eye-cross.firing{--cross:#ffd60a}"
        "#eye-panel{position:absolute;right:.7rem;bottom:.7rem;padding:.4rem .7rem;border-right:5px solid #ff3b3b;"
        "background:rgba(10,12,16,.8);text-align:right;line-height:1.45}#eye-panel.attacker{border-color:#2f8cff}"
        "#eye-who{font-size:1.05rem;font-weight:700}"
        ".bar{padding:.25rem .6rem;display:flex;gap:.25rem .5rem;flex-wrap:wrap;align-items:center;font-size:.8rem;"
        "white-space:nowrap}"
        "#cut-height{width:70px}.embedded #back,.embedded .switcher,.embedded #focus-region{display:none}"
        ".embedded .bar select{max-width:7rem}"
        ".bar "
        "select{font:600 .75rem var(--f-body);color:var(--ink);background:var(--panel-2);border:1px solid var(--line);"
        "border-radius:6px;padding:.2rem .3rem}.bar button,.bar summary{font-size:.75rem}"
        ".bar label{display:inline-flex;gap:.3rem;align-items:center}.bar [hidden]{display:none}.bar "
        ".btn{padding:.2rem .55rem;line-height:1.2;min-height:1.7rem}"
        "#layers{position:relative}#layers summary{list-style:none}#layers summary::after{content:'▾'}"
        "#layers .menu{position:absolute;z-index:30;top:1.6rem;left:0;display:grid;gap:.25rem;padding:.5rem .7rem;"
        "background:var(--panel,#fff);border:1px solid var(--line,gray);border-radius:6px;white-space:nowrap}"
        "#layers .menu{box-sizing:border-box;max-width:calc(100vw - 1.5rem)}#layers .menu>span{white-space:normal}"
        "#info{padding:.15rem .6rem;font-size:.8rem;min-height:1.2rem;white-space:nowrap;overflow:hidden;"
        "text-overflow:ellipsis}</style></head><body>"
        '<script>if(window.parent!==window)document.documentElement.className="embedded"</script>'
        f'<div class="bar" id="help" title="{words["help"]}">'
        + (f'<a id="back" href="index.html">{words["back"]}</a> ' if dashboard else "")
        + f'<label>{words["map"]} <select id="pick-map">'
        f"{options}</select></label>"
        f'<details id="layers"><summary class="btn">{words["layers"]}</summary><div class="menu">'
        f'<label><input type="checkbox" id="show-mesh" checked> {layer["show-mesh"]}</label>'
        f'<label><input type="checkbox" id="show-props" checked> {layer["show-props"]}</label>'
        f'<label><input type="checkbox" id="show-areas" checked> {layer["show-areas"]}</label>'
        f'<label><input type="checkbox" id="show-regions" checked> {layer["show-regions"]}</label>'
        f'<label><input type="checkbox" id="show-path-route" checked> {layer["show-path-route"]}</label>'
        f'<label><input type="checkbox" id="show-path-bot" checked> {layer["show-path-bot"]}</label>'
        f'<label><input type="checkbox" id="show-path-target" checked> {layer["show-path-target"]}</label>'
        f'<label><input type="checkbox" id="areas-on-top"> {layer["areas-on-top"]}</label>'
        f'<label><input type="checkbox" id="hide-outside"> {layer["hide-outside"]}</label>'
        f'<label hidden><input type="checkbox" id="hide-dead"> {layer["hide-dead"]}</label>'
        f'<label hidden title="{escape(texts.MAP3D_CONE_HINT)}">'
        f'<input type="checkbox" id="show-cone"> {layer["show-cone"]}</label>'
        f'<label hidden><input type="checkbox" id="sight-debug"> {layer["sight-debug"]}</label>'
        f"<span>{words['connections']} {kinds}</span></div></details>"
        f'<label><input type="checkbox" id="cut-on" checked> {words["cut"]}</label>'
        f'<label hidden title="{words["auto_hint"]}"><input type="checkbox" id="cut-auto" checked> '
        f"{words['auto']}</label>"
        '<label><input type="range" id="cut-height" min="0" max="1" step="1" value="1"> '
        '<span id="cut-value">0</span></label>'
        f'<button id="focus-region" class="btn" type="button" title="{words["focus_hint"]}">{words["focus"]}</button>'
        f'<button id="reset-view" class="btn" type="button">{words["reset"]}</button>'
        f'<span title="{words["help_hint"]}">?</span></div>'
        '<div id="view"></div><div id="info" aria-live="polite"></div>'
        f'{texts.block("map3d")}<script src="{THREE}"></script><script src="{UI}"></script><script '
        f'src="{SCRIPT}"></script></body></html>'
    )


def map_script(export_dir: Path, name: str, requests: Sequence[RegionRequest] = (), allow_stale: bool = False) -> str:
    """The data file of one map of an export. Only an outlined region needs the map as the sampler reads it."""
    regions: list[dict[str, object]] = []
    if requests:
        source = load_exported_sources(export_dir, [name], allow_stale=allow_stale)[name]
        sim, mesh = source.sim, source.mesh
        regions = region_documents(source, requests)
    else:
        sim, mesh = load_drawn_map(export_dir, name, allow_stale=allow_stale)
    assert mesh is not None  # exported maps always carry a mesh
    return _data_script(map_document(sim, mesh.vertices, mesh.faces, mesh.prop_faces, regions))


def viewer_maps(export_dir: Path) -> list[str]:
    """The maps of an export the viewer can draw; a folder with none, or a map with no mesh, is an error."""
    names = exported_maps(export_dir)
    if not names:
        raise RegionError(f"{export_dir}: no exported maps ({MAP_SUFFIX} files)")
    if missing := [n for n in names if not (export_dir / f"{n}{MESH_SUFFIX}").is_file()]:
        raise RegionError(f"{export_dir}: {', '.join(missing)} missing from the exported region files")
    return names


def write_page(names: Sequence[str], out: Path, dashboard: bool = False) -> list[Path]:
    """Write the viewer without the data of its maps; return the files written."""
    (out / DATA_FOLDER).mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for asset in (THREE, UI, SCRIPT, "site.css"):
        (out / asset).write_text((_TEMPLATES / asset).read_text(encoding="utf-8"), encoding="utf-8")
        written.append(out / asset)
    written.extend(write_icons(out))
    (out / PAGE).write_text(assets.stamp(page_html(names, dashboard)), encoding="utf-8")
    written.append(out / PAGE)
    return written


def write_viewer(
    export_dir: Path,
    out: Path,
    regions: Sequence[RegionRequest] = (),
    dashboard: bool = False,
    allow_stale: bool = False,
) -> list[Path]:
    """Write the viewer for every exported map of `export_dir` into `out`; return the files written, sorted.

    Each of `regions` is outlined, with its anchor, on its map. A region of a map that was not exported is an error.
    `dashboard` adds a link back to the dashboard page `index.html` beside it.
    `allow_stale` draws an export that other code wrote too."""
    names = viewer_maps(export_dir)
    unknown = sorted({r.map_name for r in regions} - set(names))
    if unknown:
        raise RegionError(f"{export_dir}: no exported map {', '.join(unknown)} for the regions asked")
    written = write_page(names, out, dashboard)
    for name in names:
        path = out / DATA_FOLDER / f"{name}.js"
        wanted = [r for r in regions if r.map_name == name]
        path.write_text(map_script(export_dir, name, wanted, allow_stale), encoding="utf-8")
        written.append(path)
    return sorted(written)
