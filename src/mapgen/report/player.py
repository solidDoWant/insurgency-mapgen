"""The replay player of the training dashboard: `player.html` and `player.js`.

The page draws the exam rounds of `replays/step-N.json` top-down on a canvas: the bot, its target, its route,
its aim line and the hits. It has play and pause, a scrub bar, a speed, frame stepping and an episode picker,
and it shows the episode's score next to the player. Compare mode plays two checkpoints on the same episode
side by side with one clock. Click a bot, or pick it in the list, to open the inspector: the fields that the
curriculum stage declares, from the re-simulated `step-N.episode-K.full.json`, and a timeline strip with the
episode's events as marks that jump to their frame.

All data is read from the run folder and embedded in the page as JSON, so the static page needs no fetch. A
file is read only when its real path is inside `replays/` of the run folder. Every text is escaped here when
the JSON is embedded and written with `textContent` by the script. The server (`mapgen.report.live`) adds
`/api/resim`, which builds an episode that has no `.full.json` yet.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from html import escape
from pathlib import Path
from typing import Any, Final

from mapgen.model.exposure import CROUCH_EYE_HEIGHT
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.report import assets
from mapgen.report import copy as texts
from mapgen.report.episode_schema import (
    CORE_FIELDS,
    CORE_LEGACY_FIELDS,
    CORE_UTILITY_FIELDS,
    EVENT_TYPES,
    EpisodeSchemaError,
    validate_full,
    validate_light,
)
from mapgen.sim.curriculum import CURRICULUM, INSPECTOR_FIELDS

PAGE: Final = "player.html"
SCRIPT: Final = "player.js"
# The script tags of the page.
SCRIPTS: Final = '<script src="site.js"></script><script src="ui.js"></script><script src="player.js"></script>'
DATA_SCHEMA: Final = "player/1"
REPLAY_DIR: Final = "replays"
MAX_BYTES: Final = 64 * 1024 * 1024
_STEP_FILE: Final = re.compile(r"step-(\d{8})\.json$")
GROUPS: Final = ("state", "level 2", "level 1", "level 0", "why", "other")
# How high a player's eye is above the floor, by stance, in Hammer units (the 3D view draws the eye here).
EYE_HEIGHTS: Final = {"stand": EYE_HEIGHT, "crouch": CROUCH_EYE_HEIGHT, "prone": 16.0}
GOAL_RADIUS: Final = 40.0  # Hammer units: the bot has reached the goal when it ends this close to the end of its route
# The three path layers: (key, colour stops). Each layer runs dark at the first frame to bright at the last,
# through two hues, and the three hue pairs differ, so the layers stay apart from each other and from the map.
PATH_LAYERS: Final = (
    ("route", ("#2a0a6e", "#c2189a", "#ffd60a")),
    ("bot", ("#5a0a0a", "#ff7a00", "#fff2a8")),
    ("target", ("#06384a", "#18b57a", "#d4ff3a")),
)
RAMP_STEPS: Final = 32


def path_ramp(stops: tuple[str, ...]) -> list[str]:
    """`RAMP_STEPS` colours (`#rrggbb`) running evenly through the colour `stops`, first to last."""
    rgb = [tuple(int(stop[i : i + 2], 16) for i in (1, 3, 5)) for stop in stops]
    out = []
    for step in range(RAMP_STEPS):
        pos = (len(rgb) - 1) * step / (RAMP_STEPS - 1)
        lo = min(int(pos), len(rgb) - 2)
        frac = pos - lo
        mixed = [round(rgb[lo][c] + (rgb[lo + 1][c] - rgb[lo][c]) * frac) for c in range(3)]
        out.append("#{:02x}{:02x}{:02x}".format(*mixed))
    return out


# The legend swatch class of each path layer, so its swatch shows the layer's ramp.
SWATCH_LAYER: Final = {"path": "bot", "route": "route", "tpath": "target"}


# The legend marks of the two-bot replays: a replay that holds every player draws none of them.
OLD_ONLY_MARKS: Final = frozenset({"path", "route", "start", "goal", "outside", "outline", "wall", "drop"})
# The legend marks that only mean something when the episode has a target.
TARGET_MARKS: Final = frozenset({"tpath", "aim", "target", "hit", "height"})


def _needs_target(css: str) -> str:
    """The attribute that lets the page hide a legend mark while no shown episode has a target."""
    return " data-needs-target" if css in TARGET_MARKS else ""


def _old_only(css: str) -> str:
    """The attribute that lets the page hide a legend mark while the replays on show hold every player."""
    return " data-old-only" if css in OLD_ONLY_MARKS else ""


def _ramp_style(css: str) -> str:
    """The `style` attribute that paints a path swatch with its layer's colour stops, or nothing for other marks."""
    key = SWATCH_LAYER.get(css)
    if key is None:
        return ""
    stops = next(stops for k, stops in PATH_LAYERS if k == key)
    return f' style="background: linear-gradient(90deg, {", ".join(stops)})"'


TEAM_COLOURS: Final = {"attack": "#2f8cff", "defend": "#ff3b3b"}
# The swatch of each legend mark of a replay that holds every player.
PLAYER_LEGEND_COLOURS: Final = {
    "attacker": TEAM_COLOURS["attack"],
    "defender": TEAM_COLOURS["defend"],
    "model": "#ffffff",
    "stance": "#777777",
    "lean": "#e8e8e8",
    "picked": "#19e6ff",
    "yellow": "#ffd60a",
    "paths": "#00e0e0",
    "shot": "#fff36b",
    "hit": "#ff9d00",
    "marks": "#c9d1d9",
    "objective": "#ffd60a",
    "ordnance": "#ff595e",
    "pickup": "#00d4aa",
}


def _series(value: Any, length: int) -> list[float] | None:
    if not isinstance(value, list) or len(value) != length or not all(_is_num(v) for v in value):
        return None
    return value


PLAYER_OPTIONAL_SERIES: Final = (
    "lean", "health", "clip", "reserve", "clip_size", "weapon", "speed", "reload_kind", "reload_timer",
    "directive_utility_kind",
)  # fmt: skip


def _player(value: Any, length: int) -> dict[str, Any] | None:
    """One player of the `players` block of an episode, or None when it is malformed."""
    if not isinstance(value, dict) or not isinstance(value.get("model"), bool) or not _is_num(value.get("team")):
        return None
    track = _track(value.get("track"), length)
    heights = _heights(value.get("track"), length)
    series = {name: _series(value.get(name), length) for name in ("yaw", "pitch", "stance", "alive", "shot")}
    if track is None or None in heights or None in series.values():
        return None
    points = [[*xy, z] for xy, z in zip(track, heights, strict=True)]
    # An older replay lacks these; the player then has no such value.
    for name in PLAYER_OPTIONAL_SERIES:
        if (found := _series(value.get(name), length)) is not None:
            series[name] = found
    return {"team": value["team"], "model": value["model"], "track": points, **series}


def _player_events(value: Any) -> list[dict[str, Any]]:
    """The well-formed events of a `players` block, with only the keys the schema knows."""
    keys = ("tick", "bot", "killer", "victim", "stage")
    return [
        {"type": e["type"], **{k: e[k] for k in keys if k in e}}
        for e in (value if isinstance(value, list) else [])
        if isinstance(e, dict)
        and e.get("type") in EVENT_TYPES
        and all(_is_num(e.get(k)) for k in ("tick", "bot"))
        and all(_is_num(e[k]) for k in keys if k in e)
    ]


def _weapons(value: Any) -> dict[str, dict[str, Any]]:
    """The well-formed entries of a `players` block's weapons, by row of the weapon table. Older replays have none."""
    found: dict[str, dict[str, Any]] = {}
    for row, entry in (value if isinstance(value, dict) else {}).items():
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            continue
        kept = {k: entry[k] for k in ("name", "class", "ammo") if isinstance(entry.get(k), str)}
        kept |= {k: entry[k] for k in ("clip", "rpm", "spread", "pellets") if _is_num(entry.get(k))}
        modes = entry.get("fire_modes")
        if isinstance(modes, list) and all(isinstance(m, str) for m in modes):
            kept["fire_modes"] = modes
        found[row] = kept
    return found


OBJECTIVE_KINDS: Final = frozenset({"capture_zone", "cache"})
ORDNANCE_KIND_NAMES: Final = frozenset(
    {"frag", "smoke", "flash", "incendiary", "c4", "rocket", "gl_40mm_he", "gl_40mm_smoke"}
)
PICKUP_STATUSES: Final = frozenset({"active", "completed"})


def _point3(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 3 or not all(_is_num(v) for v in value):
        return None
    return [round(float(v), 1) for v in value]


def _ordnance_frames(value: Any, length: int, *, with_owner: bool = True) -> list[list[dict[str, Any]]] | None:
    """Per-frame active ordnance or detonation lists; None when absent or malformed. Missing `kind` defaults to frag."""
    if not isinstance(value, list) or len(value) != length:
        return None
    frames: list[list[dict[str, Any]]] = []
    for frame in value:
        if not isinstance(frame, list):
            return None
        items: list[dict[str, Any]] = []
        for raw in frame:
            if not isinstance(raw, dict):
                continue
            pos = _point3(raw.get("pos"))
            if pos is None:
                continue
            raw_kind = raw.get("kind")
            kind = raw_kind if isinstance(raw_kind, str) and raw_kind in ORDNANCE_KIND_NAMES else "frag"
            entry: dict[str, Any] = {"kind": kind, "pos": pos}
            if with_owner and _is_num(raw.get("owner")):
                entry["owner"] = int(raw["owner"])
            items.append(entry)
        frames.append(items)
    return frames if any(frames) else None


def _cloud_frames(value: Any, length: int) -> list[list[list[float]]] | None:
    """Per-frame smoke or fire position lists; None when absent or malformed."""
    if not isinstance(value, list) or len(value) != length:
        return None
    frames: list[list[list[float]]] = []
    for frame in value:
        if not isinstance(frame, list):
            return None
        pts = [pt for raw in frame if (pt := _point3(raw)) is not None]
        frames.append(pts)
    return frames if any(frames) else None


def _pickup_order_frames(value: Any, length: int) -> list[dict[str, Any] | None] | None:
    """Per-frame pickup order status; None when absent or malformed."""
    if not isinstance(value, list) or len(value) != length:
        return None
    orders: list[dict[str, Any] | None] = []
    for raw in value:
        if raw is None:
            orders.append(None)
            continue
        if not isinstance(raw, dict) or raw.get("status") not in PICKUP_STATUSES:
            return None
        order: dict[str, Any] = {
            "status": str(raw["status"]),
            "item_kind": str(raw.get("item_kind") or "item"),
        }
        raw_ord = raw.get("ordnance_kind")
        if isinstance(raw_ord, str) and raw_ord in ORDNANCE_KIND_NAMES:
            order["ordnance_kind"] = raw_ord
        if (pos := _point3(raw.get("pos"))) is not None:
            order["pos"] = pos
        orders.append(order)
    return orders if any(o is not None for o in orders) else None


def _objective_polygons(value: Any, count: int) -> list[list[list[list[float]]]] | None:
    """Per-stage 3D nav-area quad polygons for capture zones; None when absent or mismatched."""
    if not isinstance(value, list) or len(value) != count:
        return None
    stages: list[list[list[list[float]]]] = []
    for stage_entry in value:
        if not isinstance(stage_entry, list):
            return None
        polys: list[list[list[float]]] = []
        for poly in stage_entry:
            if (
                isinstance(poly, list)
                and len(poly) >= 3
                and all(isinstance(pt, list) and len(pt) == 3 and all(_is_num(v) for v in pt) for pt in poly)
            ):
                polys.append([[round(float(v), 1) for v in pt] for pt in poly])
        stages.append(polys)
    return stages


def _objective_kinds(value: Any, count: int) -> list[str] | None:
    """Per-stage objective kinds (`capture_zone` or `cache`); None when absent or malformed."""
    if not isinstance(value, list) or len(value) != count:
        return None
    if not all(isinstance(k, str) and k in OBJECTIVE_KINDS for k in value):
        return None
    return list(value)


def _players(value: Any, index: int, length: int) -> dict[str, Any] | None:
    """Every player, the objectives and the outcome of episode `index` of a core run; None for a replay without
    them or with a malformed block."""
    block = value[index] if isinstance(value, list) and index < len(value) else None
    if (
        not isinstance(block, dict)
        or not isinstance(block.get("list"), list)
        or not _is_num(block.get("attacking_team"))
    ):
        return None
    found = [_player(p, length) for p in block["list"]]
    stage, progress = _series(block.get("stage"), length), _series(block.get("progress"), length)
    outcome = block.get("outcome")
    if not found or None in found or stage is None or progress is None or not isinstance(outcome, str):
        return None
    objectives = _boxes(block.get("objectives"), 4)
    out: dict[str, Any] = {
        "attacking_team": block["attacking_team"],
        "outcome": outcome,
        "objectives": objectives,
        "stage": stage,
        "progress": progress,
        "list": found,
        "events": _player_events(block.get("events")),
        "weapons": _weapons(block.get("weapons")),
    }
    if (polygons := _objective_polygons(block.get("objective_polygons"), len(objectives))) is not None:
        out["objective_polygons"] = polygons
    if (kinds := _objective_kinds(block.get("objective_kinds"), len(objectives))) is not None:
        out["objective_kinds"] = kinds
    if (ordnance := _ordnance_frames(block.get("ordnance"), length, with_owner=True)) is not None:
        out["ordnance"] = ordnance
    if (explosions := _ordnance_frames(block.get("explosions"), length, with_owner=False)) is not None:
        out["explosions"] = explosions
    if (smokes := _cloud_frames(block.get("smokes"), length)) is not None:
        out["smokes"] = smokes
    if (fires := _cloud_frames(block.get("fires"), length)) is not None:
        out["fires"] = fires
    if (pickup_order := _pickup_order_frames(block.get("pickup_order"), length)) is not None:
        out["pickup_order"] = pickup_order
    return out


def stage_kind(stage: str | None) -> str:
    """`movement` for a stage that only trains the walk to the goal (it has no target to hit), else `aim`."""
    word = next((w for w, _ in texts.STAGE_TASKS if stage and w in stage), None)
    return "movement" if word == "movement" else "aim"


def link(step: int, other: int | None = None, episode: int | None = None) -> str:
    """The address of the player with checkpoint `step` (and, to compare, `other`) loaded."""
    query = f"a={step}" + ("" if other is None else f"&b={other}") + ("" if episode is None else f"&episode={episode}")
    return f"{PAGE}?{query}"


def _inside(path: Path, folder: Path) -> bool:
    """True for a regular file whose real path is inside `replays/` of the run folder."""
    try:
        return path.is_file() and path.resolve().is_relative_to((folder / REPLAY_DIR).resolve())
    except (OSError, RuntimeError):
        return False


def _read(path: Path, folder: Path) -> Any:
    """The JSON of a file inside the replay folder, or None when it is missing, outside, too big or not JSON."""
    if not _inside(path, folder) or path.stat().st_size > MAX_BYTES:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None


def _is_num(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _track(value: Any, length: int | None = None) -> list[list[float]] | None:
    """The x and y of a list of points, or None when it is not one."""
    if not isinstance(value, list) or not value or (length is not None and len(value) != length):
        return None
    if not all(isinstance(p, list) and len(p) >= 2 and _is_num(p[0]) and _is_num(p[1]) for p in value):
        return None
    return [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in value]


def _heights(value: Any, length: int) -> list[float | None]:
    """The z of each point of a track of `length` points; None for a point that has no z."""
    points = value if isinstance(value, list) and len(value) == length else [None] * length
    return [round(float(p[2]), 2) if isinstance(p, list) and len(p) >= 3 and _is_num(p[2]) else None for p in points]


def _recorded_heights(light: Any, length: int) -> tuple[list[float], list[float]] | None:
    """The per-tick heights `(bot, target)` of a light record, or None when it has none for `length` ticks."""
    rows = light.get("heights") if isinstance(light, dict) else None
    if not isinstance(rows, list) or len(rows) != length:
        return None
    if not all(isinstance(r, list) and len(r) >= 2 and _is_num(r[0]) and _is_num(r[1]) for r in rows):
        return None
    return [round(float(r[0]), 2) for r in rows], [round(float(r[1]), 2) for r in rows]


def _floor_under(point: list[float], areas: list[list[float]]) -> float:
    """The height of the walkable area whose centre is nearest to the xy of `point`; 0 when the map has none."""
    if not areas:
        return 0.0
    return min(areas, key=lambda a: (a[0] - point[0]) ** 2 + (a[1] - point[1]) ** 2)[2]


def _fill_heights(entry: dict[str, Any], areas: list[list[float]]) -> None:
    """Replace each missing height of the bot and target tracks with the floor under its xy."""
    for track, heights in (("bot", "bot_z"), ("target", "target_z")):
        entry[heights] = [
            z if z is not None else _floor_under(point, areas)
            for z, point in zip(entry[heights], entry[track], strict=True)
        ]


def replay_steps(folder: Path) -> list[int]:
    """The checkpoints that have a usable `replays/step-N.json`, in order."""
    found = []
    for path in sorted((folder / REPLAY_DIR).glob("step-????????.json")):
        match = _STEP_FILE.match(path.name)
        if match and _summary(path, folder) is not None:
            found.append(int(match.group(1)))
    return found


# What the list of replays needs of each file, by path, with the size and time it was read at. A replay is read
# again only when its file changed, so a new line of `metrics.jsonl` reads none.
# By replay folder, the folder used last at the end. Only those opened last are kept, so that a server over many
# runs does not grow with each one.
REPLAY_FOLDERS_KEPT: Final = 8
_summaries: dict[Path, dict[str, tuple[tuple[int, int], list[dict[str, Any]] | None]]] = {}
_summaries_lock: Final = threading.Lock()


def _known_in(replays: Path) -> dict[str, tuple[tuple[int, int], list[dict[str, Any]] | None]]:
    with _summaries_lock:
        found = _summaries.pop(replays, {})
        _summaries[replays] = found
        while len(_summaries) > REPLAY_FOLDERS_KEPT:
            del _summaries[next(iter(_summaries))]
    return found


def _summary(path: Path, folder: Path) -> list[dict[str, Any]] | None:
    """The episodes of a replay file as {index, map_name}, or None when the file holds no usable episode."""
    try:
        stat = path.stat()
    except OSError:
        return None
    signature = (stat.st_size, stat.st_mtime_ns)
    kept = _known_in(path.parent)
    known = kept.get(path.name)
    if known is not None and known[0] == signature:
        return known[1]
    document = _read(path, folder)
    episodes = _episodes(document)
    maps = _area_maps(document) if episodes else {}
    found = [{"index": e["index"], "map_name": maps.get(e["map"] or "", {}).get("map_name")} for e in episodes] or None
    kept[path.name] = (signature, found)
    return found


def _area_maps(document: Any) -> dict[str, dict[str, Any]]:
    """The walkable ground the exam rounds were played on, by id: area centres (x, y, z) and the links between them."""
    raw = document.get("area_maps") if isinstance(document, dict) else None
    found: dict[str, dict[str, Any]] = {}
    for index, entry in enumerate(raw if isinstance(raw, list) else []):
        areas = entry.get("areas") if isinstance(entry, dict) else None
        links = entry.get("links") if isinstance(entry, dict) else None
        if not isinstance(areas, list) or not isinstance(links, list):
            continue
        if not all(isinstance(a, list) and len(a) >= 3 and all(_is_num(v) for v in a[:3]) for a in areas):
            continue
        n = len(areas)
        pairs = [
            [int(link[0]), int(link[1])]
            for link in links
            if isinstance(link, list)
            and len(link) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v < n for v in link)
        ]
        found[str(index)] = {
            "areas": [[round(float(v), 1) for v in a[:3]] for a in areas],
            "links": pairs,
            "drops": _pairs(entry.get("drops"), n),
            "walls": _walls(entry.get("walls")),
            **_source(entry),
            "outside": _boxes(entry.get("outside"), 5),
            "outline": _boxes(entry.get("outline"), 4),
        }
    return found


def _source(entry: dict[str, Any]) -> dict[str, Any]:
    """The source map name, anchor area id and area ids a replay recorded for a region; nothing for an old record."""
    name, anchor, ids = entry.get("map_name"), entry.get("anchor"), entry.get("area_ids")
    if not isinstance(name, str) or not name or not isinstance(anchor, int) or isinstance(anchor, bool) or anchor < 0:
        return {}
    kept = (
        [i for i in ids if isinstance(i, int) and not isinstance(i, bool) and i >= 0] if isinstance(ids, list) else []
    )
    return {"map_name": name, "anchor": anchor, "area_ids": sorted(set(kept))}


def _pairs(value: Any, n: int) -> list[list[int]]:
    """The valid [from, to] area index pairs of a list; anything else is dropped."""
    if not isinstance(value, list):
        return []
    return [
        [p[0], p[1]]
        for p in value
        if isinstance(p, list)
        and len(p) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v < n for v in p)
    ]


def _boxes(value: Any, width: int) -> list[list[float]]:
    """The rows of `width` numbers of a list, without the malformed ones (old replay files have none)."""
    return [
        [round(float(v), 1) for v in row]
        for row in (value if isinstance(value, list) else [])
        if isinstance(row, list) and len(row) == width and all(_is_num(v) for v in row)
    ]


def _walls(value: Any) -> list[dict[str, Any]]:
    """The wall slices of a map, `{"z", "segments"}` each, without the malformed ones."""
    found = []
    for item in value if isinstance(value, list) else []:
        raw = item.get("segments") if isinstance(item, dict) else None
        if not isinstance(raw, list) or not _is_num(item.get("z")):
            continue
        segments = [
            [round(float(v), 1) for v in seg]
            for seg in raw
            if isinstance(seg, list) and len(seg) == 4 and all(_is_num(v) for v in seg)
        ]
        found.append({"z": round(float(item["z"]), 1), "segments": segments})
    return found


def _episodes(document: Any) -> list[dict[str, Any]]:
    """The episodes of a trajectory file as {bot, target, route}, skipping any that is malformed."""
    if not isinstance(document, dict) or not isinstance(document.get("bot"), list):
        return []
    targets = document.get("target_track")
    routes = document.get("route_points")
    hits = document.get("hits")
    episode_map = document.get("episode_map")
    found = []
    for index, raw in enumerate(document["bot"]):
        bot = _track(raw)
        target = (
            _track(targets[index], len(bot)) if bot and isinstance(targets, list) and index < len(targets) else None
        )
        if bot is None or target is None:
            continue
        route = _track(routes[index], len(bot)) if isinstance(routes, list) and index < len(routes) else None
        goal = _goal_point(document.get("goals"), index)
        if route and goal:
            route = _route_to_goal(route, goal, _number_at(document.get("goal_ticks"), index))
        flags = hits[index] if isinstance(hits, list) and index < len(hits) else []
        map_id = episode_map[index] if isinstance(episode_map, list) and index < len(episode_map) else None
        found.append(
            {
                "index": index,
                "map": str(map_id) if isinstance(map_id, int) and not isinstance(map_id, bool) else None,
                "bot": bot,
                "bot_z": _heights(raw, len(bot)),
                "target": target,
                "target_z": _heights(targets[index] if isinstance(targets, list) else None, len(bot)),
                "route": route or [],
                "goal": goal,
                "goal_reached": _bool_at(document.get("goal_reached"), index),
                "hits": [1 if isinstance(f, int | float) and f else 0 for f in flags][: len(bot)],
            }
        )
    return found


def timeline_marks(full: dict[str, Any], bot: int) -> list[dict[str, Any]]:
    """The events of one bot and of its team as marks; a mark's frame is the tick of its event."""
    return [
        {"type": e["type"], "frame": e["tick"]}
        for e in sorted(full["events"], key=lambda e: (e["tick"], e["type"]))
        if e["bot"] == bot or e["bot"] < 0
    ]


def _declared(folder: Path) -> dict[str, tuple[str, ...]]:
    """The fields each stage declares: from the run's `curriculum.json`, else from the code."""
    path = folder / "curriculum.json"
    try:
        stages = json.loads(path.read_text(encoding="utf-8"))["stages"] if path.is_file() else None
        if isinstance(stages, list):
            return {str(s["name"]): tuple(s["fields"]) for s in stages}
    except (ValueError, KeyError, TypeError, OSError):
        pass
    core = {f"core-level{n}": CORE_FIELDS for n in (0, 1, 2)}
    return core | {d.stage.name: tuple(d.fields) for d in CURRICULUM}


def _full(
    folder: Path,
    step: int,
    k: int,
    light_raw: bytes,
    declared: dict[str, tuple[str, ...]],
    *,
    checkpoints: frozenset[int],
) -> dict[str, Any]:
    """The state of the instrumented output of one episode: `full` holds the document when it can be shown."""
    path = folder / REPLAY_DIR / f"step-{step:08d}.episode-{k}.full.json"
    document = _read(path, folder)
    if document is None:
        state = "not-built" if step in checkpoints else "cannot-rebuild"
        return {"state": state, "full": None}
    stage = str(document.get("stage"))
    candidates: tuple[tuple[str, ...], ...] = (
        (CORE_UTILITY_FIELDS, CORE_FIELDS, CORE_LEGACY_FIELDS)
        if stage in ("core-level0", "core-level1", "core-level2")
        else (declared.get(stage, ()),)
    )
    valid = False
    for fields in candidates:
        try:
            validate_full(document, fields)
            valid = True
            break
        except EpisodeSchemaError:
            continue
    if not valid:
        return {"state": "not-built", "full": None}
    if document["resim"].get("source_sha256") not in (None, hashlib.sha256(light_raw).hexdigest()):
        return {"state": "not-built", "full": None}
    if document["resim"]["status"] == "drifted":
        return {"state": "drifted", "full": None, "drift": document["resim"]["max_keyframe_error"]}
    marks = {str(bot): timeline_marks(document, bot) for bot in range(len(document["ticks"][0]))}
    return {"state": "ok", "full": document, "marks": marks}


def _checkpoints(folder: Path) -> frozenset[int]:
    names = (folder / "checkpoints").glob("step-*") if (folder / "checkpoints").is_dir() else ()
    return frozenset(int(m.group(1)) for p in names if (m := re.match(r"step-(\d+)", p.name)))


def task_text(stage: str | None) -> str:
    """What the bot has to do in a stage, in words; the stage name itself when no rule matches."""
    if stage is None:
        return texts.STAGE_UNKNOWN
    return next((text for word, text in texts.STAGE_TASKS if word in stage), texts.STAGE_OTHER.format(stage=stage))


def _stage_rows(folder: Path) -> list[tuple[int, str]]:
    """The (step, stage) of each row of `metrics.jsonl`, in file order; unreadable lines are skipped."""
    path = folder / "metrics.jsonl"
    rows: list[tuple[int, str]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    except (OSError, UnicodeDecodeError):
        return rows
    for text in lines:
        try:
            row = json.loads(text)
        except ValueError:
            continue
        if isinstance(row, dict) and _is_num(row.get("step")) and isinstance(row.get("stage"), str):
            rows.append((int(row["step"]), row["stage"]))
    return rows


def _stage_at(rows: list[tuple[int, str]], step: int) -> str | None:
    """The stage of the last metrics row at or before `step`, else of the first row."""
    before = [stage for s, stage in rows if s <= step]
    return before[-1] if before else (rows[0][1] if rows else None)


def _goal_point(goals: Any, index: int) -> list[float] | None:
    """The recorded goal (x, y) of episode `index`; None when the replay has none (old files) or it is malformed."""
    if not isinstance(goals, list) or index >= len(goals):
        return None
    track = _track([goals[index]])
    return track[0] if track else None


def _number_at(values: Any, index: int) -> float | None:
    value = values[index] if isinstance(values, list) and index < len(values) else None
    return float(value) if value is not None and _is_num(value) else None


def _bool_at(values: Any, index: int) -> bool | None:
    value = values[index] if isinstance(values, list) and index < len(values) else None
    return value if isinstance(value, bool) else None


def _route_to_goal(route: list[list[float]], goal: list[float], goal_tick: float | None) -> list[list[float]]:
    """The route up to the goal: the pace points after it are not part of the task. The route has one point per
    tick, so the goal lies `goal_tick` ticks along it: the points before that tick, then the goal itself. Without
    the tick (a replay that did not record it), the route is cut at its point nearest the goal in x and y."""
    if goal_tick is not None:
        return [*route[: min(math.floor(goal_tick) + 1, len(route))], goal]
    near = min(range(len(route)), key=lambda i: (math.hypot(route[i][0] - goal[0], route[i][1] - goal[1]), i))
    return route[: near + 1]


def _goal_reached(episode: dict[str, Any]) -> bool | None:
    """Whether the bot reached the goal: the simulator's own answer when the replay recorded it, else whether the
    bot ended within `GOAL_RADIUS` of the goal (the end of its route when the goal was not recorded); None for an
    episode with no route."""
    if not episode["route"]:
        return None
    if episode.get("goal_reached") is not None:
        return bool(episode["goal_reached"])
    (x0, y0), (x1, y1) = episode["bot"][-1], episode.get("goal") or episode["route"][-1]
    return math.hypot(x1 - x0, y1 - y0) <= GOAL_RADIUS


def _parked_target(episode: dict[str, Any]) -> bool:
    """Whether the target never leaves the bot's start: a stage without a target parks it there."""
    start = episode["bot"][0]
    return all(p == start for p in episode["target"])


def _scores(episode: dict[str, Any], kind: str = "aim") -> dict[str, Any]:
    if kind == "movement":  # a movement stage has no target to hit: its result is the goal and the time
        return {"hits": 0, "first_hit": None, "ticks": len(episode["bot"])}
    first = next((t for t, h in enumerate(episode["hits"]) if h), None)
    return {"hits": sum(episode["hits"]), "first_hit": first, "ticks": len(episode["bot"])}


def _checkpoint(
    folder: Path,
    step: int,
    declared: dict[str, tuple[str, ...]],
    stage_rows: list[tuple[int, str]],
    kept: frozenset[int],
) -> dict[str, Any]:
    """One checkpoint of the player: the replay file of `step` with its episodes' records."""
    document = _read(folder / REPLAY_DIR / f"step-{step:08d}.json", folder)
    dt = float(document["time_step"]) if _is_num(document.get("time_step")) and document["time_step"] > 0 else 0.1
    episodes = []
    returns = document.get("returns")
    for episode in _episodes(document):
        k = episode["index"]
        light_path = folder / REPLAY_DIR / f"step-{step:08d}.episode-{k}.light.json"
        light = _read(light_path, folder)
        entry: dict[str, Any] = {**episode, "seed": None, "aim": [], "end": None}
        entry["goal_reached"] = _goal_reached(episode)
        if players := _players(document.get("players"), k, len(episode["bot"])):
            entry["players"] = players
        ret = returns[k] if isinstance(returns, list) and k < len(returns) else None
        entry["return"] = round(float(ret), 3) if isinstance(ret, int | float) and _is_num(ret) else None
        try:
            validate_light(light)
            raw = light_path.read_bytes()
        except (EpisodeSchemaError, OSError):
            light = None
        if light is not None:
            entry["seed"] = light["seed"]
            entry["end"] = light.get("end")
            # The recorded height of every tick, not a line between the keyframes.
            recorded = _recorded_heights(light, len(episode["bot"]))
            if recorded is not None:
                entry["bot_z"], entry["target_z"] = recorded
            # The policy always aims at the target by turning its view; the line marks the ticks it fires,
            # bit 0 of an action code (`mapgen.sim.episode_record`).
            entry["aim"] = [tick[0] & 1 for tick in light["actions"]][: len(episode["bot"])]
            # Where the learner's view points (yaw, pitch) and whether the target is in its sight, per tick.
            entry["view"] = light["views"][: len(episode["bot"])] if "views" in light else None
            entry["seen"] = light["seen"][: len(episode["bot"])] if "seen" in light else None
            entry.update(_full(folder, step, k, raw, declared, checkpoints=kept))
        else:
            entry.update({"state": "no-record", "full": None})
        episodes.append(entry)
    recorded = document.get("stage")
    stage = (
        (recorded if isinstance(recorded, str) else None)
        or next((e["full"]["stage"] for e in episodes if e.get("full")), None)
        or _stage_at(stage_rows, step)
    )
    kind = stage_kind(stage)
    maps = _area_maps(document)
    for entry in episodes:
        source = maps.get(entry["map"] or "", {})
        entry["map_name"] = source.get("map_name")
        entry["anchor"] = source.get("anchor")
        _fill_heights(entry, source.get("areas", []))
        # A movement stage has no target unless it was spawned as an obstacle (the replay says so).
        obstacle = bool(document.get("target_obstacle"))
        entry["has_target"] = (kind != "movement" or obstacle) and not _parked_target(entry)
        if kind == "movement":
            entry["hits"] = [0] * len(entry["bot"])
        entry["score"] = _scores(entry, kind)
    return {
        "step": step,
        "dt": dt,
        "stage": stage,
        "kind": kind,
        "task": task_text(stage),
        "maps": maps,
        "episodes": episodes,
    }


def _header(folder: Path) -> dict[str, Any]:
    """What the page needs besides the checkpoints."""
    return {
        "schema": DATA_SCHEMA,
        "run": folder.resolve().name,
        "fields": {name: list(info) for name, info in INSPECTOR_FIELDS.items()},
        "groups": list(GROUPS),
        "eye_heights": EYE_HEIGHTS,
        "path_layers": [{"key": k, "name": texts.PATH_LAYERS[k], "ramp": path_ramp(stops)} for k, stops in PATH_LAYERS],
    }


def player_data(folder: Path) -> dict[str, Any]:
    """Everything the page needs: for each checkpoint its episodes, and for each episode its tracks and score."""
    declared = _declared(folder)
    stage_rows = _stage_rows(folder)
    kept = _checkpoints(folder)
    checkpoints = [_checkpoint(folder, step, declared, stage_rows, kept) for step in replay_steps(folder)]
    return {**_header(folder), "checkpoints": checkpoints}


def _step_revisions(folder: Path, steps: list[int]) -> dict[int, str]:
    """For each step a short hash that changes when its checkpoint data may: the files of the step, whether the
    checkpoint is still there, the stage its metrics row names and the page code."""
    files: dict[str, list[str]] = {}
    replays = folder / REPLAY_DIR
    for path in sorted(replays.iterdir()) if replays.is_dir() else ():
        try:
            stat = path.stat()
        except OSError:
            continue
        files.setdefault(path.name.split(".")[0], []).append(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}")
    curriculum = folder / "curriculum.json"
    declared = curriculum.stat().st_mtime_ns if curriculum.is_file() else 0
    stage_rows = _stage_rows(folder)
    kept = _checkpoints(folder)
    found = {}
    for step in steps:
        text = f"{assets.version()} {declared} {step in kept} {_stage_at(stage_rows, step)} "
        text += " ".join(files.get(f"step-{step:08d}", []))
        found[step] = hashlib.sha256(text.encode()).hexdigest()[:16]
    return found


def replay_index(folder: Path) -> dict[str, Any]:
    """The checkpoints that have replays, without their data: step, episodes with their maps, and `rev`."""
    steps = replay_steps(folder)
    revisions = _step_revisions(folder, steps)
    checkpoints = []
    for step in steps:
        episodes = _summary(folder / REPLAY_DIR / f"step-{step:08d}.json", folder)
        if episodes is not None:
            checkpoints.append({"step": step, "episodes": episodes, "rev": revisions[step]})
    revision = hashlib.sha256(json.dumps(checkpoints, sort_keys=True).encode()).hexdigest()[:16]
    return {"schema": DATA_SCHEMA, "revision": revision, "checkpoints": checkpoints}


def replay_revision(folder: Path, step: int) -> str | None:
    """The `rev` of the checkpoint data of `step`, or None when there is no usable replay of that step."""
    if _summary(folder / REPLAY_DIR / f"step-{step:08d}.json", folder) is None:
        return None
    return _step_revisions(folder, [step])[step]


def checkpoint_data(folder: Path, step: int) -> dict[str, Any]:
    """The data of one checkpoint, as `player_data` holds it, with its `rev`."""
    rev = replay_revision(folder, step)
    data = _checkpoint(folder, step, _declared(folder), _stage_rows(folder), _checkpoints(folder))
    return {**data, "rev": rev}


def page_body(folder: Path, live: bool, has_3d: bool = False, lazy: bool = False) -> str:
    """The body of the player page; the script reads the embedded data and the query of the address.

    Without `has_3d` there is no 3D viewer beside the page, and the script never loads one. With `lazy` (the live
    server) no replay is embedded: the script asks `api/replays/` for the list and then for the chosen step."""
    data = {**_header(folder), "checkpoints": []} if lazy else player_data(folder)
    if not (replay_steps(folder) if lazy else data["checkpoints"]):
        return f'<h1>{texts.PLAYER_TITLE}</h1><p class="state-card" data-state="empty">{texts.PLAYER_EMPTY}</p>'
    dock_text, card_text = texts.DOCK, texts.CARD
    # The dock at the bottom: the timeline over the whole width, and one row of controls below it.
    timeline = (
        f'<div id="track"><input type="range" id="scrub" min="0" max="0" value="0" aria-label="{dock_text["frame"]}">'
        '<div id="track-inner"><div id="end-strip" hidden><div class="live" id="end-live"></div>'
        '<div class="frozen" id="end-frozen"></div></div><div id="playhead" aria-hidden="true"></div>'
        f'<div id="event-marks" role="group" aria-label="{dock_text["events"]}" hidden></div></div></div>'
    )
    transport = (
        f'<span class="seg"><button type="button" class="btn primary" id="play">{dock_text["play"]}</button>'
        f'<button type="button" class="btn" id="back" aria-label="{dock_text["back"]}">◀|</button>'
        f'<button type="button" class="btn" id="forward" aria-label="{dock_text["forward"]}">|▶</button></span>'
        f'<label>{dock_text["speed"]} <select id="speed"><option value="0.25">0.25x</option><option '
        'value="0.5">0.5x</option>'
        '<option value="1" selected>1x</option><option value="2">2x</option><option value="4">4x</option>'
        "</select></label>"
        '<span id="frame-text"></span><span id="end-note" class="muted"></span>'
        f'<label data-old-only><input type="checkbox" id="past-end"> {dock_text["past_end"]}</label>'
    )
    camera = (
        f'<span id="camera-tools" class="seg" role="group" aria-label="{dock_text["camera"]}">'
        f'<label data-old-only><input type="checkbox" id="cam-follow" checked> {dock_text["follow"]}</label>'
        f'<label data-old-only><input type="checkbox" id="cam-eye"> {dock_text["eye"]}</label>'
        '<span id="cam-modes" class="seg" data-needs-players hidden>'
        + "".join(
            f'<button type="button" class="btn" data-cam="{mode}" aria-pressed="{str(mode == "follow").lower()}">'
            f"{name}</button>"
            for mode, name in texts.CAMERA_MODES
        )
        + '<button type="button" class="btn" id="cam-behind" aria-pressed="false" '
        f'title="{dock_text["behind_hint"]}">{dock_text["behind"]}</button>'
        f'<button type="button" class="btn" id="focus-objective" title="{dock_text["objective_hint"]}">'
        f"{dock_text['objective']}</button>"
        "</span>"
        f'<button type="button" class="btn" id="focus-region" data-old-only>{dock_text["focus_region"]}</button>'
        f'<button type="button" class="btn" id="focus-bot" data-old-only>{dock_text["focus_bot"]}</button>'
        f'<button type="button" class="btn" id="focus-target" data-needs-target>{dock_text["focus_target"]}'
        "</button></span>"
    )
    layers = (
        f'<details class="pop" id="layer-tools"><summary class="btn">{dock_text["layers"]}</summary>'
        f'<div class="pop-body" role="group" aria-label="{dock_text["layers_label"]}">'
        + "".join(
            f"<label{' data-needs-target' if key == 'target' else ''}"
            f"{'' if key == 'target' else ' data-old-only'}>"
            f'<input type="checkbox" id="layer-{key}" checked> {escape(name)}</label>'
            for key, name in texts.PATH_LAYERS.items()
        )
        + f'<label data-needs-players hidden>{dock_text["paths"]} <select id="path-set">'
        + "".join(
            f'<option value="{key}"{" selected" * (key == "selected")}>{name}</option>' for key, name in texts.PATH_SETS
        )
        + "</select></label>"
        + f'<label data-old-only>{dock_text["walls"]} <select id="wall-pin">'
        f'<option value="follow">{dock_text["walls_follow"]}</option></select></label></div></details>'
    )
    # A lazy page does not know yet; the entries are hidden until the script finds an episode with players.
    many = lazy or any("players" in e for ck in data["checkpoints"] for e in ck["episodes"])
    legend = (
        f'<details class="pop" id="legend"><summary class="btn">{dock_text["legend"]}</summary><div '
        'class="pop-body"><ul>'
        + "".join(
            f'<li title="{escape(text)}"{_needs_target(css)}{_old_only(css)}>'
            f'<span class="swatch {css}"{_ramp_style(css)}></span> '
            f"<span><b>{escape(name)}:</b> {escape(text)}</span></li>"
            for css, name, text in texts.LEGEND
        )
        + "".join(
            f'<li title="{escape(text)}" data-needs-players hidden>'
            f'<span class="swatch" style="background:{PLAYER_LEGEND_COLOURS[key]};border:1px solid gray"></span> '
            f"<span><b>{escape(name)}:</b> {escape(text)}</span></li>"
            for key, name, text in (texts.PLAYER_LEGEND if many else ())
        )
        + "</ul></div></details>"
    )
    keys_help = (
        '<dialog id="keys-help" aria-labelledby="keys-title"><div class="keys-window"><header>'
        f'<h2 id="keys-title">{texts.SHORTCUTS_TITLE}</h2>'
        f'<button type="button" class="btn" id="keys-close">{texts.SHORTCUTS_CLOSE}</button></header><div '
        'class="keys-groups">'
        + "".join(
            f"<section><h3>{escape(title)}</h3><dl>"
            + "".join(
                f"<div{' data-needs-players hidden' * s.players}><dt><kbd>{escape(s.shown)}</kbd></dt>"
                f"<dd>{escape(s.text)}</dd></div>"
                for s in group
            )
            + "</dl></section>"
            for title, group in texts.SHORTCUTS
        )
        + "</div></div></dialog>"
    )
    dock = (
        f'<div id="player-bar" class="panel">{timeline}<div id="transport">{transport}'
        f'<span id="view-tools" class="seg">{camera}{layers}{legend}'
        '<button type="button" class="btn" id="keys-button" aria-haspopup="dialog" '
        f'aria-label="{texts.SHORTCUTS_TITLE}">?</button>'
        f"</span></div></div>{keys_help}"
    )
    # The strip at the top: what is on show, how the match stands, and which views.
    strip = (
        '<div id="player-top" class="panel">'
        f'<label>{texts.STRIP["checkpoint"]} <select id="pick-a"></select></label>'
        f'<label>{texts.STRIP["compare"]} <select id="pick-b"></select></label>'
        f'<label>{texts.STRIP["episode"]} <select id="pick-episode"></select></label>'
        f'<label>{texts.STRIP["map"]} <select id="pick-map-filter"></select></label>'
        '<div id="match-banner" hidden><p id="match-line"></p></div>'
        f'<span class="seg" id="view-modes" role="group" aria-label="{texts.STRIP["views"]}">'
        f'<button type="button" class="btn" id="mode-2d" aria-pressed="false">{texts.STRIP["2d"]}</button>'
        f'<button type="button" class="btn" id="mode-3d" aria-pressed="false">{texts.STRIP["3d"]}</button>'
        f'<button type="button" class="btn" id="mode-both" aria-pressed="true">{texts.STRIP["both"]}</button></span>'
        '<button type="button" class="btn" id="drawer-toggle" aria-expanded="true" aria-controls="side">'
        f"{texts.STRIP['panel']}</button></div>"
    )
    views = (
        '<div id="views" class="charts">'
        '<figure class="view"><figcaption><b id="title-a"></b> <span id="now-a"></span></figcaption>'
        f'<canvas id="canvas-a" width="960" height="640" aria-label="{texts.VIEWS["canvas_a"]}"></canvas>'
        '<p id="note-a" class="note"></p></figure>'
        '<figure class="view" id="view-b" hidden><figcaption><b id="title-b"></b> <span id="now-b"></span></figcaption>'
        f'<canvas id="canvas-b" width="960" height="640" aria-label="{texts.VIEWS["canvas_b"]}"></canvas>'
        '<p id="note-b" class="note"></p></figure></div>'
    )
    view3d = (
        f'<div id="view3d-box"><iframe id="view3d" title="{texts.VIEWS["3d"]}"></iframe>'
        '<p id="view3d-note" class="muted"></p></div>'
    )
    # The card of the picked player. Every part has its place whatever the values are, so it never changes its height.
    card = (
        f'<section id="bot-card" hidden aria-label="{card_text["label"]}"><div class="card-head">'
        f'<b id="card-id"></b><span id="card-team"></span><span id="card-model" class="chip">{card_text["model"]}'
        "</span>"
        '<span class="chip" id="card-badge"></span>'
        f'<button type="button" class="btn" id="card-close" aria-label="{card_text["close"]}" '
        f'title="{card_text["close"]}">'
        "\u00d7</button></div>"
        + "".join(
            f'<div class="meter" id="card-{key}"><span class="k">{name}</span><span class="bar-box">'
            f'<span class="fill"></span></span><span class="v"></span></div>'
            for key, name in (("hp", card_text["hp"]), ("ammo", card_text["ammo"]))
        )
        + '<div class="card-chips"><span class="chip" id="card-stance"></span><span class="chip" id="card-lean"></span>'
        '<span class="chip" id="card-speed"></span></div>'
        '<div class="card-orders" id="card-orders" hidden>'
        '<span class="chip" id="card-utility" hidden></span>'
        '<span class="chip" id="card-pickup" hidden></span></div>'
        '<div class="card-gun"><button type="button" id="card-weapon" aria-describedby="card-spec"></button>'
        f'<button type="button" class="btn" id="card-cone" aria-pressed="false">{card_text["cone"]}</button>'
        '<dl id="card-spec" role="tooltip"></dl></div>'
        f'<div class="card-actions" role="group" aria-label="{card_text["actions"]}">'
        f'<button type="button" class="btn" data-card="follow" aria-pressed="false">{card_text["follow"]}</button>'
        f'<button type="button" class="btn" data-card="eye" aria-pressed="false">{card_text["eye"]}</button>'
        f'<button type="button" class="btn" id="card-path" aria-pressed="true">{card_text["path"]}</button>'
        f'<button type="button" class="btn" id="card-inspect">{card_text["inspect"]}</button></div></section>'
    )
    roster = (
        f'<div id="roster" hidden><div class="team"><h3>{texts.ROSTER["attackers"]}</h3><div id="roster-a"></div></div>'
        f'<div class="team"><h3>{texts.ROSTER["defenders"]}</h3><div id="roster-d"></div></div></div>'
        '<div id="player-header"><p id="score-a"></p><p id="score-b"></p><p id="header-line"></p>'
        '<p id="header-task"></p><p id="header-result"></p></div>'
    )
    event_log = (
        f'<div id="log-filter" role="group" aria-label="{texts.LOG_LABELS["filter"]}">'
        + "".join(
            f'<button type="button" data-filter="{key}" title="{hint}" aria-pressed="{str(key == "all").lower()}">'
            f"{name}</button>"
            for key, name, hint in texts.LOG_FILTERS
        )
        + f'</div><div id="log-types" role="group" aria-label="{texts.LOG_LABELS["types"]}">'
        + "".join(
            f'<label><input type="checkbox" data-log="{kind}"{"" if kind == "shot" else " checked"}> {name}</label>'
            for kind, name in texts.LOG_TYPES
        )
        + '</div><p id="log-note" class="muted"></p><div id="log-rows"></div>'
    )
    rebuild_button = (
        f'<button type="button" class="btn" id="rebuild" hidden>{texts.INSPECTOR["rebuild"]}</button>' if live else ""
    )
    inspector = (
        f'<p class="hint" id="inspect-hint">{texts.INSPECTOR["hint"]} '
        '<select id="pick-bot"></select> '
        f'<select id="pick-side"><option value="a">{texts.INSPECTOR["side_a"]}</option>'
        f'<option value="b">{texts.INSPECTOR["side_b"]}</option></select> '
        f"{rebuild_button}</p>"
        '<p id="inspector-note" class="muted"></p>'
        f'<div id="timeline-box" hidden><h3>{texts.INSPECTOR["timeline"]}</h3>'
        f'<canvas id="timeline" width="960" height="90" aria-label="{texts.INSPECTOR["timeline"]}"></canvas>'
        f'<label hidden><input type="checkbox" id="show-shots"> {texts.INSPECTOR["shots"]}</label>'
        '<div id="marks"></div></div><div id="inspector-fields"></div>'
    )
    panels = {"match": roster, "events": event_log, "inspector": inspector}
    ids = {"match": "match-panel", "events": "event-log", "inspector": "inspector"}
    drawer = (
        f'<aside id="side" class="panel" aria-label="{texts.DRAWER_LABEL}"><div id="tabs" role="tablist">'
        + "".join(
            f'<button type="button" role="tab" id="tab-{key}" aria-controls="{ids[key]}" '
            f'aria-selected="{str(key == "match").lower()}" tabindex="{0 if key == "match" else -1}">'
            f"{escape(name)}</button>"
            for key, name in texts.DRAWER_TABS
        )
        + "</div>"
        + "".join(
            f'<div id="{ids[key]}" class="tab-panel" role="tabpanel" aria-labelledby="tab-{key}"'
            f"{'' if key == 'match' else ' hidden'}>{panels[key]}</div>"
            for key, _name in texts.DRAWER_TABS
        )
        + "</aside>"
    )
    return (
        f'<div id="player" data-live="self" data-rebuild="{"yes" if live else "no"}" '
        f'data-has-3d="{"yes" if has_3d else "no"}" data-lazy="{"yes" if lazy else "no"}">'
        f'{strip}<div id="stage-row"><div id="stage-box"><div id="stage" data-mode="both">{views}{view3d}</div>'
        f'{card}<p class="state-card" id="load-note" data-state="loading" role="status" hidden></p></div>{drawer}'
        f"</div>{dock}</div>"
        f'<script type="application/json" id="player-data">{texts.embed(data)}</script>'
        f"{texts.block('player')}"
        f"<noscript><p>{escape(texts.PLAYER_NO_SCRIPT)}</p></noscript>"
    )


def rebuilt(folder: Path, step: int, episode: int) -> dict[str, Any]:
    """Re-simulate one episode (cached in the run folder) and return what the page needs to show it.

    The keys are those that `player_data` puts on an episode: `state`, `full`, `marks` or `drift`, and a
    `message` for the inspector note. A missing light record gives `no-record`.
    """
    from mapgen.sim import resim  # noqa: PLC0415  (it imports JAX, which the static pages do not need)
    from mapgen.sim.trainer import TrainerError  # noqa: PLC0415

    try:
        result = resim.resimulate(folder, step, episode)
    except resim.ResimError as error:
        return {"state": "no-record", "full": None, "message": str(error)}
    except TrainerError as error:
        return {
            "state": "cannot-rebuild",
            "full": None,
            "message": texts.INSPECTOR["cannot_rebuild"].format(error=error),
        }
    light_path = resim.light_path(folder, step, episode)
    if result.status == "cannot-rebuild":
        return {"state": "cannot-rebuild", "full": None, "message": result.message}
    state = _full(folder, step, episode, light_path.read_bytes(), _declared(folder), checkpoints=_checkpoints(folder))
    return {**state, "message": result.message}
