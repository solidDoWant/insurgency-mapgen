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
from html import escape
from pathlib import Path
from typing import Any, Final

from mapgen.report.episode_schema import EpisodeSchemaError, validate_full, validate_light
from mapgen.sim.curriculum import CURRICULUM, INSPECTOR_FIELDS

PAGE: Final = "player.html"
SCRIPT: Final = "player.js"
DATA_SCHEMA: Final = "player/1"
REPLAY_DIR: Final = "replays"
MAX_BYTES: Final = 64 * 1024 * 1024
_STEP_FILE: Final = re.compile(r"step-(\d{8})\.json$")
GROUPS: Final = ("state", "level 2", "level 1", "level 0", "why", "other")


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


def replay_steps(folder: Path) -> list[int]:
    """The checkpoints that have a usable `replays/step-N.json`, in order."""
    found = []
    for path in sorted((folder / REPLAY_DIR).glob("step-????????.json")):
        match = _STEP_FILE.match(path.name)
        if match and _episodes(_read(path, folder)):
            found.append(int(match.group(1)))
    return found


def _episodes(document: Any) -> list[dict[str, Any]]:
    """The episodes of a trajectory file as {bot, target, route}, skipping any that is malformed."""
    if not isinstance(document, dict) or not isinstance(document.get("bot"), list):
        return []
    targets = document.get("target_track")
    routes = document.get("route_points")
    hits = document.get("hits")
    found = []
    for index, raw in enumerate(document["bot"]):
        bot = _track(raw)
        target = (
            _track(targets[index], len(bot)) if bot and isinstance(targets, list) and index < len(targets) else None
        )
        if bot is None or target is None:
            continue
        route = _track(routes[index], len(bot)) if isinstance(routes, list) and index < len(routes) else None
        flags = hits[index] if isinstance(hits, list) and index < len(hits) else []
        found.append(
            {
                "index": index,
                "bot": bot,
                "target": target,
                "route": route or [],
                "hits": [1 if isinstance(f, int | float) and f else 0 for f in flags][: len(bot)],
            }
        )
    return found


def timeline_marks(full: dict[str, Any], bot: int) -> list[dict[str, Any]]:
    """The events of one bot as marks; a mark's frame is the tick of its event."""
    return [
        {"type": e["type"], "frame": e["tick"]}
        for e in sorted(full["events"], key=lambda e: (e["tick"], e["type"]))
        if e["bot"] == bot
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
    return {d.stage.name: tuple(d.fields) for d in CURRICULUM}


def _full(folder: Path, step: int, k: int, light_raw: bytes, declared: dict[str, tuple[str, ...]]) -> dict[str, Any]:
    """The state of the instrumented output of one episode: `full` holds the document when it can be shown."""
    path = folder / REPLAY_DIR / f"step-{step:08d}.episode-{k}.full.json"
    document = _read(path, folder)
    if document is None:
        state = "not-built" if step in _checkpoints(folder) else "cannot-rebuild"
        return {"state": state, "full": None}
    try:
        validate_full(document, declared.get(str(document.get("stage")), ()))
    except EpisodeSchemaError:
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


def _scores(episode: dict[str, Any]) -> dict[str, Any]:
    first = next((t for t, h in enumerate(episode["hits"]) if h), None)
    return {"hits": sum(episode["hits"]), "first_hit": first, "ticks": len(episode["bot"])}


def player_data(folder: Path) -> dict[str, Any]:
    """Everything the page needs: for each checkpoint its episodes, and for each episode its tracks and score."""
    declared = _declared(folder)
    checkpoints = []
    for step in replay_steps(folder):
        document = _read(folder / REPLAY_DIR / f"step-{step:08d}.json", folder)
        dt = float(document["time_step"]) if _is_num(document.get("time_step")) and document["time_step"] > 0 else 0.1
        episodes = []
        for episode in _episodes(document):
            k = episode["index"]
            light_path = folder / REPLAY_DIR / f"step-{step:08d}.episode-{k}.light.json"
            light = _read(light_path, folder)
            entry: dict[str, Any] = {**episode, "score": _scores(episode), "seed": None, "aim": []}
            try:
                validate_light(light)
                raw = light_path.read_bytes()
            except (EpisodeSchemaError, OSError):
                light = None
            if light is not None:
                entry["seed"] = light["seed"]
                # Bit 1 of an action code is "aim at the target" (`mapgen.sim.episode_record`).
                entry["aim"] = [(tick[0] >> 1) & 1 for tick in light["actions"]][: len(episode["bot"])]
                entry.update(_full(folder, step, k, raw, declared))
            else:
                entry.update({"state": "no-record", "full": None})
            episodes.append(entry)
        checkpoints.append({"step": step, "dt": dt, "episodes": episodes})
    return {
        "schema": DATA_SCHEMA,
        "checkpoints": checkpoints,
        "fields": {name: list(info) for name, info in INSPECTOR_FIELDS.items()},
        "groups": list(GROUPS),
    }


def embed(document: Any) -> str:
    """JSON that is safe inside a `script` element: nothing in it can close the element or start a comment."""
    text = json.dumps(document, sort_keys=True, separators=(",", ":"))
    for char, code in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026")):
        text = text.replace(char, code)
    return text


def page_body(folder: Path, live: bool) -> str:
    """The body of the player page; the script reads the embedded data and the query of the address."""
    data = player_data(folder)
    if not data["checkpoints"]:
        return '<h1>Replay player</h1><p class="muted">No replays yet.</p>'
    controls = (
        '<div class="panel" id="player-controls">'
        '<button type="button" id="play">Play</button> '
        '<button type="button" id="back" aria-label="Previous frame">◀|</button> '
        '<button type="button" id="forward" aria-label="Next frame">|▶</button> '
        '<label>Frame <input type="range" id="scrub" min="0" max="0" value="0"></label> '
        '<span id="frame-text"></span> '
        '<label>Speed <select id="speed"><option value="0.25">0.25x</option><option value="0.5">0.5x</option>'
        '<option value="1" selected>1x</option><option value="2">2x</option><option value="4">4x</option>'
        "</select></label></div>"
    )
    pickers = (
        '<div class="panel"><label>Checkpoint <select id="pick-a"></select></label> '
        '<label>Compare with <select id="pick-b"></select></label> '
        '<label>Episode <select id="pick-episode"></select></label></div>'
    )
    views = (
        '<div id="views" class="charts">'
        '<figure class="view"><figcaption id="title-a"></figcaption><canvas id="canvas-a" width="480" height="480" '
        'aria-label="Replay of the first checkpoint"></canvas><p id="score-a"></p>'
        '<p id="note-a" class="note"></p></figure>'
        '<figure class="view" id="view-b" hidden><figcaption id="title-b"></figcaption><canvas id="canvas-b" '
        'width="480" height="480" aria-label="Replay of the second checkpoint"></canvas><p id="score-b"></p>'
        '<p id="note-b" class="note"></p></figure></div>'
    )
    inspector = (
        '<div class="panel" id="inspector"><h2>Bot inspector</h2>'
        '<p>Click a bot on the map or pick it: <select id="pick-bot"></select> '
        '<select id="pick-side"><option value="a">first checkpoint</option>'
        '<option value="b">second checkpoint</option></select> '
        '<button type="button" id="rebuild" hidden>Re-simulate this episode</button></p>'
        '<p id="inspector-note" class="muted"></p><div id="inspector-fields"></div>'
        '<h3>Timeline</h3><canvas id="timeline" width="960" height="120" aria-label="Health, ammo and events"></canvas>'
        '<div id="marks"></div></div>'
    )
    return (
        "<h1>Replay player</h1>"
        f'<div id="player" data-live="self" data-rebuild="{"yes" if live else "no"}">'
        f"{pickers}{controls}{views}{inspector}</div>"
        f'<script type="application/json" id="player-data">{embed(data)}</script>'
        f"<noscript><p>{escape('The player needs JavaScript.')}</p></noscript>"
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
        return {"state": "cannot-rebuild", "full": None, "message": f"This replay can't be rebuilt: {error}."}
    light_path = resim.light_path(folder, step, episode)
    if result.status == "cannot-rebuild":
        return {"state": "cannot-rebuild", "full": None, "message": result.message}
    state = _full(folder, step, episode, light_path.read_bytes(), _declared(folder))
    return {**state, "message": result.message}
