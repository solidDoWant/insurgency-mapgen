"""The live training dashboard: a local server over a run folder that the trainer is still writing.

It serves the pages of `mapgen.report.site`, built in the background whenever the folder changes (a request only
reads the latest build), plus small JSON
endpoints that `live.js` polls to update progress, stage states and curves in place. Extras that exist only
here (the progress panel, the stage facts, the metric explorer) are added to the pages, so the static site
stays as it was.

The server binds to 127.0.0.1 (or the address of `--host`), answers only GET and HEAD, reads only the run
folder and serves a file only
from `replays/` and `checkpoints/` inside it. Every text from the folder is escaped on the server, and the
script writes it with `textContent`. The only inputs are the run folder files, so a half-written last line of
`metrics.jsonl` is skipped instead of being an error.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import statistics
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Final
from urllib.parse import parse_qs, quote, unquote, urlsplit

from mapgen.report import assets, core_alerts, core_run, core_site, map3d, map_cache, player, runs, site
from mapgen.report import copy as texts
from mapgen.report import dashboard as base
from mapgen.report.host_rule import HostRule
from mapgen.report.icons import icon_bytes
from mapgen.sim import heartbeat
from mapgen.sim.curriculum import CURRICULUM, curriculum_json

# Browsers ask for `/favicon.ico` on their own; the PNG answers it.
_ICON_PATHS: Final = {
    "/favicon.svg": "favicon.svg",
    "/favicon.png": "favicon.png",
    "/apple-touch-icon.png": "apple-touch-icon.png",
    "/favicon.ico": "favicon.png",
}
HOST: Final = "127.0.0.1"
SCHEMA: Final = 1
FILE_FOLDERS: Final = ("replays", "checkpoints")
LIVE_SECONDS: Final = 30.0  # a run that wrote nothing for longer than this (and 3 log intervals) has stopped
POLL_SECONDS: Final = 1.0  # how often the page cache looks for a changed run folder
REPLAYS_KEPT: Final = 4  # checkpoints whose JSON the server holds in memory
MAX_LEVEL_CACHES: Final = 8
# What the trainer writes when it computes it; the page says "not recorded" for the ones a folder lacks.
EXPECTED_METRICS: Final = (
    "bc_loss",
    "policy_loss",
    "value_loss",
    "entropy",
    "kl",
    "clip_fraction",
    "explained_variance",
    "return",
    "episode_length",
    "grad_norm",
    "learning_rate",
)
PHASES: Final = {"bc": "behaviour cloning", "warm_check": "warm-start check", "ppo": "PPO"}
_JS: Final = Path(__file__).parent / "templates" / "site" / "live.js"


def _rows(folder: Path) -> list[dict[str, Any]]:
    if core_run.is_core_run(folder):
        return core_run.read_metrics(folder).rows
    return base._read_metrics(folder, partial_tail=True)


def _text(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes >= 60:
        return f"{minutes // 60} h {minutes % 60:02d} min"
    return f"{minutes} min" if minutes >= 1 else f"{round(seconds)} s"


def progress(folder: Path, now: float) -> dict[str, Any]:
    """Where the run is: phase, step, total, ETA, episodes per minute, wall time, state and device."""
    if core_run.is_core_run(folder):
        return _core_progress(folder, now)
    config = base._read_config(folder)
    rows = _rows(folder)
    timing = site.timing(folder)
    info = site._json(folder / "run.json", {})
    info = info if isinstance(info, dict) else {}
    steps_setting = config.get("steps")
    total = int(steps_setting) if isinstance(steps_setting, int | float) and base._is_number(steps_setting) else None
    last = rows[-1] if rows else {}
    step = int(last["step"]) if rows else 0
    spans = site.intervals(rows, timing)
    recent = spans[-site.RATE_WINDOW :]
    steps_per_second = sum(s[1] for s in recent) / sum(s[2] for s in recent) if recent else None
    eta = (total - step) / steps_per_second if total is not None and steps_per_second and total > step else None
    history = [[s[0], round(s[3] / s[2] * 60, 3)] for s in spans if s[3] > 0]
    times = [timing[k] for k in sorted(timing)]
    wall = times[-1] - times[0] if len(times) >= 2 else None
    if not rows:
        state = "not started"
    elif total is not None and step >= total:
        state = "finished"
    else:
        median = statistics.median(s[2] for s in spans) if spans else 0.0
        stamp = times[-1] if times else None
        state = "live" if stamp is not None and now - stamp <= max(LIVE_SECONDS, 3 * median) else "stopped"
    beat = heartbeat.run_state(folder, now)
    if beat is not None:
        state = beat["state"]
    phase = PHASES.get(str(last.get("phase")), str(last["phase"]) if "phase" in last else None)
    device = info.get("device")
    memory = info.get("device_memory_bytes")
    document: dict[str, Any] = {
        "schema": SCHEMA,
        "revision": _revision(folder),
        "state": state,
        "phase": phase,
        "stage": last.get("stage"),
        "step": step,
        "total_steps": total,
        "eta_seconds": None if eta is None else round(eta),
        "episodes_per_minute": history[-1][1] if history else None,
        "episodes_per_minute_history": history,
        "wall_seconds": None if wall is None else round(wall),
        "device": device if isinstance(device, str) else None,
        "device_memory_bytes": memory if isinstance(memory, int) else None,
        "trainer": beat,
    }
    document["text"] = _texts(document)
    return document


def _core_progress(folder: Path, now: float) -> dict[str, Any]:
    """`progress` of a core run, which records no total, rate or device."""
    rows = _rows(folder)
    stages = core_run.stages(folder, now, rows)
    active = next((s for s in stages if s.state == "training"), stages[-1])
    step = int(rows[-1]["step"]) if rows else 0
    target = "" if active.target_steps is None else f" of {active.target_steps}"
    return {
        "schema": SCHEMA,
        "revision": _revision(folder),
        "state": active.state,
        "stage": active.name,
        "step": step,
        "total_steps": active.target_steps,
        "text": {"state": active.state, "step": f"{step}{target}", "seen": core_site.seen_text(folder)},
    }


def _when(stamp: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(stamp))


def _state_text(doc: dict[str, Any]) -> str:
    """The state in words; a paused run says when it stopped, why, and the checkpoint it resumes from."""
    beat = doc["trainer"]
    if beat is None or beat["state"] != "paused":
        return str(doc["state"])
    parts = ["paused"]
    if beat["stopped_at"] is not None:
        parts.append(f"stopped {_when(beat['stopped_at'])}")
    if beat["note"]:
        parts.append(str(beat["note"]))
    elif beat["reason"]:
        parts.append(str(beat["reason"]))
    if beat["last_checkpoint"] is not None:
        parts.append(f"resumes from step {beat['last_checkpoint']}")
    return ", ".join(parts)


def _resumes_text(doc: dict[str, Any]) -> str:
    beat = doc["trainer"]
    if beat is None or not beat["resumes"]:
        return "none"
    return ", ".join(_when(t) for t in beat["resumes"])


def _texts(doc: dict[str, Any]) -> dict[str, str]:
    none = "not recorded"
    memory = doc["device_memory_bytes"]
    device = doc["device"]
    if device is not None and memory is not None:
        device = f"{device} ({memory / 2**30:.1f} GiB)"
    total = doc["total_steps"]
    return {
        "state": _state_text(doc),
        "resumes": _resumes_text(doc),
        "phase": doc["phase"] or none,
        "step": f"{doc['step']} of {total}" if total is not None else str(doc["step"]),
        "eta": "none" if doc["eta_seconds"] is None else f"about {_text(doc['eta_seconds'])}",
        "episodes_per_minute": none if doc["episodes_per_minute"] is None else f"{doc['episodes_per_minute']:.0f}",
        "wall": none if doc["wall_seconds"] is None else _text(doc["wall_seconds"]),
        "device": device or none,
    }


def _revision(folder: Path) -> str:
    """A short hash of the sizes and times of the files the pages come from: it changes when the pages do."""
    return hashlib.sha256(f"{_metrics_revision(folder)} {_replay_revision(folder)}".encode()).hexdigest()[:16]


def _replay_revision(folder: Path) -> str:
    """The part of `_revision` that comes from the replays and checkpoints."""
    digest = hashlib.sha256()
    digest.update(f"assets:{assets.version()}\n".encode())
    for name in FILE_FOLDERS:
        entries = []
        for path in sorted((folder / name).iterdir()) if (folder / name).is_dir() else ():
            try:
                stat = path.stat()
            except OSError:  # renamed or removed since the listing
                continue
            entries.append((path.name, stat.st_size if path.is_file() else 0, stat.st_mtime_ns))
        digest.update(f"{name}:{entries}\n".encode())
    return digest.hexdigest()[:16]


def _metrics_revision(folder: Path) -> str:
    """The part of `_revision` that comes from what the trainer logs: metrics, stages, exams and state."""
    digest = hashlib.sha256()
    digest.update(f"assets:{assets.version()}\n".encode())
    for name in (
        "config.yaml",
        "metrics.jsonl",
        "timing.jsonl",
        "stages.json",
        "exams.json",
        "exams_raw.json",
        core_alerts.AUDIT_FILE,
        "run.json",
        heartbeat.PHASE_NAME,
        *((heartbeat.HEARTBEAT_NAME,) if core_run.is_core_run(folder) else ()),
    ):
        path = folder / name
        stat = path.stat() if path.is_file() else None
        digest.update(f"{name}:{stat.st_size}:{stat.st_mtime_ns}\n".encode() if stat else f"{name}:-\n".encode())
    if core_run.is_core_run(folder):  # a heartbeat that goes stale changes the state while no file changes
        digest.update(f"{[s.state for s in core_run.stages(folder, time.time())]}\n".encode())
    return digest.hexdigest()[:16]


def metrics_document(folder: Path) -> dict[str, Any]:
    """Every numeric field of `metrics.jsonl` as a column, plus the expected ones the folder lacks."""
    rows = _rows(folder)
    keys = sorted({k for r in rows for k, v in r.items() if k not in base._SPECIAL_METRICS and base._is_number(v)})
    core = core_run.is_core_run(folder)
    return {
        "schema": SCHEMA,
        "keys": keys,
        "missing": [] if core else [k for k in EXPECTED_METRICS if k not in keys],
        "steps": [r["step"] for r in rows],
        "stages": [r.get("stage") for r in rows],
        "series": {k: [r[k] if base._is_number(r.get(k)) else None for r in rows] for k in keys},
        "plateaus": [
            {"stage": s["stage"], "from": s["plateau"]["from"], "to": s["plateau"]["to"]}
            for s in stages_document(folder)["stages"]
            if s.get("plateau") is not None
        ],
    }


def stages_document(folder: Path) -> dict[str, Any]:
    """Each stage: its state, passed or not, plateaued or not with its window, and its best checkpoint.

    `stages.json` may hold `plateaued` (bool), `plateau_from` and `plateau_to` (steps) and `best_checkpoint`
    (step) per stage. A stage without them is "not recorded".
    """
    if core_run.is_core_run(folder):
        stages = core_run.stages(folder, time.time())
        return {
            "schema": SCHEMA,
            "current": next((s.name for s in stages if s.state == "training"), stages[-1].name),
            "stages": [
                {
                    "stage": s.name,
                    "state": s.state,
                    "passed": None if s.exam is None else s.exam.passed,
                    "step": s.step,
                }
                for s in stages
            ],
        }
    curriculum = site._json(folder / "curriculum.json", curriculum_json(CURRICULUM))
    stages = curriculum.get("stages") if isinstance(curriculum, dict) else None
    names = [s["name"] for s in stages if isinstance(s, dict) and isinstance(s.get("name"), str)] if stages else []
    status = site._json(folder / "stages.json", {})
    status = site.paused_status(folder, status if isinstance(status, dict) else {})
    records = status.get("stages")
    records = records if isinstance(records, dict) else {}
    out = []
    for name in names:
        record = records.get(name)
        record = record if isinstance(record, dict) else {}
        state = record.get("state") if record.get("state") in site.STATES else "not started"
        window = None
        if base._is_number(record.get("plateau_from")) and base._is_number(record.get("plateau_to")):
            window = {"from": record["plateau_from"], "to": record["plateau_to"]}
        plateaued = record.get("plateaued")
        best = record.get("best_checkpoint")
        learning = record.get("learning")
        out.append(
            {
                "stage": name,
                "state": state,
                "passed": None if state in ("not started", "training", "paused", "exam pending") else state == "passed",
                "plateaued": plateaued if isinstance(plateaued, bool) else None,
                "plateau": window,
                "learning": learning if isinstance(learning, dict) else None,
                "best_checkpoint": int(best) if isinstance(best, int | float) and base._is_number(best) else None,
            }
        )
    return {"schema": SCHEMA, "current": status.get("current"), "stages": out}


def _yes_no(value: bool | None) -> str:
    return "not recorded" if value is None else ("yes" if value else "no")


PANEL_ROWS: Final = ("state", "resumes", "phase", "step", "eta", "episodes_per_minute", "wall", "device")


def _panel(doc: dict[str, Any], rows: tuple[str, ...] = PANEL_ROWS) -> str:
    cells = "".join(
        f'<dt>{texts.PROGRESS_ROWS[key]}</dt><dd data-field="{key}" data-when>{escape(doc["text"][key])}</dd>'
        for key in rows
    )
    return (
        f'<section class="panel" id="live-progress"><h2>{texts.PROGRESS_TITLE}</h2>'
        f'<dl>{cells}</dl><p><a href="metrics.html">{texts.PROGRESS_METRICS_LINK}</a></p></section>'
    )


def _stage_facts(entry: dict[str, Any]) -> str:
    best = "not recorded" if entry["best_checkpoint"] is None else f"step {entry['best_checkpoint']}"
    passed = "not decided yet" if entry["passed"] is None else _yes_no(entry["passed"])
    window = ""
    if entry["plateau"] is not None:
        window = f" (steps {entry['plateau']['from']:g} to {entry['plateau']['to']:g})"
    learning = ""
    if entry["learning"] is not None:
        info = entry["learning"]

        def cell(key: str) -> str:
            value = info.get(key)
            return "not recorded" if not base._is_number(value) else f"{value:g}"

        learning = (
            f"<dt>Learned? ({escape(str(info.get('metric')))})</dt><dd>warm start {cell('warm_start')}, "
            f"best {cell('best')}, scripted {cell('scripted')}</dd>"
        )
    return (
        '<section class="panel"><dl>'
        f"{learning}"
        f"<dt>Passed</dt><dd>{passed}</dd>"
        f"<dt>Plateaued</dt><dd>{_yes_no(entry['plateaued'])}{window}</dd>"
        f"<dt>Best checkpoint</dt><dd>{escape(best)}</dd></dl></section>"
    )


def _metrics_page(name: str, viewer: bool, crumb: tuple[str, str] | None = None) -> str:
    body = (
        f"<h1>{texts.METRICS_TITLE}</h1>"
        f'<p class="muted">{texts.METRICS_NOTE}</p>'
        f'<div id="metric-explorer" data-live="self"><label>{texts.METRICS_SMOOTHING} <input type="range" '
        'id="smooth" min="1" '
        f'max="50" value="1"> <span id="smooth-value">1</span> {texts.METRICS_POINTS}</label>'
        '<div id="metric-list"></div><div id="metric-missing" class="muted"></div>'
        '<div id="metric-charts"></div></div>'
    )
    return site.shell(name, crumb, "Metrics", "metrics.html", body, viewer=viewer)


def render_pages(folder: Path, viewer: bool = False, crumb: tuple[str, str] | None = None) -> dict[str, str]:
    """Every live page drawn from the folder now, by file name."""
    if core_run.is_core_run(folder):
        return _render_core(folder, viewer, crumb)
    run = replace(site._load(folder, folder / "_live", live=True), viewer=viewer, lazy_replays=True)
    pages = site.build_pages(run)
    name = str(run.config.get("name", run.folder.resolve().name))
    pages["metrics.html"] = _metrics_page(name, run.viewer)
    pages[player.PAGE] = site.player_page(run, live=True)
    panel = _panel(progress(folder, time.time()))
    entries = {site.slug(e["stage"]): e for e in stages_document(folder)["stages"]}
    out = {}
    for name, page in pages.items():
        extra = ""
        live_panel = name in ("index.html", "run.html")
        if live_panel:
            extra = panel
        elif name.startswith("stage-"):
            entry = entries.get(name.removeprefix("stage-").removesuffix(".html"))
            extra = _stage_facts(entry) if entry else ""
        out[name] = assets.stamp(_live_page(page, extra, live_panel))
    return out


def _live_page(page: str, extra: str, live_panel: bool) -> str:
    """A site page with `extra` on top and the script that keeps it up to date."""
    # The page revision covers what the page shows, not the progress panel (the script updates that one
    # in place), so a page is redrawn only when its own content changes.
    shown = page if live_panel else page.replace("<main>", f"<main>{extra}", 1)
    revision = hashlib.sha256(shown.encode()).hexdigest()[:16]
    html = page.replace("<main>", f'<main data-revision="{revision}">{extra}', 1)
    return html.replace(
        '<script src="site.js"></script>',
        f'<script src="site.js"></script>{texts.block("live")}<script src="ui.js"></script><script src="live.js">'
        "</script>",
        1,
    )


def _render_core(folder: Path, viewer: bool, crumb: tuple[str, str] | None = None) -> dict[str, str]:
    pages = core_site.build_pages(folder, crumb, viewer=viewer, lazy=True)
    pages["metrics.html"] = _metrics_page(folder.resolve().name, viewer, crumb)
    panel = _panel(
        _core_progress(folder, time.time()),
        ("state", "step", "seen"),
    )
    return {
        name: assets.stamp(
            _live_page(page, panel if name in ("index.html", "run.html") else "", name in ("index.html", "run.html"))
        )
        for name, page in pages.items()
    }


def render_page(folder: Path, name: str, viewer: bool = False) -> str | None:
    """The live page `name` drawn from the folder now, or None when there is no such page."""
    return render_pages(folder, viewer).get(name)


class PageCache:
    """The latest built pages. One thread rebuilds them when the run folder changes; requests only read.

    The first build happens in `__init__`, so the server never answers before it has pages. A failed
    rebuild (a file half written) keeps the last good pages and is tried again at the next change.
    """

    def __init__(
        self,
        folder: Path,
        interval: float = POLL_SECONDS,
        viewer: bool = False,
        crumb: tuple[str, str] | None = None,
    ) -> None:
        self.folder = folder
        self.crumb = crumb
        self.viewer = viewer
        self.interval = interval
        self.pages: dict[str, str] = {}
        self.error: str | None = None
        self.revision = ""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self.refresh()

    def refresh(self) -> None:
        try:
            revision = _revision(self.folder)
            if revision == self.revision and self.pages:
                return
            if self.crumb is not None:
                self.pages = render_pages(self.folder, self.viewer, self.crumb)
            else:
                self.pages = render_pages(self.folder, True) if self.viewer else render_pages(self.folder)
            self.revision = revision
            self.error = None
        except Exception as error:  # one bad rebuild must not stop the thread that rebuilds the pages
            self.error = f"{type(error).__name__}: {error}"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self.refresh()


def is_level_root(folder: Path) -> bool:
    """Whether `folder` holds core runs and nothing else that a sweep page would list."""
    return runs.serves_live(folder) and not any(run.name for run in runs.discover(folder))


def _levels_page(folder: Path, run: str = "") -> str:
    """The overview of all runs below `folder`, or of the run named `run`."""
    found = runs.discover(folder)
    only = next((r for r in found if r.name == run), None) if run else None
    nested = only is None and any(r.name for r in found)
    body = runs.comparison(found, folder.resolve().name, only)
    if exams := core_run.read_exams(folder / run):
        body += site._section("02", "Exams", core_site._exam_tables(exams))
    page = runs.root_shell(texts.RUNS["runs" if nested else "levels"], "../index.html" if run else None, body)
    # `live.js` asks `api/levels` whether this page changed, and redraws it in place when it did.
    return assets.stamp(_live_page(page, "", True).replace("<main ", "<main data-levels ", 1))


def _levels_document(folder: Path, run: str = "") -> dict[str, Any]:
    page = _levels_page(folder, run)
    found = re.search(r'data-revision="([0-9a-f]+)"', page)
    assert found is not None  # `_levels_page` always sets it
    listed = [r for r in runs.discover(folder) if not run or r.name == run]
    return {
        "schema": SCHEMA,
        "levels": runs.names(listed),
        "revision": found.group(1),
        "asset_version": assets.version(),
    }


def _asset(path: str) -> tuple[bytes, str] | None:
    """The body and content type of a script, style sheet or icon the pages use, or None."""
    if path in _ICON_PATHS:
        name = _ICON_PATHS[path]
        return icon_bytes(name), "image/svg+xml" if name.endswith(".svg") else "image/png"
    if path not in ("/site.css", "/site.js", "/live.js", "/player.js", "/ui.js"):
        return None
    source = _JS if path == "/live.js" else Path(site.__file__).parent / "templates" / "site" / path[1:]
    kind = "text/css" if path.endswith(".css") else "text/javascript"
    return source.read_bytes(), f"{kind}; charset=utf-8"


_DOCUMENTS: Final = {"/api/metrics": metrics_document, "/api/stages": stages_document}


def _json_bytes(document: Any) -> bytes:
    return json.dumps(document, sort_keys=True).encode("utf-8")


class _Handler(BaseHTTPRequestHandler):
    server: LiveServer  # ty: ignore[incompatible-mutable-override]

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _missing(self) -> None:
        self._send(HTTPStatus.NOT_FOUND, b"not found\n", "text/plain; charset=utf-8")

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        if not self.server.hosts.allows(self.headers.get("Host")):
            self._send(HTTPStatus.FORBIDDEN, b"forbidden\n", "text/plain; charset=utf-8")
            return
        path = unquote(urlsplit(self.path).path)
        folder = self.server.folder
        try:
            if self.server.levels:
                self._level(path)
            else:
                self._route(folder, path, self.server.cache)
        except (base.DashboardError, OSError) as error:
            self._send(
                HTTPStatus.SERVICE_UNAVAILABLE,
                f"The run folder cannot be read yet: {error}\n".encode(),
                "text/plain; charset=utf-8",
            )

    def _redirect(self, location: str) -> None:
        self.send_response(HTTPStatus.FOUND)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _overview(self, path: str, run: str = "") -> bool:
        """Answer the page or document of a parent folder; False when `path` is neither."""
        if path in ("/", "/index.html"):
            page = _levels_page(self.server.folder, run)
            self._send(HTTPStatus.OK, page.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/levels":
            document = _levels_document(self.server.folder, run)
            self._send(HTTPStatus.OK, _json_bytes(document), "application/json")
        else:
            return False
        return True

    def _level(self, path: str) -> None:
        """A parent of runs: its own page compares them, and each level is served below its names."""
        if self._overview(path):
            return
        root = self.server.folder
        found = runs.discover(root)
        match = runs.resolve(found, path)
        if match is None:
            if (asset := _asset(path)) is not None:
                self._send(HTTPStatus.OK, *asset)
            else:
                self._missing()
            return
        run, level, rest = match
        if rest is None:
            self._redirect(quote(path, safe="/") + "/")
        elif level is None:
            if self._overview(rest, run.name):
                return
            if (asset := _asset(rest)) is not None:
                self._send(HTTPStatus.OK, *asset)
            else:
                self._missing()
        else:
            page = "index.html" if rest == "/" else rest[1:]
            bar = runs.switcher(found, root.resolve().name, run, level, page)
            self._route(level.folder, rest, self.server.level_cache(level.folder, bar_depth=bool(run.name)), bar)

    def _route(self, folder: Path, path: str, cache: PageCache, bar: str = "") -> None:
        if path == "/":
            path = "/index.html"
        if path == "/api/progress":
            document = {**progress(folder, time.time()), "asset_version": assets.version()}
            self._send(HTTPStatus.OK, _json_bytes(document), "application/json")
        elif path in _DOCUMENTS:
            self._send(HTTPStatus.OK, _json_bytes(_DOCUMENTS[path](folder)), "application/json")
        elif path.startswith("/api/replays/"):
            self._replays(folder, path.removeprefix("/api/replays/"))
        elif path == "/api/resim":
            self._resim(folder, urlsplit(self.path).query)
        elif (asset := _asset(path)) is not None:
            self._send(HTTPStatus.OK, *asset)
        elif self.server.viewer_folder is not None and self._viewer(path, bar):
            return
        elif re.fullmatch(r"/[A-Za-z0-9_.-]+\.html", path):
            self._built(cache, path[1:], bar)
        else:
            self._file(folder, path)

    def _replays(self, folder: Path, name: str) -> None:
        """The list of replays (`index.json`) or one checkpoint (`step-N.json`); the step is digits only."""
        if name == "index.json":
            self._send(HTTPStatus.OK, _json_bytes(player.replay_index(folder)), "application/json")
            return
        found = re.fullmatch(r"step-([0-9]{1,8})\.json", name)
        body = self.server.replay(folder, int(found.group(1))) if found else None
        if body is None:
            self._missing()
        else:
            self._send(HTTPStatus.OK, body, "application/json")

    def _built(self, cache: PageCache, name: str, bar: str) -> None:
        """A page of the latest build, with the bar of runs and levels when there is one."""
        html = cache.pages.get(name)
        if cache.error is not None:
            raise base.DashboardError(cache.error)
        if html is None and bar:  # a switch to a level that lacks this page
            self._redirect("index.html")
        elif html is None:
            self._missing()
        else:
            html = runs.add_switcher(html, bar) if bar else html
            self._send(HTTPStatus.OK, html.encode("utf-8"), "text/html; charset=utf-8")

    def _viewer(self, path: str, bar: str = "") -> bool:
        """Answer a request for a 3D viewer file; False when `path` is not one."""
        root = self.server.viewer_folder
        assert root is not None
        names = {f"/{map3d.PAGE}", f"/{map3d.SCRIPT}", f"/{map3d.THREE}"}
        if path not in names and not re.fullmatch(rf"/{map3d.DATA_FOLDER}/[A-Za-z0-9_.-]+\.js", path):
            return False
        name = path.removeprefix(f"/{map3d.DATA_FOLDER}/").removesuffix(".js")
        if path not in names:
            self._map_data(name)
            return True
        body = self.server.viewer_file(path[1:])
        if body is None:
            self._missing()
            return True
        if bar and path.endswith(".html"):
            body = runs.add_switcher(body.decode("utf-8"), bar).encode("utf-8")
        kind = "text/html" if path.endswith(".html") else "text/javascript"
        self._send(HTTPStatus.OK, body, f"{kind}; charset=utf-8")
        return True

    def _map_data(self, name: str) -> None:
        """The 3D data of one map, built when the page first asks for it."""
        if name not in self.server.map_names:
            self._missing()
            return
        assert self.server.maps_dir is not None
        try:
            with self.server.map_lock:  # one build at a time: a map takes much memory
                body = map_cache.map_data(self.server.maps_dir, name, self.server.map_cache)
        except Exception as error:  # a broken export must answer, not drop the connection
            message = f"The map {name} cannot be drawn: {error}\n".encode()
            self._send(HTTPStatus.SERVICE_UNAVAILABLE, message, "text/plain; charset=utf-8")
            return
        self._send(HTTPStatus.OK, body, "text/javascript; charset=utf-8")

    def _resim(self, folder: Path, query: str) -> None:
        """Re-simulate one episode (`step` and `episode` in the query); the answer is what the player shows."""
        try:
            values = parse_qs(query, strict_parsing=True)
            step, episode = (int(values[key][0]) for key in ("step", "episode"))
        except (ValueError, KeyError):
            self._send(HTTPStatus.BAD_REQUEST, b"needs a step and an episode\n", "text/plain; charset=utf-8")
            return
        self._send(HTTPStatus.OK, _json_bytes(player.rebuilt(folder, step, episode)), "application/json")

    def _file(self, folder: Path, path: str) -> None:
        parts = [p for p in path.split("/") if p]
        if len(parts) < 2 or parts[0] not in FILE_FOLDERS or "\0" in path:
            self._missing()
            return
        root = folder.resolve()
        try:
            target = (root / Path(*parts)).resolve()
        except (OSError, ValueError, RuntimeError):
            self._missing()
            return
        allowed = root / parts[0]
        if not target.is_relative_to(allowed) or not target.is_file():
            self._missing()
            return
        kind = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        self._send(HTTPStatus.OK, target.read_bytes(), kind)


class LiveServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        folder: Path,
        port: int,
        host: str = HOST,
        maps_dir: Path | None = None,
        hosts: HostRule | None = None,
        *,
        cache_dir: Path | None = None,
    ) -> None:
        self.hosts = hosts if hosts is not None else HostRule(host)
        super().__init__((host, port), _Handler)
        self.folder = folder
        self.maps_dir = maps_dir
        self.map_cache = cache_dir if cache_dir is not None else map_cache.default_folder()
        self.map_names: frozenset[str] = frozenset()
        self.map_lock = threading.Lock()
        self._viewer_lock = threading.Lock()
        # The bytes of the checkpoints asked for last, with the `rev` they were made at.
        self._replays: dict[tuple[Path, int], tuple[str, bytes]] = {}
        self._replay_lock = threading.Lock()
        self._viewer_version = ""
        # The viewer page lives in a temporary folder of this machine; the data of a map is made on request.
        self._viewer_files = tempfile.TemporaryDirectory(prefix="map3d-") if maps_dir is not None else None
        self.viewer_folder = Path(self._viewer_files.name) if self._viewer_files is not None else None
        if maps_dir is not None and self.viewer_folder is not None:
            try:
                names = map3d.viewer_maps(maps_dir)
                self.map_names = frozenset(names)
                self._viewer_version = assets.version()
                map3d.write_page(names, self.viewer_folder, dashboard=True)
            except BaseException:
                self.server_close()
                raise
        # A parent of runs has one page cache for each level, made when the level is first opened.
        self.levels = runs.holds_runs(folder)
        self._level_caches: dict[Path, PageCache] = {}
        self._level_lock = threading.Lock()
        self._serving = False
        if not self.levels:
            self.cache = PageCache(folder, viewer=maps_dir is not None)

    def replay(self, folder: Path, step: int) -> bytes | None:
        """One checkpoint of the player as JSON, or None when the step has no replay."""
        with self._replay_lock:  # one at a time: a large replay takes much memory
            rev = player.replay_revision(folder, step)
            if rev is None:
                return None
            known = self._replays.pop((folder, step), None)
            if known is None or known[0] != rev:
                known = (rev, _json_bytes(player.checkpoint_data(folder, step)))
            self._replays[(folder, step)] = known
            if len(self._replays) > REPLAYS_KEPT:
                del self._replays[next(iter(self._replays))]
            return known[1]

    def viewer_file(self, name: str) -> bytes | None:
        """A file of the 3D viewer, written again first when the assets changed since it was written."""
        assert self.viewer_folder is not None
        with self._viewer_lock:  # no request reads a file while it is written
            version = assets.version()
            if version != self._viewer_version:
                map3d.write_page(sorted(self.map_names), self.viewer_folder, dashboard=True)
                self._viewer_version = version
            target = self.viewer_folder / name
            return target.read_bytes() if target.is_file() else None

    def level_cache(self, folder: Path, bar_depth: bool = False) -> PageCache:
        """The page cache of a level. Only the levels opened last keep theirs, so that the threads stay few."""
        with self._level_lock:
            cache = self._level_caches.pop(folder, None)
            if cache is None:
                crumb = (
                    ("../../index.html", texts.RUNS["all_runs"])
                    if bar_depth
                    else ("../index.html", texts.RUNS["all_levels"])
                )
                cache = PageCache(folder, viewer=self.maps_dir is not None, crumb=crumb)
                if self._serving:
                    cache.start()
            self._level_caches[folder] = cache  # last: the one used last
            while len(self._level_caches) > MAX_LEVEL_CACHES:
                self._level_caches.pop(next(iter(self._level_caches))).stop()
            return cache

    def server_close(self) -> None:
        super().server_close()
        if self._viewer_files is not None:
            self._viewer_files.cleanup()

    def serve_forever(self, poll_interval: float = 0.5) -> None:
        with self._level_lock:
            self._serving = True
            caches = list(self._level_caches.values()) if self.levels else [self.cache]
            for cache in caches:
                cache.start()
        try:
            super().serve_forever(poll_interval)
        finally:
            with self._level_lock:
                self._serving = False
                for cache in self._level_caches.values() if self.levels else [self.cache]:
                    cache.stop()


def make_server(
    folder: Path,
    port: int = 8000,
    host: str = HOST,
    maps_dir: Path | None = None,
    hosts: HostRule | None = None,
    *,
    cache_dir: Path | None = None,
) -> LiveServer:
    """A server for the run folder, on 127.0.0.1 unless `host` says otherwise; port 0 picks a free port.

    A request is answered only when `hosts` allows its Host header; by default it names the loopback address,
    `localhost` or `host`.
    """
    if not folder.is_dir():
        raise base.DashboardError(f"{folder} is not a folder")
    return LiveServer(folder, port, host, maps_dir, hosts, cache_dir=cache_dir)


def serve(
    folder: Path,
    port: int,
    announce: Callable[[str], None],
    host: str = HOST,
    maps_dir: Path | None = None,
    *,
    hosts: HostRule | None = None,
    cache_dir: Path | None = None,
) -> None:
    """Serve until Ctrl-C, then close the socket. `folder` is a run folder or a parent of the runs of the levels.
    `maps_dir` (the folder of `sim export-regions`) adds the 3D viewer, whose map data is kept in `cache_dir`."""
    server = make_server(folder, port, host, maps_dir, hosts, cache_dir=cache_dir)
    announce(f"http://{host}:{server.server_address[1]}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
