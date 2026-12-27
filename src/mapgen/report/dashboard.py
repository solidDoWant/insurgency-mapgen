"""The training dashboard: one static HTML page drawn from a training run folder.

The run folder holds `config.yaml`, `metrics.jsonl` (one JSON object per line with a `step`), `checkpoints/`
(one file or folder for each checkpoint), `exams.json` (the trainer's exams) or `exams/*.json` (one result per
exam) and `replays/` (the recorded
rounds and their videos). Any of them may be missing early in a run. The page is one file with its CSS inline
and its curves drawn as inline SVG: no server, no script, no network fetch. Links to replays are relative to
the page. Jinja2 escapes every text taken from the folder. The same folder gives the same bytes.
"""

import json
import math
import os
import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final
from urllib.parse import quote

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from mapgen.report import core_run, level1_run
from mapgen.sim.metric_help import help_for

DASHBOARD_FILE: Final = "dashboard.html"
VIDEO_SUFFIXES: Final = (".mp4", ".gif")
REPLAY_SUFFIXES: Final = (".mp4", ".gif", ".npz")
_SPECIAL_METRICS: Final = frozenset({"step", "rounds_per_minute", "workers", "stage", "phase_step"})
_MAX_FILE_BYTES: Final = 256 * 1024 * 1024

_ENVIRONMENT = Environment(
    loader=FileSystemLoader(Path(__file__).parent / "templates"),
    autoescape=select_autoescape(["html"]),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)


class DashboardError(Exception):
    """The run folder cannot be read."""


def _number(value: float) -> str:
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return text if text != "-0" else "0"


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _read_text(path: Path) -> str:
    if path.stat().st_size > _MAX_FILE_BYTES:
        raise DashboardError(f"{path} is too large")
    return path.read_text(encoding="utf-8")


def _read_config(folder: Path) -> dict[str, Any]:
    path = folder / "config.yaml"
    if not path.is_file():
        return {}
    try:
        data = YAML(typ="safe", pure=True).load(_read_text(path))
    except (YAMLError, UnicodeDecodeError) as error:
        raise DashboardError(f"{path}: {error}") from error
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise DashboardError(f"{path} must hold a mapping")
    return {str(key): value for key, value in data.items()}


def _read_metrics(folder: Path, partial_tail: bool = False) -> list[dict[str, Any]]:
    """The rows sorted by step. With `partial_tail`, a last line that is not yet whole (a run is writing) is skipped."""
    path = folder / "metrics.jsonl"
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        lines = _read_text(path).splitlines()
    except UnicodeDecodeError as error:
        raise DashboardError(f"{path}: {error}") from error
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as error:
            if partial_tail and number == len(lines):
                continue
            raise DashboardError(f"{path} line {number}: {error}") from error
        if not isinstance(row, dict) or not _is_number(row.get("step")):
            raise DashboardError(f"{path} line {number}: needs an object with a numeric step")
        rows.append(row)
    if level1_run.is_level1(_read_config(folder)):
        return level1_run.level1_rows(rows)
    return sorted(rows, key=lambda row: row["step"])


def _read_trainer_exams(folder: Path) -> list[dict[str, Any]]:
    """The exams in the trainer's single `exams.json`, one row for each checkpoint."""
    path = folder / "exams.json"
    if not path.is_file():
        return []
    try:
        data = json.loads(_read_text(path))
    except (ValueError, UnicodeDecodeError) as error:
        raise DashboardError(f"{path}: {error}") from error
    entries = data.get("exams") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not all(isinstance(e, dict) and _is_number(e.get("step")) for e in entries):
        raise DashboardError(f"{path} must hold an `exams` list of objects with a numeric step")
    exams: list[dict[str, Any]] = []
    for entry in sorted(entries, key=lambda e: e["step"]):
        scores: list[tuple[str, str]] = []
        for split in ("training", "holdout"):
            results = entry.get(split)
            if not isinstance(results, dict):
                continue
            for who in ("policy", "scripted"):
                values = results.get(who)
                if isinstance(values, dict):
                    scores.extend(
                        (f"{split} {who} {k}", _number(v) if _is_number(v) else str(v))
                        for k, v in sorted(values.items())
                    )
        improved = entry.get("improved_over_warm_start")
        summary = "" if improved is None else f"Improved over the warm start: {'yes' if improved else 'no'}"
        exams.append(
            {
                "name": f"step-{int(entry['step']):08d}",
                "checkpoint": f"step-{int(entry['step']):08d}",
                "stage": str(entry.get("phase", "")),
                "summary": summary,
                "scores": scores,
                "elo": [],
            }
        )
    return exams


def _read_exams(folder: Path) -> list[dict[str, Any]]:
    exams = _read_trainer_exams(folder)
    for path in sorted((folder / "exams").glob("*.json")):
        try:
            data = json.loads(_read_text(path))
        except (ValueError, UnicodeDecodeError) as error:
            raise DashboardError(f"{path}: {error}") from error
        if not isinstance(data, dict):
            raise DashboardError(f"{path} must hold an object")
        scores = data.get("scores", {})
        elo = data.get("elo", {})
        if not isinstance(scores, dict) or not isinstance(elo, dict):
            raise DashboardError(f"{path}: scores and elo must be objects")
        exams.append(
            {
                "name": path.stem,
                "checkpoint": str(data.get("checkpoint", "")),
                "stage": str(data.get("stage", "")),
                "summary": str(data.get("summary", "")),
                "scores": [(str(k), _number(v) if _is_number(v) else str(v)) for k, v in sorted(scores.items())],
                "elo": [(str(k), _number(v) if _is_number(v) else str(v)) for k, v in sorted(elo.items())],
            }
        )
    return exams


def _core_exams(folder: Path) -> list[dict[str, Any]]:
    """The exam results of a core run as the rows of the page."""
    verdicts = {True: "Passed. ", False: "Not passed. ", None: ""}
    return [
        {
            "name": f"exam {number}",
            "checkpoint": exam.checkpoint,
            "stage": exam.stage,
            "summary": verdicts[exam.passed] + exam.summary,
            "scores": [(str(k), _number(v) if _is_number(v) else str(v)) for k, v in sorted(exam.scores.items())],
            "elo": [] if exam.elo is None else [("elo", _number(exam.elo))],
        }
        for number, exam in enumerate(core_run.read_exams(folder), 1)
    ]


def _relative_link(target: Path, page_folder: Path) -> str:
    return quote(Path(os.path.relpath(target, page_folder)).as_posix())


def natural_key(text: str) -> list[tuple[int, int, str]]:
    """A sort key that orders digit runs by value: 2 before 10, step-9 before step-10."""
    return [(0, int(part), "") if part.isdigit() else (1, 0, part) for part in re.split(r"(\d+)", text) if part]


def _listing(folder: Path, page_folder: Path, suffixes: tuple[str, ...] | None) -> list[dict[str, str]]:
    if not folder.is_dir():
        return []
    entries = sorted(
        (p for p in folder.iterdir() if suffixes is None or p.suffix in suffixes), key=lambda p: natural_key(p.name)
    )
    return [{"name": p.name, "link": _relative_link(p, page_folder)} for p in entries]


def _with_videos(checkpoints: list[dict[str, str]], folder: Path, page_folder: Path) -> list[dict[str, str]]:
    """Each checkpoint with the link of its replay video (`replays/<checkpoint stem>.mp4` or `.gif`), if any."""
    for item in checkpoints:
        item["video"] = ""
        stem = item["name"].split(".", 1)[0]
        for suffix in VIDEO_SUFFIXES:
            video = folder / "replays" / f"{stem}{suffix}"
            if video.is_file():
                item["video"] = _relative_link(video, page_folder)
                break
    return checkpoints


def _curve(rows: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    points = [(float(r["step"]), float(r[key])) for r in rows if _is_number(r.get(key))]
    if not points:
        return None
    width, height, pad = 360.0, 140.0, 8.0
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_low, x_high = min(xs), max(xs)
    y_low, y_high = min(ys), max(ys)

    def scale(value: float, low: float, high: float, size: float) -> float:
        return pad + (size - 2 * pad) * (0.5 if high == low else (value - low) / (high - low))

    path = " ".join(
        f"{scale(x, x_low, x_high, width):.1f},{height - scale(y, y_low, y_high, height):.1f}" for x, y in points
    )
    return {
        "key": key,
        "points": path,
        "width": int(width),
        "height": int(height),
        "first": _number(ys[0]),
        "last": _number(ys[-1]),
        "low": _number(y_low),
        "high": _number(y_high),
        "steps": _number(x_high),
    }


_BADGES: Final = {"retrain": "stale", "reexamine-failed": "stale", "reexamined": "re-examined"}
# The records the pins write into `run.json`, in the order they are shown, with the label of each.
_PINNED_LEVELS: Final = (("level1", "Level-1 checkpoint"), ("level0", "Level-0 checkpoint"))


def _text_list(value: object) -> str:
    return "; ".join(str(v) for v in value) if isinstance(value, list) else ""


def pins_of(info: object) -> list[dict[str, str]]:
    """The lower-level checkpoints a `run.json` record says the run pinned: the short sha256, the fingerprint and a
    badge (`stale` when the pin refused the checkpoint, `re-examined` when a model differed and the exams passed,
    else none), with the fields that differ, the refusal reason and the failing exam rules when present."""
    if not isinstance(info, dict):
        return []
    pins: list[dict[str, str]] = []
    for key, label in _PINNED_LEVELS:
        record = info.get(key)
        if not isinstance(record, dict):
            continue
        digest = record.get("sha256")
        check = record.get("check")
        pins.append(
            {
                "label": label,
                "source": str(record.get("source", "")),
                "sha256": digest[:12] if isinstance(digest, str) else "",
                "fingerprint": json.dumps(record["fingerprint"], sort_keys=True) if "fingerprint" in record else "",
                "badge": _BADGES.get(check, "") if isinstance(check, str) else "",
                "fields": _text_list(record.get("fields")) or _text_list(record.get("models_changed")),
                "reason": str(record.get("reason", "")),
                "failing": _text_list(record.get("failing")),
            }
        )
    return pins


def _read_pins(folder: Path) -> list[dict[str, str]]:
    """`pins_of` the folder's `run.json`, or nothing when it has none."""
    path = folder / "run.json"
    if not path.is_file():
        return []
    try:
        return pins_of(json.loads(_read_text(path)))
    except (ValueError, UnicodeDecodeError) as error:
        raise DashboardError(f"{path}: {error}") from error


def dashboard_html(folder: Path, page_folder: Path | None = None) -> str:
    """The page for one run folder; `page_folder` is where the page will be written (for relative links)."""
    if not folder.is_dir():
        raise DashboardError(f"{folder} is not a folder")
    where = page_folder if page_folder is not None else folder
    core = core_run.is_core_run(folder)
    config = core_run.run_info(folder) if core else _read_config(folder)
    rows = core_run.read_metrics(folder).rows if core else _read_metrics(folder)
    keys = sorted({k for r in rows for k, v in r.items() if k not in _SPECIAL_METRICS and _is_number(v)})
    curves = [c for c in (_curve(rows, key) for key in keys) if c is not None]
    speed = _curve(rows, "rounds_per_minute")
    last = rows[-1] if rows else {}
    stage = next((str(r["stage"]) for r in reversed(rows) if "stage" in r), str(config.get("stage", "")))
    if core:
        stage = "; ".join(f"{s.name}: {s.state}" for s in core_run.stages(folder, time.time(), rows))
        for curve in curves:
            info = help_for(curve["key"])
            curve["key"] = info.variant_label if info else curve["key"]
    summary: Mapping[str, str] = {
        "stage": stage,
        "steps": _number(float(last["step"])) if rows else "",
        "rounds_per_minute": _number(float(last["rounds_per_minute"]))
        if _is_number(last.get("rounds_per_minute"))
        else "",
        "workers": _number(float(last["workers"])) if _is_number(last.get("workers")) else "",
    }
    return _ENVIRONMENT.get_template("dashboard.html").render(
        title=folder.resolve().name if core else str(config.get("name", folder.resolve().name)),
        summary=summary,
        pins=[] if core else _read_pins(folder),
        config=[(k, json.dumps(v, sort_keys=True, default=str)) for k, v in sorted(config.items())],
        curves=curves,
        speed=speed,
        exams=_core_exams(folder) if core else _read_exams(folder),
        checkpoints=_with_videos(_listing(folder / "checkpoints", where, None), folder, where),
        replays=_listing(folder / "replays", where, REPLAY_SUFFIXES),
    )


def write_dashboard(folder: Path, out: Path | None = None) -> Path:
    """Write the page, by default `dashboard.html` in the run folder; return its path."""
    target = out if out is not None else folder / DASHBOARD_FILE
    html = dashboard_html(folder, target.parent)
    target.write_text(html, encoding="utf-8")
    return target
