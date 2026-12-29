"""The runs and levels below one folder: finding them, switching between them and comparing them.

A run is a folder of core runs, one for each level; core runs directly below the served folder are the levels
of one more run. The folder is looked through again at each request, so a new run appears without a restart.
A folder listing is read again only when the folder's change time moved, and `run.json` only when the file did.
A request names a run or a level by its listed name; no path is ever built from the text of a request.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Final
from urllib.parse import quote

from mapgen.report import copy as texts
from mapgen.report import core_alerts, core_play, core_run, site, sweep_site
from mapgen.report import dashboard as base
from mapgen.report.site_charts import number
from mapgen.sim import heartbeat

LEVEL_COLUMNS: Final = (0, 1, 2)  # always shown in the comparison, so that a missing level is seen
OPEN_RUNS: Final = 3  # the others are folded
NOT_CHECKED: Final = texts.NOT_CHECKED
_SUMMARY_FILES: Final = (
    "run.json",
    "metrics.jsonl",
    "stages.json",
    "exams.json",
    "exams_raw.json",
    "best_checkpoint.json",
    core_alerts.AUDIT_FILE,
)

_listings: dict[Path, tuple[int, list[str]]] = {}
_core: dict[Path, tuple[tuple[int, int], bool]] = {}
_summaries: dict[Path, tuple[object, dict[str, str]]] = {}


@dataclass(frozen=True)
class Level:
    name: str  # the folder's name
    folder: Path
    number: int | None  # 0, 1 or 2 from `run.json`, None when it names none


@dataclass(frozen=True)
class Run:
    name: str  # "" for the levels directly below the served folder
    levels: tuple[Level, ...]


def _listable(name: str) -> bool:
    if name.startswith("."):
        return False
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _folders(folder: Path) -> list[str]:
    """The names of the folders in `folder`; nothing when it cannot be read."""
    try:
        stamp = folder.stat().st_mtime_ns
        found = _listings.get(folder)
        if found is None or found[0] != stamp:
            names = sorted(p.name for p in folder.iterdir() if _listable(p.name) and p.is_dir())
            found = _listings[folder] = (stamp, names)
    except OSError:
        return []
    return found[1]


def _is_core(folder: Path) -> bool:
    try:
        stat = (folder / "run.json").stat()
    except OSError:
        return False
    signature = (stat.st_mtime_ns, stat.st_size)
    found = _core.get(folder)
    if found is None or found[0] != signature:
        found = _core[folder] = (signature, core_run.is_core_run(folder))
    return found[1]


def _level(folder: Path) -> Level:
    return Level(folder.name, folder, core_run.LEVELS.get(str(core_run.run_info(folder).get("level"))))


def discover(root: Path) -> list[Run]:
    """The runs below `root`: the levels directly in it first, then the others, the highest name first."""
    direct: list[Level] = []
    nested: list[Run] = []
    for name in _folders(root):
        child = root / name
        if _is_core(child):
            direct.append(_level(child))
        elif not (sweep_site.is_run(child) or sweep_site.is_sweep(child)):
            levels = tuple(_level(child / n) for n in _folders(child) if _is_core(child / n))
            if levels:
                nested.append(Run(name, levels))
    nested.sort(key=lambda r: base.natural_key(r.name), reverse=True)
    return ([Run("", tuple(direct))] if direct else []) + nested


def holds_runs(folder: Path) -> bool:
    """Whether the live server shows `folder` as a parent of runs."""
    if not folder.is_dir() or sweep_site.is_run(folder) or sweep_site.is_sweep(folder):
        return False
    return bool(discover(folder))


def serves_live(folder: Path) -> bool:
    """Whether a folder that also looks like a parent of sweeps is served live: it holds no sweep, and either
    runs with levels or nothing but levels."""
    if not holds_runs(folder) or any(sweep_site.is_sweep(folder / n) for n in _folders(folder)):
        return False
    found = discover(folder)
    return any(r.name for r in found) or [level.name for level in found[0].levels] == [
        name for _, name, _ in sweep_site._children(folder)
    ]


def _address(run: str, *parts: str) -> str:
    return "/".join(quote(p, safe="") for p in (run, *parts) if p)


def _short(level: Level) -> str:
    return level.name if level.number is None else f"L{level.number} ({level.name})"


def _same_level(run: Run, level: Level) -> Level:
    """The level of `run` that a switch from `level` goes to."""
    for matches in (lambda x: x.name == level.name, lambda x: x.number == level.number):
        for other in run.levels:
            if matches(other):
                return other
    return run.levels[0]


def switcher(found: list[Run], root: str, run: Run, level: Level, page: str) -> str:
    """The bar with every run and the levels of this one. Each link keeps the page."""
    up = "../" * (2 if run.name else 1)

    def link(target: Run, to: Level, text: str, current: bool) -> str:
        mark = ' aria-current="page"' if current else ""
        return f'<a href="{up}{_address(target.name, to.name, page)}"{mark}>{escape(text)}</a>'

    levels = "".join(link(run, x, _short(x), x.name == level.name) for x in run.levels)
    runs = ""
    if len(found) > 1:
        listed = "".join(link(r, _same_level(r, level), r.name or root, r.name == run.name) for r in found)
        runs = (
            f'<details id="run-list"><summary>{escape(texts.RUNS["run"].format(name=run.name or root))}</summary>'
            f'<div class="runs">{listed}</div></details>'
        )
    return (
        f'<nav class="switcher" aria-label="{texts.RUNS["bar"]}">{runs}'
        f'<span class="levels">{texts.RUNS["level"]} {levels}</span></nav>'
    )


def add_switcher(page: str, bar: str) -> str:
    """`page` with the bar below its header, or at the top of a page without one."""
    if "</header>" in page:
        return page.replace("</header>", f"</header>{bar}", 1)
    return page.replace("<body>", f"<body>{bar}", 1)


def _collisions(folder: Path) -> str:
    document = core_run._document(folder / core_alerts.AUDIT_FILE)
    if document is None:
        return NOT_CHECKED
    count = len(core_alerts.findings(folder))
    if count:
        return texts.RUNS["found"].format(count=count)
    return texts.RUNS["none_found"] if core_alerts.is_audit(document) else NOT_CHECKED


def _summarise(folder: Path) -> dict[str, str]:
    """The rows of one level's column, by their label."""
    label = texts.RUN_ROWS
    rows = core_run.read_metrics(folder).rows
    exams = core_run.read_exams(folder)
    stage = core_run.stages(folder, time.time(), rows)[-1]
    out = {label["state"]: stage.state, label["step"]: str(int(rows[-1]["step"])) if rows else core_play.NOT_MEASURED}
    latest = core_play.by_stage(exams)[0][1][-1] if exams else None
    if latest is None:
        out[label["exam"]] = NOT_CHECKED
    else:
        verdict = texts.EXAM_VERDICTS[latest.passed]
        out[label["exam"]] = " ".join(filter(None, (latest.stage, latest.checkpoint))) + f": {verdict}"
    measures = {m.key: m for _, group in core_play.GROUPS for m in group}
    for names in core_play.TRACKED:
        key = next((n for n in names if latest is not None and core_play._value(latest, n) is not None), names[-1])
        value = None if latest is None else core_play._value(latest, key)
        missing = NOT_CHECKED if latest is None else core_play.NOT_MEASURED
        name = measures[names[-1]].label
        out[name] = missing if value is None else number(value) + (measures[key].unit or "")
        if key != names[-1] and value is not None:
            out[name] += f" ({measures[key].label.lower()})"
    best = core_run._document(folder / "best_checkpoint.json")
    if isinstance(best, dict) and best.get("name"):
        gate = best.get("gate_score")
        name = str(best["name"])
        scored = texts.RUNS["gate_score"]
        out[label["best"]] = scored.format(name=name, score=number(float(gate))) if core_run.is_number(gate) else name
    none = texts.RUNS["none_of_these"]
    stalled = site.unchanged_keys(rows, core_alerts.WATCHED)
    out[label["regressions"]] = NOT_CHECKED if latest is None else str(core_alerts.regression_count(exams) or none)
    out[label["stalled"]] = ", ".join(stalled) if stalled else (none if len(rows) >= 3 else NOT_CHECKED)
    out[label["collisions"]] = _collisions(folder)
    return out


def _signature(folder: Path) -> object:
    stats = []
    for name in _SUMMARY_FILES:
        try:
            stat = (folder / name).stat()
        except OSError:
            stats.append(None)
        else:
            stats.append((stat.st_mtime_ns, stat.st_size))
    beat = heartbeat.run_state(folder, time.time())
    return (*stats, beat["state"] if beat else None)


def summary(folder: Path) -> dict[str, str]:
    """`_summarise`, worked out again only when a file or the heartbeat's state changed."""
    try:
        signature = _signature(folder)
        found = _summaries.get(folder)
        if found is None or found[0] != signature:
            found = _summaries[folder] = (signature, _summarise(folder))
    except Exception:  # one unreadable level must not take the whole overview down
        return {texts.RUN_ROWS["state"]: texts.RUNS["unreadable"], texts.RUN_ROWS["exam"]: NOT_CHECKED}
    return found[1]


def _matrix(run: Run, address: str) -> str:
    columns: list[tuple[str, Level | None]] = []
    for n in LEVEL_COLUMNS:
        own = [x for x in run.levels if x.number == n]
        columns += [(_short(x), x) for x in own] or [(f"L{n}", None)]
    columns += [(x.name, x) for x in run.levels if x.number not in LEVEL_COLUMNS]
    found = [None if x is None else summary(x.folder) for _, x in columns]
    labels = list(dict.fromkeys(label for column in found if column for label in column))
    head = [texts.RUNS["measure"]]
    for text, level in columns:
        if level is None:
            head.append(escape(text))
        else:
            head.append(f'<a href="{_address(address, level.name, "index.html")}">{escape(text)}</a>')
    body = [
        [
            escape(label),
            *(texts.RUNS["no_run"] if c is None else escape(c.get(label, core_play.NOT_MEASURED)) for c in found),
        ]
        for label in labels
    ]
    top = "".join(f"<th>{cell}</th>" for cell in head)
    cells = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in body)
    return f'<div class="scroll"><table class="data levels-table"><tr>{top}</tr>{cells}</table></div>'


def comparison(found: list[Run], root: str, only: Run | None = None) -> str:
    """The body of the overview of all runs, or of the run `only` (whose links start at its own address)."""
    shown = found if only is None else [only]
    if not shown:
        return f'<p class="state-card" data-state="empty">{texts.RUNS["none"]}</p>'
    parts = []
    folded = []
    for i, run in enumerate(shown):
        matrix = _matrix(run, "" if only else run.name)
        section = f'<section class="section"><h2>{escape(run.name or root)}</h2>{matrix}</section>'
        (parts if i < OPEN_RUNS else folded).append(section)
    note = f'<p class="muted">{texts.RUNS["note"]}</p>'
    rest = ""
    if folded:
        rest = (
            '<details class="empty-group" id="older-runs">'
            f"<summary>{texts.RUNS['more'].format(count=len(folded))}</summary>"
            f"{''.join(folded)}</details>"
        )
    return note + "".join(parts) + rest


def names(found: list[Run]) -> list[str]:
    return ["/".join(filter(None, (run.name, level.name))) for run in found for level in run.levels]


def root_shell(title: str, up: str | None, body: str) -> str:
    """The page of a parent folder: no links to pages that only a level has."""
    back = f'<a href="{up}">{texts.RUNS["all_runs"]}</a>' if up else ""
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>{escape(title)}</title>'
        f"{site.ICON_LINKS}{site.THEME_SCRIPT}"
        '<link rel="stylesheet" href="site.css"></head><body>'
        f'<header class="top"><span class="brand">{texts.RUNS["brand"]}</span><nav>{back}'
        f'<a href="index.html" aria-current="page">{escape(title)}</a></nav>'
        '<button class="theme-toggle" type="button">Theme: auto</button></header>'
        f'<main><div class="page-head"><h1>{escape(title)}</h1></div>{body}</main>'
        '<script src="site.js"></script></body></html>\n'
    )


def resolve(found: list[Run], path: str) -> tuple[Run, Level | None, str | None] | None:
    """The run, level and rest of `path`. The level is None for a path of the run's own page, and the rest is
    None when the address lacks its closing slash. None when the path names nothing listed."""
    parts = path[1:].split("/")
    for run in found:
        if run.name:
            if parts[0] != run.name:
                continue
            tail = parts[1:]
            for level in run.levels:
                if tail and tail[0] == level.name:
                    return run, level, "/" + "/".join(tail[1:]) if len(tail) > 1 else None
            return run, None, "/" + "/".join(tail) if tail else None
        for level in run.levels:
            if parts[0] == level.name:
                return run, level, "/" + "/".join(parts[1:]) if len(parts) > 1 else None
    return None
