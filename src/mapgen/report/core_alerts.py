"""The alerts of a unified-core run's overview: a lasting drop of an exam score, a stalled training value and
the findings of the collision check.

The check's file is `collision_audit.json` in the run folder, as `scripts/sim/fuzz-collision.py --json-out`
writes it. It is optional, and a file that cannot be read gives no alert.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any, Final

from mapgen.report import copy as texts
from mapgen.report import core_play, core_run, player, site

AUDIT_FILE: Final = "collision_audit.json"
_AUDIT_SCHEMA: Final = "collision_audit/1"
# The training values that are meant to move. Settings and counts are never watched.
WATCHED: Final = site.WATCHED_METRICS | {"mean_reward", "her_mean_reward"}
# An exam script writes 0.0 for these when it has no value, so a zero says nothing.
_ZERO_IS_NO_VALUE: Final = frozenset({"stuck_walk_frac", "directive_progress_u"})
_SHOWN_FINDINGS: Final = 5  # the others are in a closed list
_MAX_FINDINGS: Final = 200
# Some exam scripts write only this file, which the pages do not read.
_OTHER_EXAMS: Final = "exams_raw.json"
_NOT_CHECKED: Final = (
    f'<div class="alert" role="listitem"><span class="ico">⚠ {texts.ALERTS["not_checked"]}</span>'
    f"<div>{texts.ALERTS['exams_unread']}</div></div>"
)


def _alert(kind: str, body: str) -> str:
    return f'<div class="alert bad" role="listitem"><span class="ico">✘ {kind}</span><div>{body}</div></div>'


def _drops(exams: list[core_run.Exam]) -> list[str]:
    """For the exams of one stage: each tracked score that stayed below its best at the last exams."""
    measures = {m.key: m for _, group in core_play.GROUPS for m in group}
    stepped = sorted({step: e for e in exams if (step := core_play._step(e)) is not None}.items())
    found = []
    tracked = core_play.tracked_for(exams[-1].stage)
    for key in (name for names in tracked for name in names):
        points = [
            (step, v)
            for step, e in stepped
            if (v := core_play._value(e, key)) is not None and not (v == 0 and key in _ZERO_IS_NO_VALUE)
        ]
        measure = measures[key]
        drop = site.sustained_drop(points, measure.better, lambda _, best: site.REGRESSION_DROP * max(abs(best), 1e-9))
        if drop is None:
            continue
        (best_step, best), (step, value), _ = drop
        reg = site.Regression(exams[-1].stage, key, measure.label, measure.better, step, value, best, best_step)
        found.append(f"{escape(reg.text)}.")
    return found


def _regressions(exams: list[core_run.Exam]) -> list[str]:
    out = []
    for stage, own in core_play.by_stage(exams):
        if found := _drops(own):
            lead = f"<strong>{escape(stage or texts.ALERTS['exam'])}</strong>"
            lead += texts.ALERTS["worse"].format(count=site.ALERT_EXAMS)
            out.append(_alert(texts.ALERTS["regression"], lead + "<br>" + "<br>".join(found)))
    return out


@dataclass(frozen=True)
class Finding:
    """A bot that went into a wall or hung in the air, over one or more ticks in a row."""

    kind: str  # "Clip" or "Freeze"
    step: int | None  # None for the movement test, which has no replay
    episode: int | None
    bot: int | None
    first: int | None
    last: int | None
    map_name: str


def _index(entry: dict[str, Any], *names: str) -> int | None:
    for name in names:
        value = entry.get(name)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def _list(value: object) -> list[dict[str, Any]]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def findings(folder: Path) -> list[Finding]:
    """The findings of the collision check. A replay audit names its replay file, and so its step; the
    movement test (`maps`) names none."""
    document = core_run._document(folder / AUDIT_FILE)
    if not isinstance(document, dict) or document.get("schema") != _AUDIT_SCHEMA:
        return []
    frames: dict[tuple[str, int | None, str, int | None, int | None], set[int | None]] = {}
    for report in [*_list(document.get("replays")), *_list(document.get("maps"))]:
        named = player._STEP_FILE.search(str(report.get("replay", "")))
        step = int(named.group(1)) if named else None
        for field, kind in (("clips", "Clip"), ("mid_air_freezes", "Freeze")):
            for entry in _list(report.get(field)):
                map_name = str(entry.get("map") or report.get("map") or "")
                key = (kind, step, map_name, _index(entry, "ep", "episode"), _index(entry, "bot"))
                frames.setdefault(key, set()).add(_index(entry, "frame", "tick"))
    found = []
    for (kind, step, map_name, episode, bot), ticks in frames.items():
        runs: list[list[int]] = []
        for tick in sorted(t for t in ticks if t is not None):
            if runs and tick == runs[-1][1] + 1:
                runs[-1][1] = tick
            else:
                runs.append([tick, tick])
        found += [Finding(kind, step, episode, bot, first, last, map_name) for first, last in runs]
        if not runs:
            found.append(Finding(kind, step, episode, bot, None, None, map_name))
    return found


def _card(finding: Finding, steps: Sequence[int]) -> str:
    words = texts.ALERTS
    bot = words["a_bot"] if finding.bot is None else words["bot"].format(number=finding.bot)
    title, what = texts.COLLISIONS[finding.kind]
    where = []
    if finding.step is not None:
        where.append(words["step"].format(step=finding.step))
    if finding.map_name:
        where.append(words["map"].format(name=finding.map_name))
    if finding.episode is not None:
        where.append(words["episode"].format(episode=finding.episode))
    if finding.first is not None:
        ticks = words["tick" if finding.first == finding.last else "ticks"]
        where.append(ticks.format(first=finding.first, last=finding.last))
    text = what.format(bot=bot) + (f": {', '.join(where)}" if where else "") + "."
    body = escape(text)
    # A step with no replay would open another step's replay, so it gets no link.
    if finding.step in steps and None not in (finding.episode, finding.first, finding.bot):
        query = f"a={finding.step}&episode={finding.episode}&tick={finding.first}&bot={finding.bot}"
        body += f' <a href="{escape(f"{player.PAGE}?{query}")}">{words["open"]}</a>'
    return _alert(title, body)


def is_audit(document: object) -> bool:
    return isinstance(document, dict) and document.get("schema") == _AUDIT_SCHEMA


def regression_count(exams: list[core_run.Exam]) -> int:
    return sum(len(_drops(own)) for _, own in core_play.by_stage(exams))


def _box(cards: list[str]) -> str:
    return f'<section class="alerts" aria-label="{texts.ALERTS["label"]}" role="list">{"".join(cards)}</section>'


def alerts(folder: Path, rows: list[dict[str, Any]], exams: list[core_run.Exam]) -> str:
    """The alert boxes of the overview, or nothing."""
    unread = (folder / _OTHER_EXAMS).is_file() and not exams and not (folder / "exams.json").exists()
    cards = [_NOT_CHECKED] if unread else _regressions(exams)
    cards += [site.stalled_alert(key) for key in site.unchanged_keys(rows, WATCHED)]
    found = findings(folder)
    steps = player.replay_steps(folder) if found else []
    cards += [_card(f, steps) for f in found[:_SHOWN_FINDINGS]]
    out = _box(cards) if cards else ""
    rest = found[_SHOWN_FINDINGS:]
    if rest:
        listed = [_card(f, steps) for f in rest[:_MAX_FINDINGS]]
        more = texts.ALERTS["more_listed" if len(rest) > _MAX_FINDINGS else "more"]
        out += (
            f'<details class="empty-group" id="more-collisions"><summary>'
            f"{more.format(count=len(rest), listed=_MAX_FINDINGS)}</summary>{_box(listed)}</details>"
        )
    return out
