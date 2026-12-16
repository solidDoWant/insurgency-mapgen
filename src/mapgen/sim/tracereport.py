"""Report how players behave: human traces next to bot and simulator traces, map by map.

Each version 2 trace (JSON or its Parquet copy) is reduced to a few counts per group of players
(`human`, `bots`, or the label of a folder given to compare), then the counts of all rounds on a map are
combined. Every figure carries its sample count and a 95% band from a seeded bootstrap over rounds, so
two runs on the same files write the same bytes. The report holds random ids only in the traces it reads
and writes none of them.

Not measured: time from first sight to first shot, because a trace has no sight events.
"""

from __future__ import annotations

import html
import json
import math
import multiprocessing
import os
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

from mapgen.stats import median
from mapgen.workerpool import die_with_parent
from mapgen_trace import HumanTrace, TraceError, load_trace
from mapgen_trace.parquet import COPY_SUFFIX, SUFFIXES, is_parquet, prefix_of
from mapgen_trace.v2 import Life, Player

SCHEMA_NAME: Final = "trace-report"
SCHEMA_VERSION: Final = 1
CELL: Final = 128.0  # occupancy cell size, in Hammer units
SPEED_BIN: Final = 10.0  # units per second
SPEED_BINS: Final = 60  # the last bin holds everything faster
HOLD_SPEED: Final = 10.0  # horizontal units per second at or below which a player holds
CROUCH_STANCE: Final = 1
BOOTSTRAPS: Final = 200
SEED: Final = 0
HUMAN: Final = "human"
BOTS: Final = "bots"
NOT_MEASURED: Final = {"first_sight_to_first_shot": "a trace has no sight events"}
RATIOS: Final = (
    "alive_share",
    "zone_share",
    "sprint_share",
    "crouch_share",
    "hold_share",
    "shots_per_kill",
)
LISTS: Final = ("life_seconds", "kill_distance")


@dataclass
class RoundStats:
    """What one round gives for one group of players."""

    players: int = 0
    cells: defaultdict[tuple[int, int], float] = field(default_factory=lambda: defaultdict(float))  # seconds, by cell
    speed: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(SPEED_BINS + 1))
    ratios: dict[str, list[float]] = field(default_factory=lambda: {name: [0.0, 0.0, 0.0] for name in RATIOS})
    lists: dict[str, list[float]] = field(default_factory=lambda: {name: [] for name in LISTS})


def _rate(trace: HumanTrace, player: Player) -> int:
    return trace.bot_rate_hz if player.bot else trace.rate_hz


def _life_at(player: Player, t: float) -> Life | None:
    return next((life for life in player.lives if life.start <= t <= life.end and life.samples), None)


def _life_end(player: Player, t: float) -> float | None:
    """The end of the life that holds time `t`."""
    return next((life.end for life in player.lives if life.start <= t <= life.end), None)


def _zone_seconds(trace: HumanTrace, zero: float) -> dict[str, float]:
    """Seconds each player spent in the active objective's zone, from the enter and leave events.

    A zone_leave is not written when a player dies inside, so an open interval ends at the end of the life
    that holds its enter time; a later life's zone_enter starts a new interval.
    """
    by_id = {p.id: p for p in trace.players}
    inside: dict[str, float] = {}
    total: dict[str, float] = {}

    def close(who: str, at: float) -> None:
        since = inside.pop(who)
        end = _life_end(by_id[who], since)
        stop = at if end is None else min(at, end)
        total[who] = total.get(who, 0.0) + max(stop - max(since, zero), 0.0)

    for event in trace.events:
        if event.player is None:
            continue
        if event.type == "zone_enter":
            if event.player in inside:
                end = _life_end(by_id[event.player], inside[event.player])
                if end is None or end >= event.t:
                    continue
                close(event.player, end)
            inside[event.player] = event.t
        elif event.type == "zone_leave" and event.player in inside:
            close(event.player, event.t)
    for who in sorted(inside):
        close(who, trace.round_seconds)
    return total


def round_stats(trace: HumanTrace, group_of: Mapping[bool, str]) -> dict[str, RoundStats]:
    """The stats of one round for each group; `group_of` maps a player's bot flag to its group."""
    zero = next((event.t for event in trace.events if event.type == "round_start"), 0.0)
    play = max(trace.round_seconds - zero, 1e-9)
    groups: dict[str, RoundStats] = {}
    by_id = {p.id: p for p in trace.players}
    zone = _zone_seconds(trace, zero)
    for player in trace.players:
        stats = groups.setdefault(group_of[player.bot], RoundStats())
        stats.players += 1
        alive = 0.0
        for life in player.lives:
            alive += max(life.end - max(life.start, zero), 0.0)
            if life.died and life.end > zero:
                stats.lists["life_seconds"].append(life.end - max(life.start, zero))
            step = 1.0 / _rate(trace, player) if life.samples else 0.0
            for i, s in enumerate(life.samples):
                if life.start + i * step < zero:
                    continue
                stats.cells[(math.floor(s.x / CELL), math.floor(s.y / CELL))] += step
                speed = math.hypot(s.vx, s.vy)
                stats.speed[min(int(speed / SPEED_BIN), SPEED_BINS)] += step
                stats.ratios["sprint_share"][0] += s.sprint * step
                stats.ratios["crouch_share"][0] += (s.stance == CROUCH_STANCE) * step
                stats.ratios["hold_share"][0] += (speed <= HOLD_SPEED) * step
                for name in ("sprint_share", "crouch_share", "hold_share"):
                    stats.ratios[name][1] += step
                    stats.ratios[name][2] += 1
        stats.ratios["alive_share"][0] += alive
        stats.ratios["alive_share"][1] += play
        stats.ratios["alive_share"][2] += 1
        stats.ratios["zone_share"][0] += zone.get(player.id, 0.0)
        stats.ratios["zone_share"][1] += alive
        stats.ratios["zone_share"][2] += 1
    for event in trace.events:
        if event.type == "shot" and event.player in by_id:
            groups[group_of[by_id[event.player].bot]].ratios["shots_per_kill"][0] += 1
        elif event.type == "kill" and event.attacker in by_id and event.victim in by_id:
            if event.attacker == event.victim:
                continue
            attacker, victim = by_id[event.attacker], by_id[event.victim]
            stats = groups[group_of[attacker.bot]]
            stats.ratios["shots_per_kill"][1] += 1
            stats.ratios["shots_per_kill"][2] += 1
            a_life, v_life = _life_at(attacker, event.t), _life_at(victim, event.t)
            if a_life and v_life:
                a = a_life.samples[
                    min(round((event.t - a_life.start) * _rate(trace, attacker)), len(a_life.samples) - 1)
                ]
                v = v_life.samples[min(round((event.t - v_life.start) * _rate(trace, victim)), len(v_life.samples) - 1)]
                stats.lists["kill_distance"].append(math.dist((a.x, a.y, a.z), (v.x, v.y, v.z)))
    return groups


def trace_files(folder: Path) -> list[Path]:
    """One file per round under `folder` and its subfolders, sorted by path.

    A round is its Parquet copy when there is one, else its JSON.

    A symlink is skipped, so the walk never leaves `folder`.
    """
    found: dict[str, Path] = {}
    for path in sorted(_walk(folder), key=lambda p: p.relative_to(folder).as_posix()):
        if is_parquet(path):
            key = prefix_of(path)
            round_id = key.relative_to(folder).as_posix()
            found[round_id] = path if path.name.endswith(COPY_SUFFIX) else key.with_name(key.name + SUFFIXES[0])
        elif path.name.endswith((".trace.json", ".trace.json.gz")):
            round_id = (path.parent / path.name.split(".trace.json")[0]).relative_to(folder).as_posix()
            found.setdefault(round_id, path)
    return [found[name] for name in sorted(found)]


def _walk(folder: Path) -> list[Path]:
    """Every regular file under `folder`; symlinked files and folders are left out."""
    files: list[Path] = []
    for path in folder.iterdir():
        if path.is_symlink():
            continue
        if path.is_dir():
            files.extend(_walk(path))
        elif path.is_file():
            files.append(path)
    return files


@dataclass
class GroupTotals:
    """What one group on one map keeps of its rounds.

    The occupancy of all rounds is added into `cells` as each round arrives, so only the small per-round
    figures the bootstrap resamples stay in memory (their cell counts are emptied).
    """

    rounds: list[RoundStats] = field(default_factory=list)
    cells: defaultdict[tuple[int, int], float] = field(default_factory=lambda: defaultdict(float))

    def add(self, stats: RoundStats) -> None:
        for cell, spent in stats.cells.items():
            self.cells[cell] += spent
        stats.cells = defaultdict(float)
        self.rounds.append(stats)


@dataclass
class Collected:
    """The totals of all rounds, by map then group."""

    maps: dict[str, dict[str, GroupTotals]] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)


def _load_round(path: Path, mapping: Mapping[bool, str]) -> tuple[str | None, dict[str, RoundStats] | None, str]:
    """One round's stats (or the reason it was skipped); the trace is freed on return."""
    try:
        trace = load_trace(path)
    except TraceError as error:
        return None, None, f"{path.name}: {error}"
    return trace.map, round_stats(trace, mapping), ""


def _load_round_args(args: tuple[Path, Mapping[bool, str]]) -> tuple[str | None, dict[str, RoundStats] | None, str]:
    return _load_round(*args)


def collect(folder: Path, mapping: Mapping[bool, str], into: Collected, jobs: int = 1) -> None:
    """Add every round under `folder` to `into`, in path order, with `jobs` worker processes.

    Rounds are merged in path order whatever the number of workers, so the sums are the same bytes.
    """
    paths = trace_files(folder)
    if jobs <= 1 or len(paths) <= 1:
        results = (_load_round(path, mapping) for path in paths)
        _merge(results, into)
        return
    with multiprocessing.get_context("spawn").Pool(
        min(jobs, len(paths)), initializer=die_with_parent, initargs=(os.getpid(),)
    ) as pool:
        _merge(pool.imap(_load_round_args, [(path, mapping) for path in paths], chunksize=4), into)


def _merge(
    results: Iterable[tuple[str | None, dict[str, RoundStats] | None, str]],
    into: Collected,
) -> None:
    for map_name, groups, error in results:
        if groups is None or map_name is None:
            into.skipped.append(error)
            continue
        for name, stats in groups.items():
            into.maps.setdefault(map_name, {}).setdefault(name, GroupTotals()).add(stats)


def _band(values: npt.NDArray[np.float64]) -> list[float | None]:
    finite = values[np.isfinite(values)]
    if not len(finite):
        return [None, None]
    low, high = np.percentile(finite, [2.5, 97.5])
    return [round(float(low), 6), round(float(high), 6)]


def _number(value: float) -> float | None:
    return round(float(value), 6) if math.isfinite(value) else None


def _ratio(nums: npt.NDArray[np.float64], dens: npt.NDArray[np.float64]) -> float:
    return float(nums.sum() / dens.sum()) if dens.sum() > 0 else math.nan


def _speed_median(hist: npt.NDArray[np.float64]) -> float:
    total = hist.sum()
    if total <= 0:
        return math.nan
    return float((np.searchsorted(np.cumsum(hist), total / 2) + 0.5) * SPEED_BIN)


def _group_report(totals: GroupTotals) -> dict[str, object]:
    rounds = totals.rounds
    rng = np.random.default_rng(SEED)
    n = len(rounds)
    picks = rng.integers(0, n, size=(BOOTSTRAPS, n))
    metrics: dict[str, object] = {}
    for name in RATIOS:
        nums = np.array([r.ratios[name][0] for r in rounds])
        dens = np.array([r.ratios[name][1] for r in rounds])
        counts = np.array([r.ratios[name][2] for r in rounds])
        boots = np.array([_ratio(nums[p], dens[p]) for p in picks])
        metrics[name] = {"value": _number(_ratio(nums, dens)), "band": _band(boots), "samples": int(counts.sum())}
    for name in LISTS:
        per_round = [np.array(r.lists[name]) for r in rounds]
        every = np.concatenate(per_round) if per_round else np.array([])
        boots = np.array([_median(np.concatenate([per_round[i] for i in p])) for p in picks])
        quant = [_number(float(q)) for q in np.percentile(every, [25, 50, 75])] if len(every) else [None] * 3
        metrics[name] = {
            "median": quant[1],
            "quartiles": [quant[0], quant[2]],
            "band": _band(boots),
            "samples": len(every),
        }
    hist = np.stack([r.speed for r in rounds]).astype(np.float64)
    boots = np.array([_speed_median(hist[p].sum(axis=0)) for p in picks])
    metrics["speed"] = {
        "median": _number(_speed_median(hist.sum(axis=0))),
        "band": _band(boots),
        "samples": int(sum(r.ratios["hold_share"][2] for r in rounds)),
        "histogram": [round(float(v), 6) for v in hist.sum(axis=0)],
    }
    return {
        "rounds": n,
        "players": sum(r.players for r in rounds),
        "metrics": metrics,
        "occupancy": [[x, y, round(c, 6)] for (x, y), c in sorted(totals.cells.items())],
    }


def _median(values: npt.NDArray[np.float64]) -> float:
    middle = median(values.tolist())
    return math.nan if middle is None else float(middle)


def overlap(a: Iterable[Sequence[float]], b: Iterable[Sequence[float]]) -> float | None:
    """Shared share of two occupancy maps: 1 for the same, 0 for no cell in common."""
    p = {(x, y): c for x, y, c in a}
    q = {(x, y): c for x, y, c in b}
    sp, sq = sum(p.values()), sum(q.values())
    if not sp or not sq:
        return None
    return round(sum(min(c / sp, q.get(k, 0) / sq) for k, c in p.items()), 6)


def build_report(collected: Collected) -> dict[str, object]:
    maps: dict[str, object] = {}
    for name in sorted(collected.maps):
        groups = {g: _group_report(r) for g, r in sorted(collected.maps[name].items())}
        entry: dict[str, object] = {"groups": groups}
        if HUMAN in groups:
            human = groups[HUMAN]["occupancy"]
            entry["occupancy_overlap_with_human"] = {
                g: overlap(human, data["occupancy"])  # type: ignore[arg-type]
                for g, data in groups.items()
                if g != HUMAN
            }
        maps[name] = entry
    return {
        "schema": SCHEMA_NAME,
        "version": SCHEMA_VERSION,
        "cell": CELL,
        "bootstrap": {"resamples": BOOTSTRAPS, "seed": SEED, "unit": "round"},
        "not_measured": NOT_MEASURED,
        "skipped": sorted(collected.skipped),
        "maps": maps,
    }


def report_json(report: Mapping[str, object]) -> str:
    return json.dumps(report, sort_keys=True, indent=1) + "\n"


def _fmt(value: object) -> str:
    return "-" if value is None else f"{value:,.3g}" if isinstance(value, float) else str(value)


def _bar(value: float | None, low: float | None, high: float | None, top: float) -> str:
    if value is None or top <= 0:
        return ""
    width = 160
    scale = width / top
    interval = ""
    if low is not None and high is not None:
        interval = f'<line x1="{low * scale:.1f}" x2="{high * scale:.1f}" y1="6" y2="6" stroke="black"/>'
    rect = f'<rect width="{value * scale:.1f}" height="12" fill="#4477aa"/>'
    return f'<svg width="{width}" height="12">{rect}{interval}</svg>'


def report_html(report: Mapping[str, object]) -> str:
    out = ["<!doctype html><meta charset=utf-8><title>Trace report</title><h1>How players behave</h1>"]
    out.append(
        "<p>Bars show the value; the line is the 95% band over rounds. Not measured: "
        + html.escape("; ".join(f"{k.replace('_', ' ')} ({v})" for k, v in NOT_MEASURED.items()))
        + ".</p>"
    )
    maps = report["maps"]
    assert isinstance(maps, dict)
    for name, entry in maps.items():
        out.append(f"<h2>{html.escape(name)}</h2>")
        groups = entry["groups"]
        out.append(
            "<table><tr><th>metric</th>"
            + "".join(
                f"<th>{html.escape(g)}<br>{d['rounds']} rounds, {d['players']} players</th>" for g, d in groups.items()
            )
            + "</tr>"
        )
        for metric in (*RATIOS, *LISTS, "speed"):
            key = "value" if metric in RATIOS else "median"
            top = max((d["metrics"][metric][key] or 0) for d in groups.values()) or 1.0
            row = f"<td>{html.escape(metric.replace('_', ' '))}</td>"
            for d in groups.values():
                m = d["metrics"][metric]
                low, high = m["band"]
                row += f"<td>{_fmt(m[key])} (n={m['samples']}) {_bar(m[key], low, high, max(top, high or 0))}</td>"
            out.append(f"<tr>{row}</tr>")
        out.append("</table>")
        shared = entry.get("occupancy_overlap_with_human", {})
        if shared:
            out.append(
                "<p>Occupancy overlap with human: "
                + ", ".join(f"{html.escape(g)} {_fmt(v)}" for g, v in shared.items())
                + "</p>"
            )
    return "\n".join(out) + "\n"


def write_report(folder: Path, compare: Mapping[str, Path], out: Path, jobs: int = 1) -> dict[str, object]:
    """Read the traces in `folder` (human and bot players) and in each `compare` folder; write the JSON and HTML."""
    collected = Collected()
    collect(folder, {False: HUMAN, True: BOTS}, collected, jobs)
    for label, other in sorted(compare.items()):
        collect(other, {False: label, True: label}, collected, jobs)
    report = build_report(collected)
    out.mkdir(parents=True, exist_ok=True)
    (out / "trace-report.json").write_text(report_json(report))
    (out / "trace-report.html").write_text(report_html(report))
    return report
