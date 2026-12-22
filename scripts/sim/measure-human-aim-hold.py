#!/usr/bin/env python3
"""How long people keep one aim error, how large it is close to the target, and how soon they hit.

    measure-human-aim-hold.py TRACES MESHES... --work DIR --out tests/fixtures/human_aim_hold.json

It reads the same traces as `measure-human-limits.py` and writes totals over all rounds only: no number is about one
player, round or map. Each has the value over all rounds, the 95% range over resamples of whole map runs, and the value
in each of two halves of the map runs. `docs/dev/human-trace.md` says what each number means."""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Final

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr

from mapgen.sim.limits import AIM_OFFSET_UNITS
from mapgen.sim.settings import MEASURED_AIM_SPREAD

_spec = importlib.util.spec_from_file_location("limits_script", Path(__file__).with_name("measure-human-limits.py"))
assert _spec is not None and _spec.loader is not None
limits_script: Any = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(limits_script)

Array = np.ndarray[Any, Any]

# The view is this far behind a crossing enemy on the server (`tracking_lag` of `human_limits.json`).
VIEW_LAG: Final = 0.2
# The cone round the bullet line in which an enemy can be its target, in degrees. A miss of the same size in units is a
# wider angle at a near enemy.
CONE: Final = 20.0
NEAR_CONE: Final = 40.0
NEAR: Final = 150.0
# Rounds at one enemy belong together while no pause is longer than this.
PAUSE: Final = 3.0
SIZE_BANDS: Final = ((20.0, 60.0), (60.0, 100.0), (100.0, 150.0))
HOLD_BANDS: Final = ((20.0, 150.0), (150.0, 300.0), (300.0, 500.0), (500.0, 800.0), (800.0, 1200.0), (1200.0, 2000.0))
HIT_BANDS: Final = ((30.0, 90.0), (70.0, 140.0), (200.0, 400.0), (700.0, 1200.0))
HIT_TIMES: Final = (0.0, 0.5, 1.0, 2.0, 3.0, 6.0)
STEPS: Final = (0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.3)
# First rounds of a connection that its own aim needs.
LEAST_SHOTS: Final = 12
RESAMPLES: Final = 60
# The columns of a round: miss sideways and vertically (degrees), distance, hit, time, gap to the round before, angle
# to the next enemy, then the enemy, the life and the connection.
SIDE, UP, AWAY, HIT, TIME, GAP, NEXT, ENEMY, LIFE, WHO = range(10)


def rounds_at_enemies(me: Any, number: int, lives: list[Any], ground: Any, fired: Any, hurt: Any, zero: float) -> Array:
    """Each round of a life with the visible enemy nearest its line."""
    end = me.start + (len(me.samples) - 1) / me.rate
    shots = [e for e in fired if max(me.start, zero) <= e["t"] <= end and limits_script.is_gun(e["weapon"])]
    if not shots:
        return np.zeros((0, 10))
    times = np.array([e["t"] for e in shots])
    origin = np.array([e["origin"] for e in shots], float)
    way = np.array([e["dir"] for e in shots], float)
    rows = np.zeros((len(times), 10))
    rows[:, TIME], rows[:, GAP], rows[:, LIFE] = times, np.diff(times, prepend=-9.0), number
    rows[:, WHO] = int(me.player[:10], 16)
    best = np.full(len(times), np.inf)
    rows[:, NEXT] = np.inf
    for index, enemy in enumerate(lives):
        if enemy.team == me.team or not enemy.bot or enemy.start >= end:
            continue
        feet, velocity, stance, inside = limits_script.place_at(enemy, times)
        chest, head = limits_script.body(feet, stance)
        yaw, pitch, away = limits_script.bearing(origin, chest)
        off = limits_script.angle_between(way[:, 0], way[:, 1], yaw, pitch)
        cone = np.where(away < NEAR, NEAR_CONE, CONE)
        ask = np.flatnonzero(inside & (away > SIZE_BANDS[0][0]) & (away < HOLD_BANDS[-1][1]) & (off < cone))
        if len(ask) == 0:
            continue
        ask = ask[ground.open(origin[ask], chest[ask], head[ask])]
        crossing = np.clip(limits_script.crossing_rate(origin, chest, velocity), -60, 60)
        wounds = np.array(hurt.get(enemy.player, []), float)
        for j in ask:
            if off[j] >= best[j]:
                rows[j, NEXT] = min(rows[j, NEXT], off[j])
                continue
            rows[j, NEXT], best[j] = best[j], off[j]
            hit = ((wounds >= times[j] - 1e-3) & (wounds <= times[j] + 0.1)).any()
            side = limits_script.wrap(way[j, 0] - yaw[j]) + VIEW_LAG * crossing[j]
            rows[j, [SIDE, UP, AWAY, HIT, ENEMY]] = side, way[j, 1] - pitch[j], away[j], hit, index
    return rows[np.isfinite(best)]


def read_round(work: Path, folders: Sequence[Path], numbered: tuple[int, Path]) -> None:
    number, path = numbered
    with gzip.open(path) as file:
        trace = json.load(file)
    events = trace["events"]
    zero = next((e["t"] for e in events if e["type"] == "round_start"), None)
    ground = limits_script.Geometry(folders, trace["map"], events)
    if trace["mode"] != "checkpoint" or zero is None or ground.mesh is None:
        return
    fired: Any = defaultdict(list)
    hurt: Any = defaultdict(lambda: defaultdict(list))
    for e in events:
        if e["type"] == "shot" and e.get("origin") and e.get("dir"):
            fired[e["player"]].append(e)
        elif e["type"] == "damage" and e.get("attacker"):
            hurt[e["attacker"]][e["victim"]].append(e["t"])
    lives = limits_script.lives_of(trace)
    people = [(i, me) for i, me in enumerate(lives) if not me.bot and len(me.samples) >= 100]
    rows = [rounds_at_enemies(me, i, lives, ground, fired[me.player], hurt[me.player], zero) for i, me in people]
    if rows:
        np.savez(work / f"{number}.npz", rows=np.concatenate(rows), run=int(trace["session"][:8], 16))


def fights_of(rows: Array) -> tuple[Array, Array]:
    """The rows sorted by life, enemy and time, and for each the row its fight (the rounds at one enemy) starts with."""
    rows = rows[np.lexsort((rows[:, TIME], rows[:, ENEMY], rows[:, LIFE]))]
    other = (np.diff(rows[:, LIFE]) != 0) | (np.diff(rows[:, ENEMY]) != 0) | (np.diff(rows[:, TIME]) > PAUSE)
    starts = np.flatnonzero(np.r_[True, other])
    return rows, np.repeat(starts, np.diff(np.r_[starts, len(rows)]))


class Tables:
    """The tables of all rounds, each with the map run of a row in its last column.

    `shots`: the first rounds of bursts with one enemy in the cone. `pairs`: the first and a later round of a fight.
    `fights`: distance, time to the first hit (or to the last round) and whether there was a hit."""

    def __init__(self, work: Path) -> None:
        shots, pairs, fights, connections = [], [], [], set()
        self.rounds = 0
        runs = set()
        for path in sorted(work.glob("*.npz"), key=lambda p: int(p.stem)):
            with np.load(path) as held:
                rows, run = held["rows"], float(held["run"])
            if len(rows) == 0:
                continue
            self.rounds += 1
            runs.add(run)
            connections |= set(rows[:, WHO].tolist())
            rows, start = fights_of(rows)
            alone = rows[:, NEXT] >= CONE
            first = (rows[:, GAP] > limits_script.BURST_GAP) & alone
            shots.append(np.c_[rows[first][:, [SIDE, UP, AWAY, WHO]], np.full(first.sum(), run)])
            after = rows[:, TIME] - rows[start, TIME]
            # One round of a fight for each step of time, so a long burst does not count more than a short one.
            step = np.searchsorted(STEPS, after, "right")
            kept = np.zeros(len(rows), bool)
            kept[np.unique(np.c_[start, step], axis=0, return_index=True)[1]] = True
            kept &= (step > 0) & (step < len(STEPS)) & alone & alone[start]
            before = start[kept]
            pairs.append(
                np.c_[
                    rows[before, SIDE],
                    rows[kept, SIDE],
                    after[kept],
                    step[kept],
                    rows[before, AWAY],
                    np.full(kept.sum(), run),
                ]
            )
            for begin in np.unique(start):
                of = start == begin
                hits = after[of & (rows[:, HIT] > 0)]
                fights.append((rows[begin, AWAY], hits.min() if len(hits) else after[of].max(), len(hits) > 0, run))
        self.all = {"shots": np.concatenate(shots), "pairs": np.concatenate(pairs), "fights": np.array(fights, float)}
        self.connections = len(connections)
        self.runs = np.array(sorted(runs))
        self.where = {
            name: {run: np.flatnonzero(table[:, -1] == run) for run in runs} for name, table in self.all.items()
        }

    def pick(self, name: str, runs: Array) -> Array:
        rows = self.all[name][np.concatenate([self.where[name][run] for run in runs])]
        if name == "shots":
            # A map run drawn twice counts as two, so its connections get other keys the second time.
            rows[:, 3] += np.repeat(np.arange(len(runs)), [len(self.where[name][run]) for run in runs]) * 2.0**41
        return rows


def within(rows: Array, column: int, band: tuple[float, float]) -> Array:
    return rows[(rows[:, column] >= band[0]) & (rows[:, column] < band[1])]


def miss_size(shots: Array, band: tuple[float, float]) -> list[float]:
    """The middle distance, and p50 and p90 of the miss sideways and vertically, in degrees."""
    rows = within(shots, 2, band)
    sizes = [np.percentile(np.abs(rows[:, axis]), share) for axis in (0, 1) for share in (50, 90)]
    return [float(np.median(rows[:, 2])), *map(float, sizes)]


def hold(pairs: Array, band: tuple[float, float]) -> list[float]:
    """The middle distance, and the time in which the agreement of two sideways misses (their rank correlation) falls
    to 1/e, from the best `exp(-time / hold)` through the steps of time."""
    rows = within(pairs, 4, band)
    agreement, time, weight = [], [], []
    for step in range(1, len(STEPS)):
        of = rows[rows[:, 3] == step]
        if len(of) >= 40:
            agreement.append(spearmanr(of[:, 0], of[:, 1])[0])
            time.append(of[:, 2].mean())
            weight.append(len(of))
    y, t, w = np.array(agreement), np.array(time), np.array(weight)
    best = minimize_scalar(lambda s: float((w * (y - np.exp(-t / s)) ** 2).sum()), bounds=(0.03, 5), method="bounded")
    return [float(np.median(rows[:, 4])), float(best.x)]


def not_hit(fights: Array, band: tuple[float, float]) -> list[float]:
    """The share of enemies not hit yet, at each of `HIT_TIMES` after the first round at them (Kaplan-Meier: a fight
    that ends without a hit counts up to its last round)."""
    rows = within(fights, 0, band)
    rows = rows[np.argsort(rows[:, 1], kind="stable")]
    left = np.cumprod(1.0 - rows[:, 2] / np.arange(len(rows), 0, -1))
    return [float(left[max(int(np.searchsorted(rows[:, 1], t, "right")) - 1, 0)]) for t in HIT_TIMES]


def people(chance: dict[int, float], shots: Array) -> list[float]:
    """The `aim_spread` of the connections at the 5th and 95th percentile. The scale of a connection is the middle size
    of its misses against the model's; the variance that chance gives so few shots is taken off."""
    away = shots[:, 2]
    ours = np.hypot(away * np.tan(np.radians(MEASURED_AIM_SPREAD)), AIM_OFFSET_UNITS)
    size = away * np.radians(np.abs(shots[:, 0])) / ours
    kept = (away >= 100) & (np.abs(shots[:, 0]) < limits_script.MISS_CONE)
    who, inverse, count = np.unique(shots[kept, 3], return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind="stable")
    each = np.split(size[kept][order], np.cumsum(count)[:-1])
    logs = [np.log(np.median(x)) for x in each if len(x) >= LEAST_SHOTS]
    noise = np.mean([chance[min(len(x), max(chance))] for x in each if len(x) >= LEAST_SHOTS])
    spread = float(np.sqrt(max(np.var(logs) - noise, 0.0)))
    return [MEASURED_AIM_SPREAD * float(np.exp(z * spread)) for z in (-1.645, 1.645)]


def chance_of(shots: Array) -> dict[int, float]:
    """The variance of the log of the middle size of `n` misses drawn from all people."""
    away = shots[:, 2]
    kept = (away >= 100) & (np.abs(shots[:, 0]) < limits_script.MISS_CONE)
    ours = np.hypot(away * np.tan(np.radians(MEASURED_AIM_SPREAD)), AIM_OFFSET_UNITS)
    size = (away * np.radians(np.abs(shots[:, 0])) / ours)[kept]
    rng = np.random.default_rng(3)
    return {n: float(np.var(np.log(np.median(rng.choice(size, (400, n)), axis=1)))) for n in range(LEAST_SHOTS, 200)}


def measured(tables: Tables, name: str, names: Sequence[str], measure: Callable[[Array], list[float]], n: int) -> Any:
    rng = np.random.default_rng(0)
    halves = [tables.runs[tables.runs // 7 % 2 == k] for k in (0, 1)]
    whole, a, b = (measure(tables.pick(name, runs)) for runs in (tables.runs, *halves))
    spread = [measure(tables.pick(name, rng.choice(tables.runs, len(tables.runs)))) for _ in range(RESAMPLES)]
    low, high = np.percentile(spread, [2.5, 97.5], axis=0)
    values = {
        key: {
            "value": round(whole[i], 4),
            "range": [round(float(low[i]), 4), round(float(high[i]), 4)],
            "halves": [round(a[i], 4), round(b[i], 4)],
        }
        for i, key in enumerate(names)
    }
    return {"n": int(n), "values": values}


def summarise(tables: Tables) -> dict[str, Any]:
    if tables.rounds < limits_script.MIN_ROUNDS or tables.connections < limits_script.MIN_CONNECTIONS:
        raise SystemExit(f"{tables.rounds} rounds, {tables.connections} connections: too few to publish totals")
    out: dict[str, Any] = {
        "schema": "human-aim-hold-fixture",
        "schema_version": 1,
        "rounds": tables.rounds,
        "map_runs": len(tables.runs),
        "connections": tables.connections,
    }
    sizes = ("distance", "side_p50", "side_p90", "up_p50", "up_p90")
    for title, name, column, bands, names, measure in (
        ("miss", "shots", 2, SIZE_BANDS, sizes, miss_size),
        ("hold", "pairs", 4, HOLD_BANDS, ("distance", "seconds"), hold),
        ("not_hit", "fights", 0, HIT_BANDS, [f"after_{t:g}" for t in HIT_TIMES], not_hit),
    ):
        for band in bands:
            count = len(within(tables.all[name], column, band))
            key = f"{title}_{band[0]:g}_{band[1]:g}"
            out[key] = measured(tables, name, names, partial(measure, band=band), count)
    shots = tables.all["shots"]
    out["people"] = measured(tables, "shots", ("p5", "p95"), partial(people, chance_of(shots)), len(shots))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", type=Path)
    parser.add_argument("meshes", type=Path, nargs="+")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--processes", type=int, default=3)
    parser.add_argument("--reuse", action="store_true", help="use the tables that are in --work")
    args = parser.parse_args()
    if not args.reuse:
        args.work.mkdir(parents=True)
        files = list(enumerate(sorted(args.traces.rglob("*.trace.json.gz"))))
        with Pool(args.processes, maxtasksperchild=20) as pool:
            for _ in pool.imap_unordered(partial(read_round, args.work, args.meshes), files):
                pass
    args.out.write_text(json.dumps(summarise(Tables(args.work)), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
