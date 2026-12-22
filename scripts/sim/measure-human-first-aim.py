#!/usr/bin/env python3
"""How far the first round of a burst of people misses, at a new enemy and later in the same fight, and how often it hits.

    measure-human-first-aim.py TRACES MESHES... --work DIR --out tests/fixtures/human_first_aim.json

It reads the same traces as `measure-human-limits.py` and writes totals over all rounds only: no number is about one
player, round or map. The aim model is fitted to the misses alone, never to the hits; the hits are the check.
`docs/dev/human-trace.md` says what each number means."""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
from collections import defaultdict
from collections.abc import Sequence
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Final

import numpy as np
from scipy import optimize, stats

from mapgen.sim import limits
from mapgen.sim.settings import MEASURED_AIM_SPREAD

_spec = importlib.util.spec_from_file_location("hold_script", Path(__file__).with_name("measure-human-aim-hold.py"))
assert _spec is not None and _spec.loader is not None
hold_script: Any = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hold_script)
limits_script: Any = hold_script.limits_script

Array = np.ndarray[Any, Any]

SIDE, UP, AWAY, HIT, TIME, GAP, NEXT, ENEMY, LIFE, WHO = range(10)
# The columns added to those of `measure-human-aim-hold.py`: the height of the enemy's body, whether the round is the
# first of its fight, and which of the 35 points of the body the shooter sees.
TALL, OPENS = 10, 11
CELLS = slice(12, 47)
ACROSS: Final = np.array([-8.0, -4.0, 0.0, 4.0, 8.0])
HEIGHTS: Final = np.linspace(0.08, 0.96, 7)
HALF_WIDTH: Final = 10.0
BANDS: Final = ((40.0, 150.0), (150.0, 400.0), (400.0, 800.0), (800.0, 2000.0))
# The cone of the fit in degrees; a round farther off its enemy was not aimed at it. The narrower ones show how much the
# answer depends on it. Within 150 units the cone is twice as wide.
FIT_CONE: Final = 20.0
OTHER_CONES: Final = (12.0, 8.0)
RESAMPLES: Final = 20
DRAWS: Final = 200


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
    out = []
    for index, me in enumerate(lives):
        if me.bot or len(me.samples) < 100:
            continue
        rows = hold_script.rounds_at_enemies(me, index, lives, ground, fired[me.player], hurt[me.player], zero)
        if not len(rows):
            continue
        rows, start = hold_script.fights_of(rows)
        origins = {e["t"]: e["origin"] for e in fired[me.player]}
        opens = np.arange(len(rows)) == start
        more = np.zeros((len(rows), 2 + 35))
        more[:, 1] = opens
        for k in np.flatnonzero(opens | (rows[:, GAP] > limits_script.BURST_GAP)):
            origin = np.array(origins[rows[k, TIME]], float)
            enemy = lives[int(rows[k, ENEMY])]
            feet, _, stance, _ = limits_script.place_at(enemy, rows[k : k + 1, TIME])
            chest, head = limits_script.body(feet, stance)
            tall = float(head[0, 2] - feet[0, 2]) + 7.0
            way = chest[0] - origin
            right = np.array([-way[1], way[0], 0.0]) / max(float(np.hypot(way[0], way[1])), 1.0)
            points = np.array([feet[0] + right * a + [0, 0, u * tall] for u in HEIGHTS for a in ACROSS])
            more[k, 0] = tall
            more[k, 2:] = ground.mesh.visible_many(np.stack([np.repeat(origin[None], 35, 0), points], 1))
        out.append(np.c_[rows, more])
    if out:
        np.savez(work / f"{number}.npz", rows=np.concatenate(out), run=int(trace["session"][:8], 16))


class Tables:
    """The first rounds of bursts with one enemy in the cone, and for each whether it is the first at a new enemy."""

    def __init__(self, work: Path) -> None:
        tables, runs, fresh = [], [], []
        self.rounds = 0
        for path in sorted(work.glob("*.npz"), key=lambda p: int(p.stem)):
            with np.load(path) as held:
                rows, run = held["rows"], float(held["run"])
            if len(rows) == 0:
                continue
            self.rounds += 1
            keep = (rows[:, GAP] > limits_script.BURST_GAP) & (rows[:, NEXT] >= hold_script.CONE)
            keep &= (rows[:, AWAY] >= BANDS[0][0]) & (rows[:, AWAY] < BANDS[-1][1])
            tables.append(rows[keep])
            runs.append(np.full(keep.sum(), run))
            fresh.append(rows[keep, OPENS] > 0)
        self.rows, self.run, self.fresh = np.concatenate(tables), np.concatenate(runs), np.concatenate(fresh)
        self.runs = np.unique(self.run)
        self.connections = len(np.unique(self.rows[:, WHO]))


def cone(away: Array, degrees: float) -> Array:
    return np.where(away < hold_script.NEAR, 2 * degrees, degrees)


def units(rows: Array) -> tuple[Array, Array]:
    """The miss sideways and vertically in units at the enemy."""
    angles = np.radians(np.clip(rows[:, [SIDE, UP]], -80, 80))
    return rows[:, AWAY] * np.tan(angles[:, 0]), rows[:, AWAY] * np.tan(angles[:, 1])


def log_t(x: Array, scale: Array, freedom: float) -> Array:
    return stats.t.logpdf(x / scale, freedom) - np.log(scale)


def fit(rows: Array, degrees: float, start: Sequence[float] | None = None) -> Array:
    """The offset sideways, the ratio of the vertical angle to `MEASURED_AIM_SPREAD`, the vertical offset, the degrees
    of freedom and how far below the chest the aim is centred (near, and more for each 1,000 units); then, for each
    range band, the share of the rounds that were not aimed at the enemy.

    A round in the cone is aimed (two Student-t draws, cut off at the cone) or not (spread evenly over the cone). The
    likelihood of both together says how many are not, so no round is sorted by hand."""
    away = rows[:, AWAY]
    kept = np.hypot(rows[:, SIDE], rows[:, UP]) < cone(away, degrees)
    rows, away = rows[kept], away[kept]
    side, up = units(rows)
    edge = cone(away, degrees)
    limit = away * np.tan(np.radians(edge))
    band = np.digitize(away, [b[0] for b in BANDS[1:]])
    size = 2 * np.log(away * np.pi / 180) + np.log1p((side / away) ** 2) + np.log1p((up / away) ** 2)

    def loss(x: Array) -> float:
        sideways = np.hypot(away * np.tan(np.radians(MEASURED_AIM_SPREAD)), np.exp(x[0]))
        upward = np.hypot(away * np.tan(np.radians(np.exp(x[1]) * MEASURED_AIM_SPREAD)), np.exp(x[2]))
        freedom = 1.5 + float(np.exp(x[3]))
        middle = x[4] + x[5] * away / 1000
        inside = 2 * stats.t.cdf(limit / sideways, freedom) - 1
        inside *= stats.t.cdf((limit - middle) / upward, freedom) - stats.t.cdf((-limit - middle) / upward, freedom)
        aimed = log_t(side, sideways, freedom) + log_t(up - middle, upward, freedom) + size - np.log(inside)
        wrong = 1 / (1 + np.exp(-x[6:]))[band]
        return -float(np.logaddexp(np.log1p(-wrong) + aimed, np.log(wrong) - np.log(np.pi * edge**2)).mean())

    first = np.r_[np.log([20.0, 0.5, 12.0, 1.0]), 5.0, 4.0, np.full(len(BANDS), -2.5)] if start is None else start
    bounds = [(None, None)] * 6 + [(-9.0, 5.0)] * len(BANDS)
    found: Array = optimize.minimize(loss, first, method="L-BFGS-B", bounds=bounds).x
    return found


def shown(x: Array) -> list[float]:
    return [*np.exp(x[:3]), 1.5 + np.exp(x[3]), x[4], x[5], *(1 / (1 + np.exp(-x[6:])))]


NAMES: Final = ("side_units", "up_ratio", "up_units", "freedom", "below", "below_per_1000", *(f"other_{b[0]:g}_{b[1]:g}" for b in BANDS))  # fmt: skip


def play(rows: Array, x: Array | None, rng: np.random.Generator) -> tuple[Array, Array, Array]:
    """`DRAWS` rounds of a bot at each recorded enemy, as it stood and as much of it as the shooter saw: the misses in
    units and the share of hits. Without `x` with the limits that the simulator plays."""
    away = rows[:, AWAY]
    if x is None:
        offsets, ratio, freedom = (limits.AIM_OFFSET_UNITS, limits.AIM_VERTICAL_OFFSET_UNITS), limits.AIM_VERTICAL_RATIO, limits.AIM_TAIL_DF  # fmt: skip
    else:
        side_units, ratio, up_units, freedom = shown(x)[:4]
        offsets = (side_units, up_units)
    cut = np.radians(limits.AIM_MAX_ERROR_DEG)
    out = []
    for angle, offset in zip((MEASURED_AIM_SPREAD, ratio * MEASURED_AIM_SPREAD), offsets, strict=True):
        scale = np.arctan(np.hypot(away * np.tan(np.radians(angle)), offset) / away)[:, None]
        error = np.clip(scale * rng.standard_t(freedom, (len(rows), DRAWS)), -cut, cut)
        out.append(away[:, None] * np.tan(error))
    side, up = out
    tall = rows[:, TALL][:, None]
    height = up + (tall - 7.0) * limits_script.CHEST_RATIO
    seen = rows[:, CELLS].reshape(-1, len(HEIGHTS), len(ACROSS)) > 0.5
    row = np.clip((height / tall * len(HEIGHTS)).astype(int), 0, len(HEIGHTS) - 1)
    column = np.clip(((side + HALF_WIDTH) / 4).astype(int), 0, len(ACROSS) - 1)
    hit = (
        (np.abs(side) <= HALF_WIDTH)
        & (height >= 0)
        & (height <= tall)
        & seen[np.arange(len(rows))[:, None], row, column]
    )
    return side, up, hit.mean(axis=1)


def band_values(rows: Array, x: Array | None, rng: np.random.Generator) -> list[float]:
    """The middle distance; the middle size of the miss sideways and vertically of the people in the fit's cone (the
    vertical one round its own middle, which lies below the chest), and the same of a bot; the share of hits of all the
    people's rounds, and of a bot's."""
    away = rows[:, AWAY]
    side, up = units(rows)
    inside = np.hypot(rows[:, SIDE], rows[:, UP]) < cone(away, FIT_CONE)
    ours_side, ours_up, hit = play(rows, x, rng)
    angle = np.degrees(np.hypot(np.arctan(ours_side / away[:, None]), np.arctan(ours_up / away[:, None])))
    ours = angle < cone(away, FIT_CONE)[:, None]
    return [
        float(np.median(away)),
        float(np.median(np.abs(side[inside]))),
        float(np.median(np.abs(up[inside] - np.median(up[inside])))),
        float(np.median(np.abs(ours_side[ours]))),
        float(np.median(np.abs(ours_up[ours]))),
        float(rows[:, HIT].mean()),
        float(hit.mean()),
    ]


BAND_NAMES: Final = ("distance", "side_p50", "up_p50", "bot_side_p50", "bot_up_p50", "hits", "bot_hits")


def packed(
    names: Sequence[str], n: int, whole: Sequence[float], halves: Sequence[Sequence[float]], spread: Any
) -> dict[str, Any]:
    low, high = np.percentile(np.array(spread), [2.5, 97.5], axis=0)
    values = {
        name: {
            "value": round(float(whole[i]), 4),
            "range": [round(float(low[i]), 4), round(float(high[i]), 4)],
            "halves": [round(float(half[i]), 4) for half in halves],
        }
        for i, name in enumerate(names)
    }
    return {"n": int(n), "values": values}


def summarise(tables: Tables) -> dict[str, Any]:
    if tables.rounds < limits_script.MIN_ROUNDS or tables.connections < limits_script.MIN_CONNECTIONS:
        raise SystemExit(f"{tables.rounds} rounds, {tables.connections} connections: too few to publish totals")
    out: dict[str, Any] = {
        "schema": "human-first-aim-fixture",
        "schema_version": 1,
        "rounds": tables.rounds,
        "map_runs": len(tables.runs),
        "connections": tables.connections,
    }
    rng = np.random.default_rng(0)
    where = {run: np.flatnonzero(tables.run == run) for run in tables.runs}
    samples = [np.concatenate([where[r] for r in rng.choice(tables.runs, len(tables.runs))]) for _ in range(RESAMPLES)]
    half = tables.run // 7 % 2
    halves = [np.flatnonzero(half == k) for k in (0, 1)]
    fits: dict[float, Array] = {}
    for degrees in (FIT_CONE, *OTHER_CONES):
        fits[degrees] = whole = fit(tables.rows, degrees)
        parts = [fit(tables.rows[rows], degrees, whole) for rows in halves]
        spread = [shown(fit(tables.rows[rows], degrees, whole)) for rows in samples]
        out[f"model_{degrees:g}"] = packed(NAMES, len(tables.rows), shown(whole), [shown(x) for x in parts], spread)
        if degrees == FIT_CONE:
            other = parts
        print(degrees, "done", flush=True)
    for band in BANDS:
        for title, of in (("first", tables.fresh), ("later", ~tables.fresh)):
            here = of & (tables.rows[:, AWAY] >= band[0]) & (tables.rows[:, AWAY] < band[1])
            # A half is checked with the model of the other half.
            parts_ = [
                band_values(tables.rows[rows[here[rows]]], x, rng) for rows, x in zip(halves, other[::-1], strict=True)
            ]
            spread = [band_values(tables.rows[rows[here[rows]]], None, rng) for rows in samples]
            whole_ = band_values(tables.rows[here], None, rng)
            if len(np.unique(tables.rows[here, WHO])) < limits_script.MIN_CONNECTIONS // 2:
                raise SystemExit(f"{title} rounds at {band}: too few connections")
            out[f"{title}_{band[0]:g}_{band[1]:g}"] = packed(BAND_NAMES, here.sum(), whole_, parts_, spread)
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
        with Pool(args.processes, maxtasksperchild=1) as pool:
            for _ in pool.imap_unordered(partial(read_round, args.work, args.meshes), files):
                pass
    args.out.write_text(json.dumps(summarise(Tables(args.work)), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
