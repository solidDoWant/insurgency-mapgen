#!/usr/bin/env python3
"""Print the terms of the calibration fit's loss: per fit map and distribution, the engine spread, the floor of its
distribution, and, with `--simulate`, the EMD of one candidate (the middle of each parameter's bounds,
or `--vector`), its term (EMD / spread used) and its share of the loss.

Reads engine telemetry and the corpus maps only. Usage:
    nice -n 19 uv run python scripts/calibrate-loss-terms.py ENGINE_DIR --corpus CORPUS [--simulate]
Output is JSON on stdout (numbers only)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from mapgen.sim import calibrate as cal


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("engine_dir", type=Path)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--vector", type=float, nargs="*")
    ap.add_argument("--spreads", type=Path, help="a previous output: reuse its spreads (the slow step)")
    ap.add_argument("--rounds", type=int, default=cal.FIT_ROUNDS)
    args = ap.parse_args()

    maps = cal.load_inputs(args.engine_dir, args.corpus)
    kept = [dataclasses.replace(m, runs=tuple(r for r in m.runs if not r.suspect_reasons)) for m in maps]
    by_name = {m.name: m for m in kept if m.runs}
    fit_names, held = cal.split(sorted(by_name), cal.SPLIT_SEED, cal.HELD_OUT)
    out: dict[str, object] = {"fit_maps": fit_names, "held_out": held, "floors": {}, "terms": []}
    rows: list[dict[str, object]] = []
    known: dict[str, dict[str, float | None]] = {}
    if args.spreads:
        for r in json.loads(args.spreads.read_text())["terms"]:
            known.setdefault(r["map"], {})[r["distribution"]] = r["spread"]
    spreads = {n: known[n] if n in known else cal._spread(by_name[n]) for n in sorted(by_name)}
    floors = cal.spread_floors([by_name[n] for n in fit_names], spreads)
    out["floors"] = floors
    for name in sorted(by_name):
        m = by_name[name]
        spread = spreads[name]
        engine = cal.distributions(cal._pooled(m), cal.FIT_CELL)
        sim = None
        if args.simulate and name in fit_names:
            vector = args.vector or [(lo + hi) / 2 for _, lo, hi in cal.PARAMETERS]
            records = cal.simulate(m, vector, rounds=args.rounds, seed=cal.FIT_SEED)
            sim = cal.emd(engine, cal.distributions(records, cal.FIT_CELL), cal.FIT_CELL)
        for d in cal.DISTRIBUTIONS:
            s = spread[d]
            used = cal._divisor(s, floors[d])
            e = sim[d] if sim else None
            rows.append(
                {
                    "map": name,
                    "distribution": d,
                    "fit_map": name in fit_names,
                    "spread": s,
                    "spread_used": used,
                    "floor": floors[d],
                    "hit_floor": (s or 0.0) < floors[d],
                    "emd": e,
                    "term": None if e is None else e / used,
                }
            )
    total = sum(r["term"] for r in rows if isinstance(r["term"], float))
    for r in rows:
        if isinstance(r["term"], float) and total > 0:
            r["share"] = r["term"] / total
    rows.sort(key=lambda r: -(r.get("share") or 0.0) if args.simulate else (r["spread"] or 0.0))
    out["loss"] = total if args.simulate else None
    out["terms"] = rows
    json.dump(out, sys.stdout, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
