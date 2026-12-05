"""Per-map, per-stage comparison of the engine's rounds with the simulator's rounds.

Run `python -m mapgen.sim.stage_compare ENGINE_DIR CORPUS_DIR --out DIR` for one `<map>.json` and one `<map>.md` of
each map. `ENGINE_DIR` has the layout `mapgen sim calibrate` documents. The rounds come from the readers of
`mapgen.sim.compare` (`engine_traces`, `sim_traces`), so both sides are reduced the same way.

For each value the document gives the engine number, the simulator number and their difference, and sorts the rows by
the largest absolute difference. Counts of rounds are fractions of that side's rounds, so sides with different round
counts compare fairly; the raw counts stay in `engine_count` and `simulator_count`.
A value that a side did not record is `null` and is named in `not_recorded`; nothing
is estimated. The Markdown table is drawn from the JSON only.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim.calibrate import ATTACK, DEFEND, CalibrationError, MapInput, load_inputs
from mapgen.sim.compare import (
    DEFAULT_ROUNDS,
    DEFAULT_VECTOR,
    RoundTrace,
    engine_traces,
    objective_positions,
    sim_traces,
)

SCHEMA_NAME: Final = "sim-stage-comparison"
SCHEMA_VERSION: Final = 2
# Edges (game units) of the distance bins of an attacker death to the active objective; the last bin is open.
DISTANCE_EDGES: Final = (0.0, 400.0, 800.0, 1200.0, 1600.0, 2400.0)
RESULTS: Final = ("attackers_win", "defenders_win", "time")

NOT_RECORDED: Final = {
    "first_contact": (
        "neither side records a first sighting or first shot; the first kill of the stage is given instead "
        "(first_kill_seconds)"
    ),
    "nav_areas_of_deaths": "the engine log has victim positions only; deaths are binned by distance to the objective",
}


def _stage_of(t: float, captures: Sequence[float], stages: int) -> int:
    return min(sum(1 for c in captures if c <= t), stages - 1)


def _stage_start(trace: RoundTrace, stage: int) -> float:
    return sorted(trace.captures)[stage - 1] if stage > 0 else 0.0


def _bin_label(index: int) -> str:
    low = int(DISTANCE_EDGES[index])
    return f"{low}+" if index == len(DISTANCE_EDGES) - 1 else f"{low}-{int(DISTANCE_EDGES[index + 1])}"


def _bin_of(distance: float) -> int:
    return max(i for i, edge in enumerate(DISTANCE_EDGES) if distance >= edge)


def side_values(
    traces: Sequence[RoundTrace], objectives: Sequence[tuple[float, float]]
) -> dict[str, dict[str, float | None]]:
    """The values of one side, by scope (`map` or `stage N`, from 1) and name; a value with nothing to measure is
    `None`."""
    stages = max(len(objectives), 1)
    rounds = len(traces)
    out: dict[str, dict[str, float | None]] = {"map": {}}
    out["map"]["objectives_per_round"] = sum(len(t.captures) for t in traces) / rounds if rounds else None
    known = [t for t in traces if t.result is not None]
    for result in RESULTS:
        out["map"][f"round_end_{result}_share"] = (
            sum(1 for t in known if t.result == result) / len(known) if known else None
        )
    for stage in range(stages):
        reached = [t for t in traces if stage == 0 or len(t.captures) >= stage]
        values: dict[str, float | None] = {"rounds_reaching_share": len(reached) / rounds if rounds else None}
        values["taken_share"] = sum(1 for t in reached if len(t.captures) > stage) / len(reached) if reached else None
        first: list[float] = []
        attacker_deaths = defender_deaths = 0
        bins = np.zeros(len(DISTANCE_EDGES), dtype=np.int64)
        for t in reached:
            start = _stage_start(t, stage)
            here = [k for k in t.kills if _stage_of(k.t, t.captures, stages) == stage]
            if here:
                first.append(min(k.t for k in here) - start)
            attacker_deaths += sum(1 for k in here if k.victim_team == ATTACK)
            defender_deaths += sum(1 for k in here if k.victim_team == DEFEND)
            for k in here:
                if k.victim_team == ATTACK and k.x is not None and k.y is not None and stage < len(objectives):
                    bins[_bin_of(math.hypot(k.x - objectives[stage][0], k.y - objectives[stage][1]))] += 1
        values["first_kill_seconds_median"] = float(np.median(first)) if first else None
        values["attacker_deaths_per_round"] = attacker_deaths / len(reached) if reached else None
        values["defender_deaths_per_round"] = defender_deaths / len(reached) if reached else None
        for index in range(len(DISTANCE_EDGES)):
            values[f"attacker_deaths_per_round_at_{_bin_label(index)}"] = (
                int(bins[index]) / len(reached) if reached else None
            )
        out[f"stage {stage + 1}"] = values
    return out


def side_counts(traces: Sequence[RoundTrace], objectives: Sequence[tuple[float, float]]) -> dict[str, dict[str, int]]:
    """The raw counts behind the count-based values, by scope and value name."""
    stages = max(len(objectives), 1)
    return {
        f"stage {stage + 1}": {
            "rounds_reaching_share": sum(1 for t in traces if stage == 0 or len(t.captures) >= stage)
        }
        for stage in range(stages)
    }


def compare_traces(
    engine: Sequence[RoundTrace], simulator: Sequence[RoundTrace], objectives: Sequence[tuple[float, float]]
) -> dict[str, object]:
    """The rows that compare the two sides, sorted by the largest absolute difference (`null` rows last)."""
    a, b = side_values(engine, objectives), side_values(simulator, objectives)
    ca, cb = side_counts(engine, objectives), side_counts(simulator, objectives)
    rows: list[dict[str, object]] = []
    for scope in sorted(a.keys() | b.keys()):
        for name in sorted(a.get(scope, {}).keys() | b.get(scope, {}).keys()):
            e, s = a.get(scope, {}).get(name), b.get(scope, {}).get(name)
            rows.append(
                {
                    "scope": scope,
                    "value": name,
                    "engine": e,
                    "simulator": s,
                    "difference": None if e is None or s is None else s - e,
                    "engine_count": ca.get(scope, {}).get(name),
                    "simulator_count": cb.get(scope, {}).get(name),
                }
            )

    def order(row: dict[str, object]) -> tuple[bool, float, str, str]:
        difference = row["difference"]
        assert difference is None or isinstance(difference, float)
        return difference is None, -abs(difference or 0.0), str(row["scope"]), str(row["value"])

    rows.sort(key=order)
    return {"engine_rounds": len(engine), "simulator_rounds": len(simulator), "rows": rows}


def stage_comparison(
    items: Iterable[MapInput],
    engine_dir: Path,
    *,
    vector: Sequence[float] = DEFAULT_VECTOR,
    rounds: int = DEFAULT_ROUNDS,
    seed: int = 1,
) -> dict[str, object]:
    """The comparison of every map: engine rounds read from `engine_dir`, simulator rounds played."""
    maps = []
    for item in sorted(items, key=lambda i: i.name):
        positions = objective_positions(item)
        engine: list[RoundTrace] = []
        for run in sorted(p for p in (engine_dir / item.name).iterdir() if (p / "summary.json").is_file()):
            engine += engine_traces(run, positions)
        simulated = sim_traces(item, vector, rounds=rounds, seed=seed)
        maps.append({"name": item.name, **compare_traces(engine, simulated, positions)})
    return document_of(maps, vector=vector, rounds=rounds, seed=seed)


def document_of(
    maps: Sequence[Mapping[str, object]], *, vector: Sequence[float], rounds: int, seed: int
) -> dict[str, object]:
    return {
        "schema": SCHEMA_NAME,
        "version": SCHEMA_VERSION,
        "parameters": [float(v) for v in vector],
        "rounds": rounds,
        "seed": seed,
        "distance_edges": list(DISTANCE_EDGES),
        "not_recorded": dict(sorted(NOT_RECORDED.items())),
        "maps": list(maps),
    }


def _cell(value: object) -> str:
    if value is None:
        return "not recorded"
    assert isinstance(value, int | float)
    return f"{value:.3f}"


def render_markdown(document: Mapping[str, object], name: str) -> str:
    """The Markdown table of one map of the document, rows in the order of the JSON."""
    maps = document["maps"]
    assert isinstance(maps, list)
    entry = next(m for m in maps if m["name"] == name)
    lines = [
        f"# {name}: engine and simulator, by stage",
        "",
        f"Engine rounds: {entry['engine_rounds']}. Simulator rounds: {entry['simulator_rounds']}.",
        "",
        "| Scope | Value | Engine | Simulator | Difference |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in entry["rows"]:
        lines.append(
            f"| {row['scope']} | {row['value']} | {_cell(row['engine'])} | {_cell(row['simulator'])} "
            f"| {_cell(row['difference'])} |"
        )
    notes = document["not_recorded"]
    assert isinstance(notes, dict)
    lines += ["", "Not recorded:", ""] + [f"- {key}: {text}" for key, text in notes.items()]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str]) -> int:
    import argparse  # noqa: PLC0415

    parser = argparse.ArgumentParser(prog="python -m mapgen.sim.stage_compare")
    parser.add_argument("engine_dir", type=Path)
    parser.add_argument("corpus_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="the folder for <map>.json and <map>.md")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--vector", type=float, nargs="+", default=None, help="the fitted parameters")
    parser.add_argument("--maps", nargs="*", default=None, help="only these maps (default: every map)")
    args = parser.parse_args(argv)
    items = [i for i in load_inputs(args.engine_dir, args.corpus_dir) if args.maps is None or i.name in args.maps]
    vector = DEFAULT_VECTOR if args.vector is None else tuple(args.vector)
    try:
        document = stage_comparison(items, args.engine_dir, vector=vector, rounds=args.rounds, seed=args.seed)
    except CalibrationError as error:
        parser.error(str(error))
    args.out.mkdir(parents=True, exist_ok=True)
    maps = document["maps"]
    assert isinstance(maps, list)
    for entry in maps:
        (args.out / f"{entry['name']}.json").write_bytes(dumps({**document, "maps": [entry]}))
        (args.out / f"{entry['name']}.md").write_text(render_markdown(document, str(entry["name"])), encoding="utf-8")
    sys.stdout.write(f"wrote {len(maps)} maps to {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
