"""Timing of one fit evaluation with the fit maps of each team-size group played together.

`mapgen sim calibrate-timing` runs this. It plays one population of the fit at several `fit_rounds` values with
`fit_loss(..., grouped=True)` and reports, for each value, the wall time, the loops played (one call for each
team-size group when every map of a group pads to the same shapes), their batch shapes and the groups. With
`per_map` it also times the default per-map fit for comparison. The losses are not reported: the spreads are
all 1, so the numbers say nothing about the fit.

GPU command buffers (XLA records a loop's kernels once and replays them as one launch) are on by default in
XLA. `command_buffer_flags` turns them off through `XLA_FLAGS`, which XLA reads when the backend starts, so the
command sets it before the first JAX call and one process measures one setting.
"""

from __future__ import annotations

import os
import time
from collections.abc import MutableMapping, Sequence
from dataclasses import replace
from typing import Final

import jax

from mapgen.sim.calibrate import (
    DISTRIBUTIONS,
    FIT_SEED,
    HELD_OUT,
    PARAMETERS,
    SPLIT_SEED,
    MapInput,
    fit_loss,
    progress,
    split,
    team_groups,
    warm_population,
)

SCHEMA_NAME: Final = "sim-calibration-grouped-timing"
SCHEMA_VERSION: Final = 1
FIT_ROUNDS: Final = (4, 40, 400)
POPULATION: Final = 2
COMMAND_BUFFER_FLAG: Final = "--xla_gpu_enable_command_buffer"


def command_buffer_flags(existing: str, enabled: bool) -> str:
    """`existing` XLA flags with GPU command buffers turned off when not `enabled` (an empty list of command
    types); a command buffer flag already in `existing` is kept as it is."""
    flags = existing.split()
    if not enabled and not any(f == COMMAND_BUFFER_FLAG or f.startswith(COMMAND_BUFFER_FLAG + "=") for f in flags):
        flags.append(f"{COMMAND_BUFFER_FLAG}=")
    return " ".join(flags)


def set_command_buffers(enabled: bool, environ: MutableMapping[str, str] | None = None) -> None:
    """Turn GPU command buffers off in `XLA_FLAGS` (default: the process environment) when not `enabled`."""
    env = os.environ if environ is None else environ
    env["XLA_FLAGS"] = command_buffer_flags(env.get("XLA_FLAGS", ""), enabled)


def fit_maps(maps: Sequence[MapInput], *, split_seed: int = SPLIT_SEED, held_out: int = HELD_OUT) -> list[MapInput]:
    """The maps the fit plays, as `calibrate` picks them: suspect runs left out, then the split."""
    kept = [replace(m, runs=tuple(r for r in m.runs if not r.suspect_reasons)) for m in maps]
    by_name = {m.name: m for m in kept if m.runs}
    names, _ = split(sorted(by_name), split_seed, held_out)
    return [by_name[n] for n in names]


def time_grouped_fit(
    maps: Sequence[MapInput],
    *,
    fit_rounds: Sequence[int] = FIT_ROUNDS,
    population: int = POPULATION,
    seed: int = FIT_SEED,
    per_map: bool = False,
    command_buffers: bool = True,
) -> dict[str, object]:
    """The timing document of one grouped fit evaluation of `maps` at each of `fit_rounds`: `population` times
    the parameters candidates, drawn around the middle of the bounds with `seed`. `command_buffers` only records
    the setting the process runs with (`set_command_buffers`)."""
    middle = [(lo + hi) / 2 for _, lo, hi in PARAMETERS]
    vectors = warm_population(middle, population * len(PARAMETERS), seed)
    spreads = {m.name: dict.fromkeys(DISTRIBUTIONS, 1.0) for m in maps}
    groups = team_groups(maps)
    runs: list[dict[str, object]] = []
    for rounds in fit_rounds:
        programs: list[dict[str, object]] = []
        loss = fit_loss(maps, spreads, rounds=rounds, seed=seed, grouped=True, programs=programs)
        began = time.perf_counter()
        loss(vectors.T)
        grouped = time.perf_counter() - began
        progress(f"timing: fit_rounds {rounds}: grouped evaluation in {grouped:.1f}s, {len(programs)} loops")
        run: dict[str, object] = {
            "fit_rounds": rounds,
            "grouped_seconds": round(grouped, 3),
            "loop_programs": len(programs),
            "programs": programs,
            "per_map_seconds": None,
        }
        if per_map:
            loss = fit_loss(maps, spreads, rounds=rounds, seed=seed, chunk=len(vectors))
            began = time.perf_counter()
            loss(vectors.T)
            run["per_map_seconds"] = round(time.perf_counter() - began, 3)
            progress(f"timing: fit_rounds {rounds}: per-map evaluation in {run['per_map_seconds']}s")
        runs.append(run)
    return {
        "schema": {"name": SCHEMA_NAME, "version": SCHEMA_VERSION},
        "backend": jax.default_backend(),
        "command_buffers": command_buffers,
        "candidates": len(vectors),
        "team_size_groups": len(groups),
        "groups": [
            {"attackers": teams[0], "defenders": teams[1], "maps": [m.name for m in members]}
            for teams, members in groups
        ],
        "runs": runs,
    }
