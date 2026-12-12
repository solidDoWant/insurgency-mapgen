"""Host memory budget of a level-0 curriculum run: where the resident memory goes at three points.

    uv run python scripts/sim/memory-budget.py RUN_DIR CONFIG.yaml [--json OUT.json]

Runs the real curriculum (`train_curriculum`) on CONFIG and stops after the aim stage's first checkpoint. At
three points (the movement stage's first checkpoint, the aim stage's first step, the aim stage's first checkpoint
(its exam and its record)) it writes a census: the resident memory of the process, the numpy arrays and JAX arrays that are alive (by
dtype and shape, each buffer counted once), and the compiles so far by function with the resident memory each one
added. At the last point it also drops every compiled program and trims the heap, and the fall of resident memory
is the host memory of the compiled programs. The first line is the baseline: the process after `import jax` and one
tiny jit, with nothing loaded."""

from __future__ import annotations

import argparse
import collections
import gc
import json
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.memory import process_memory_bytes
from mapgen.sim import curriculum_trainer, jaxcache
from mapgen.sim.curriculum import LEVEL0_AIM, LEVEL0_MOVEMENT
from mapgen.sim.curriculum_run import train_curriculum
from mapgen.sim.trainer import release_compiled_memory, trim_heap

MIB = 1024 * 1024
FIRST_CHECKPOINT = "movement_first_checkpoint"
AIM_FIRST_STEP = "aim_first_step"
AIM_CHECKPOINT = "aim_first_checkpoint"


class Done(Exception):
    """Raised after the last point to stop the run."""


def rss() -> int:
    return process_memory_bytes().get("rss_anon_bytes", 0)


def numpy_census() -> dict[str, dict[str, int]]:
    """Every live numpy array by dtype and shape: the count and the bytes of its distinct buffers."""
    seen: set[int] = set()
    table: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"count": 0, "bytes": 0})
    for obj in gc.get_objects():
        if not isinstance(obj, np.ndarray):
            continue
        base = obj
        while isinstance(base.base, np.ndarray):
            base = base.base
        key = f"{obj.dtype} {tuple(obj.shape)}"
        table[key]["count"] += 1
        address = base.__array_interface__["data"][0]
        if address not in seen:
            seen.add(address)
            table[key]["bytes"] += base.nbytes
    return dict(table)


def jax_census() -> dict[str, dict[str, int]]:
    table: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"count": 0, "bytes": 0})
    for array in jax.live_arrays():
        key = f"{array.dtype} {tuple(array.shape)}"
        table[key]["count"] += 1
        table[key]["bytes"] += int(array.nbytes)
    return dict(table)


def top(table: dict[str, dict[str, int]], count: int = 12) -> list[dict[str, Any]]:
    rows = sorted(table.items(), key=lambda kv: (-kv[1]["bytes"], kv[0]))
    return [{"what": k, **v} for k, v in rows[:count]]


compiles: list[tuple[str, int]] = []  # function name, resident memory change across the compile
_last = {"rss": 0}


def _on_compile(event: str, duration_secs: float, **kwargs: Any) -> None:
    if event == "/jax/core/compile/backend_compile_duration":
        now = rss()
        compiles.append((str(kwargs.get("fun_name", "?")), now - _last["rss"]))
        _last["rss"] = now


snapshots: dict[str, dict[str, Any]] = {}


def snapshot(point: str, *, drop_programs: bool = False) -> None:
    gc.collect()
    arrays_np, arrays_jax = numpy_census(), jax_census()
    by_function: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"count": 0, "rss_added": 0})
    for name, added in compiles:
        by_function[name]["count"] += 1
        by_function[name]["rss_added"] += added
    entry: dict[str, Any] = {
        "rss_anon_bytes": rss(),
        "numpy_bytes": sum(v["bytes"] for v in arrays_np.values()),
        "jax_live_bytes": sum(v["bytes"] for v in arrays_jax.values()),
        "compiles": len(compiles),
        "numpy_top": top(arrays_np),
        "jax_top": top(arrays_jax),
        "compiles_top": [
            {"what": k, **v} for k, v in sorted(by_function.items(), key=lambda kv: -kv[1]["rss_added"])[:15]
        ],
    }
    if drop_programs:
        before = rss()
        release_compiled_memory()
        entry["programs_dropped_bytes"] = before - rss()
        entry["rss_after_drop_bytes"] = rss()
    snapshots[point] = entry
    print(
        f"{point}: rss {entry['rss_anon_bytes'] // MIB} MiB, numpy {entry['numpy_bytes'] // MIB} MiB, "
        f"jax {entry['jax_live_bytes'] // MIB} MiB, compiles {entry['compiles']}",
        file=sys.stderr,
    )
    _last["rss"] = rss()


def micro_grenade_regions() -> None:
    """Without a corpus the grenade stage has no regions: give it the one-wall test region, as its tests do."""
    from dataclasses import replace

    from tests.sim.test_grenadeexam import FLOOR, WALL, _config

    from mapgen.sim import curriculum_run
    from mapgen.sim.grenadestage import GrenadeEnvironment

    def make(config: Any) -> GrenadeEnvironment:
        env = GrenadeEnvironment(config)
        env.train_config = replace(_config(FLOOR, WALL), batch=config.rollout_episodes)
        return env

    curriculum_run.GrenadeEnvironment = make  # type: ignore[misc,assignment]


def install() -> None:
    original_checkpoint = curriculum_trainer.CurriculumTrainer._checkpoint
    original_after = curriculum_trainer.CurriculumTrainer._log_after_first_step

    def checkpoint(self: Any, decl: Any, *args: Any, **kwargs: Any) -> Any:
        out = original_checkpoint(self, decl, *args, **kwargs)
        if decl.name == LEVEL0_MOVEMENT.name and FIRST_CHECKPOINT not in snapshots:
            snapshot(FIRST_CHECKPOINT)
        if decl.name == LEVEL0_AIM.name and AIM_CHECKPOINT not in snapshots:
            snapshot(AIM_CHECKPOINT, drop_programs=True)
            raise Done
        return out

    def after_first(self: Any, decl: Any, step: int) -> None:
        original_after(self, decl, step)
        if decl.name == LEVEL0_AIM.name and AIM_FIRST_STEP not in snapshots:
            snapshot(AIM_FIRST_STEP)

    curriculum_trainer.CurriculumTrainer._checkpoint = checkpoint  # type: ignore[method-assign]
    curriculum_trainer.CurriculumTrainer._log_after_first_step = after_first  # type: ignore[method-assign]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--micro", action="store_true", help="micro-map smoke without a corpus (run from the repo root)"
    )
    args = parser.parse_args()
    jax.jit(lambda x: x + 1)(jnp.zeros(4)).block_until_ready()
    trim_heap()
    baseline = rss()
    print(f"baseline: rss {baseline // MIB} MiB", file=sys.stderr)
    jaxcache.count_compiles()
    jax.monitoring.register_event_duration_secs_listener(_on_compile)
    _last["rss"] = rss()
    if args.micro:
        micro_grenade_regions()
    install()
    try:
        train_curriculum(args.run_dir, config=args.config)
    except Done:
        pass
    result = {"baseline_rss_anon_bytes": baseline, "points": snapshots}
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
