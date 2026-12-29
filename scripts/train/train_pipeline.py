#!/usr/bin/env python3
"""Thin wrapper chaining Level-0 -> Level-1 -> Level-2 training scripts with automatic checkpoint wiring."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from _common import (  # noqa: E402
    BEST_SYMLINK_NAME,
    DEFAULT_JAX_CACHE_DIR,
    write_summary_json,
)

VALID_LEVELS: Final[tuple[str, ...]] = ("l0", "l1", "l2")
LEVEL_SCRIPTS: Final[dict[str, str]] = {
    "l0": "train_l0.py",
    "l1": "train_l1.py",
    "l2": "train_l2.py",
}


def parse_levels(raw: str) -> tuple[str, ...]:
    """Parse and validate a comma-separated list of pipeline levels in execution order."""
    parsed = tuple(part.strip().lower() for part in raw.split(",") if part.strip())
    if not parsed:
        raise ValueError("--levels must select at least one level from l0,l1,l2")
    unknown = [lvl for lvl in parsed if lvl not in VALID_LEVELS]
    if unknown:
        raise ValueError(f"Unknown level(s) in --levels: {unknown}; expected subset of {list(VALID_LEVELS)}")
    seen: set[str] = set()
    ordered: list[str] = []
    for lvl in parsed:
        if lvl in seen:
            raise ValueError(f"Duplicate level in --levels: {lvl!r}")
        seen.add(lvl)
        ordered.append(lvl)
    expected_order = [lvl for lvl in VALID_LEVELS if lvl in seen]
    if ordered != expected_order:
        raise ValueError(f"--levels must be ordered {expected_order}, got {ordered}")
    return tuple(ordered)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the chained L0 -> L1 -> L2 training pipeline."""
    parser = argparse.ArgumentParser(
        prog="train_pipeline.py",
        description="Chain train_l0.py -> train_l1.py -> train_l2.py, wiring each level's best checkpoint forward.",
    )
    parser.add_argument(
        "--levels",
        type=str,
        default="l0,l1,l2",
        help="Comma-separated levels to run in order (default: l0,l1,l2).",
    )
    parser.add_argument("--maps-dir", type=Path, required=True, help="Directory containing *.simmap.json files.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Root output directory; each level writes into <out-dir>/<level>/.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_JAX_CACHE_DIR,
        help=f"Shared XLA/MapSpec/baseline cache directory (default: {DEFAULT_JAX_CACHE_DIR}).",
    )
    parser.add_argument(
        "--dashboard-dir",
        type=Path,
        action="append",
        default=[],
        help="Optional extra dashboard directory to mirror exams.json into (repeatable).",
    )
    parser.add_argument(
        "--l0-checkpoint",
        type=Path,
        default=None,
        help="Existing Level-0 checkpoint (required when l0 is omitted and l1 or l2 is selected).",
    )
    parser.add_argument(
        "--l1-checkpoint",
        type=Path,
        default=None,
        help="Existing Level-1 checkpoint (required when l1 is omitted and l2 is selected).",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Override --batch-size for all selected levels.")
    parser.add_argument(
        "--num-minibatches",
        type=int,
        default=None,
        help="Override --num-minibatches for all selected levels.",
    )
    parser.add_argument("--hidden-dim", type=int, default=None, help="Override --hidden-dim for all selected levels.")
    parser.add_argument("--passes", type=int, default=None, help="Override --passes for all selected levels.")
    parser.add_argument(
        "--iterations-per-pass",
        type=int,
        default=None,
        help="Override --iterations-per-pass for all selected levels.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override --seed for all selected levels.")
    parser.add_argument(
        "--export-replays",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Forward --export-replays to L0 and L1 stages (default: True; --no-export-replays disables all).",
    )
    parser.add_argument("--l0-args", type=str, default="", help="Extra CLI arguments appended to train_l0.py.")
    parser.add_argument("--l1-args", type=str, default="", help="Extra CLI arguments appended to train_l1.py.")
    parser.add_argument("--l2-args", type=str, default="", help="Extra CLI arguments appended to train_l2.py.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print the exact chained execution plan (commands and wired checkpoints) without running.",
    )
    return parser


def _shared_flags(args: argparse.Namespace, level_out: Path) -> list[str]:
    flags: list[str] = [
        "--maps-dir",
        str(args.maps_dir),
        "--out-dir",
        str(level_out),
    ]
    if args.cache_dir is not None:
        flags.extend(["--cache-dir", str(args.cache_dir)])
    for dash_dir in args.dashboard_dir:
        flags.extend(["--dashboard-dir", str(dash_dir)])
    if args.batch_size is not None:
        flags.extend(["--batch-size", str(args.batch_size)])
    if args.num_minibatches is not None:
        flags.extend(["--num-minibatches", str(args.num_minibatches)])
    if args.hidden_dim is not None:
        flags.extend(["--hidden-dim", str(args.hidden_dim)])
    if args.passes is not None:
        flags.extend(["--passes", str(args.passes)])
    if args.iterations_per_pass is not None:
        flags.extend(["--iterations-per-pass", str(args.iterations_per_pass)])
    if args.seed is not None:
        flags.extend(["--seed", str(args.seed)])
    return flags


def build_pipeline_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Build the ordered stage commands and checkpoint wiring for the requested levels."""
    levels = parse_levels(args.levels)
    out_dir: Path = args.out_dir

    l0_ckpt = out_dir / "l0" / "checkpoints" / BEST_SYMLINK_NAME if "l0" in levels else args.l0_checkpoint
    l1_ckpt = out_dir / "l1" / "checkpoints" / BEST_SYMLINK_NAME if "l1" in levels else args.l1_checkpoint

    if ("l1" in levels or "l2" in levels) and l0_ckpt is None:
        raise ValueError("--l0-checkpoint is required when running l1 or l2 without l0")
    if "l2" in levels and l1_ckpt is None:
        raise ValueError("--l1-checkpoint is required when running l2 without l1")

    extra_by_level = {
        "l0": shlex.split(args.l0_args) if args.l0_args else [],
        "l1": shlex.split(args.l1_args) if args.l1_args else [],
        "l2": shlex.split(args.l2_args) if args.l2_args else [],
    }

    stages: list[dict[str, Any]] = []
    for level in levels:
        script_path = _SCRIPT_DIR / LEVEL_SCRIPTS[level]
        level_out = out_dir / level
        cmd: list[str] = [sys.executable, str(script_path), *_shared_flags(args, level_out)]
        if level == "l1":
            assert l0_ckpt is not None
            cmd.extend(["--l0-checkpoint", str(l0_ckpt)])
        elif level == "l2":
            assert l0_ckpt is not None and l1_ckpt is not None
            cmd.extend(["--l0-checkpoint", str(l0_ckpt), "--l1-checkpoint", str(l1_ckpt)])
        if args.export_replays:
            if level in ("l0", "l1"):
                cmd.append("--export-replays")
        else:
            cmd.append("--no-export-replays")
        cmd.extend(extra_by_level[level])
        stages.append(
            {
                "level": level,
                "script": str(script_path),
                "out_dir": str(level_out),
                "argv": cmd,
                "shell": shlex.join(cmd),
            }
        )

    return {
        "levels": list(levels),
        "maps_dir": str(args.maps_dir),
        "out_dir": str(out_dir),
        "cache_dir": str(args.cache_dir) if args.cache_dir is not None else None,
        "wired_checkpoints": {
            "l0_best": str(l0_ckpt) if l0_ckpt is not None else None,
            "l1_best": str(l1_ckpt) if l1_ckpt is not None else None,
            "l2_best": str(out_dir / "l2" / "checkpoints" / BEST_SYMLINK_NAME) if "l2" in levels else None,
        },
        "stages": stages,
    }


def run_pipeline(args: argparse.Namespace) -> int:
    """Print the execution plan (on ``--dry-run``) or execute each selected training stage in order."""
    plan = build_pipeline_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    t0 = time.perf_counter()
    out_dir: Path = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_results: list[dict[str, Any]] = []

    for stage in plan["stages"]:
        stage_t0 = time.perf_counter()
        completed = subprocess.run(stage["argv"], check=False)
        stage_results.append(
            {
                "level": stage["level"],
                "returncode": int(completed.returncode),
                "elapsed_seconds": round(time.perf_counter() - stage_t0, 2),
                "out_dir": stage["out_dir"],
            }
        )
        if completed.returncode != 0:
            write_summary_json(
                out_dir / "pipeline_summary.json",
                {
                    "status": "failed",
                    "failed_level": stage["level"],
                    "plan": plan,
                    "stages": stage_results,
                    "elapsed_seconds": round(time.perf_counter() - t0, 2),
                },
            )
            return int(completed.returncode)

    write_summary_json(
        out_dir / "pipeline_summary.json",
        {
            "status": "ok",
            "plan": plan,
            "stages": stage_results,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        },
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the chained L0 -> L1 -> L2 training pipeline."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
