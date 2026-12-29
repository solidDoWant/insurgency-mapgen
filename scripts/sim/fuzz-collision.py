#!/usr/bin/env python3
"""Pre-training 3D collision fuzzer and exported replay clip checker.

Fuzz mode (default):
    fuzz-collision.py MAPS_DIR [--map NAME] [--bots 16] [--ticks 150] [--seed 0] [--json-out PATH]

Replay audit mode:
    fuzz-collision.py --replay REPLAY.json MAPS_DIR [--json-out PATH]

Exits non-zero if any mesh-penetration clip or mid-air freeze is detected.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from mapgen.sim.core.collision_audit import (
    DEFAULT_AIR_GAP_EPS,
    DEFAULT_FREEZE_VEL_EPS,
    DEFAULT_HULL_HALF_WIDTH,
    DEFAULT_HULL_INSET,
    DEFAULT_MIN_FREEZE_TICKS,
    CollisionAuditor,
    NavLinkPassabilitySummary,
    ReplayAuditReport,
    TrajectoryAuditReport,
    audit_replay_file,
    run_movement_stress_rollout,
)
from mapgen.sim.core.map_bridge import load_blocked_links_sidecar, map_spec_from_simmap
from mapgen.sim.map import read_sim_map
from mapgen.sim.regions import read_mesh

SCHEMA_VERSION = "collision_audit/1"
SIMMAP_SUFFIX = ".simmap.json"
SIMMESH_SUFFIX = ".simmesh.npz"


def _discover_simmaps(maps_dir: Path, only_maps: list[str] | None) -> list[Path]:
    """Return sorted ``*.simmap.json`` paths in ``maps_dir``, optionally filtered by map name."""
    found = sorted(maps_dir.glob(f"*{SIMMAP_SUFFIX}"))
    if not only_maps:
        return found
    wanted = set(only_maps)
    selected = [p for p in found if p.name[: -len(SIMMAP_SUFFIX)] in wanted]
    missing = wanted - {p.name[: -len(SIMMAP_SUFFIX)] for p in selected}
    if missing:
        raise SystemExit(f"requested map(s) not found in {maps_dir}: {', '.join(sorted(missing))}")
    return selected


def _fuzz_one_map(
    simmap_path: Path,
    maps_dir: Path,
    *,
    num_bots: int,
    num_ticks: int,
    seed: int,
    hull_half_width: float,
    hull_inset: float,
    freeze_vel_eps: float,
    air_gap_eps: float,
    min_freeze_ticks: int,
) -> tuple[str, NavLinkPassabilitySummary, TrajectoryAuditReport, float]:
    """Run nav-link passability audit and movement stress rollout on a single map."""
    t0 = time.perf_counter()
    map_name = simmap_path.name[: -len(SIMMAP_SUFFIX)]
    sim_map = read_sim_map(simmap_path)
    simmesh_path = maps_dir / f"{map_name}{SIMMESH_SUFFIX}"
    mesh = read_mesh(simmesh_path) if simmesh_path.is_file() else None
    blocked_links = load_blocked_links_sidecar(maps_dir, map_name)

    map_spec = map_spec_from_simmap(
        sim_map,
        collision_mesh=mesh,
        num_agents=num_bots,
        blocked_links=blocked_links,
        sim_cache=maps_dir,
    )
    if mesh is not None:
        auditor = CollisionAuditor.from_collision_mesh(
            mesh,
            sim_map=sim_map,
            exclude_doors=True,
            exclude_breakables=True,
            hull_half_width=hull_half_width,
            hull_inset=hull_inset,
        )
    else:
        auditor = CollisionAuditor.from_map_spec(
            map_spec,
            sim_map=sim_map,
            hull_half_width=hull_half_width,
            hull_inset=hull_inset,
        )

    nav_summary = auditor.audit_nav_links(sim_map, blocked_links=blocked_links)
    rollout = run_movement_stress_rollout(
        map_spec,
        num_bots=num_bots,
        num_ticks=num_ticks,
        seed=seed,
        open_doors=True,
    )
    report = auditor.audit_trajectory(
        rollout.positions,
        rollout.stances,
        alive=rollout.alive,
        on_ground=rollout.on_ground,
        on_ladder=rollout.on_ladder,
        vel=rollout.velocities,
        freeze_vel_eps=freeze_vel_eps,
        air_gap_eps=air_gap_eps,
        min_freeze_ticks=min_freeze_ticks,
    )
    elapsed = time.perf_counter() - t0
    return map_name, nav_summary, report, elapsed


def _print_map_report(
    map_name: str,
    nav: NavLinkPassabilitySummary,
    report: TrajectoryAuditReport,
    elapsed: float,
    *,
    max_print: int,
) -> None:
    status = "PASS" if (report.clip_count == 0 and report.mid_air_freeze_count == 0) else "FAIL"
    print(
        f"[{status}] {map_name} ({elapsed:.2f}s) | "
        f"walk links: {nav.walk_passable}/{nav.walk_total} passable ({nav.walk_clipped} clipped) | "
        f"drop links: {nav.drop_passable}/{nav.drop_total} passable ({nav.drop_clipped} clipped) | "
        f"known_blocked={nav.known_blocked} | "
        f"samples={report.total_samples} clips={report.clip_count} mid_air_freezes={report.mid_air_freeze_count}"
    )
    limit = report.clip_count if max_print <= 0 else min(max_print, report.clip_count)
    for finding in report.clips[:limit]:
        x, y, z = finding.pos
        print(
            f"  CLIP   tick={finding.tick} bot={finding.bot} "
            f"pos=({x:.1f}, {y:.1f}, {z:.1f}) stance={finding.stance_name}"
        )
    if limit < report.clip_count:
        print(f"  ... ({report.clip_count - limit} more clips omitted; pass --max-print 0 to show all)")

    f_limit = report.mid_air_freeze_count if max_print <= 0 else min(max_print, report.mid_air_freeze_count)
    for finding in report.mid_air_freezes[:f_limit]:
        x, y, z = finding.pos
        print(
            f"  FREEZE tick={finding.tick} bot={finding.bot} "
            f"pos=({x:.1f}, {y:.1f}, {z:.1f}) stance={finding.stance_name}"
        )
    if f_limit < report.mid_air_freeze_count:
        print(f"  ... ({report.mid_air_freeze_count - f_limit} more mid-air freezes omitted)")


def _print_replay_report(report: ReplayAuditReport, *, max_print: int) -> None:
    status = "PASS" if report.clip_count == 0 else "FAIL"
    print(
        f"[{status}] replay={report.replay_path} | "
        f"episodes={report.episodes_checked} frames={report.frames_checked} clips={report.clip_count}"
    )
    limit = report.clip_count if max_print <= 0 else min(max_print, report.clip_count)
    for c in report.clips[:limit]:
        x, y, z = c.pos
        print(
            f"  CLIP ep={c.episode} map={c.map_name} bot={c.bot} frame={c.frame} "
            f"pos=({x:.1f}, {y:.1f}, {z:.1f}) stance={c.stance_name}"
        )
    if limit < report.clip_count:
        print(f"  ... ({report.clip_count - limit} more clipped frames omitted; pass --max-print 0 to show all)")


def _serialize_map_result(
    map_name: str,
    nav: NavLinkPassabilitySummary,
    report: TrajectoryAuditReport,
) -> dict[str, Any]:
    return {
        "map": map_name,
        "nav_links": {
            "walk_total": nav.walk_total,
            "walk_passable": nav.walk_passable,
            "walk_clipped": nav.walk_clipped,
            "drop_total": nav.drop_total,
            "drop_passable": nav.drop_passable,
            "drop_clipped": nav.drop_clipped,
            "known_blocked": nav.known_blocked,
        },
        "total_samples": report.total_samples,
        "clip_count": report.clip_count,
        "mid_air_freeze_count": report.mid_air_freeze_count,
        "clips": [
            {
                "tick": c.tick,
                "bot": c.bot,
                "pos": [round(v, 3) for v in c.pos],
                "stance": c.stance_name,
            }
            for c in report.clips
        ],
        "mid_air_freezes": [
            {
                "tick": f.tick,
                "bot": f.bot,
                "pos": [round(v, 3) for v in f.pos],
                "stance": f.stance_name,
            }
            for f in report.mid_air_freezes
        ],
    }


def _serialize_replay_result(report: ReplayAuditReport) -> dict[str, Any]:
    return {
        "replay": report.replay_path,
        "episodes_checked": report.episodes_checked,
        "frames_checked": report.frames_checked,
        "clip_count": report.clip_count,
        "clips": [
            {
                "ep": c.episode,
                "map": c.map_name,
                "bot": c.bot,
                "frame": c.frame,
                "pos": [round(v, 3) for v in c.pos],
                "stance": c.stance_name,
            }
            for c in report.clips
        ],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="All-map 3D collision fuzzer and replay clip checker.")
    parser.add_argument("maps_dir", type=Path, help="Directory holding <map>.simmap.json and <map>.simmesh.npz files.")
    parser.add_argument(
        "--replay",
        type=Path,
        action="append",
        help="Audit exported step-*.json replay file(s) instead of running the movement fuzzer.",
    )
    parser.add_argument("--map", dest="maps", action="append", help="Only fuzz this map name (repeatable).")
    parser.add_argument("--bots", type=int, default=16, help="Number of bots per map rollout (default: 16).")
    parser.add_argument("--ticks", type=int, default=150, help="Ticks per map stress rollout (default: 150).")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed (default: 0).")
    parser.add_argument(
        "--hull-half-width",
        type=float,
        default=DEFAULT_HULL_HALF_WIDTH,
        help=f"Player hull half-width in world units (default: {DEFAULT_HULL_HALF_WIDTH}).",
    )
    parser.add_argument(
        "--hull-inset",
        type=float,
        default=DEFAULT_HULL_INSET,
        help=f"Surface inset epsilon in world units (default: {DEFAULT_HULL_INSET}).",
    )
    parser.add_argument(
        "--freeze-vel-eps",
        type=float,
        default=DEFAULT_FREEZE_VEL_EPS,
        help=f"Max speed (u/s) for mid-air freeze detection (default: {DEFAULT_FREEZE_VEL_EPS}).",
    )
    parser.add_argument(
        "--air-gap-eps",
        type=float,
        default=DEFAULT_AIR_GAP_EPS,
        help=f"Min floor gap (u) below feet to flag mid-air freeze (default: {DEFAULT_AIR_GAP_EPS}).",
    )
    parser.add_argument(
        "--min-freeze-ticks",
        type=int,
        default=DEFAULT_MIN_FREEZE_TICKS,
        help=f"Consecutive frozen airborne ticks required to flag (default: {DEFAULT_MIN_FREEZE_TICKS}).",
    )
    parser.add_argument(
        "--max-print",
        type=int,
        default=50,
        help="Max clip/freeze entries printed per map/replay (0 = print all, default: 50).",
    )
    parser.add_argument("--json-out", type=Path, help="Optional path to write machine-readable JSON report.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    maps_dir: Path = args.maps_dir
    if not maps_dir.is_dir():
        print(f"error: maps directory not found: {maps_dir}", file=sys.stderr)
        return 2

    if args.replay:
        auditor_cache: dict[str, CollisionAuditor] = {}
        reports: list[ReplayAuditReport] = []
        total_clips = 0
        for replay_path in args.replay:
            report = audit_replay_file(
                replay_path,
                maps_dir,
                hull_half_width=args.hull_half_width,
                hull_inset=args.hull_inset,
                auditor_cache=auditor_cache,
            )
            reports.append(report)
            total_clips += report.clip_count
            _print_replay_report(report, max_print=args.max_print)
        if args.json_out is not None:
            payload = {
                "schema": SCHEMA_VERSION,
                "mode": "replay",
                "replays": [_serialize_replay_result(r) for r in reports],
                "total_clips": total_clips,
            }
            args.json_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return 1 if total_clips > 0 else 0

    simmaps = _discover_simmaps(maps_dir, args.maps)
    if not simmaps:
        print(f"error: no *{SIMMAP_SUFFIX} files found in {maps_dir}", file=sys.stderr)
        return 2

    results_json: list[dict[str, Any]] = []
    total_clips = 0
    total_freezes = 0

    for simmap_path in simmaps:
        map_name, nav, report, elapsed = _fuzz_one_map(
            simmap_path,
            maps_dir,
            num_bots=args.bots,
            num_ticks=args.ticks,
            seed=args.seed,
            hull_half_width=args.hull_half_width,
            hull_inset=args.hull_inset,
            freeze_vel_eps=args.freeze_vel_eps,
            air_gap_eps=args.air_gap_eps,
            min_freeze_ticks=args.min_freeze_ticks,
        )
        _print_map_report(map_name, nav, report, elapsed, max_print=args.max_print)
        total_clips += report.clip_count
        total_freezes += report.mid_air_freeze_count
        results_json.append(_serialize_map_result(map_name, nav, report))
        sys.stdout.flush()

    if args.json_out is not None:
        payload = {
            "schema": SCHEMA_VERSION,
            "mode": "fuzz",
            "seed": args.seed,
            "bots": args.bots,
            "ticks": args.ticks,
            "maps": results_json,
            "total_clips": total_clips,
            "total_mid_air_freezes": total_freezes,
        }
        args.json_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return 1 if (total_clips > 0 or total_freezes > 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
