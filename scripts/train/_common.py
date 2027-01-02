"""Shared helpers for reproducible, parameterized L0/L1/L2 unified-core training scripts.

This module performs no JAX array allocation at import time and keeps JAX imports lazy so
``--dry-run``, CLI parsing, checkpoint gating, and dashboard sync remain fast and CPU-safe.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import dataclasses
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from mapgen.sim.core.checkpoint import LoadedCorePolicy
    from mapgen.sim.core.exams_metrics import CoreExamConfig, CoreExamMetrics
    from mapgen.sim.core.map_bridge import CommonMapPadTarget, MapSpec
    from mapgen.sim.core.train_runner import CoreTrainConfig

MAP_SUFFIX: Final[str] = ".simmap.json"
GENERATED_MAP_PREFIX: Final[str] = "mg_"
SNAPSHOT_PREFIX: Final[str] = "snap_step_"
BEST_SYMLINK_NAME: Final[str] = "best"
LATEST_CHECKPOINT_NAME: Final[str] = "latest"
LOWER_CHECKPOINT_SUBDIR: Final[str] = "lower"
EXAMS_FILENAME: Final[str] = "exams.json"
LOWER_GATE_MAX_NO_VIS_CROUCH_FRAC: Final[float] = 0.65
LOWER_GATE_MIN_NO_VIS_MEDIAN_SPEED_U_S: Final[float] = 55.0
LOWER_GATE_L1_MIN_NO_VIS_MEDIAN_SPEED_U_S: Final[float] = 70.0
LOWER_GATE_MAX_STUCK_WALK_FRAC: Final[float] = 0.40
LOWER_GATE_MIN_UTILITY_COMPLIANCE: Final[float] = 0.25
SUMMARY_FILENAME: Final[str] = "summary.json"
BASELINE_CACHE_FILENAME: Final[str] = "exam_baselines.json"
L2_NO_ORDER_BASELINE_CACHE_FILENAME: Final[str] = "l2_no_order_baselines.json"
DEFAULT_JAX_CACHE_DIR: Final[Path] = Path.home() / ".cache" / "mapgen-jax"

# Nine stock Checkpoint maps used for training (fit set).
FIT_MAP_NAMES: Final[tuple[str, ...]] = (
    "buhriz_coop",
    "contact_coop",
    "district_coop",
    "drycanal_coop",
    "embassy_coop",
    "market_coop",
    "ministry_coop",
    "sinjar_coop",
    "tell_coop",
)

# Four held-out stock Checkpoint maps used for hold-out exams.
EXAM_MAP_NAMES: Final[tuple[str, ...]] = (
    "heights_coop",
    "revolt_coop",
    "siege_coop",
    "verticality_coop",
)

# Held-out maps used for 8v8 team exams.
EXAM_8V8_MAP_NAMES: Final[tuple[str, ...]] = (
    "heights_coop",
    "revolt_coop",
    "siege_coop",
    "verticality_coop",
)

# Optional forward-compatible CoreTrainConfig fields accepted by CLI flags when present.
_OPTIONAL_CORE_CONFIG_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "obs_min_std",
        "defender_ratio",
        "reinforcement_waves",
    }
)


def trim_process_heap() -> None:
    """Run Python GC and return freed glibc heap arenas to the OS on Linux (no-op elsewhere)."""
    gc.collect()
    if sys.platform != "linux":
        return
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def configure_jax_cache(cache_dir: Path | None) -> Path | None:
    """Configure ``JAX_COMPILATION_CACHE_DIR`` and ``MAPGEN_CORE_MAPSPEC_CACHE`` before importing JAX."""
    if cache_dir is None:
        return None
    resolved = cache_dir.expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    os.environ["JAX_COMPILATION_CACHE_DIR"] = str(resolved)
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")
    os.environ.setdefault("MAPGEN_CORE_MAPSPEC_CACHE", str(resolved / "mapspecs"))
    return resolved


def parse_csv_names(raw: str | None, default: Sequence[str]) -> tuple[str, ...]:
    """Parse a comma-separated list of map names, falling back to ``default`` when empty."""
    if raw is None or not raw.strip():
        return tuple(default)
    parsed = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not parsed:
        return tuple(default)
    return parsed


def parse_csv_paths(raw: str | None) -> tuple[Path, ...]:
    """Parse an optional comma-separated list of filesystem paths."""
    if raw is None or not raw.strip():
        return ()
    return tuple(Path(part.strip()) for part in raw.split(",") if part.strip())


def counterattack_disable_for_pass(
    *,
    pass_index: int,
    counterattack_disable: bool,
    counterattack_after_pass: int,
) -> bool:
    """Resolve ``counterattack_disable`` for 0-based ``pass_index``.

    When ``counterattack_after_pass == 0``, preserves ``counterattack_disable`` across all passes.
    When ``counterattack_after_pass > 0``, disables counterattacks for the first
    ``counterattack_after_pass`` passes (1-based) and enables them on all subsequent passes.
    """
    if counterattack_after_pass < 0:
        raise ValueError(f"--counterattack-after-pass must be >= 0, got {counterattack_after_pass}")
    if counterattack_after_pass == 0:
        return bool(counterattack_disable)
    return (pass_index + 1) <= counterattack_after_pass


def with_counterattack_disable(map_specs: Sequence[MapSpec], counterattack_disable: bool) -> list[MapSpec]:
    """Return ``map_specs`` with ``rules.counterattack_disable`` set to ``counterattack_disable``."""
    flag = bool(counterattack_disable)
    return [
        spec._replace(rules=dataclasses.replace(spec.rules, counterattack_disable=flag))
        if bool(spec.rules.counterattack_disable) != flag
        else spec
        for spec in map_specs
    ]


def parse_float_schedule(raw: str, *, name: str = "schedule") -> tuple[float, ...]:
    """Parse a non-empty comma-separated schedule of finite non-negative floats."""
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError(f"{name} must contain at least one float value")
    values: list[float] = []
    for part in parts:
        val = float(part)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} values must be finite and >= 0.0, got {val!r}")
        values.append(val)
    return tuple(values)


def schedule_value_for_pass(schedule: Sequence[float], pass_index: int) -> float:
    """Return the scheduled value for ``pass_index``, clamping to the final entry."""
    if not schedule:
        raise ValueError("schedule must be non-empty")
    idx = max(0, min(pass_index, len(schedule) - 1))
    return float(schedule[idx])


def discover_maps(
    maps_dir: Path,
    names: Sequence[str],
    *,
    require_all: bool = False,
) -> list[Path]:
    """Resolve ``<name>.simmap.json`` paths under ``maps_dir``, refusing generated maps."""
    generated = sorted({name for name in names if name.startswith(GENERATED_MAP_PREFIX)})
    if generated:
        raise ValueError(f"Generated maps are for evaluation only, never training: {generated}")

    base = maps_dir.expanduser()
    found: list[Path] = []
    missing: list[str] = []
    for name in names:
        candidate = base / f"{name}{MAP_SUFFIX}"
        if candidate.is_file():
            found.append(candidate)
        else:
            missing.append(candidate.name)

    if require_all and missing:
        raise FileNotFoundError(f"Missing required maps in {base}: {', '.join(missing)}")
    if not found:
        raise FileNotFoundError(f"No matching *{MAP_SUFFIX} files found in {base} for {list(names)}")
    return found


def resolve_checkpoint_path(checkpoint_dir: Path, *, label: str = "checkpoint") -> Path:
    """Resolve symlinks and verify that ``checkpoint_dir/meta.json`` exists."""
    resolved = checkpoint_dir.expanduser().resolve()
    if not (resolved / "meta.json").is_file():
        raise FileNotFoundError(f"{label} does not contain meta.json: {resolved}")
    return resolved


def resolve_nested_lower_checkpoint(checkpoint_dir: Path | None, fallback: Path) -> Path:
    """Return ``checkpoint_dir / 'lower'`` when it holds a valid checkpoint, else ``fallback``."""
    if checkpoint_dir is not None:
        candidate = checkpoint_dir.expanduser() / LOWER_CHECKPOINT_SUBDIR
        if (candidate / "meta.json").is_file():
            return candidate.resolve()
    return fallback


def try_load_core_policy(checkpoint_dir: Path | None) -> LoadedCorePolicy | None:
    """Load ``checkpoint_dir`` when both ``meta.json`` and ``weights.npz`` exist, else return ``None``."""
    if checkpoint_dir is None:
        return None
    resolved = checkpoint_dir.expanduser()
    if not ((resolved / "meta.json").is_file() and (resolved / "weights.npz").is_file()):
        return None
    from mapgen.sim.core.checkpoint import load_core_policy

    return load_core_policy(resolved)


def build_core_train_config(**kwargs: Any) -> CoreTrainConfig:
    """Instantiate :class:`CoreTrainConfig`, filtering optional forward-compatible fields."""
    from mapgen.sim.core.train_runner import CoreTrainConfig

    valid_fields = {field.name for field in dataclasses.fields(CoreTrainConfig)}
    filtered: dict[str, Any] = {}
    for key, value in kwargs.items():
        if key in valid_fields:
            filtered[key] = value
        elif key in _OPTIONAL_CORE_CONFIG_FIELDS:
            continue
        else:
            raise TypeError(f"Unexpected CoreTrainConfig argument: {key!r}")
    return CoreTrainConfig(**filtered)


def resolve_defender_bounds(
    *,
    num_agents: int,
    defender_ratio: float,
    min_defenders: int | None = None,
    max_defenders: int | None = None,
) -> tuple[int | None, int | None]:
    """Translate ``defender_ratio`` into ``(min_defenders, max_defenders)`` when not overridden."""
    if defender_ratio <= 0.0 or not math.isfinite(defender_ratio):
        raise ValueError(f"defender_ratio must be finite and > 0.0, got {defender_ratio}")
    if min_defenders is not None or max_defenders is not None:
        return min_defenders, max_defenders
    # Core state splits active agents evenly into attackers and defenders by default.
    avail_def = max(1, num_agents // 2)
    attackers = max(1, num_agents - avail_def)
    scaled_hi = min(avail_def, max(1, round(attackers * defender_ratio)))
    scaled_lo = min(scaled_hi, max(1, round(scaled_hi * 0.5)))
    return scaled_lo, scaled_hi


def load_map_specs_with_rules(
    map_paths: Sequence[Path],
    *,
    num_agents: int,
    num_rays: int,
    enable_rays: bool,
    map_cache_dir: Path | None = None,
    counterattack_disable: bool | None = None,
    capture_respawns: bool | None = None,
    attacker_frag_stock_max: int | None = None,
    initial_cache_health: float | None = None,
    require_foliage: bool = True,
) -> list[MapSpec]:
    """Load cached :class:`MapSpec` instances and apply optional :class:`ObjectiveRules` overrides."""
    import jax

    from mapgen.sim.core.map_bridge import map_spec_from_simmap
    from mapgen.sim.core.map_cache import load_or_build_map_spec
    from mapgen.sim.core.objectives import DEFAULT_INITIAL_CACHE_HEALTH
    from mapgen.sim.map import read_sim_map

    if not map_paths:
        return []
    resolved_cache_health = (
        float(DEFAULT_INITIAL_CACHE_HEALTH) if initial_cache_health is None else float(initial_cache_health)
    )
    rule_updates: dict[str, Any] = {"initial_cache_health": resolved_cache_health}
    if counterattack_disable is not None:
        rule_updates["counterattack_disable"] = bool(counterattack_disable)
    if capture_respawns is not None:
        rule_updates["capture_respawns"] = bool(capture_respawns)
    if attacker_frag_stock_max is not None:
        rule_updates["attacker_frag_stock_max"] = int(attacker_frag_stock_max)
    load_device = jax.devices("cpu")[0] if len(map_paths) > 1 else None

    def _load_one(path: Path) -> MapSpec:
        spec = load_or_build_map_spec(
            path,
            cache_dir=map_cache_dir,
            num_agents=num_agents,
            num_rays=num_rays,
            enable_rays=enable_rays,
            read_sim_map_fn=read_sim_map,
            map_spec_from_simmap_fn=map_spec_from_simmap,
            device=load_device,
            require_foliage=require_foliage,
        )
        if rule_updates:
            spec = spec._replace(rules=dataclasses.replace(spec.rules, **rule_updates))
        return spec

    if len(map_paths) == 1:
        specs = [_load_one(map_paths[0])]
    else:
        with ThreadPoolExecutor(max_workers=min(8, len(map_paths)), thread_name_prefix="mapspec-load") as pool:
            specs = list(pool.map(_load_one, map_paths))
    trim_process_heap()
    return specs


def _atomic_write_text(path: Path, text: str) -> Path:
    """Write ``text`` to ``path`` atomically using a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return path


def _json_default(value: Any) -> Any:
    """JSON fallback serializer for ``Path`` and dataclass objects."""
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_summary_json(out_path: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write a sorted, indented summary JSON document."""
    rendered = json.dumps(dict(payload), indent=2, sort_keys=True, default=_json_default) + "\n"
    return _atomic_write_text(out_path, rendered)


def _link_or_copy_snapshot_file(src: str, dst: str) -> str:
    """Hardlink immutable binary weight archives while copying small metadata files."""
    if Path(src).name == "weights.npz":
        try:
            os.link(src, dst)
            return dst
        except OSError:
            pass
    return shutil.copy2(src, dst)


def _snapshot_best(
    checkpoints_dir: Path,
    source_dir: Path,
    *,
    step: int,
    score: float,
    best_score: float,
    always_snapshot: bool = False,
) -> tuple[bool, float, Path | None]:
    """Create an immutable ``snap_step_NNNNNN`` snapshot and update ``best`` symlink on improvement.

    Existing ``snap_step_NNNNNN`` directories are never overwritten so historical snapshots remain
    immutable. When ``score > best_score``, ``checkpoints_dir/best`` is atomically pointed to the
    relative target ``snap_step_NNNNNN``.
    """
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint source directory not found: {source_dir}")

    improved = score > best_score
    if not improved and not always_snapshot:
        return False, best_score, None

    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    snap_name = f"{SNAPSHOT_PREFIX}{step:06d}"
    snap_dir = checkpoints_dir / snap_name

    if not snap_dir.exists():
        tmp_dir = checkpoints_dir / f".{snap_name}.tmp.{os.getpid()}.{time.time_ns()}"
        try:
            shutil.copytree(source_dir, tmp_dir, symlinks=False, copy_function=_link_or_copy_snapshot_file)
            tmp_dir.replace(snap_dir)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    if improved:
        best_link = checkpoints_dir / BEST_SYMLINK_NAME
        tmp_link = checkpoints_dir / f".{BEST_SYMLINK_NAME}.tmp.{os.getpid()}.{time.time_ns()}"
        try:
            os.symlink(snap_name, tmp_link)
            os.replace(tmp_link, best_link)
        except Exception:
            tmp_link.unlink(missing_ok=True)
            raise
        return True, float(score), snap_dir

    return False, best_score, snap_dir


snapshot_best = _snapshot_best


def _load_existing_exam_entries(path: Path) -> list[dict[str, Any]]:
    """Read existing exam entries from ``exams.json`` across legacy and canonical formats."""
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        exams = raw.get("exams")
        if isinstance(exams, list):
            return [dict(item) for item in exams if isinstance(item, dict)]
        if {"passed", "scores"} & raw.keys():
            return [dict(raw)]
        return []
    if isinstance(raw, list):
        return [dict(item) for item in raw if isinstance(item, dict)]
    return []


def _sync_dashboard_exams(
    run_dir: Path,
    entry: Mapping[str, Any],
    *,
    extra_dashboard_dirs: Sequence[Path] = (),
) -> Path:
    """Atomically append/update ``entry`` in ``run_dir/exams.json`` and mirror to dashboard dirs."""
    normalized = dict(entry)
    if "step" not in normalized or not isinstance(normalized["step"], (int, float)):
        raise ValueError("Exam entry must include a numeric 'step' field for dashboard compatibility")
    normalized["step"] = int(normalized["step"])

    target = run_dir / EXAMS_FILENAME
    entries = _load_existing_exam_entries(target)
    key = (normalized.get("checkpoint"), normalized.get("stage"), normalized["step"])
    replaced = False
    for idx, existing in enumerate(entries):
        if (existing.get("checkpoint"), existing.get("stage"), existing.get("step")) == key:
            entries[idx] = normalized
            replaced = True
            break
    if not replaced:
        entries.append(normalized)

    payload = {"exams": entries}
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    _atomic_write_text(target, rendered)

    for mirror_dir in extra_dashboard_dirs:
        mirror_target = mirror_dir / EXAMS_FILENAME
        if mirror_target.resolve() != target.resolve():
            _atomic_write_text(mirror_target, rendered)

    return target


sync_dashboard_exams = _sync_dashboard_exams


def _find_checkpoint_exams_file(checkpoint_path: Path) -> Path | None:
    """Locate the sibling ``exams.json`` for ``checkpoint_path``, or ``None`` if absent."""
    resolved = checkpoint_path.expanduser().resolve()
    candidates = [
        resolved.parent / EXAMS_FILENAME,
        resolved.parent.parent / EXAMS_FILENAME,
    ]
    if resolved.name == LOWER_CHECKPOINT_SUBDIR:
        candidates.append(resolved.parent.parent.parent / EXAMS_FILENAME)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _read_checkpoint_meta(checkpoint_path: Path) -> dict[str, Any]:
    """Read ``meta.json`` for ``checkpoint_path``, returning ``{}`` when absent or unreadable."""
    meta_path = checkpoint_path.expanduser().resolve() / "meta.json"
    if not meta_path.is_file():
        return {}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return dict(meta) if isinstance(meta, dict) else {}


def _select_matching_exam_entry(
    checkpoint_path: Path,
    pool: Sequence[Mapping[str, Any]],
    *,
    meta_step: int | None,
) -> Mapping[str, Any] | None:
    """Pick the entry in ``pool`` matching ``checkpoint_path`` by name, step, or latest step."""
    if not pool:
        return None
    resolved = checkpoint_path.expanduser().resolve()
    target_name = resolved.parent.name if resolved.name == LOWER_CHECKPOINT_SUBDIR else resolved.name
    by_name = [e for e in pool if e.get("checkpoint") == target_name]
    if by_name:
        return max(by_name, key=lambda e: int(e.get("step", -1)))
    if meta_step is not None:
        by_step = [e for e in pool if isinstance(e.get("step"), (int, float)) and int(e["step"]) == meta_step]
        if by_step:
            return by_step[-1]
    return max(pool, key=lambda e: int(e.get("step", -1)))


def _select_checkpoint_motor_exam_entry(
    checkpoint_path: Path,
    entries: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    """Select the most relevant exam entry carrying motor metrics for ``checkpoint_path``."""
    motor_entries = [
        e
        for e in entries
        if isinstance(e.get("scores"), Mapping)
        and ("no_vis_crouch_frac" in e["scores"] or "no_vis_median_speed_u_s" in e["scores"])
    ]
    if not motor_entries:
        return None
    # Prefer full-length team/directive exams over short 1v1 combat duel exams when both exist.
    non_combat = [e for e in motor_entries if str(e.get("stage", "")) != "level0-combat"]
    pool = non_combat if non_combat else motor_entries
    meta = _read_checkpoint_meta(checkpoint_path)
    raw_step = meta.get("step")
    meta_step = int(raw_step) if isinstance(raw_step, (int, float)) else None
    return _select_matching_exam_entry(checkpoint_path, pool, meta_step=meta_step)


def _select_checkpoint_utility_exam_entry(
    checkpoint_path: Path,
    entries: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    """Select the most relevant exam entry carrying ``utility_exact_compliance_rate``."""
    utility_entries = [
        e for e in entries if isinstance(e.get("scores"), Mapping) and "utility_exact_compliance_rate" in e["scores"]
    ]
    if not utility_entries:
        return None
    obedience = [e for e in utility_entries if str(e.get("stage", "")) == "level0-obedience"]
    pool = obedience if obedience else utility_entries
    meta = _read_checkpoint_meta(checkpoint_path)
    raw_step = meta.get("step")
    meta_step = int(raw_step) if isinstance(raw_step, (int, float)) else None
    return _select_matching_exam_entry(checkpoint_path, pool, meta_step=meta_step)


def check_lower_checkpoint_motor_gates(
    checkpoint_path: Path,
    *,
    label: str = "--l0-checkpoint",
    max_no_vis_crouch_frac: float = LOWER_GATE_MAX_NO_VIS_CROUCH_FRAC,
    min_no_vis_median_speed_u_s: float | None = None,
    max_stuck_walk_frac: float = LOWER_GATE_MAX_STUCK_WALK_FRAC,
    min_utility_compliance: float = LOWER_GATE_MIN_UTILITY_COMPLIANCE,
) -> dict[str, Any]:
    """Fail fast when a lower checkpoint's sibling ``exams.json`` is missing or fails motor/utility gates.

    Raises :class:`ValueError` when ``exams.json`` is missing, has no matching motor-metric exam
    entry, or violates any calibrated threshold. Pass ``--no-check-lower-gates`` on the CLI to
    bypass for synthetic checkpoints without ``exams.json``.
    """
    exams_path = _find_checkpoint_exams_file(checkpoint_path)
    if exams_path is None:
        raise ValueError(
            f"{label} ({checkpoint_path}) has no sibling {EXAMS_FILENAME}; cannot verify lower-checkpoint "
            f"motor gates. Run exams before training higher levels, or pass --no-check-lower-gates to override."
        )
    entries = _load_existing_exam_entries(exams_path)
    entry = _select_checkpoint_motor_exam_entry(checkpoint_path, entries)
    if entry is None:
        raise ValueError(
            f"{label} ({checkpoint_path}) has no matching motor-metric exam entry in {exams_path}; "
            f"cannot verify lower-checkpoint motor gates. Run exams before training higher levels, "
            f"or pass --no-check-lower-gates to override."
        )

    resolved = checkpoint_path.expanduser().resolve()
    meta = _read_checkpoint_meta(resolved)
    checkpoint_level = meta.get("level") if isinstance(meta.get("level"), str) else None
    is_nested_lower = resolved.name == LOWER_CHECKPOINT_SUBDIR
    is_l1 = checkpoint_level == "level1" or (
        checkpoint_level is None and (label == "--l1-checkpoint" or str(entry.get("stage", "")).startswith("level1"))
    )
    resolved_min_speed = (
        float(min_no_vis_median_speed_u_s)
        if min_no_vis_median_speed_u_s is not None
        else (LOWER_GATE_L1_MIN_NO_VIS_MEDIAN_SPEED_U_S if is_l1 else LOWER_GATE_MIN_NO_VIS_MEDIAN_SPEED_U_S)
    )

    scores = entry["scores"]
    failures: list[str] = []
    if "no_vis_crouch_frac" in scores:
        crouch_frac = float(scores["no_vis_crouch_frac"])
        if math.isfinite(crouch_frac) and crouch_frac > max_no_vis_crouch_frac:
            failures.append(f"no_vis_crouch_frac={crouch_frac:.3f} > {max_no_vis_crouch_frac:.2f}")
    if "no_vis_median_speed_u_s" in scores:
        median_speed = float(scores["no_vis_median_speed_u_s"])
        if math.isfinite(median_speed) and median_speed < resolved_min_speed:
            failures.append(f"no_vis_median_speed_u_s={median_speed:.1f} < {resolved_min_speed:.1f}")
    if "stuck_walk_frac" in scores:
        stuck_frac = float(scores["stuck_walk_frac"])
        if math.isfinite(stuck_frac) and stuck_frac > max_stuck_walk_frac:
            failures.append(f"stuck_walk_frac={stuck_frac:.3f} > {max_stuck_walk_frac:.2f}")

    utility_entry = _select_checkpoint_utility_exam_entry(resolved, entries)
    has_l0_obedience = any(str(e.get("stage", "")) == "level0-obedience" for e in entries)
    check_utility = (
        (checkpoint_level == "level0" and not is_nested_lower)
        or has_l0_obedience
        or (utility_entry is not None and not is_l1)
    )
    if check_utility:
        if utility_entry is None:
            failures.append(
                f"missing utility_exact_compliance_rate (required >= {min_utility_compliance:.2f} for level0)"
            )
        else:
            util_rate = float(utility_entry["scores"]["utility_exact_compliance_rate"])
            if math.isfinite(util_rate) and util_rate < min_utility_compliance:
                failures.append(f"utility_exact_compliance_rate={util_rate:.3f} < {min_utility_compliance:.2f}")

    if failures:
        detail = ", ".join(failures)
        raise ValueError(
            f"{label} ({checkpoint_path}) failed lower-checkpoint motor gates in {exams_path} "
            f"(checkpoint={entry.get('checkpoint')}, stage={entry.get('stage')}, step={entry.get('step')}): "
            f"{detail}. Fix L0 before training higher levels, or pass --no-check-lower-gates to override."
        )
    return dict(entry)


def exam_gate_score(entry: Mapping[str, Any]) -> float:
    """Compute a deterministic scalar checkpoint-gating score from an exam entry.

    ``win_rate`` and ``objectives_per_round`` dominate once checkpoints begin completing
    stages or full rounds, while ``kills_per_episode``, ``team_kills_per_episode``,
    ``directive_progress_u``, and ``mean_reward`` cleanly break ties before full-round
    wins occur.
    """
    scores = entry.get("scores")
    if not isinstance(scores, Mapping):
        return -math.inf
    win_rate = float(scores.get("win_rate", 0.0))
    objectives_per_round = float(scores.get("objectives_per_round", 0.0))
    kills_per_episode = float(scores.get("kills_per_episode", 0.0))
    team_kills_per_episode = float(scores.get("team_kills_per_episode", 0.0))
    directive_progress_u = float(scores.get("directive_progress_u", 0.0))
    mean_reward = float(scores.get("mean_reward", 0.0))
    return (
        10.0 * win_rate
        + 2.0 * objectives_per_round
        + 0.5 * kills_per_episode
        - 1.0 * team_kills_per_episode
        + 0.0005 * directive_progress_u
        + mean_reward
    )


@dataclass(frozen=True, slots=True)
class BaselineMetricsBundle:
    """Cached scripted, random, and idle exam metrics for one exam configuration."""

    scripted: CoreExamMetrics
    random: CoreExamMetrics
    idle: CoreExamMetrics


def _metrics_to_dict(metrics: CoreExamMetrics) -> dict[str, Any]:
    """Serialize :class:`CoreExamMetrics` into a plain JSON-safe dict."""
    return asdict(metrics)


def _metrics_from_dict(data: Mapping[str, Any]) -> CoreExamMetrics:
    """Deserialize :class:`CoreExamMetrics` from a cached JSON dict."""
    from mapgen.sim.core.exams_metrics import CoreExamMetrics

    valid = {field.name for field in dataclasses.fields(CoreExamMetrics)}
    return CoreExamMetrics(**{k: v for k, v in data.items() if k in valid})


class ExamBaselineCache:
    """In-memory and optional on-disk cache for deterministic scripted/random/idle exam baselines.

    Computing the three reference baselines once per exam configuration avoids repeating 3 of 4
    rollout sets on every training pass.
    """

    def __init__(self, cache_path: Path | None = None) -> None:
        self._cache_path = cache_path
        self._memory: dict[str, BaselineMetricsBundle] = {}
        self._disk_raw: dict[str, dict[str, Any]] = {}
        if cache_path is not None and cache_path.is_file():
            try:
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._disk_raw = {str(k): v for k, v in loaded.items() if isinstance(v, dict)}
            except (OSError, json.JSONDecodeError):
                self._disk_raw = {}

    @staticmethod
    def make_key(payload: Mapping[str, Any]) -> str:
        """Build a stable SHA-256 key from exam baseline parameters."""
        encoded = json.dumps(dict(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _get(self, key: str) -> BaselineMetricsBundle | None:
        if key in self._memory:
            return self._memory[key]
        raw = self._disk_raw.get(key)
        if raw is None:
            return None
        try:
            bundle = BaselineMetricsBundle(
                scripted=_metrics_from_dict(raw["scripted"]),
                random=_metrics_from_dict(raw["random"]),
                idle=_metrics_from_dict(raw["idle"]),
            )
        except (KeyError, TypeError, ValueError):
            return None
        self._memory[key] = bundle
        return bundle

    def _put(self, key: str, bundle: BaselineMetricsBundle) -> None:
        self._memory[key] = bundle
        if self._cache_path is not None:
            self._disk_raw[key] = {
                "scripted": _metrics_to_dict(bundle.scripted),
                "random": _metrics_to_dict(bundle.random),
                "idle": _metrics_to_dict(bundle.idle),
            }
            _atomic_write_text(
                self._cache_path,
                json.dumps(self._disk_raw, indent=2, sort_keys=True) + "\n",
            )

    def get_or_compute_team_baselines(
        self,
        map_specs: Sequence[MapSpec],
        *,
        cfg: CoreExamConfig,
        controlled_agent: int = 0,
        control_full_team: bool = True,
        pad_target: CommonMapPadTarget | None = None,
    ) -> BaselineMetricsBundle:
        """Return cached scripted/random/idle team exam baselines, computing them on cache miss."""
        import jax

        from mapgen.sim.core.exams_eval import _dispatch_policy_on_map
        from mapgen.sim.core.exams_metrics import CoreExamConfig, _aggregate_exam_metrics, _metrics_from_batch_out
        from mapgen.sim.core.map_bridge import compute_common_map_pad_target

        key = self.make_key(
            {
                "kind": "team",
                "maps": [spec.map_name for spec in map_specs],
                "counterattack_disable": [bool(spec.rules.counterattack_disable) for spec in map_specs],
                "attacker_frag_stock_max": [int(spec.rules.attacker_frag_stock_max) for spec in map_specs],
                "initial_cache_health": [float(spec.rules.initial_cache_health) for spec in map_specs],
                "agents": [int(spec.config.caps.agents) for spec in map_specs],
                "episodes_per_map": int(cfg.episodes_per_map),
                "max_ticks": int(cfg.max_ticks),
                "seed": int(cfg.seed),
                "controlled_agent": int(controlled_agent),
                "control_full_team": bool(control_full_team),
            }
        )
        cached = self._get(key)
        if cached is not None:
            return cached

        resolved_pad_target = (
            pad_target
            if pad_target is not None
            else (compute_common_map_pad_target(map_specs, unify_rules=True) if len(map_specs) > 1 else None)
        )
        scripted_outs = []
        random_outs = []
        idle_outs = []
        for idx, map_spec in enumerate(map_specs):
            map_cfg = CoreExamConfig(
                episodes_per_map=cfg.episodes_per_map,
                max_ticks=cfg.max_ticks,
                seed=cfg.seed + idx,
                pass_win_margin=cfg.pass_win_margin,
                pass_reward_margin=cfg.pass_reward_margin,
                min_kill_margin=cfg.min_kill_margin,
                min_objective_margin=cfg.min_objective_margin,
            )
            scripted_outs.append(
                _dispatch_policy_on_map(
                    map_spec,
                    None,
                    cfg=map_cfg,
                    mode="scripted",
                    controlled_agent=controlled_agent,
                    control_full_team=control_full_team,
                    pad_target=resolved_pad_target,
                )
            )
            random_outs.append(
                _dispatch_policy_on_map(
                    map_spec,
                    None,
                    cfg=map_cfg,
                    mode="random",
                    controlled_agent=controlled_agent,
                    control_full_team=control_full_team,
                    pad_target=resolved_pad_target,
                )
            )
            idle_outs.append(
                _dispatch_policy_on_map(
                    map_spec,
                    None,
                    cfg=map_cfg,
                    mode="idle",
                    controlled_agent=controlled_agent,
                    control_full_team=control_full_team,
                    pad_target=resolved_pad_target,
                )
            )

        host_scripted, host_random, host_idle = jax.device_get((scripted_outs, random_outs, idle_outs))
        bundle = BaselineMetricsBundle(
            scripted=_aggregate_exam_metrics(
                [_metrics_from_batch_out(out, cfg.episodes_per_map) for out in host_scripted]
            ),
            random=_aggregate_exam_metrics([_metrics_from_batch_out(out, cfg.episodes_per_map) for out in host_random]),
            idle=_aggregate_exam_metrics([_metrics_from_batch_out(out, cfg.episodes_per_map) for out in host_idle]),
        )
        self._put(key, bundle)
        return bundle

    def get_or_compute_l0_combat_baselines(
        self,
        map_specs: Sequence[MapSpec],
        *,
        cfg: CoreExamConfig,
        controlled_agent: int = 0,
        max_ticks: int = 300,
        pad_target: CommonMapPadTarget | None = None,
    ) -> BaselineMetricsBundle:
        """Return cached scripted/random/idle L0 1v1 combat duel baselines."""
        import jax

        from mapgen.sim.core.exams_l0 import _dispatch_l0_combat_on_map
        from mapgen.sim.core.exams_metrics import CoreExamConfig, _aggregate_exam_metrics, _metrics_from_batch_out
        from mapgen.sim.core.map_bridge import compute_common_map_pad_target

        key = self.make_key(
            {
                "kind": "l0_combat",
                "maps": [spec.map_name for spec in map_specs],
                "agents": [int(spec.config.caps.agents) for spec in map_specs],
                "episodes_per_map": int(cfg.episodes_per_map),
                "max_ticks": int(max_ticks),
                "seed": int(cfg.seed),
                "controlled_agent": int(controlled_agent),
            }
        )
        cached = self._get(key)
        if cached is not None:
            return cached

        resolved_pad_target = (
            pad_target
            if pad_target is not None
            else (compute_common_map_pad_target(map_specs, unify_rules=True) if len(map_specs) > 1 else None)
        )
        scripted_outs = []
        random_outs = []
        idle_outs = []
        for idx, map_spec in enumerate(map_specs):
            map_cfg = CoreExamConfig(
                episodes_per_map=cfg.episodes_per_map,
                max_ticks=max_ticks,
                seed=cfg.seed + idx,
                pass_win_margin=cfg.pass_win_margin,
                pass_reward_margin=cfg.pass_reward_margin,
                min_kill_margin=cfg.min_kill_margin,
                min_objective_margin=cfg.min_objective_margin,
            )
            scripted_outs.append(
                _dispatch_l0_combat_on_map(
                    map_spec,
                    None,
                    cfg=map_cfg,
                    mode="scripted",
                    controlled_agent=controlled_agent,
                    max_ticks=max_ticks,
                    pad_target=resolved_pad_target,
                )
            )
            random_outs.append(
                _dispatch_l0_combat_on_map(
                    map_spec,
                    None,
                    cfg=map_cfg,
                    mode="random",
                    controlled_agent=controlled_agent,
                    max_ticks=max_ticks,
                    pad_target=resolved_pad_target,
                )
            )
            idle_outs.append(
                _dispatch_l0_combat_on_map(
                    map_spec,
                    None,
                    cfg=map_cfg,
                    mode="idle",
                    controlled_agent=controlled_agent,
                    max_ticks=max_ticks,
                    pad_target=resolved_pad_target,
                )
            )

        host_scripted, host_random, host_idle = jax.device_get((scripted_outs, random_outs, idle_outs))
        bundle = BaselineMetricsBundle(
            scripted=_aggregate_exam_metrics(
                [_metrics_from_batch_out(out, cfg.episodes_per_map) for out in host_scripted]
            ),
            random=_aggregate_exam_metrics([_metrics_from_batch_out(out, cfg.episodes_per_map) for out in host_random]),
            idle=_aggregate_exam_metrics([_metrics_from_batch_out(out, cfg.episodes_per_map) for out in host_idle]),
        )
        self._put(key, bundle)
        return bundle


def _format_exam_entry(
    *,
    checkpoint_name: str,
    stage: str,
    step: int,
    policy_m: CoreExamMetrics,
    baselines: BaselineMetricsBundle,
    cfg: CoreExamConfig,
) -> dict[str, Any]:
    """Build a dashboard-compatible ``exams.json`` entry from policy and baseline metrics."""
    from mapgen.sim.core.exams_metrics import _anchored_elo, _evaluate_exam_pass

    passed, beats_random, beats_idle, beats_scripted, has_combat_skill = _evaluate_exam_pass(
        policy_m,
        baselines.scripted,
        baselines.random,
        baselines.idle,
        cfg,
    )
    return {
        "checkpoint": checkpoint_name,
        "stage": stage,
        "step": int(step),
        "summary": (
            f"win_rate={policy_m.win_rate:.2f} "
            f"(scripted={baselines.scripted.win_rate:.2f}, "
            f"random={baselines.random.win_rate:.2f}, idle={baselines.idle.win_rate:.2f}), "
            f"lives_ratio={policy_m.lives_ratio:.2f}"
        ),
        "scores": {
            "win_rate": policy_m.win_rate,
            "mean_reward": policy_m.mean_reward,
            "lives_ratio": policy_m.lives_ratio,
            "kills_per_episode": policy_m.kills_per_episode,
            "team_kills_per_episode": policy_m.team_kills_per_episode,
            "deaths_per_episode": policy_m.deaths_per_episode,
            "objectives_per_round": policy_m.objectives_per_round,
            "damage_dealt_per_episode": policy_m.damage_dealt_per_episode,
            "cache_damage_per_episode": policy_m.cache_damage_per_episode,
            "frags_thrown_per_episode": policy_m.frags_thrown_per_episode,
            "aim_yaw_error_deg": policy_m.aim_yaw_error_deg,
            "aim_pitch_error_deg": policy_m.aim_pitch_error_deg,
            "fire_aim_yaw_error_deg": policy_m.fire_aim_yaw_error_deg,
            "fire_aim_pitch_error_deg": policy_m.fire_aim_pitch_error_deg,
            "pistol_tick_frac": policy_m.pistol_tick_frac,
            "knife_tick_frac": policy_m.knife_tick_frac,
            "stuck_walk_frac": policy_m.stuck_walk_frac,
            "directive_progress_u": policy_m.directive_progress_u,
            "fire_order_frac": policy_m.fire_order_frac,
            "no_vis_fire_frac": policy_m.no_vis_fire_frac,
            "loaded_reload_frac": policy_m.loaded_reload_frac,
            "no_vis_median_pitch_deg": policy_m.no_vis_median_pitch_deg,
            "crouch_frac": policy_m.crouch_frac,
            "no_vis_crouch_frac": policy_m.no_vis_crouch_frac,
            "no_vis_median_speed_u_s": policy_m.no_vis_median_speed_u_s,
            "target_route_angle_deg": policy_m.target_route_angle_deg,
            "baseline.scripted.win_rate": baselines.scripted.win_rate,
            "baseline.scripted.mean_reward": baselines.scripted.mean_reward,
            "baseline.random.win_rate": baselines.random.win_rate,
            "baseline.random.mean_reward": baselines.random.mean_reward,
            "baseline.idle.win_rate": baselines.idle.win_rate,
            "baseline.idle.mean_reward": baselines.idle.mean_reward,
            "pass.beats_random": 1.0 if beats_random else 0.0,
            "pass.beats_scripted": 1.0 if beats_scripted else 0.0,
            "pass.beats_idle": 1.0 if beats_idle else 0.0,
            "pass.has_combat_skill": 1.0 if has_combat_skill else 0.0,
        },
        "elo": _anchored_elo(policy_m.win_rate, baselines.scripted.win_rate),
        "passed": passed,
    }


def evaluate_cached_team_exam(
    checkpoint_dir: Path,
    map_specs: Sequence[MapSpec],
    *,
    stage: str,
    step: int,
    cfg: CoreExamConfig,
    baseline_cache: ExamBaselineCache,
    lower_checkpoint: Path | None = None,
    controlled_agent: int = 0,
    control_full_team: bool = True,
    fixed_objective_directive: bool = False,
    policy: LoadedCorePolicy | None = None,
    lower_policy: LoadedCorePolicy | None = None,
    pad_target: CommonMapPadTarget | None = None,
) -> dict[str, Any]:
    """Run a hold-out team exam using cached scripted/random/idle baselines."""
    import jax

    from mapgen.sim.core.checkpoint import load_core_policy
    from mapgen.sim.core.exams_eval import _dispatch_policy_on_map
    from mapgen.sim.core.exams_metrics import CoreExamConfig, _aggregate_exam_metrics, _metrics_from_batch_out
    from mapgen.sim.core.map_bridge import compute_common_map_pad_target

    resolved_policy = policy if policy is not None else load_core_policy(checkpoint_dir)
    resolved_lower = (
        lower_policy
        if lower_policy is not None
        else (load_core_policy(lower_checkpoint) if lower_checkpoint is not None else None)
    )
    resolved_pad_target = (
        pad_target
        if pad_target is not None
        else (compute_common_map_pad_target(map_specs, unify_rules=True) if len(map_specs) > 1 else None)
    )
    baselines = baseline_cache.get_or_compute_team_baselines(
        map_specs,
        cfg=cfg,
        controlled_agent=controlled_agent,
        control_full_team=control_full_team,
        pad_target=resolved_pad_target,
    )

    device_outs = []
    for idx, map_spec in enumerate(map_specs):
        map_cfg = CoreExamConfig(
            episodes_per_map=cfg.episodes_per_map,
            max_ticks=cfg.max_ticks,
            seed=cfg.seed + idx,
            pass_win_margin=cfg.pass_win_margin,
            pass_reward_margin=cfg.pass_reward_margin,
            min_kill_margin=cfg.min_kill_margin,
            min_objective_margin=cfg.min_objective_margin,
        )
        device_outs.append(
            _dispatch_policy_on_map(
                map_spec,
                resolved_policy,
                cfg=map_cfg,
                lower_policy=resolved_lower,
                mode="policy",
                controlled_agent=controlled_agent,
                control_full_team=control_full_team,
                fixed_objective_directive=fixed_objective_directive,
                pad_target=resolved_pad_target,
            )
        )

    host_outs = jax.device_get(device_outs)
    policy_results = [_metrics_from_batch_out(host_out, cfg.episodes_per_map) for host_out in host_outs]
    policy_m = _aggregate_exam_metrics(policy_results)
    return _format_exam_entry(
        checkpoint_name=f"{SNAPSHOT_PREFIX}{step:06d}",
        stage=stage,
        step=step,
        policy_m=policy_m,
        baselines=baselines,
        cfg=cfg,
    )


def evaluate_cached_l0_combat_exam(
    checkpoint_dir: Path,
    map_specs: Sequence[MapSpec],
    *,
    stage: str,
    step: int,
    cfg: CoreExamConfig,
    baseline_cache: ExamBaselineCache,
    controlled_agent: int = 0,
    max_ticks: int = 300,
    policy: LoadedCorePolicy | None = None,
    pad_target: CommonMapPadTarget | None = None,
) -> dict[str, Any]:
    """Run a hold-out L0 1v1 combat duel exam using cached scripted/random/idle baselines."""
    import jax

    from mapgen.sim.core.checkpoint import load_core_policy
    from mapgen.sim.core.exams_l0 import _dispatch_l0_combat_on_map
    from mapgen.sim.core.exams_metrics import CoreExamConfig, _aggregate_exam_metrics, _metrics_from_batch_out
    from mapgen.sim.core.map_bridge import compute_common_map_pad_target

    resolved_policy = policy if policy is not None else load_core_policy(checkpoint_dir)
    resolved_pad_target = (
        pad_target
        if pad_target is not None
        else (compute_common_map_pad_target(map_specs, unify_rules=True) if len(map_specs) > 1 else None)
    )
    baselines = baseline_cache.get_or_compute_l0_combat_baselines(
        map_specs,
        cfg=cfg,
        controlled_agent=controlled_agent,
        max_ticks=max_ticks,
        pad_target=resolved_pad_target,
    )

    device_outs = []
    for idx, map_spec in enumerate(map_specs):
        map_cfg = CoreExamConfig(
            episodes_per_map=cfg.episodes_per_map,
            max_ticks=max_ticks,
            seed=cfg.seed + idx,
            pass_win_margin=cfg.pass_win_margin,
            pass_reward_margin=cfg.pass_reward_margin,
            min_kill_margin=cfg.min_kill_margin,
            min_objective_margin=cfg.min_objective_margin,
        )
        device_outs.append(
            _dispatch_l0_combat_on_map(
                map_spec,
                resolved_policy,
                cfg=map_cfg,
                mode="policy",
                controlled_agent=controlled_agent,
                max_ticks=max_ticks,
                pad_target=resolved_pad_target,
            )
        )

    host_outs = jax.device_get(device_outs)
    policy_results = [_metrics_from_batch_out(host_out, cfg.episodes_per_map) for host_out in host_outs]
    policy_m = _aggregate_exam_metrics(policy_results)
    return _format_exam_entry(
        checkpoint_name=f"{SNAPSHOT_PREFIX}{step:06d}",
        stage=stage,
        step=step,
        policy_m=policy_m,
        baselines=baselines,
        cfg=cfg,
    )


def _format_l0_obedience_exam_entry(
    m: Any,
    *,
    stage: str,
    step: int,
) -> dict[str, Any]:
    """Build a dashboard-compatible ``exams.json`` entry from :class:`L0ObedienceMetrics`."""
    passed = bool(
        m.directive_move_progress_u > 0.0
        and m.directive_move_angle_deg < 60.0
        and m.directive_watch_yaw_error_deg < 60.0
    )
    return {
        "checkpoint": f"{SNAPSHOT_PREFIX}{step:06d}",
        "stage": stage,
        "step": int(step),
        "summary": (
            f"move_prog={m.directive_move_progress_u:.1f}u, "
            f"route_prog={m.directive_route_progress_u:.1f}u, "
            f"move_ang={m.directive_move_angle_deg:.1f}deg, "
            f"watch_err={m.directive_watch_yaw_error_deg:.1f}deg, "
            f"util_exact={m.utility_exact_compliance_rate:.2f}, "
            f"pickup={m.pickup_completion_rate:.2f}"
        ),
        "scores": {
            "directive_move_progress_u": m.directive_move_progress_u,
            "directive_route_progress_u": m.directive_route_progress_u,
            "directive_move_angle_deg": m.directive_move_angle_deg,
            "directive_watch_yaw_error_deg": m.directive_watch_yaw_error_deg,
            "utility_exact_compliance_rate": m.utility_exact_compliance_rate,
            "utility_wrong_kind_rate": m.utility_wrong_kind_rate,
            "utility_uncommanded_rate": m.utility_uncommanded_rate,
            "pickup_completion_rate": m.pickup_completion_rate,
        },
        "passed": passed,
    }


def _format_l1_obedience_exam_entry(
    *,
    stage: str,
    step: int,
    metrics: Any,
) -> dict[str, Any]:
    """Format aggregated :class:`L1ObedienceMetrics` into a dashboard-compatible ``exams.json`` entry."""
    passed = bool(
        metrics.l2_order_target_angle_deg < 60.0
        and metrics.l2_order_hold_within_200u_frac >= 0.5
        and metrics.l2_order_leave_progress_u > 0.0
    )
    return {
        "checkpoint": f"{SNAPSHOT_PREFIX}{step:06d}",
        "stage": stage,
        "step": int(step),
        "summary": (
            f"target_ang={metrics.l2_order_target_angle_deg:.1f}deg, "
            f"hold_200u={metrics.l2_order_hold_within_200u_frac:.2f}, "
            f"leave_prog={metrics.l2_order_leave_progress_u:.1f}u"
        ),
        "scores": {
            "l2_order_target_angle_deg": metrics.l2_order_target_angle_deg,
            "l2_order_hold_within_200u_frac": metrics.l2_order_hold_within_200u_frac,
            "l2_order_leave_progress_u": metrics.l2_order_leave_progress_u,
        },
        "passed": passed,
    }


def evaluate_l0_obedience_exam_entry(
    checkpoint_dir: Path,
    map_specs: Sequence[MapSpec],
    *,
    stage: str = "level0-obedience",
    step: int,
    episodes_per_map: int = 16,
    max_ticks: int = 300,
    directive_renew_ticks: int = 60,
    pickup_order_prob: float = 0.25,
    controlled_agent: int = 0,
    seed: int = 42,
    policy: LoadedCorePolicy | None = None,
    pad_target: CommonMapPadTarget | None = None,
) -> dict[str, Any]:
    """Run the dedicated L0 directive obedience exam and return a dashboard-compatible ``exams.json`` entry."""
    from mapgen.sim.core.exams_l0 import evaluate_l0_obedience_exam

    m = evaluate_l0_obedience_exam(
        policy if policy is not None else checkpoint_dir,
        map_specs,
        episodes_per_map=episodes_per_map,
        max_ticks=max_ticks,
        directive_renew_ticks=directive_renew_ticks,
        pickup_order_prob=pickup_order_prob,
        controlled_agent=controlled_agent,
        seed=seed,
        pad_target=pad_target,
    )
    return _format_l0_obedience_exam_entry(m, stage=stage, step=step)


def evaluate_l0_pass_exams(
    checkpoint_dir: Path,
    team_map_specs: Sequence[MapSpec],
    *,
    step: int,
    cfg: CoreExamConfig,
    baseline_cache: ExamBaselineCache,
    fixed_objective_directive: bool = False,
    combat_map_specs: Sequence[MapSpec] | None = None,
    combat_max_ticks: int = 300,
    run_combat_exam: bool = True,
    run_obedience_exam: bool = True,
    obedience_episodes_per_map: int = 16,
    obedience_max_ticks: int = 300,
    obedience_directive_renew_ticks: int = 60,
    obedience_pickup_order_prob: float = 0.25,
    controlled_agent: int = 0,
    control_full_team: bool = True,
    policy: LoadedCorePolicy | None = None,
    team_pad_target: CommonMapPadTarget | None = None,
    combat_pad_target: CommonMapPadTarget | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    """Enqueue all L0 pass exams (team + combat + obedience) back-to-back with a single ``jax.device_get``."""
    import jax

    from mapgen.sim.core.checkpoint import load_core_policy
    from mapgen.sim.core.exams_eval import _dispatch_policy_on_map
    from mapgen.sim.core.exams_l0 import (
        _aggregate_l0_obedience_metrics,
        _dispatch_l0_combat_on_map,
        _dispatch_l0_obedience_on_map,
        _l0_obedience_metrics_from_host_out,
    )
    from mapgen.sim.core.exams_metrics import CoreExamConfig, _aggregate_exam_metrics, _metrics_from_batch_out
    from mapgen.sim.core.map_bridge import compute_common_map_pad_target

    resolved_policy = policy if policy is not None else load_core_policy(checkpoint_dir)
    resolved_team_pad = (
        team_pad_target
        if team_pad_target is not None
        else (compute_common_map_pad_target(team_map_specs, unify_rules=True) if len(team_map_specs) > 1 else None)
    )
    resolved_combat_specs = team_map_specs if combat_map_specs is None else combat_map_specs
    resolved_combat_pad = (
        combat_pad_target
        if combat_pad_target is not None
        else (
            compute_common_map_pad_target(resolved_combat_specs, unify_rules=True)
            if run_combat_exam and len(resolved_combat_specs) > 1
            else None
        )
    )

    team_baselines = baseline_cache.get_or_compute_team_baselines(
        team_map_specs,
        cfg=cfg,
        controlled_agent=controlled_agent,
        control_full_team=control_full_team,
        pad_target=resolved_team_pad,
    )
    combat_baselines = (
        baseline_cache.get_or_compute_l0_combat_baselines(
            resolved_combat_specs,
            cfg=cfg,
            controlled_agent=controlled_agent,
            max_ticks=combat_max_ticks,
            pad_target=resolved_combat_pad,
        )
        if run_combat_exam
        else None
    )

    team_outs = [
        _dispatch_policy_on_map(
            map_spec,
            resolved_policy,
            cfg=CoreExamConfig(
                episodes_per_map=cfg.episodes_per_map,
                max_ticks=cfg.max_ticks,
                seed=cfg.seed + idx,
                pass_win_margin=cfg.pass_win_margin,
                pass_reward_margin=cfg.pass_reward_margin,
                min_kill_margin=cfg.min_kill_margin,
                min_objective_margin=cfg.min_objective_margin,
            ),
            lower_policy=None,
            mode="policy",
            controlled_agent=controlled_agent,
            control_full_team=control_full_team,
            fixed_objective_directive=fixed_objective_directive,
            pad_target=resolved_team_pad,
        )
        for idx, map_spec in enumerate(team_map_specs)
    ]

    combat_outs = (
        [
            _dispatch_l0_combat_on_map(
                map_spec,
                resolved_policy,
                cfg=CoreExamConfig(
                    episodes_per_map=cfg.episodes_per_map,
                    max_ticks=combat_max_ticks,
                    seed=cfg.seed + idx,
                    pass_win_margin=cfg.pass_win_margin,
                    pass_reward_margin=cfg.pass_reward_margin,
                    min_kill_margin=cfg.min_kill_margin,
                    min_objective_margin=cfg.min_objective_margin,
                ),
                mode="policy",
                controlled_agent=controlled_agent,
                max_ticks=combat_max_ticks,
                pad_target=resolved_combat_pad,
            )
            for idx, map_spec in enumerate(resolved_combat_specs)
        ]
        if run_combat_exam
        else []
    )

    obed_dispatched = (
        [
            _dispatch_l0_obedience_on_map(
                map_spec,
                resolved_policy,
                episodes_per_map=obedience_episodes_per_map,
                max_ticks=obedience_max_ticks,
                directive_renew_ticks=obedience_directive_renew_ticks,
                pickup_order_prob=obedience_pickup_order_prob,
                controlled_agent=controlled_agent,
                seed=42 + idx,
                deterministic=True,
                pad_target=resolved_team_pad,
            )
            for idx, map_spec in enumerate(team_map_specs)
        ]
        if run_obedience_exam
        else []
    )

    host_team_outs, host_combat_outs, host_obed_outs = jax.device_get(
        (team_outs, combat_outs, [batch_out for batch_out, _, _ in obed_dispatched])
    )

    team_policy_m = _aggregate_exam_metrics(
        [_metrics_from_batch_out(out, cfg.episodes_per_map) for out in host_team_outs]
    )
    team_entry = _format_exam_entry(
        checkpoint_name=f"{SNAPSHOT_PREFIX}{step:06d}",
        stage="level0-8v8",
        step=step,
        policy_m=team_policy_m,
        baselines=team_baselines,
        cfg=cfg,
    )

    combat_entry: dict[str, Any] | None = None
    if run_combat_exam and combat_baselines is not None:
        combat_policy_m = _aggregate_exam_metrics(
            [_metrics_from_batch_out(out, cfg.episodes_per_map) for out in host_combat_outs]
        )
        combat_entry = _format_exam_entry(
            checkpoint_name=f"{SNAPSHOT_PREFIX}{step:06d}",
            stage="level0-combat",
            step=step,
            policy_m=combat_policy_m,
            baselines=combat_baselines,
            cfg=cfg,
        )

    obed_entry: dict[str, Any] | None = None
    if run_obedience_exam:
        per_map_obed = [
            _l0_obedience_metrics_from_host_out(host_out, episodes=ep, enable_pickups=en_pk)
            for host_out, (_, ep, en_pk) in zip(host_obed_outs, obed_dispatched, strict=True)
        ]
        obed_entry = _format_l0_obedience_exam_entry(
            _aggregate_l0_obedience_metrics(per_map_obed),
            stage="level0-obedience",
            step=step,
        )

    return team_entry, combat_entry, obed_entry


def evaluate_l0_multi_threat_exam_entry(
    checkpoint_dir: Path,
    map_specs: Sequence[MapSpec],
    *,
    stage: str = "level0-multi-threat",
    step: int,
    episodes_per_map: int = 16,
    max_ticks: int = 300,
    controlled_agent: int = 0,
    seed: int = 42,
    policy: LoadedCorePolicy | None = None,
    pad_target: CommonMapPadTarget | None = None,
) -> dict[str, Any]:
    """Run the outcome-based asymmetric multi-threat L0 exam and return an ``exams.json`` entry."""
    from mapgen.sim.core.exams_l0_multi_threat import evaluate_l0_multi_threat_exam

    m = evaluate_l0_multi_threat_exam(
        policy if policy is not None else checkpoint_dir,
        map_specs,
        episodes_per_map=episodes_per_map,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        seed=seed,
        pad_target=pad_target,
    )
    passed = bool(m.win_rate >= 0.25 and m.kills_per_episode >= 1.0)
    return {
        "checkpoint": f"{SNAPSHOT_PREFIX}{step:06d}",
        "stage": stage,
        "step": int(step),
        "summary": (
            f"win_rate={m.win_rate:.2f}, surv={m.survival_rate:.2f}, "
            f"hp={m.mean_remaining_hp:.1f}, alive_s={m.mean_time_alive_s:.1f}s, "
            f"kd={m.kd_ratio:.2f}, dmg_taken={m.mean_damage_taken:.1f}"
        ),
        "scores": {
            "win_rate": m.win_rate,
            "survival_rate": m.survival_rate,
            "mean_remaining_hp": m.mean_remaining_hp,
            "mean_time_alive_s": m.mean_time_alive_s,
            "kills_per_episode": m.kills_per_episode,
            "deaths_per_episode": m.deaths_per_episode,
            "kd_ratio": m.kd_ratio,
            "mean_damage_taken": m.mean_damage_taken,
        },
        "passed": passed,
    }


def evaluate_l1_obedience_exam_entry(
    checkpoint_dir: Path,
    map_specs: Sequence[MapSpec],
    *,
    lower_checkpoint: Path | None = None,
    stage: str = "level1-obedience",
    step: int,
    episodes_per_map: int = 16,
    max_ticks: int = 360,
    order_renew_ticks: int = 120,
    controlled_agent: int = 0,
    control_full_team: bool = True,
    seed: int = 42,
    policy: LoadedCorePolicy | None = None,
    lower_policy: LoadedCorePolicy | None = None,
    pad_target: CommonMapPadTarget | None = None,
) -> dict[str, Any]:
    """Run the dedicated L1 L2-order obedience exam and return a dashboard-compatible ``exams.json`` entry."""
    from mapgen.sim.core.exams_eval import evaluate_l1_obedience_exam

    m = evaluate_l1_obedience_exam(
        policy if policy is not None else checkpoint_dir,
        map_specs,
        l0_policy=lower_policy if lower_policy is not None else lower_checkpoint,
        episodes_per_map=episodes_per_map,
        max_ticks=max_ticks,
        order_renew_ticks=order_renew_ticks,
        controlled_agent=controlled_agent,
        control_full_team=control_full_team,
        seed=seed,
        pad_target=pad_target,
    )
    return _format_l1_obedience_exam_entry(stage=stage, step=step, metrics=m)


def evaluate_cached_l1_team_and_obedience_exams(
    checkpoint_dir: Path,
    map_specs: Sequence[MapSpec],
    *,
    team_stage: str = "level1-8v8",
    obedience_stage: str = "level1-obedience",
    step: int,
    cfg: CoreExamConfig,
    baseline_cache: ExamBaselineCache,
    lower_checkpoint: Path | None = None,
    controlled_agent: int = 0,
    control_full_team: bool = True,
    fixed_objective_directive: bool = False,
    obedience_episodes_per_map: int = 16,
    obedience_max_ticks: int = 360,
    order_renew_ticks: int = 120,
    obedience_seed: int = 42,
    policy: LoadedCorePolicy | None = None,
    lower_policy: LoadedCorePolicy | None = None,
    pad_target: CommonMapPadTarget | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pipeline L1 team and L1 obedience exam dispatches across all maps before one ``jax.device_get`` barrier."""
    import jax

    from mapgen.sim.core.checkpoint import load_core_policy
    from mapgen.sim.core.exams_eval import (
        _aggregate_l1_obedience_metrics,
        _dispatch_l1_obedience_on_map,
        _dispatch_policy_on_map,
        _l1_obedience_metrics_from_host_out,
    )
    from mapgen.sim.core.exams_metrics import CoreExamConfig, _aggregate_exam_metrics, _metrics_from_batch_out
    from mapgen.sim.core.map_bridge import compute_common_map_pad_target

    if len(map_specs) == 0:
        raise ValueError("map_specs must be non-empty")
    resolved_policy = policy if policy is not None else load_core_policy(checkpoint_dir)
    resolved_lower = (
        lower_policy
        if lower_policy is not None
        else (load_core_policy(lower_checkpoint) if lower_checkpoint is not None else None)
    )
    resolved_pad_target = (
        pad_target
        if pad_target is not None
        else (compute_common_map_pad_target(map_specs, unify_rules=True) if len(map_specs) > 1 else None)
    )
    baselines = baseline_cache.get_or_compute_team_baselines(
        map_specs,
        cfg=cfg,
        controlled_agent=controlled_agent,
        control_full_team=control_full_team,
        pad_target=resolved_pad_target,
    )

    team_device_outs = []
    for idx, map_spec in enumerate(map_specs):
        map_cfg = CoreExamConfig(
            episodes_per_map=cfg.episodes_per_map,
            max_ticks=cfg.max_ticks,
            seed=cfg.seed + idx,
            pass_win_margin=cfg.pass_win_margin,
            pass_reward_margin=cfg.pass_reward_margin,
            min_kill_margin=cfg.min_kill_margin,
            min_objective_margin=cfg.min_objective_margin,
        )
        team_device_outs.append(
            _dispatch_policy_on_map(
                map_spec,
                resolved_policy,
                cfg=map_cfg,
                lower_policy=resolved_lower,
                mode="policy",
                controlled_agent=controlled_agent,
                control_full_team=control_full_team,
                fixed_objective_directive=fixed_objective_directive,
                pad_target=resolved_pad_target,
            )
        )

    obed_dispatched = [
        _dispatch_l1_obedience_on_map(
            map_spec,
            resolved_policy,
            l0_policy=resolved_lower,
            episodes_per_map=obedience_episodes_per_map,
            max_ticks=obedience_max_ticks,
            order_renew_ticks=order_renew_ticks,
            controlled_agent=controlled_agent,
            control_full_team=control_full_team,
            seed=obedience_seed + idx,
            deterministic=True,
            pad_target=resolved_pad_target,
        )
        for idx, map_spec in enumerate(map_specs)
    ]

    team_host_outs, obed_host_outs = jax.device_get((team_device_outs, [batch_out for batch_out, _ in obed_dispatched]))
    policy_m = _aggregate_exam_metrics(
        [_metrics_from_batch_out(host_out, cfg.episodes_per_map) for host_out in team_host_outs]
    )
    team_entry = _format_exam_entry(
        checkpoint_name=f"{SNAPSHOT_PREFIX}{step:06d}",
        stage=team_stage,
        step=step,
        policy_m=policy_m,
        baselines=baselines,
        cfg=cfg,
    )
    obed_m = _aggregate_l1_obedience_metrics(
        [
            _l1_obedience_metrics_from_host_out(host_out, episodes=ep)
            for host_out, (_, ep) in zip(obed_host_outs, obed_dispatched, strict=True)
        ]
    )
    obed_entry = _format_l1_obedience_exam_entry(stage=obedience_stage, step=step, metrics=obed_m)
    return team_entry, obed_entry


DEFAULT_REPLAY_WAIT_TIMEOUT_S: Final[float] = 1800.0
_REPLAY_SUPPORTED_LEVELS: Final[frozenset[str]] = frozenset({"level0", "level1", "level2"})


@dataclass(frozen=True, slots=True)
class ReplayExportHandle:
    """In-process replay export handle compatible with :func:`wait_for_replay_exports`."""

    checkpoint: str
    returncode: int
    log_path: Path
    output_path: Path | None = None
    elapsed_seconds: float = 0.0
    write_future: Future[Path] | None = None

    def wait(self, timeout: float | None = None) -> int:
        """Wait for any pending background replay write and return the exit code."""
        if self.write_future is None:
            return int(self.returncode)
        try:
            written = self.write_future.result(timeout=timeout)
        except Exception:
            self.log_path.write_text(traceback.format_exc(), encoding="utf-8")
            return 1
        size_mb = written.stat().st_size / 1e6 if written.is_file() else 0.0
        self.log_path.write_text(
            f"{written} ({size_mb:.1f} MB) exported in {self.elapsed_seconds:.2f}s (async write)\n",
            encoding="utf-8",
        )
        return 0


def build_replay_export_cmd(
    run_dir: Path,
    maps_dir: Path,
    *,
    checkpoint: str = BEST_SYMLINK_NAME,
    l0_checkpoint: Path | None = None,
    l1_checkpoint: Path | None = None,
    held_out: Sequence[str] = EXAM_MAP_NAMES,
    episodes: int = 16,
    keep: int = 2,
    max_ticks: int = 1800,
    seed: int = 42,
) -> list[str]:
    """Build the ``python -m mapgen.sim.core_replays`` command for a checkpoint."""
    cmd = [
        sys.executable,
        "-m",
        "mapgen.sim.core_replays",
        str(run_dir),
        str(maps_dir),
        "--checkpoint",
        checkpoint,
        "--episodes",
        str(episodes),
        "--keep",
        str(keep),
        "--max-ticks",
        str(max_ticks),
        "--seed",
        str(seed),
        "--held-out",
        *held_out,
    ]
    if l1_checkpoint is not None:
        cmd.extend(["--l1", str(l1_checkpoint)])
    if l0_checkpoint is not None:
        cmd.extend(["--l0", str(l0_checkpoint)])
    return cmd


def build_cpu_replay_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a CPU-only subprocess environment that never contends with GPU training."""
    env = dict(os.environ if base_env is None else base_env)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["MAPGEN_SIM_DEVICE"] = "cpu"
    return env


def resolve_pass_checkpoint_name(
    checkpoints_dir: Path,
    *,
    step: int,
    snap_dir: Path | None = None,
) -> str:
    """Return the checkpoint directory name under ``checkpoints_dir`` for a completed pass."""
    if snap_dir is not None and snap_dir.is_dir():
        return snap_dir.name
    for candidate in (f"{SNAPSHOT_PREFIX}{step:06d}", f"step_{step:06d}"):
        if (checkpoints_dir / candidate).is_dir():
            return candidate
    return LATEST_CHECKPOINT_NAME


def export_replays_cpu(
    run_dir: Path,
    maps_dir: Path,
    *,
    checkpoint: str = BEST_SYMLINK_NAME,
    l0_checkpoint: Path | None = None,
    l1_checkpoint: Path | None = None,
    held_out: Sequence[str] = EXAM_MAP_NAMES,
    episodes: int = 16,
    keep: int = 2,
    max_ticks: int = 1800,
    seed: int = 42,
) -> int:
    """Export dashboard replays in a CPU-only subprocess so GPU memory is never contended."""
    cmd = build_replay_export_cmd(
        run_dir,
        maps_dir,
        checkpoint=checkpoint,
        l0_checkpoint=l0_checkpoint,
        l1_checkpoint=l1_checkpoint,
        held_out=held_out,
        episodes=episodes,
        keep=keep,
        max_ticks=max_ticks,
        seed=seed,
    )
    completed = subprocess.run(cmd, env=build_cpu_replay_env(), check=False)
    return int(completed.returncode)


def spawn_pass_replay_export(
    run_dir: Path,
    maps_dir: Path,
    *,
    checkpoint: str,
    l0_checkpoint: Path | None = None,
    l1_checkpoint: Path | None = None,
    held_out: Sequence[str] = EXAM_MAP_NAMES,
    episodes: int | None = None,
    keep: int = 2,
    max_ticks: int = 1800,
    seed: int = 42,
    map_specs: Mapping[str, MapSpec] | Sequence[MapSpec] | None = None,
    map_cache_dir: Path | None = None,
    async_write: bool = False,
    policy: LoadedCorePolicy | None = None,
    lower_policy: LoadedCorePolicy | None = None,
    l1_policy: LoadedCorePolicy | None = None,
    l0_policy: LoadedCorePolicy | None = None,
    pad_target: CommonMapPadTarget | None = None,
) -> ReplayExportHandle | None:
    """Export dashboard replays in-process on the active JAX device.

    Runs :func:`mapgen.sim.core_replays.export_level` directly in the current process so replay
    rollouts reuse the already-allocated GPU memory pool instead of spawning a second process or
    falling back to slow CPU execution. When ``async_write=True``, CPU episode construction and
    JSON serialization run on a background thread while the caller proceeds to the next pass.
    Failures are caught and written to ``replays_export_<checkpoint>.log`` so a replay error
    never aborts a training run.

    Returns ``None`` without importing JAX when the checkpoint's ``meta.json`` declares a level
    that ``mapgen.sim.core_replays`` does not support.
    """
    meta_path = run_dir / "checkpoints" / checkpoint / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}
        if isinstance(meta, dict):
            level = meta.get("level")
            if isinstance(level, str) and level not in _REPLAY_SUPPORTED_LEVELS:
                return None

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / f"replays_export_{checkpoint}.log"
    t0 = time.perf_counter()
    try:
        from mapgen.sim.core_replays import export_level, pop_last_replay_write_future

        extra_kwargs: dict[str, Any] = {}
        if map_specs is not None:
            extra_kwargs["map_specs"] = map_specs
        if map_cache_dir is not None:
            extra_kwargs["map_cache_dir"] = map_cache_dir
        if async_write:
            extra_kwargs["async_write"] = True
        if policy is not None:
            extra_kwargs["policy"] = policy
        if lower_policy is not None:
            extra_kwargs["lower_policy"] = lower_policy
        if l1_policy is not None:
            extra_kwargs["l1_policy"] = l1_policy
        if l0_policy is not None:
            extra_kwargs["l0_policy"] = l0_policy
        if pad_target is not None:
            extra_kwargs["pad_target"] = pad_target

        resolved_episodes = int(keep) if episodes is None else int(episodes)
        output_path = export_level(
            run_dir,
            maps_dir,
            checkpoint=checkpoint,
            l0=l0_checkpoint,
            l1=l1_checkpoint,
            held_out=held_out,
            episodes=resolved_episodes,
            keep=keep,
            max_ticks=max_ticks,
            seed=seed,
            **extra_kwargs,
        )
        write_future = pop_last_replay_write_future() if async_write else None
    except Exception:
        elapsed = time.perf_counter() - t0
        log_path.write_text(traceback.format_exc(), encoding="utf-8")
        return ReplayExportHandle(
            checkpoint=checkpoint,
            returncode=1,
            log_path=log_path,
            output_path=None,
            elapsed_seconds=round(elapsed, 2),
        )

    elapsed = time.perf_counter() - t0
    if write_future is not None:
        log_path.write_text(
            f"{output_path} rollout finished in {elapsed:.2f}s; serializing in background\n",
            encoding="utf-8",
        )
        return ReplayExportHandle(
            checkpoint=checkpoint,
            returncode=0,
            log_path=log_path,
            output_path=output_path,
            elapsed_seconds=round(elapsed, 2),
            write_future=write_future,
        )

    size_mb = output_path.stat().st_size / 1e6 if output_path.is_file() else 0.0
    log_path.write_text(
        f"{output_path} ({size_mb:.1f} MB) exported in {elapsed:.2f}s\n",
        encoding="utf-8",
    )
    return ReplayExportHandle(
        checkpoint=checkpoint,
        returncode=0,
        log_path=log_path,
        output_path=output_path,
        elapsed_seconds=round(elapsed, 2),
    )


def flush_background_replay_writes() -> None:
    """Drain and shut down any pending background replay writes if ``core_replays`` was imported."""
    core_replays_mod = sys.modules.get("mapgen.sim.core_replays")
    if core_replays_mod is not None and hasattr(core_replays_mod, "flush_replay_writes"):
        core_replays_mod.flush_replay_writes(ignore_errors=True)


def wait_for_replay_exports(
    exports: Sequence[tuple[str, ReplayExportHandle | subprocess.Popen[bytes]]],
    *,
    timeout_s: float = DEFAULT_REPLAY_WAIT_TIMEOUT_S,
) -> dict[str, int | None]:
    """Collect exit codes from in-process replay handles (awaiting async writes) or background subprocesses."""
    results: dict[str, int | None] = {}
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    try:
        for ckpt_name, handle in exports:
            remaining = max(0.0, deadline - time.monotonic())
            if isinstance(handle, ReplayExportHandle):
                results[ckpt_name] = int(handle.wait(timeout=remaining))
                continue
            try:
                results[ckpt_name] = int(handle.wait(timeout=remaining))
            except subprocess.TimeoutExpired:
                handle.terminate()
                try:
                    handle.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    handle.kill()
                    handle.wait(timeout=5.0)
                results[ckpt_name] = None
    finally:
        flush_background_replay_writes()
    return results


def summarize_replay_exit_code(exit_codes: Mapping[str, int | None]) -> int | None:
    """Collapse per-pass replay exit codes into a single summary status code."""
    if not exit_codes:
        return None
    for code in exit_codes.values():
        if code is None:
            return None
        if code != 0:
            return int(code)
    return 0


def add_common_cli_args(
    parser: argparse.ArgumentParser,
    *,
    default_staged_bptt_chunks: str | None = None,
) -> None:
    """Register shared CLI options across L0, L1, and L2 training scripts."""
    parser.add_argument(
        "--maps-dir",
        type=Path,
        required=True,
        help="Directory containing *.simmap.json files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output run directory for checkpoints, metrics.jsonl, exams.json, and summary.json.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_JAX_CACHE_DIR,
        help=f"Directory for XLA compilation cache, MapSpec cache, and exam baselines (default: {DEFAULT_JAX_CACHE_DIR}).",
    )
    parser.add_argument(
        "--fit-maps",
        type=str,
        default=None,
        help="Comma-separated training map names (default: 9 stock fit maps).",
    )
    parser.add_argument(
        "--exam-maps",
        type=str,
        default=None,
        help="Comma-separated hold-out exam map names (default: 4 stock exam maps).",
    )
    parser.add_argument(
        "--dashboard-dir",
        type=Path,
        action="append",
        default=[],
        help="Optional extra dashboard directory to mirror exams.json into (repeatable).",
    )
    parser.add_argument("--seed", type=int, default=1, help="Base PRNG seed (default: 1).")
    parser.add_argument("--num-agents", type=int, default=16, help="Total padded agent slots (default: 16).")
    parser.add_argument("--num-rays", type=int, default=32, help="Per-agent ray count (default: 32).")
    parser.add_argument(
        "--obs-min-std",
        type=float,
        default=None,
        help=(
            "Optional scalar override for observation normalization std floor "
            "(default: None = use per-channel CoreTrainConfig default)."
        ),
    )
    parser.add_argument(
        "--neuron-revival-every",
        type=int,
        default=0,
        help=(
            "Run exact function-preserving dormant encoder neuron revival every N PPO iterations "
            "(0 = disabled by default)."
        ),
    )
    parser.add_argument(
        "--neuron-revival-threshold",
        type=float,
        default=0.01,
        help="Relative mean-activation cutoff below which an encoder unit is treated as dormant (default: 0.01).",
    )
    staged_bptt_default_desc = (
        f"{default_staged_bptt_chunks!r}; pass '' or 'none' to disable"
        if default_staged_bptt_chunks is not None
        else "None = single full chunk_len"
    )
    parser.add_argument(
        "--staged-bptt-chunks",
        type=str,
        default=default_staged_bptt_chunks,
        help=(
            "Optional staged BPTT chunk_len curriculum formatted as '<chunk_len>:<fraction>,...' "
            f"(e.g. '32:0.8,128:0.2'; default: {staged_bptt_default_desc})."
        ),
    )
    parser.add_argument(
        "--optimizer-mode",
        type=str,
        choices=("adam", "adamh", "muonh"),
        default="adam",
        help="Optimizer mode: standard adam, Hyperball adamh, or Hyperball muonh with 6-step Polar Express (default: adam).",
    )
    parser.add_argument(
        "--use-enemy-qk-norm-gate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable QK-RMSNorm and per-head 2*sigmoid output gate in EnemySetEncoder (default: False).",
    )
    parser.add_argument(
        "--use-encoder-rmsnorm-silu",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable RMSNorm + SiLU MLP encoder and unit-RMS pre-GRU fusion (default: False).",
    )
    parser.add_argument(
        "--mup-base-width",
        type=int,
        default=None,
        help="Optional μP base hidden width for zero-shot width transfer (default: None = disabled).",
    )
    parser.add_argument(
        "--hard-state-mix-prob",
        type=float,
        default=0.0,
        help=(
            "Probability of drawing a mid-episode pre-failure snapshot from the hard-state ring buffer "
            "instead of a fresh tick-0 reset in the rollout reset pool (default: 0.0 = disabled)."
        ),
    )
    parser.add_argument(
        "--hard-state-buffer-size",
        type=int,
        default=256,
        help="Capacity of the per-map JAX hard-state snapshot ring buffer (default: 256).",
    )
    parser.add_argument(
        "--hard-state-lead-ticks",
        type=int,
        default=20,
        help="Number of rollout steps before failure/death to snapshot into the hard-state buffer (default: 20).",
    )
    parser.add_argument(
        "--export-replays",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export dashboard replays in-process on the active JAX device after each pass (default: True).",
    )
    parser.add_argument(
        "--replay-episodes",
        type=int,
        default=None,
        help="Episodes per map for replay export (default: matches --replay-keep to avoid simulating discarded lanes).",
    )
    parser.add_argument("--replay-keep", type=int, default=2, help="Episodes kept per map for replay export.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print the resolved JSON execution plan and exit without importing JAX or training.",
    )


def add_pfsp_self_play_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register opt-in PFSP self-play defender and counterattack-ramp CLI flags for L1/L2 scripts."""
    parser.add_argument(
        "--pfsp-self-play",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Maintain a PFSP pool of past saved checkpoints (plus optional --opponent-checkpoints) "
            "and mix them with the calibrated scripted defender on defending lanes (default: False)."
        ),
    )
    parser.add_argument(
        "--pfsp-scripted-weight",
        type=float,
        default=0.5,
        help=(
            "Fraction of defending lanes driven by the calibrated scripted defender when "
            "--pfsp-self-play is enabled; remaining lanes use the PFSP checkpoint (default: 0.5)."
        ),
    )
    parser.add_argument(
        "--pfsp-mode",
        type=str,
        choices=("hard", "variance", "uniform"),
        default="hard",
        help="PFSP opponent sampling mode over pool win rates (default: hard).",
    )
    parser.add_argument(
        "--pfsp-pool-size",
        type=int,
        default=8,
        help="Maximum number of past checkpoints retained in the PFSP defender pool (default: 8).",
    )
    parser.add_argument(
        "--opponent-checkpoints",
        type=str,
        default=None,
        help="Optional comma-separated seed checkpoint directories for the PFSP defender pool.",
    )
    parser.add_argument(
        "--counterattack-after-pass",
        type=int,
        default=0,
        help=(
            "Enable counterattacks starting after this many 1-based passes "
            "(0 = use --counterattack-disable for every pass; 1 = disable in Pass 1, enable in Pass 2+)."
        ),
    )
