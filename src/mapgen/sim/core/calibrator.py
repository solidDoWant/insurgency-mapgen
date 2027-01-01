"""Pure-GPU multi-map calibrator over unified ``core`` maps and scripted policies.

Loads pre-exported simulator maps via :func:`mapgen.sim.map.read_sim_map` and
:func:`mapgen.sim.core.map_bridge.map_spec_from_simmap`, reads engine round summaries and
telemetry distributions, and optimizes combat and tactical policy scalars inside a single
``jax.jit`` + ``jax.lax.scan`` loop using :mod:`mapgen.sim.gpu_calibrate` with zero host
synchronizations during optimization.

All ``jax.jit`` wrappers are hoisted to module scope so no nested compilation occurs.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import kendalltau

from mapgen.sim import gpu_calibrate
from mapgen.sim.core.ballistics import BallisticsTables, default_ballistics_tables
from mapgen.sim.core.map_bridge import USE_DEFAULT_WEAPON_STATS, MapSpec
from mapgen.sim.core.map_cache import load_or_build_map_spec
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.scripted_policy import (
    ScriptedPolicyParams,
    default_scripted_params,
    scripted_sim_action,
)
from mapgen.sim.core.state import (
    DEFAULT_AGENTS,
    DEFAULT_RAYS,
    OUTCOME_ATTACK_WIN,
    TEAM_SECURITY,
    SimConfig,
    SimStaticTables,
)
from mapgen.sim.core.step import sim_reset, sim_step

_MAP_SUFFIX: Final = ".simmap.json"
_PARQUET_METADATA_KEY: Final = b"trace"
_PARQUET_TABLE_SUFFIXES: Final = (".samples.parquet", ".events.parquet", ".players.parquet")
_PARQUET_COPY_SUFFIX: Final = ".trace.parquet"
_PARQUET_INTERP_GAP_S: Final = 2.0
_PARQUET_NEAREST_TOL_S: Final = 1.0
_PARQUET_SHOT_FALLBACK_S: Final = 0.5
_EARLY_WINDOW_S: Final = 20.0
_DEFENDER_SPREAD_PROBE_S: Final = 5.0
_SURVIVAL_END_SLACK_S: Final = 10.0
_MAX_TELEMETRY_LINES: Final = 200_000
_ATTACKER_WINNER_NAMES: Final = frozenset({"security", "attack", "attackers", "attacker", "blue", "win"})
_DEFENDER_WINNER_NAMES: Final = frozenset(
    {"insurgents", "insurgent", "defend", "defenders", "defender", "red", "loss", "timeout"}
)

OptimizerKind = Literal["cma", "sep_cma"]
MapSpecLoader = Callable[[], MapSpec]
MapSpecSource = MapSpec | Path | MapSpecLoader


@dataclass(frozen=True, slots=True)
class CalibrationParamSpec:
    """Box-bounded tunable combat or scripted-policy scalar parameter."""

    name: str
    low: float
    high: float

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("parameter name must be non-empty")
        if self.high <= self.low:
            raise ValueError(f"parameter {self.name!r} requires high > low, got [{self.low}, {self.high}]")


DEFAULT_PARAM_SPECS: Final[tuple[CalibrationParamSpec, ...]] = (
    CalibrationParamSpec("damage_scale", 0.25, 3.0),
    CalibrationParamSpec("spread_scale", 0.25, 4.0),
    CalibrationParamSpec("recoil_scale", 0.25, 3.0),
    CalibrationParamSpec("fire_interval_scale", 0.4, 2.5),
    CalibrationParamSpec("suppression_scale", 0.25, 3.0),
    CalibrationParamSpec("fire_angle_deg", 5.0, 45.0),
    CalibrationParamSpec("cover_health_threshold", 0.1, 0.85),
    CalibrationParamSpec("max_yaw_step_deg", 8.0, 45.0),
    CalibrationParamSpec("defender_damage_scale", 0.1, 1.5),
    CalibrationParamSpec("defender_spread_scale", 0.5, 6.0),
)

SCRIPTED_DEFENDER_PARAM_SPECS: Final[tuple[CalibrationParamSpec, ...]] = (
    CalibrationParamSpec("defender_anchor_frac", 0.0, 1.0),
    CalibrationParamSpec("defender_anchor_spread_radius", 0.0, 600.0),
    CalibrationParamSpec("defender_patrol_enabled", 0.0, 1.0),
    CalibrationParamSpec("aim_error_deg", 1.0, 15.0),
    CalibrationParamSpec("fire_angle_deg", 5.0, 45.0),
    CalibrationParamSpec("max_yaw_step_deg", 8.0, 45.0),
    CalibrationParamSpec("cover_health_threshold", 0.1, 0.85),
    CalibrationParamSpec("fire_interval_scale", 0.4, 2.5),
    CalibrationParamSpec("defender_damage_scale", 0.1, 1.5),
    CalibrationParamSpec("defender_spread_scale", 0.5, 6.0),
)

_DEFAULT_PARAM_NAMES: Final[tuple[str, ...]] = tuple(spec.name for spec in DEFAULT_PARAM_SPECS)

_BALLISTICS_PARAM_NAMES: Final[frozenset[str]] = frozenset(
    {
        "damage_scale",
        "spread_scale",
        "recoil_scale",
        "fire_interval_scale",
        "suppression_scale",
        "defender_damage_scale",
        "defender_spread_scale",
    }
)

_SCRIPTED_POLICY_PARAM_NAMES: Final[frozenset[str]] = frozenset(
    {
        "arrive_radius",
        "cover_health_threshold",
        "cover_suppression_threshold",
        "tactical_reload_clip_frac",
        "max_yaw_step_deg",
        "yaw_gain",
        "fire_angle_deg",
        "aim_error_deg",
        "defender_patrol_enabled",
        "defender_anchor_frac",
        "defender_anchor_spread_radius",
        "defender_patrol_period_ticks",
        "defender_investigate_ticks",
    }
)

_SUPPORTED_PARAM_NAMES: Final[frozenset[str]] = _BALLISTICS_PARAM_NAMES | _SCRIPTED_POLICY_PARAM_NAMES


@dataclass(frozen=True, slots=True)
class LossWeights:
    """Non-negative per-metric weights for the multi-map calibration objective."""

    duration: float = 1.0
    survival: float = 1.0
    kills: float = 0.5
    objective_progress: float = 1.0
    win_rate: float = 1.0
    defender_kills: float = 0.5
    early_attacker_kills: float = 1.0
    early_defender_kills: float = 0.5
    initial_contact_distance: float = 1.0
    defender_spread_distance: float = 0.5


DEFAULT_LOSS_WEIGHTS: Final = LossWeights()


@dataclass(frozen=True, slots=True)
class EngineMapStats:
    """Empirical round-level distributions parsed from engine summaries, telemetry, or Parquet traces."""

    map_name: str
    num_runs: int
    num_rounds: int
    durations_s: tuple[float, ...]
    attacker_survival: tuple[float, ...]
    attacker_kills: tuple[float, ...]
    objective_progress: tuple[float, ...]
    win_rate: float | None
    attacker_count: int | None = None
    defender_count: int | None = None
    defender_kills: tuple[float, ...] = ()
    early_attacker_kills: tuple[float, ...] = ()
    early_defender_kills: tuple[float, ...] = ()
    initial_contact_distances: tuple[float, ...] = ()
    defender_spread_distances: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class DefenderEngagementSummary:
    """Summary of defender bot kill distances and first-contact timings from Parquet traces."""

    map_name: str | None
    num_rounds: int
    num_defender_kills: int
    kill_distance_p25: float | None
    kill_distance_median: float | None
    kill_distance_p75: float | None
    num_first_contacts: int
    first_contact_p25_s: float | None
    first_contact_median_s: float | None
    first_contact_p75_s: float | None


class SimMapMetrics(NamedTuple):
    """Per-lane rollout summary arrays produced on device for a single map."""

    durations_s: jax.Array  # float32[B]
    attacker_survival: jax.Array  # float32[B]
    attacker_kills: jax.Array  # float32[B]
    objective_progress: jax.Array  # float32[B]
    win_rate: jax.Array  # float32[]
    defender_kills: jax.Array  # float32[B]
    early_attacker_kills: jax.Array  # float32[B]
    early_defender_kills: jax.Array  # float32[B]
    initial_contact_distances: jax.Array  # float32[B]
    defender_spread_distances: jax.Array  # float32[B]


class _MapTargetArrays(NamedTuple):
    """Pre-uploaded device target arrays and scale normalizers for one map."""

    durations_s: jax.Array | None
    duration_scale: jax.Array
    attacker_survival: jax.Array | None
    attacker_kills: jax.Array | None
    kills_scale: jax.Array
    objective_progress: jax.Array | None
    win_rate: jax.Array | None
    defender_kills: jax.Array | None = None
    defender_kills_scale: jax.Array | None = None
    early_attacker_kills: jax.Array | None = None
    early_attacker_kills_scale: jax.Array | None = None
    early_defender_kills: jax.Array | None = None
    early_defender_kills_scale: jax.Array | None = None
    initial_contact_distances: jax.Array | None = None
    initial_contact_scale: jax.Array | None = None
    defender_spread_distances: jax.Array | None = None
    defender_spread_scale: jax.Array | None = None


def _as_finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _as_pos_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value


def _classify_winner(value: object) -> float | None:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in _ATTACKER_WINNER_NAMES:
            return 1.0
        if norm in _DEFENDER_WINNER_NAMES:
            return 0.0
    return None


def _read_telemetry_rows(path: Path) -> list[tuple[int, int, float]]:
    """Read ``(uid, team, t)`` triples from a telemetry JSONL file, skipping malformed lines."""
    if not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return []
    rows: list[tuple[int, int, float]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        if len(rows) >= _MAX_TELEMETRY_LINES:
            break
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        uid_f = _as_finite_float(obj.get("uid"))
        team_f = _as_finite_float(obj.get("team"))
        t_f = _as_finite_float(obj.get("t"))
        if uid_f is None or team_f is None or t_f is None:
            continue
        rows.append((int(uid_f), int(team_f), t_f))
    return rows


def _extract_survival_from_telemetry(
    rows: Sequence[tuple[int, int, float]],
    *,
    attacking_team: int,
    end_t: float | None,
) -> float | None:
    """Compute fraction of attacking players observed near the end of the round."""
    if not rows:
        return None
    last_seen: dict[int, float] = {}
    teams: dict[int, int] = {}
    max_t = rows[0][2]
    for uid, team, t in rows:
        teams.setdefault(uid, team)
        prev = last_seen.get(uid)
        if prev is None or t > prev:
            last_seen[uid] = t
        max_t = max(max_t, t)
    att_uids = [uid for uid, team in teams.items() if team == attacking_team]
    if not att_uids:
        return None
    ref_end = max_t if end_t is None else max(end_t, max_t)
    cutoff = ref_end - _SURVIVAL_END_SLACK_S
    survivors = sum(1 for uid in att_uids if last_seen[uid] >= cutoff)
    return float(survivors) / float(len(att_uids))


def _resolve_round_duration(
    entry: Mapping[str, Any],
    rows: Sequence[tuple[int, int, float]],
) -> float | None:
    minutes = _as_finite_float(entry.get("minutes"))
    if minutes is not None and minutes > 0.0:
        return minutes * 60.0
    for key in ("duration_s", "duration", "round_seconds"):
        val = _as_finite_float(entry.get(key))
        if val is not None and val > 0.0:
            return val
    if rows:
        ts = [r[2] for r in rows]
        span = max(ts) - min(ts)
        if span > 0.0:
            return span
    return None


def _resolve_round_progress(
    entry: Mapping[str, Any],
    *,
    summary_stages: int | None,
    num_stages: int | None,
) -> float | None:
    explicit = _as_finite_float(entry.get("objective_progress"))
    if explicit is not None:
        return max(0.0, min(1.0, explicit))
    captures = entry.get("captures")
    if isinstance(captures, list):
        captured = len(captures)
    else:
        cap_count = _as_finite_float(entry.get("objectives_captured"))
        if cap_count is None:
            return None
        captured = max(0.0, cap_count)
    denom_opt = num_stages or _as_pos_int(entry.get("stages")) or summary_stages
    denom = max(denom_opt if denom_opt is not None else max(math.ceil(captured), 1), 1)
    return max(0.0, min(1.0, float(captured) / float(denom)))


def _resolve_round_kills(entry: Mapping[str, Any]) -> float | None:
    for key in ("attacker_kills", "security_kills", "kills", "defender_deaths"):
        val = _as_finite_float(entry.get(key))
        if val is not None and val >= 0.0:
            return val
    return None


def _parse_round_entry(
    run_dir: Path,
    round_idx: int,
    entry: Mapping[str, Any],
    *,
    summary_stages: int | None,
    num_stages: int | None,
    attacking_team: int,
    durations: list[float],
    survivals: list[float],
    kills: list[float],
    progress: list[float],
    wins: list[float],
) -> tuple[int | None, int | None]:
    att_cnt = _as_pos_int(entry.get("security_bots")) or _as_pos_int(entry.get("attackers"))
    def_cnt = _as_pos_int(entry.get("insurgent_bots")) or _as_pos_int(entry.get("defenders"))

    rows = _read_telemetry_rows(run_dir / f"telemetry-{round_idx}.jsonl")
    dur = _resolve_round_duration(entry, rows)
    if dur is not None:
        durations.append(dur)

    explicit_surv = _as_finite_float(entry.get("attacker_survival"))
    if explicit_surv is not None:
        survivals.append(max(0.0, min(1.0, explicit_surv)))
    else:
        surv = _extract_survival_from_telemetry(rows, attacking_team=attacking_team, end_t=dur)
        if surv is not None:
            survivals.append(surv)

    round_kills = _resolve_round_kills(entry)
    if round_kills is not None:
        kills.append(round_kills)

    round_prog = _resolve_round_progress(entry, summary_stages=summary_stages, num_stages=num_stages)
    if round_prog is not None:
        progress.append(round_prog)

    winner = _classify_winner(entry.get("winner"))
    if winner is None:
        winner = _classify_winner(entry.get("attacker_win"))
    if winner is not None:
        wins.append(winner)
    return att_cnt, def_cnt


def load_engine_map_stats(
    engine_dir: Path,
    map_name: str,
    *,
    num_stages: int | None = None,
    attacking_team: int = TEAM_SECURITY,
) -> EngineMapStats:
    """Parse ``summary.json`` and ``telemetry-*.jsonl`` distributions for one map.

    Gracefully skips missing optional fields, unreadable run folders, or malformed telemetry
    lines so partial engine dumps remain usable.
    """
    map_dir = engine_dir / map_name
    if not map_dir.is_dir():
        raise FileNotFoundError(f"engine map directory not found: {map_dir}")
    run_dirs = sorted(p for p in map_dir.iterdir() if p.is_dir() and (p / "summary.json").is_file())
    if not run_dirs:
        raise FileNotFoundError(f"no run folders with summary.json under {map_dir}")

    durations: list[float] = []
    survivals: list[float] = []
    kills: list[float] = []
    progress: list[float] = []
    wins: list[float] = []
    valid_runs = 0
    num_rounds = 0
    attacker_count: int | None = None
    defender_count: int | None = None

    for run_dir in run_dirs:
        try:
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(summary, dict):
            continue
        rounds = summary.get("rounds")
        if not isinstance(rounds, list) or not rounds:
            continue
        valid_runs += 1
        summary_stages = _as_pos_int(summary.get("stages"))
        attacker_count = (
            attacker_count or _as_pos_int(summary.get("security_bots")) or _as_pos_int(summary.get("attacker_count"))
        )
        defender_count = (
            defender_count or _as_pos_int(summary.get("insurgent_bots")) or _as_pos_int(summary.get("defender_count"))
        )

        for round_idx, entry in enumerate(rounds, 1):
            if not isinstance(entry, dict):
                continue
            num_rounds += 1
            att_r, def_r = _parse_round_entry(
                run_dir,
                round_idx,
                entry,
                summary_stages=summary_stages,
                num_stages=num_stages,
                attacking_team=attacking_team,
                durations=durations,
                survivals=survivals,
                kills=kills,
                progress=progress,
                wins=wins,
            )
            attacker_count = attacker_count or att_r
            defender_count = defender_count or def_r

    win_rate = float(sum(wins) / len(wins)) if wins else None
    return EngineMapStats(
        map_name=map_name,
        num_runs=valid_runs,
        num_rounds=num_rounds,
        durations_s=tuple(durations),
        attacker_survival=tuple(survivals),
        attacker_kills=tuple(kills),
        objective_progress=tuple(progress),
        win_rate=win_rate,
        attacker_count=attacker_count,
        defender_count=defender_count,
    )


def load_engine_dataset(
    engine_dir: Path,
    map_names: Sequence[str] | None = None,
    *,
    num_stages_by_map: Mapping[str, int] | None = None,
    attacking_team: int = TEAM_SECURITY,
) -> dict[str, EngineMapStats]:
    """Load :class:`EngineMapStats` for all (or selected) maps under ``engine_dir``."""
    if map_names is not None:
        names = list(map_names)
    else:
        if not engine_dir.is_dir():
            raise FileNotFoundError(f"engine directory not found: {engine_dir}")
        names = sorted(p.name for p in engine_dir.iterdir() if p.is_dir())
    dataset: dict[str, EngineMapStats] = {}
    for name in names:
        stages = None if num_stages_by_map is None else num_stages_by_map.get(name)
        try:
            stats = load_engine_map_stats(engine_dir, name, num_stages=stages, attacking_team=attacking_team)
        except FileNotFoundError:
            if map_names is not None:
                raise
            continue
        if stats.num_rounds > 0:
            dataset[name] = stats
    if not dataset:
        raise FileNotFoundError(f"no usable engine map runs found under {engine_dir}")
    return dataset


class _ParquetTriplet(NamedTuple):
    samples: Path
    events: Path
    players: Path


class _ParquetMapAccumulator:
    __slots__ = (
        "attacker_counts",
        "defender_counts",
        "defender_kills",
        "defender_spread_distances",
        "durations",
        "early_attacker_kills",
        "early_defender_kills",
        "initial_contact_distances",
        "kills",
        "num_rounds",
        "progress",
        "sessions",
        "survivals",
        "wins",
    )

    def __init__(self) -> None:
        self.sessions: set[str] = set()
        self.num_rounds: int = 0
        self.durations: list[float] = []
        self.survivals: list[float] = []
        self.kills: list[float] = []
        self.defender_kills: list[float] = []
        self.early_attacker_kills: list[float] = []
        self.early_defender_kills: list[float] = []
        self.initial_contact_distances: list[float] = []
        self.defender_spread_distances: list[float] = []
        self.progress: list[float] = []
        self.wins: list[float] = []
        self.attacker_counts: list[int] = []
        self.defender_counts: list[int] = []


class _ParsedParquetRound(NamedTuple):
    duration_s: float | None
    survival: float | None
    attacker_kills: float
    defender_kills: float
    early_attacker_kills: float
    early_defender_kills: float
    initial_contact_distance: float | None
    defender_spread_distance: float | None
    progress: float | None
    win: float | None
    attacker_count: int | None
    defender_count: int | None


class _ScannedRoundEvents(NamedTuple):
    round_start_t: float | None
    round_end_t: float | None
    round_end_reason: str | None
    max_event_t: float | None
    att_kills: int
    def_kills: int
    kill_events: list[tuple[float, bool]]
    first_contact: tuple[float, str, str] | None
    defender_shots: dict[str, list[tuple[float, tuple[float, float, float]]]]
    completed_stages: set[int]


def _parquet_prefix(path: Path) -> Path | None:
    name = path.name
    for suffix in (*_PARQUET_TABLE_SUFFIXES, _PARQUET_COPY_SUFFIX):
        if name.endswith(suffix) and len(name) > len(suffix):
            return path.with_name(name[: -len(suffix)])
    return None


def _discover_parquet_triplets(trace_root: Path) -> list[_ParquetTriplet]:
    """Recursively find complete ``(samples, events, players)`` Parquet triplets under ``trace_root``."""
    if not trace_root.is_dir():
        raise FileNotFoundError(f"trace directory not found: {trace_root}")
    prefixes: set[Path] = set()
    for path in trace_root.rglob("*.parquet"):
        if not path.is_file():
            continue
        prefix = _parquet_prefix(path)
        if prefix is not None:
            prefixes.add(prefix)
    triplets: list[_ParquetTriplet] = []
    for prefix in sorted(prefixes):
        samples = prefix.with_name(prefix.name + ".samples.parquet")
        events = prefix.with_name(prefix.name + ".events.parquet")
        players = prefix.with_name(prefix.name + ".players.parquet")
        if samples.is_file() and events.is_file() and players.is_file():
            triplets.append(_ParquetTriplet(samples=samples, events=events, players=players))
    return triplets


def _read_parquet_trace_metadata(path: Path) -> dict[str, Any] | None:
    """Read and decode the ``trace`` JSON metadata header from a Parquet file without loading rows."""
    try:
        with pq.ParquetFile(path) as parquet:
            raw = (parquet.schema_arrow.metadata or {}).get(_PARQUET_METADATA_KEY)
    except (OSError, pa.ArrowException):
        return None
    if raw is None:
        return None
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeError):
        return None
    if not isinstance(doc, dict):
        return None
    return doc


def _validate_parquet_triplet_metadata(triplet: _ParquetTriplet) -> dict[str, Any] | None:
    """Validate that all three Parquet files are readable and share valid trace metadata."""
    meta = _read_parquet_trace_metadata(triplet.events)
    if meta is None:
        return None
    map_val = meta.get("map")
    if not isinstance(map_val, str) or not map_val:
        return None
    players_meta = _read_parquet_trace_metadata(triplet.players)
    samples_meta = _read_parquet_trace_metadata(triplet.samples)
    if players_meta is None or samples_meta is None:
        return None
    if players_meta.get("map") != map_val or samples_meta.get("map") != map_val:
        return None
    return meta


def _infer_attacking_team(
    player_meta: Mapping[str, tuple[bool, int]],
    explicit_team: int | None,
) -> int:
    if explicit_team is not None:
        return explicit_team
    human_team_counts: dict[int, int] = {}
    for is_bot, team in player_meta.values():
        if not is_bot:
            human_team_counts[team] = human_team_counts.get(team, 0) + 1
    if not human_team_counts:
        return TEAM_SECURITY
    return min(human_team_counts, key=lambda t: (-human_team_counts[t], t))


def _read_parquet_players(
    path: Path,
) -> tuple[dict[str, tuple[bool, int]], dict[str, tuple[int, float, bool]]] | None:
    """Read minimal player metadata and final-life status from ``<round>.players.parquet``."""
    try:
        table = pq.read_table(path, columns=["player", "bot", "team", "life", "end", "died"])
    except (OSError, pa.ArrowException, KeyError):
        return None
    pids = table.column("player").to_pylist()
    bots = table.column("bot").to_pylist()
    teams = table.column("team").to_pylist()
    lives = table.column("life").to_pylist()
    ends = table.column("end").to_pylist()
    dieds = table.column("died").to_pylist()

    player_meta: dict[str, tuple[bool, int]] = {}
    last_life: dict[str, tuple[int, float, bool]] = {}
    for pid, bot, team, life, end, died in zip(pids, bots, teams, lives, ends, dieds, strict=True):
        if not isinstance(pid, str) or not isinstance(bot, bool) or isinstance(team, bool) or not isinstance(team, int):
            continue
        player_meta[pid] = (bot, team)
        if life is None or isinstance(life, bool) or not isinstance(life, int):
            continue
        end_f = _as_finite_float(end)
        if end_f is None or not isinstance(died, bool):
            continue
        prev = last_life.get(pid)
        if prev is None or life >= prev[0]:
            last_life[pid] = (life, end_f, died)
    return player_meta, last_life


def _select_first_contact(
    contact_events: Sequence[tuple[float, str, str]],
    start_ref: float,
) -> tuple[float, str, str] | None:
    first_contact: tuple[float, str, str] | None = None
    for c_t, att_p, def_p in contact_events:
        if c_t >= start_ref and (first_contact is None or c_t < first_contact[0]):
            first_contact = (c_t, att_p, def_p)
    return first_contact


def _record_combat_event(
    *,
    ev_type: object,
    t_val: float | None,
    att_pid: object,
    vic_pid: object,
    player_meta: Mapping[str, tuple[bool, int]],
    eff_att_team: int,
    contact_events: list[tuple[float, str, str]],
    kill_events: list[tuple[float, bool]],
) -> tuple[int, int]:
    if not (isinstance(att_pid, str) and isinstance(vic_pid, str)):
        return 0, 0
    att_info = player_meta.get(att_pid)
    vic_info = player_meta.get(vic_pid)
    if att_info is None or vic_info is None:
        return 0, 0
    att_is_attacker = att_info[1] == eff_att_team
    vic_is_attacker = vic_info[1] == eff_att_team
    if att_is_attacker == vic_is_attacker:
        return 0, 0
    if t_val is not None:
        att_side_pid = att_pid if att_is_attacker else vic_pid
        def_side_pid = vic_pid if att_is_attacker else att_pid
        contact_events.append((t_val, att_side_pid, def_side_pid))
    if ev_type != "kill":
        return 0, 0
    if t_val is not None:
        kill_events.append((t_val, att_is_attacker))
    return (1, 0) if att_is_attacker else (0, 1)


def _scan_parquet_round_events(
    events: pa.Table,
    player_meta: Mapping[str, tuple[bool, int]],
    eff_att_team: int,
) -> _ScannedRoundEvents:
    """Scan minimal event columns for timing, kills, first contact, shots, stages, and outcome."""
    round_start_t: float | None = None
    round_end_t: float | None = None
    round_end_reason: str | None = None
    max_event_t: float | None = None
    att_kills = 0
    def_kills = 0
    kill_events: list[tuple[float, bool]] = []
    contact_events: list[tuple[float, str, str]] = []
    defender_shots: dict[str, list[tuple[float, tuple[float, float, float]]]] = {}
    completed_stages: set[int] = set()

    player_col = events.column("player").to_pylist() if "player" in events.column_names else [None] * events.num_rows
    origin_col = events.column("origin").to_pylist() if "origin" in events.column_names else [None] * events.num_rows

    for t_raw, ev_type, player_pid, att_pid, vic_pid, origin, stage_val, reason in zip(
        events.column("t").to_pylist(),
        events.column("type").to_pylist(),
        player_col,
        events.column("attacker").to_pylist(),
        events.column("victim").to_pylist(),
        origin_col,
        events.column("stage").to_pylist(),
        events.column("reason").to_pylist(),
        strict=True,
    ):
        t_val = _as_finite_float(t_raw)
        if t_val is not None:
            max_event_t = t_val if max_event_t is None else max(max_event_t, t_val)
        if ev_type == "round_start" and round_start_t is None and t_val is not None:
            round_start_t = t_val
        elif ev_type == "round_end":
            round_end_t = t_val if t_val is not None else round_end_t
            round_end_reason = reason if isinstance(reason, str) else round_end_reason
        elif (
            ev_type == "shot"
            and t_val is not None
            and isinstance(player_pid, str)
            and player_pid in player_meta
            and player_meta[player_pid][1] != eff_att_team
        ):
            pos = _parse_origin_xyz(origin)
            if pos is not None:
                defender_shots.setdefault(player_pid, []).append((t_val, pos))
        elif ev_type in {"damage", "kill"}:
            da, dd = _record_combat_event(
                ev_type=ev_type,
                t_val=t_val,
                att_pid=att_pid,
                vic_pid=vic_pid,
                player_meta=player_meta,
                eff_att_team=eff_att_team,
                contact_events=contact_events,
                kill_events=kill_events,
            )
            att_kills += da
            def_kills += dd
        elif (
            ev_type in {"capture_end", "cache_destroyed"}
            and not isinstance(stage_val, bool)
            and isinstance(stage_val, int)
        ):
            completed_stages.add(stage_val)

    start_ref = 0.0 if round_start_t is None else round_start_t
    return _ScannedRoundEvents(
        round_start_t=round_start_t,
        round_end_t=round_end_t,
        round_end_reason=round_end_reason,
        max_event_t=max_event_t,
        att_kills=att_kills,
        def_kills=def_kills,
        kill_events=kill_events,
        first_contact=_select_first_contact(contact_events, start_ref),
        defender_shots=defender_shots,
        completed_stages=completed_stages,
    )


def _compute_parquet_attacker_survival(
    spawned_attackers: Sequence[str],
    last_life: Mapping[str, tuple[int, float, bool]],
    end_ref: float | None,
) -> float | None:
    if not spawned_attackers:
        return None
    alive_count = sum(
        1
        for pid in spawned_attackers
        if not last_life[pid][2] and (end_ref is None or last_life[pid][1] >= end_ref - _SURVIVAL_END_SLACK_S)
    )
    return float(alive_count) / float(len(spawned_attackers))


def _earliest_track_pos(
    track: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    min_t: float,
) -> tuple[float, float, float] | None:
    if track is None or track[0].size == 0:
        return None
    ts, xs, ys, zs = track
    idx = int(np.searchsorted(ts, min_t))
    if idx >= ts.size:
        idx = ts.size - 1
    return float(xs[idx]), float(ys[idx]), float(zs[idx])


def _earliest_shot_origin(
    shots: Sequence[tuple[float, tuple[float, float, float]]] | None,
    min_t: float,
) -> tuple[float, float, float] | None:
    if not shots:
        return None
    best: tuple[float, tuple[float, float, float]] | None = None
    for shot_t, origin in shots:
        if shot_t >= min_t and (best is None or shot_t < best[0]):
            best = (shot_t, origin)
    return None if best is None else best[1]


def _compute_defender_spread_distance(
    spawned_defenders: Sequence[str],
    tracks: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    defender_shots: Mapping[str, Sequence[tuple[float, tuple[float, float, float]]]],
    *,
    start_ref: float,
    probe_t: float,
) -> float | None:
    if len(spawned_defenders) < 2:
        return None
    def_positions: list[tuple[float, float, float]] = []
    for pid in spawned_defenders:
        pos = (
            _interpolate_player_pos(tracks.get(pid), probe_t)
            or _earliest_track_pos(tracks.get(pid), start_ref)
            or _earliest_shot_origin(defender_shots.get(pid), start_ref)
        )
        if pos is not None:
            def_positions.append(pos)
    if len(def_positions) < 2:
        return None
    arr = np.asarray(def_positions, dtype=np.float64)
    centroid = np.mean(arr, axis=0)
    mean_spread = float(np.mean(np.linalg.norm(arr - centroid[None, :], axis=-1)))
    return mean_spread if math.isfinite(mean_spread) else None


def _resolve_round_spatial_metrics(
    samples_path: Path,
    *,
    spawned_defenders: Sequence[str],
    first_contact: tuple[float, str, str] | None,
    defender_shots: Mapping[str, Sequence[tuple[float, tuple[float, float, float]]]],
    start_ref: float,
    end_ref: float | None,
) -> tuple[float | None, float | None]:
    """Compute ``(initial_contact_distance, defender_spread_distance)`` for one Parquet round."""
    needed_pids: set[str] = set()
    if first_contact is not None:
        needed_pids.add(first_contact[1])
        needed_pids.add(first_contact[2])
    if len(spawned_defenders) >= 2:
        needed_pids.update(spawned_defenders)
    if not needed_pids:
        return None, None

    tracks = _load_sample_tracks(samples_path, needed_pids)

    initial_contact_dist: float | None = None
    if first_contact is not None:
        c_t, att_pid, def_pid = first_contact
        att_pos = _interpolate_player_pos(tracks.get(att_pid), c_t)
        def_pos = _interpolate_player_pos(tracks.get(def_pid), c_t) or _fallback_shot_origin(
            defender_shots.get(def_pid), c_t
        )
        if att_pos is not None and def_pos is not None:
            dist = math.dist(att_pos, def_pos)
            if math.isfinite(dist):
                initial_contact_dist = dist

    probe_t = start_ref + _DEFENDER_SPREAD_PROBE_S
    if first_contact is not None:
        probe_t = min(probe_t, first_contact[0])
    if end_ref is not None:
        probe_t = min(probe_t, end_ref)
    spread_dist = _compute_defender_spread_distance(
        spawned_defenders,
        tracks,
        defender_shots,
        start_ref=start_ref,
        probe_t=probe_t,
    )
    return initial_contact_dist, spread_dist


def _parse_parquet_round_metrics(
    triplet: _ParquetTriplet,
    meta: Mapping[str, Any],
    *,
    attacking_team: int | None,
    include_sample_metrics: bool = True,
) -> _ParsedParquetRound | None:
    """Extract round-level metrics from one validated Parquet triplet."""
    players_out = _read_parquet_players(triplet.players)
    if players_out is None:
        return None
    player_meta, last_life = players_out
    eff_att_team = _infer_attacking_team(player_meta, attacking_team)

    try:
        events = pq.read_table(
            triplet.events,
            columns=["t", "type", "player", "attacker", "victim", "origin", "stage", "reason"],
        )
    except (OSError, pa.ArrowException, KeyError):
        return None

    scanned = _scan_parquet_round_events(events, player_meta, eff_att_team)

    start_ref = 0.0 if scanned.round_start_t is None else scanned.round_start_t
    meta_round_s = _as_finite_float(meta.get("round_seconds"))
    end_ref = scanned.round_end_t
    if end_ref is None and meta_round_s is not None and meta_round_s > start_ref:
        end_ref = meta_round_s
    if end_ref is None and scanned.max_event_t is not None and scanned.max_event_t > start_ref:
        end_ref = scanned.max_event_t
    duration_s = (end_ref - start_ref) if (end_ref is not None and end_ref > start_ref) else None

    early_cutoff = start_ref + _EARLY_WINDOW_S
    early_att_kills = sum(1 for k_t, is_att in scanned.kill_events if is_att and start_ref <= k_t <= early_cutoff)
    early_def_kills = sum(1 for k_t, is_att in scanned.kill_events if (not is_att) and start_ref <= k_t <= early_cutoff)

    spawned_attackers = [pid for pid, (_, team) in player_meta.items() if team == eff_att_team and pid in last_life]
    spawned_defenders = [pid for pid, (_, team) in player_meta.items() if team != eff_att_team and pid in last_life]
    survival = _compute_parquet_attacker_survival(spawned_attackers, last_life, end_ref)

    initial_contact_dist: float | None = None
    defender_spread_dist: float | None = None
    if include_sample_metrics:
        initial_contact_dist, defender_spread_dist = _resolve_round_spatial_metrics(
            triplet.samples,
            spawned_defenders=spawned_defenders,
            first_contact=scanned.first_contact,
            defender_shots=scanned.defender_shots,
            start_ref=start_ref,
            end_ref=end_ref,
        )

    num_stages = _as_pos_int(meta.get("stages"))
    progress: float | None = None
    if num_stages is not None:
        progress = max(0.0, min(1.0, float(len(scanned.completed_stages)) / float(num_stages)))
    elif scanned.completed_stages:
        progress = 1.0

    win = (
        1.0
        if scanned.round_end_reason == "capture"
        else (0.0 if scanned.round_end_reason in {"wipe", "time"} else None)
    )
    att_count = len(spawned_attackers) if spawned_attackers else None
    def_count = len(spawned_defenders) if spawned_defenders else None
    return _ParsedParquetRound(
        duration_s=duration_s,
        survival=survival,
        attacker_kills=float(scanned.att_kills),
        defender_kills=float(scanned.def_kills),
        early_attacker_kills=float(early_att_kills),
        early_defender_kills=float(early_def_kills),
        initial_contact_distance=initial_contact_dist,
        defender_spread_distance=defender_spread_dist,
        progress=progress,
        win=win,
        attacker_count=att_count,
        defender_count=def_count,
    )


def _accumulate_parquet_round(
    acc: _ParquetMapAccumulator,
    parsed: _ParsedParquetRound,
    meta: Mapping[str, Any],
) -> None:
    acc.num_rounds += 1
    session_id = meta.get("session")
    if isinstance(session_id, str) and session_id:
        acc.sessions.add(session_id)
    if parsed.duration_s is not None:
        acc.durations.append(parsed.duration_s)
    if parsed.survival is not None:
        acc.survivals.append(parsed.survival)
    acc.kills.append(parsed.attacker_kills)
    acc.defender_kills.append(parsed.defender_kills)
    acc.early_attacker_kills.append(parsed.early_attacker_kills)
    acc.early_defender_kills.append(parsed.early_defender_kills)
    if parsed.initial_contact_distance is not None:
        acc.initial_contact_distances.append(parsed.initial_contact_distance)
    if parsed.defender_spread_distance is not None:
        acc.defender_spread_distances.append(parsed.defender_spread_distance)
    if parsed.progress is not None:
        acc.progress.append(parsed.progress)
    if parsed.win is not None:
        acc.wins.append(parsed.win)
    if parsed.attacker_count is not None:
        acc.attacker_counts.append(parsed.attacker_count)
    if parsed.defender_count is not None:
        acc.defender_counts.append(parsed.defender_count)


def load_parquet_trace_distributions(
    trace_root: Path,
    *,
    map_name: str | None = None,
    attacking_team: int | None = None,
    include_sample_metrics: bool = True,
) -> dict[str, EngineMapStats]:
    """Load round-level target distributions from ingested v2 Parquet traces.

    Recursively discovers ``<round>.samples.parquet`` / ``<round>.events.parquet`` /
    ``<round>.players.parquet`` triplets under ``trace_root``, extracts round duration,
    survival, attacker/defender round kills, early-20s kill rates, objective progress,
    win rate, initial contact distance, and defender anchor/spread distance distributions,
    and returns :class:`EngineMapStats` grouped by map name for :func:`calibrate_maps_gpu`.

    Incomplete or malformed Parquet triplets are skipped gracefully.
    """
    triplets = _discover_parquet_triplets(trace_root)
    accumulators: dict[str, _ParquetMapAccumulator] = {}

    for triplet in triplets:
        meta = _validate_parquet_triplet_metadata(triplet)
        if meta is None:
            continue
        round_map = str(meta["map"])
        if map_name is not None and round_map != map_name:
            continue
        parsed = _parse_parquet_round_metrics(
            triplet,
            meta,
            attacking_team=attacking_team,
            include_sample_metrics=include_sample_metrics,
        )
        if parsed is None:
            continue
        acc = accumulators.setdefault(round_map, _ParquetMapAccumulator())
        _accumulate_parquet_round(acc, parsed, meta)

    results: dict[str, EngineMapStats] = {}
    for name in sorted(accumulators):
        acc = accumulators[name]
        win_rate = float(sum(acc.wins) / len(acc.wins)) if acc.wins else None
        att_med = round(float(np.median(acc.attacker_counts))) if acc.attacker_counts else None
        def_med = round(float(np.median(acc.defender_counts))) if acc.defender_counts else None
        results[name] = EngineMapStats(
            map_name=name,
            num_runs=len(acc.sessions) if acc.sessions else acc.num_rounds,
            num_rounds=acc.num_rounds,
            durations_s=tuple(acc.durations),
            attacker_survival=tuple(acc.survivals),
            attacker_kills=tuple(acc.kills),
            objective_progress=tuple(acc.progress),
            win_rate=win_rate,
            attacker_count=att_med,
            defender_count=def_med,
            defender_kills=tuple(acc.defender_kills),
            early_attacker_kills=tuple(acc.early_attacker_kills),
            early_defender_kills=tuple(acc.early_defender_kills),
            initial_contact_distances=tuple(acc.initial_contact_distances),
            defender_spread_distances=tuple(acc.defender_spread_distances),
        )
    return results


def load_parquet_trace_map_stats(
    trace_root: Path,
    map_name: str,
    *,
    attacking_team: int | None = None,
    include_sample_metrics: bool = True,
) -> EngineMapStats:
    """Load :class:`EngineMapStats` for a single map from ingested v2 Parquet traces."""
    dataset = load_parquet_trace_distributions(
        trace_root,
        map_name=map_name,
        attacking_team=attacking_team,
        include_sample_metrics=include_sample_metrics,
    )
    stats = dataset.get(map_name)
    if stats is None:
        raise FileNotFoundError(f"no usable parquet traces for map {map_name!r} under {trace_root}")
    return stats


def _interpolate_player_pos(
    track: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    target_t: float,
) -> tuple[float, float, float] | None:
    if track is None or track[0].size == 0:
        return None
    ts, xs, ys, zs = track
    n = ts.size
    idx = int(np.searchsorted(ts, target_t))
    if idx == 0 or idx >= n:
        edge = 0 if idx == 0 else n - 1
        if abs(float(ts[edge]) - target_t) <= _PARQUET_NEAREST_TOL_S:
            return float(xs[edge]), float(ys[edge]), float(zs[edge])
        return None
    t0 = float(ts[idx - 1])
    t1 = float(ts[idx])
    gap = t1 - t0
    if 0.0 < gap <= _PARQUET_INTERP_GAP_S:
        alpha = (target_t - t0) / gap
        return (
            float(xs[idx - 1]) + alpha * (float(xs[idx]) - float(xs[idx - 1])),
            float(ys[idx - 1]) + alpha * (float(ys[idx]) - float(ys[idx - 1])),
            float(zs[idx - 1]) + alpha * (float(zs[idx]) - float(zs[idx - 1])),
        )
    best = idx - 1 if abs(target_t - t0) <= abs(t1 - target_t) else idx
    if abs(float(ts[best]) - target_t) <= _PARQUET_NEAREST_TOL_S:
        return float(xs[best]), float(ys[best]), float(zs[best])
    return None


def _load_sample_tracks(
    samples_path: Path,
    player_ids: set[str],
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    if not player_ids:
        return {}
    try:
        table = pq.read_table(
            samples_path,
            columns=["player", "t", "x", "y", "z"],
            filters=[("player", "in", sorted(player_ids))],
        )
    except (OSError, pa.ArrowException, KeyError):
        return {}
    buckets: dict[str, list[tuple[float, float, float, float]]] = {}
    for pid, t_val, x_val, y_val, z_val in zip(
        table.column("player").to_pylist(),
        table.column("t").to_pylist(),
        table.column("x").to_pylist(),
        table.column("y").to_pylist(),
        table.column("z").to_pylist(),
        strict=True,
    ):
        if not isinstance(pid, str):
            continue
        tf = _as_finite_float(t_val)
        xf = _as_finite_float(x_val)
        yf = _as_finite_float(y_val)
        zf = _as_finite_float(z_val)
        if tf is None or xf is None or yf is None or zf is None:
            continue
        buckets.setdefault(pid, []).append((tf, xf, yf, zf))

    tracks: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for pid, rows in buckets.items():
        rows.sort(key=lambda r: r[0])
        arr = np.asarray(rows, dtype=np.float64)
        tracks[pid] = (arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3])
    return tracks


def _fallback_shot_origin(
    shots: Sequence[tuple[float, tuple[float, float, float]]] | None,
    kill_t: float,
) -> tuple[float, float, float] | None:
    if not shots:
        return None
    best_pos: tuple[float, float, float] | None = None
    best_dt = _PARQUET_SHOT_FALLBACK_S
    for shot_t, origin in shots:
        dt = kill_t - shot_t
        if -0.05 <= dt <= best_dt:
            best_dt = max(dt, 0.0)
            best_pos = origin
    return best_pos


def _parse_origin_xyz(origin: object) -> tuple[float, float, float] | None:
    if not isinstance(origin, list) or len(origin) != 3:
        return None
    ox = _as_finite_float(origin[0])
    oy = _as_finite_float(origin[1])
    oz = _as_finite_float(origin[2])
    if ox is None or oy is None or oz is None:
        return None
    return ox, oy, oz


def _scan_engagement_events(
    events: pa.Table,
    defenders: set[str],
    attackers: set[str],
) -> tuple[
    float | None, float | None, list[tuple[float, str, str]], dict[str, list[tuple[float, tuple[float, float, float]]]]
]:
    round_start_t: float | None = None
    first_contact_t: float | None = None
    defender_kills: list[tuple[float, str, str]] = []
    defender_shots: dict[str, list[tuple[float, tuple[float, float, float]]]] = {}

    for t_raw, ev_type, player_pid, att_pid, vic_pid, origin in zip(
        events.column("t").to_pylist(),
        events.column("type").to_pylist(),
        events.column("player").to_pylist(),
        events.column("attacker").to_pylist(),
        events.column("victim").to_pylist(),
        events.column("origin").to_pylist(),
        strict=True,
    ):
        t_val = _as_finite_float(t_raw)
        if t_val is None:
            continue
        if ev_type == "round_start" and round_start_t is None:
            round_start_t = t_val
            continue
        if ev_type == "shot" and isinstance(player_pid, str) and player_pid in defenders:
            pos = _parse_origin_xyz(origin)
            if pos is not None:
                defender_shots.setdefault(player_pid, []).append((t_val, pos))
            continue
        if ev_type in {"damage", "kill"} and isinstance(att_pid, str) and isinstance(vic_pid, str):
            is_def_vs_att = att_pid in defenders and vic_pid in attackers
            is_att_vs_def = att_pid in attackers and vic_pid in defenders
            if (
                (is_def_vs_att or is_att_vs_def)
                and (round_start_t is None or t_val >= round_start_t)
                and (first_contact_t is None or t_val < first_contact_t)
            ):
                first_contact_t = t_val
            if ev_type == "kill" and is_def_vs_att:
                defender_kills.append((t_val, att_pid, vic_pid))
    return round_start_t, first_contact_t, defender_kills, defender_shots


def _extract_round_defender_engagement(
    triplet: _ParquetTriplet,
    *,
    attacking_team: int | None,
) -> tuple[list[float], float | None] | None:
    players_out = _read_parquet_players(triplet.players)
    if players_out is None:
        return None
    player_meta, _ = players_out
    eff_att_team = _infer_attacking_team(player_meta, attacking_team)
    defenders = {pid for pid, (is_bot, team) in player_meta.items() if is_bot and team != eff_att_team}
    attackers = {pid for pid, (_, team) in player_meta.items() if team == eff_att_team}

    try:
        events = pq.read_table(
            triplet.events,
            columns=["t", "type", "player", "attacker", "victim", "origin"],
        )
    except (OSError, pa.ArrowException, KeyError):
        return None

    round_start_t, first_contact_t, defender_kills, defender_shots = _scan_engagement_events(
        events, defenders, attackers
    )
    start_ref = 0.0 if round_start_t is None else round_start_t
    first_contact_s = (
        (first_contact_t - start_ref) if (first_contact_t is not None and first_contact_t >= start_ref) else None
    )

    distances: list[float] = []
    if defender_kills:
        needed_pids = {pid for _, att_pid, vic_pid in defender_kills for pid in (att_pid, vic_pid)}
        tracks = _load_sample_tracks(triplet.samples, needed_pids)
        for kill_t, att_pid, vic_pid in defender_kills:
            att_pos = _interpolate_player_pos(tracks.get(att_pid), kill_t) or _fallback_shot_origin(
                defender_shots.get(att_pid), kill_t
            )
            vic_pos = _interpolate_player_pos(tracks.get(vic_pid), kill_t)
            if att_pos is not None and vic_pos is not None:
                dist = math.dist(att_pos, vic_pos)
                if math.isfinite(dist):
                    distances.append(dist)
    return distances, first_contact_s


def _percentiles_25_50_75(values: Sequence[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    p25, p50, p75 = np.percentile(np.asarray(values, dtype=np.float64), [25.0, 50.0, 75.0])
    return float(p25), float(p50), float(p75)


def summarize_defender_engagement_from_parquet(
    trace_root: Path,
    *,
    map_name: str | None = None,
    attacking_team: int | None = None,
) -> DefenderEngagementSummary:
    """Summarize defender bot kill distances and first-contact timings from Parquet traces.

    Measures 3D kill distances (Hammer units) for ``bot == True`` defenders killing attackers
    and first-contact elapsed seconds (from ``round_start`` to the first damage/kill event
    between a defender bot and an attacker). Malformed or incomplete triplets are skipped.
    """
    triplets = _discover_parquet_triplets(trace_root)
    num_rounds = 0
    kill_distances: list[float] = []
    first_contacts: list[float] = []

    for triplet in triplets:
        meta = _validate_parquet_triplet_metadata(triplet)
        if meta is None:
            continue
        if map_name is not None and str(meta["map"]) != map_name:
            continue
        extracted = _extract_round_defender_engagement(triplet, attacking_team=attacking_team)
        if extracted is None:
            continue
        round_dists, round_fc = extracted
        num_rounds += 1
        kill_distances.extend(round_dists)
        if round_fc is not None:
            first_contacts.append(round_fc)

    kd_p25, kd_med, kd_p75 = _percentiles_25_50_75(kill_distances)
    fc_p25, fc_med, fc_p75 = _percentiles_25_50_75(first_contacts)
    return DefenderEngagementSummary(
        map_name=map_name,
        num_rounds=num_rounds,
        num_defender_kills=len(kill_distances),
        kill_distance_p25=kd_p25,
        kill_distance_median=kd_med,
        kill_distance_p75=kd_p75,
        num_first_contacts=len(first_contacts),
        first_contact_p25_s=fc_p25,
        first_contact_median_s=fc_med,
        first_contact_p75_s=fc_p75,
    )


def discover_map_paths_from_cache(
    sim_cache: Path,
    map_names: Sequence[str] | None = None,
) -> dict[str, Path]:
    """Discover ``*.simmap.json`` paths in ``sim_cache`` without loading any map buffers."""
    if not sim_cache.is_dir():
        raise FileNotFoundError(f"sim cache directory not found: {sim_cache}")
    available = {p.name.removesuffix(_MAP_SUFFIX): p for p in sorted(sim_cache.glob(f"*{_MAP_SUFFIX}")) if p.is_file()}
    if map_names is not None:
        selected = list(map_names)
        missing = [n for n in selected if n not in available]
        if missing:
            raise FileNotFoundError(f"maps missing from sim cache {sim_cache}: {missing}")
    else:
        selected = sorted(available)
    if not selected:
        raise FileNotFoundError(f"no *{_MAP_SUFFIX} files found under {sim_cache}")
    return {name: available[name] for name in selected}


def read_cache_num_stages(map_paths: Mapping[str, Path]) -> dict[str, int]:
    """Read stage counts from ``*.simmap.json`` metadata without loading sidecar arrays."""
    counts: dict[str, int] = {}
    for name, map_path in map_paths.items():
        try:
            doc = json.loads(map_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict):
            stages = doc.get("stages")
            if isinstance(stages, list):
                counts[name] = max(len(stages), 1)
    return counts


def load_map_spec_from_path(
    map_path: Path,
    *,
    num_agents: int = DEFAULT_AGENTS,
    num_rays: int = DEFAULT_RAYS,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
    cache_dir: Path | None = None,
) -> MapSpec:
    """Load a single :class:`MapSpec` from one ``*.simmap.json`` file (using disk cache if enabled)."""
    return load_or_build_map_spec(
        map_path,
        cache_dir=cache_dir,
        num_agents=num_agents,
        num_rays=num_rays,
        enable_rays=num_rays > 0,
        weapon_stats_doc=weapon_stats_doc,
    )


def _make_path_loader(
    map_path: Path,
    *,
    num_agents: int,
    num_rays: int,
    weapon_stats_doc: Mapping[str, Any] | object | None,
) -> MapSpecLoader:
    def _load() -> MapSpec:
        return load_map_spec_from_path(
            map_path,
            num_agents=num_agents,
            num_rays=num_rays,
            weapon_stats_doc=weapon_stats_doc,
        )

    return _load


def make_map_spec_loaders_from_cache(
    sim_cache: Path,
    map_names: Sequence[str] | None = None,
    *,
    num_agents: int = DEFAULT_AGENTS,
    num_rays: int = DEFAULT_RAYS,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
) -> dict[str, MapSpecLoader]:
    """Build lazy zero-argument :class:`MapSpec` loaders for a ``*.simmap.json`` cache."""
    paths = discover_map_paths_from_cache(sim_cache, map_names)
    return {
        name: _make_path_loader(
            map_path,
            num_agents=num_agents,
            num_rays=num_rays,
            weapon_stats_doc=weapon_stats_doc,
        )
        for name, map_path in paths.items()
    }


def load_map_specs_from_cache(
    sim_cache: Path,
    map_names: Sequence[str] | None = None,
    *,
    num_agents: int = DEFAULT_AGENTS,
    num_rays: int = DEFAULT_RAYS,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
) -> dict[str, MapSpec]:
    """Load real :class:`MapSpec` objects directly from a pre-exported ``*.simmap.json`` cache."""
    paths = discover_map_paths_from_cache(sim_cache, map_names)
    return {
        name: load_map_spec_from_path(
            map_path,
            num_agents=num_agents,
            num_rays=num_rays,
            weapon_stats_doc=weapon_stats_doc,
        )
        for name, map_path in paths.items()
    }


def _is_lazy_source(source: MapSpecSource) -> bool:
    return not isinstance(source, MapSpec)


def _resolve_map_spec(source: MapSpecSource) -> tuple[MapSpec, bool]:
    """Return ``(spec, owned)`` where ``owned`` is True when loaded from a lazy source."""
    if isinstance(source, MapSpec):
        return source, False
    if isinstance(source, Path):
        return load_map_spec_from_path(source), True
    return source(), True


def _apply_params_to_tables(
    tables: SimStaticTables,
    theta: jax.Array,
    param_names: tuple[str, ...] = _DEFAULT_PARAM_NAMES,
) -> SimStaticTables:
    """Scale ``BallisticsTables`` combat fields from parameter vector ``theta`` by name."""
    idx_by_name = {name: i for i, name in enumerate(param_names)}
    if not (_BALLISTICS_PARAM_NAMES & idx_by_name.keys()):
        return tables
    base_wt = (
        tables.weapon_tables if isinstance(tables.weapon_tables, BallisticsTables) else default_ballistics_tables()
    )
    updates: dict[str, jax.Array] = {}
    if "damage_scale" in idx_by_name:
        dmg_scale = theta[idx_by_name["damage_scale"]].astype(jnp.float32)
        updates["base_damage"] = base_wt.base_damage * dmg_scale
        updates["min_damage"] = base_wt.min_damage * dmg_scale
    if "spread_scale" in idx_by_name:
        spread_scale = theta[idx_by_name["spread_scale"]].astype(jnp.float32)
        updates["spread_hip"] = base_wt.spread_hip * spread_scale
        updates["spread_ads"] = base_wt.spread_ads * spread_scale
        updates["spread_per_shot"] = base_wt.spread_per_shot * spread_scale
    if "recoil_scale" in idx_by_name:
        recoil_scale = theta[idx_by_name["recoil_scale"]].astype(jnp.float32)
        updates["recoil_pitch_per_shot"] = base_wt.recoil_pitch_per_shot * recoil_scale
        updates["recoil_yaw_per_shot"] = base_wt.recoil_yaw_per_shot * recoil_scale
    if "fire_interval_scale" in idx_by_name:
        cadence_scale = theta[idx_by_name["fire_interval_scale"]].astype(jnp.float32)
        updates["fire_interval"] = base_wt.fire_interval * cadence_scale
    if "suppression_scale" in idx_by_name:
        supp_scale = theta[idx_by_name["suppression_scale"]].astype(jnp.float32)
        updates["suppression_increment"] = base_wt.suppression_increment * supp_scale
    if "defender_damage_scale" in idx_by_name:
        updates["defender_damage_scale"] = theta[idx_by_name["defender_damage_scale"]].astype(jnp.float32)
    if "defender_spread_scale" in idx_by_name:
        updates["defender_spread_scale"] = theta[idx_by_name["defender_spread_scale"]].astype(jnp.float32)
    tuned_wt = base_wt._replace(**updates)
    return tables._replace(weapon_tables=tuned_wt)


def _apply_params_to_policy(
    base_params: ScriptedPolicyParams,
    theta: jax.Array,
    param_names: tuple[str, ...] = _DEFAULT_PARAM_NAMES,
) -> ScriptedPolicyParams:
    """Attach tunable scalar fields from ``theta`` onto :class:`ScriptedPolicyParams` by name."""
    idx_by_name = {name: i for i, name in enumerate(param_names)}
    updates: dict[str, Any] = {}
    for float_field in (
        "arrive_radius",
        "cover_health_threshold",
        "cover_suppression_threshold",
        "tactical_reload_clip_frac",
        "max_yaw_step_deg",
        "yaw_gain",
        "fire_angle_deg",
        "aim_error_deg",
        "defender_anchor_frac",
        "defender_anchor_spread_radius",
    ):
        if float_field in idx_by_name:
            updates[float_field] = cast(float, theta[idx_by_name[float_field]].astype(jnp.float32))
    if "defender_patrol_enabled" in idx_by_name:
        patrol_flag = theta[idx_by_name["defender_patrol_enabled"]].astype(jnp.float32) >= jnp.float32(0.5)
        updates["defender_patrol_enabled"] = cast(bool, patrol_flag)
    if "defender_patrol_period_ticks" in idx_by_name:
        period_val = jnp.maximum(
            jnp.rint(theta[idx_by_name["defender_patrol_period_ticks"]]).astype(jnp.int32),
            jnp.int32(3),
        )
        updates["defender_patrol_period_ticks"] = cast(int, period_val)
    if "defender_investigate_ticks" in idx_by_name:
        invest_val = jnp.maximum(
            jnp.rint(theta[idx_by_name["defender_investigate_ticks"]]).astype(jnp.int32),
            jnp.int32(0),
        )
        updates["defender_investigate_ticks"] = cast(int, invest_val)
    return base_params._replace(**updates) if updates else base_params


def scripted_policy_params_from_calibration(
    calibrated: Mapping[str, Any],
    *,
    tables: SimStaticTables | None = None,
    rules: ObjectiveRules | None = None,
    base: ScriptedPolicyParams | None = None,
) -> ScriptedPolicyParams:
    """Build concrete :class:`ScriptedPolicyParams` from a calibration report or parameter mapping."""
    params_map: Mapping[str, Any] = calibrated
    fit_block = calibrated.get("fit")
    if isinstance(fit_block, Mapping) and isinstance(fit_block.get("params"), Mapping):
        params_map = fit_block["params"]

    resolved_base = default_scripted_params(tables, rules) if base is None else base
    updates: dict[str, Any] = {}
    for float_field in (
        "arrive_radius",
        "cover_health_threshold",
        "cover_suppression_threshold",
        "tactical_reload_clip_frac",
        "max_yaw_step_deg",
        "yaw_gain",
        "fire_angle_deg",
        "aim_error_deg",
        "defender_anchor_frac",
        "defender_anchor_spread_radius",
    ):
        val = params_map.get(float_field)
        if val is not None and not isinstance(val, bool) and isinstance(val, (int, float)):
            updates[float_field] = float(val)
    if "defender_patrol_enabled" in params_map:
        raw_patrol = params_map["defender_patrol_enabled"]
        if isinstance(raw_patrol, bool):
            updates["defender_patrol_enabled"] = raw_patrol
        elif isinstance(raw_patrol, (int, float)):
            updates["defender_patrol_enabled"] = bool(float(raw_patrol) >= 0.5)
    if "defender_patrol_period_ticks" in params_map:
        raw_period = params_map["defender_patrol_period_ticks"]
        if not isinstance(raw_period, bool) and isinstance(raw_period, (int, float)):
            updates["defender_patrol_period_ticks"] = max(3, round(float(raw_period)))
    if "defender_investigate_ticks" in params_map:
        raw_inv = params_map["defender_investigate_ticks"]
        if not isinstance(raw_inv, bool) and isinstance(raw_inv, (int, float)):
            updates["defender_investigate_ticks"] = max(0, round(float(raw_inv)))
    return resolved_base._replace(**updates) if updates else resolved_base


def _serialize_scripted_policy_params(params: ScriptedPolicyParams) -> dict[str, float | int | bool]:
    """Serialize scalar :class:`ScriptedPolicyParams` fields into a JSON-friendly dictionary."""
    return {
        "arrive_radius": float(params.arrive_radius),
        "cover_health_threshold": float(params.cover_health_threshold),
        "cover_suppression_threshold": float(params.cover_suppression_threshold),
        "tactical_reload_clip_frac": float(params.tactical_reload_clip_frac),
        "max_yaw_step_deg": float(params.max_yaw_step_deg),
        "yaw_gain": float(params.yaw_gain),
        "fire_angle_deg": float(params.fire_angle_deg),
        "aim_error_deg": float(params.aim_error_deg),
        "defender_patrol_enabled": bool(params.defender_patrol_enabled),
        "defender_anchor_frac": float(params.defender_anchor_frac),
        "defender_anchor_spread_radius": float(params.defender_anchor_spread_radius),
        "defender_patrol_period_ticks": int(params.defender_patrol_period_ticks),
        "defender_investigate_ticks": int(params.defender_investigate_ticks),
    }


def _min_attacker_defender_distance(
    pos: jax.Array,
    active_mask: jax.Array,
    alive: jax.Array,
    team: jax.Array,
    attacking_team: int,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(min_dist[B], has_pair[B])`` between active alive attackers and defenders."""
    att_alive = active_mask & alive & (team == attacking_team)
    def_alive = active_mask & alive & (team != attacking_team)
    pair_mask = att_alive[:, :, None] & def_alive[:, None, :]
    diff = pos[:, :, None, :] - pos[:, None, :, :]
    dist_mat = jnp.linalg.norm(diff, axis=-1)
    min_dist = jnp.min(jnp.where(pair_mask, dist_mat, jnp.float32(jnp.inf)), axis=(-2, -1))
    has_pair = jnp.any(pair_mask, axis=(-2, -1))
    return jnp.where(has_pair, min_dist, jnp.float32(0.0)).astype(jnp.float32), has_pair


def _defender_mean_spread_distance(
    pos: jax.Array,
    active_mask: jax.Array,
    alive: jax.Array,
    team: jax.Array,
    attacking_team: int,
) -> jax.Array:
    """Return mean 3D distance ``float32[B]`` of alive defenders from the alive defender centroid."""
    def_alive = active_mask & alive & (team != attacking_team)
    def_alive_f = def_alive.astype(jnp.float32)
    def_cnt = jnp.sum(def_alive_f, axis=-1)
    centroid = jnp.sum(pos * def_alive_f[..., None], axis=1) / jnp.maximum(def_cnt[:, None], jnp.float32(1.0))
    dists = jnp.linalg.norm(pos - centroid[:, None, :], axis=-1)
    mean_spread = jnp.sum(jnp.where(def_alive, dists, jnp.float32(0.0)), axis=-1) / jnp.maximum(
        def_cnt, jnp.float32(1.0)
    )
    return jnp.where(def_cnt >= jnp.float32(2.0), mean_spread, jnp.float32(0.0)).astype(jnp.float32)


def _rollout_map_metrics(
    theta: jax.Array,
    key: jax.Array,
    tables: SimStaticTables,
    config: SimConfig,
    rules: ObjectiveRules,
    *,
    batch_size: int,
    horizon: int,
    param_names: tuple[str, ...] = _DEFAULT_PARAM_NAMES,
) -> SimMapMetrics:
    """Run a pure-JAX ``lax.scan`` rollout for one map and return per-lane distribution arrays."""
    tables_t = _apply_params_to_tables(tables, theta, param_names)
    policy_params = _apply_params_to_policy(default_scripted_params(tables_t, rules), theta, param_names)
    k_reset, k_scan = jax.random.split(key)
    all_scripted = jnp.ones((batch_size, config.caps.agents), dtype=jnp.bool_)
    init_state, _ = sim_reset(
        k_reset, tables_t, config, batch_size=batch_size, rules=rules, scripted_viewer_mask=all_scripted
    )

    early_window_ticks = max(1, round(_EARLY_WINDOW_S / float(config.dt)))
    spread_probe_tick = min(max(1, round(_DEFENDER_SPREAD_PROBE_S / float(config.dt))), horizon)
    zeros_b = jnp.zeros((batch_size,), dtype=jnp.float32)
    false_b = jnp.zeros((batch_size,), dtype=jnp.bool_)

    def _scan_body(
        carry: tuple[
            Any,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
        ],
        step_idx: jax.Array,
    ) -> tuple[
        tuple[
            Any,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
        ],
        None,
    ]:
        (
            state,
            att_kills,
            def_kills,
            early_att_kills,
            early_def_kills,
            first_contact_dist,
            has_contact,
            spread_dist,
            k,
        ) = carry
        k_next, k_pol, k_step = jax.random.split(k, 3)
        action = scripted_sim_action(
            k_pol,
            state,
            tables_t,
            config,
            rules=rules,
            params=policy_params,
        )
        next_state, step_out = sim_step(
            k_step,
            state,
            action,
            tables_t,
            config,
            rules=rules,
            max_ticks=horizon,
            scripted_viewer_mask=all_scripted,
        )
        kills_f = step_out.info["kills"].astype(jnp.float32)
        att_mask = next_state.agents.active_mask & (next_state.agents.team == rules.attacking_team)
        def_mask = next_state.agents.active_mask & (next_state.agents.team != rules.attacking_team)
        step_att_kills = jnp.sum(kills_f * att_mask.astype(jnp.float32), axis=-1)
        step_def_kills = jnp.sum(kills_f * def_mask.astype(jnp.float32), axis=-1)
        is_early = (step_idx <= jnp.int32(early_window_ticks)).astype(jnp.float32)

        any_contact = jnp.any(step_out.info["damage_dealt"] > jnp.float32(0.0), axis=-1) | jnp.any(
            step_out.info["kills"] > jnp.int32(0), axis=-1
        )
        pair_dist, has_pair = _min_attacker_defender_distance(
            state.agents.pos,
            state.agents.active_mask,
            state.agents.alive,
            state.agents.team,
            rules.attacking_team,
        )
        record_contact = (~has_contact) & any_contact & has_pair
        next_contact_dist = jnp.where(record_contact, pair_dist, first_contact_dist)
        next_has_contact = has_contact | record_contact

        step_spread = _defender_mean_spread_distance(
            next_state.agents.pos,
            next_state.agents.active_mask,
            next_state.agents.alive,
            next_state.agents.team,
            rules.attacking_team,
        )
        next_spread = jnp.where(step_idx == jnp.int32(spread_probe_tick), step_spread, spread_dist)

        return (
            (
                next_state,
                att_kills + step_att_kills,
                def_kills + step_def_kills,
                early_att_kills + step_att_kills * is_early,
                early_def_kills + step_def_kills * is_early,
                next_contact_dist,
                next_has_contact,
                next_spread,
                k_next,
            ),
            None,
        )

    step_indices = jnp.arange(1, horizon + 1, dtype=jnp.int32)
    (
        (
            final_state,
            total_att_kills,
            total_def_kills,
            total_early_att_kills,
            total_early_def_kills,
            first_contact_dist,
            has_contact,
            defender_spread_dist,
            _,
        ),
        _,
    ) = jax.lax.scan(
        _scan_body,
        (init_state, zeros_b, zeros_b, zeros_b, zeros_b, zeros_b, false_b, zeros_b, k_scan),
        step_indices,
    )

    fallback_contact_dist, _ = _min_attacker_defender_distance(
        final_state.agents.pos,
        final_state.agents.active_mask,
        final_state.agents.alive,
        final_state.agents.team,
        rules.attacking_team,
    )
    resolved_contact_dist = jnp.where(has_contact, first_contact_dist, fallback_contact_dist)

    durations_s = final_state.tick.astype(jnp.float32) * jnp.float32(config.dt)
    att_mask = final_state.agents.active_mask & (final_state.agents.team == rules.attacking_team)
    att_alive = jnp.sum((att_mask & final_state.agents.alive).astype(jnp.float32), axis=-1)
    att_total = jnp.maximum(jnp.sum(att_mask.astype(jnp.float32), axis=-1), jnp.float32(1.0))
    survival = att_alive / att_total
    num_stages_f = jnp.float32(max(rules.num_stages, 1))
    obj_prog = (
        jnp.clip(
            final_state.objectives.stage.astype(jnp.float32) + final_state.objectives.capture_progress,
            jnp.float32(0.0),
            num_stages_f,
        )
        / num_stages_f
    )
    win_rate = jnp.mean((final_state.objectives.outcome == OUTCOME_ATTACK_WIN).astype(jnp.float32))
    return SimMapMetrics(
        durations_s=durations_s.astype(jnp.float32),
        attacker_survival=survival.astype(jnp.float32),
        attacker_kills=total_att_kills.astype(jnp.float32),
        objective_progress=obj_prog.astype(jnp.float32),
        win_rate=win_rate.astype(jnp.float32),
        defender_kills=total_def_kills.astype(jnp.float32),
        early_attacker_kills=total_early_att_kills.astype(jnp.float32),
        early_defender_kills=total_early_def_kills.astype(jnp.float32),
        initial_contact_distances=resolved_contact_dist.astype(jnp.float32),
        defender_spread_distances=defender_spread_dist.astype(jnp.float32),
    )


def _eval_map_metrics_entry(  # noqa: PLR0917 - positional for jax.jit static_argnums
    theta: jax.Array,
    key: jax.Array,
    tables: SimStaticTables,
    config: SimConfig,
    rules: ObjectiveRules,
    batch_size: int,
    horizon: int,
    param_names: tuple[str, ...] = _DEFAULT_PARAM_NAMES,
) -> SimMapMetrics:
    return _rollout_map_metrics(
        theta,
        key,
        tables,
        config,
        rules,
        batch_size=batch_size,
        horizon=horizon,
        param_names=param_names,
    )


def _sep_cma_minimize_entry(  # noqa: PLR0917 - positional for jax.jit static/donate markers
    loss_fn: Callable[[jax.Array], jax.Array],
    state: gpu_calibrate.SepCMAState,
    rng: jax.Array,
    lo: jax.Array,
    hi: jax.Array,
    generations: int,
    lam: int,
) -> gpu_calibrate.SepCMAState:
    batched_loss = jax.vmap(loss_fn)

    def _step(
        carry: tuple[gpu_calibrate.SepCMAState, jax.Array],
        _: None,
    ) -> tuple[tuple[gpu_calibrate.SepCMAState, jax.Array], None]:
        st, k = carry
        k_next, k_ask = jax.random.split(k)
        candidates = gpu_calibrate.sep_cma_ask(k_ask, st, lo, hi, popsize=lam)
        losses = batched_loss(candidates)
        return (gpu_calibrate.sep_cma_tell(st, candidates, losses, lo, hi), k_next), None

    (final_state, _), _ = jax.lax.scan(_step, (state, rng), None, length=generations)
    return final_state


def _eval_pop_map_loss_entry(  # noqa: PLR0917 - positional for jax.jit static_argnums
    candidates: jax.Array,
    map_key: jax.Array,
    tables: SimStaticTables,
    config: SimConfig,
    rules: ObjectiveRules,
    target: _MapTargetArrays,
    batch_size: int,
    horizon: int,
    weights: LossWeights,
    param_names: tuple[str, ...] = _DEFAULT_PARAM_NAMES,
) -> jax.Array:
    def _one(theta: jax.Array) -> jax.Array:
        metrics = _rollout_map_metrics(
            theta,
            map_key,
            tables,
            config,
            rules,
            batch_size=batch_size,
            horizon=horizon,
            param_names=param_names,
        )
        return _map_loss_jax(metrics, target, weights)

    return jax.vmap(_one)(candidates)


_JIT_EVAL_MAP = jax.jit(_eval_map_metrics_entry, static_argnums=(3, 4, 5, 6, 7))
_JIT_EVAL_POP_MAP_LOSS = jax.jit(_eval_pop_map_loss_entry, static_argnums=(3, 4, 6, 7, 8, 9))
_JIT_CMA_ASK = jax.jit(gpu_calibrate.cma_ask, static_argnames=("popsize",))
_JIT_CMA_TELL = jax.jit(gpu_calibrate.cma_tell)
_JIT_SEP_CMA_ASK = jax.jit(gpu_calibrate.sep_cma_ask, static_argnames=("popsize",))
_JIT_SEP_CMA_TELL = jax.jit(gpu_calibrate.sep_cma_tell)
_JIT_SEP_CMA_DONATED = jax.jit(_sep_cma_minimize_entry, donate_argnums=(1,), static_argnums=(0, 5, 6))
_JIT_SEP_CMA_KEPT = jax.jit(_sep_cma_minimize_entry, static_argnums=(0, 5, 6))


def _prepare_target_arrays(stats: EngineMapStats) -> _MapTargetArrays:
    dur = jnp.asarray(stats.durations_s, dtype=jnp.float32) if stats.durations_s else None
    dur_scale = float(np.mean(stats.durations_s)) if stats.durations_s else 1.0
    surv = jnp.asarray(stats.attacker_survival, dtype=jnp.float32) if stats.attacker_survival else None
    kls = jnp.asarray(stats.attacker_kills, dtype=jnp.float32) if stats.attacker_kills else None
    kills_scale = float(np.mean(stats.attacker_kills)) if stats.attacker_kills else 1.0
    prog = jnp.asarray(stats.objective_progress, dtype=jnp.float32) if stats.objective_progress else None
    win = jnp.float32(stats.win_rate) if stats.win_rate is not None else None
    def_kls = jnp.asarray(stats.defender_kills, dtype=jnp.float32) if stats.defender_kills else None
    def_kls_scale = jnp.float32(max(float(np.mean(stats.defender_kills)), 1.0)) if stats.defender_kills else None
    early_att = jnp.asarray(stats.early_attacker_kills, dtype=jnp.float32) if stats.early_attacker_kills else None
    early_att_scale = (
        jnp.float32(max(float(np.mean(stats.early_attacker_kills)), 1.0)) if stats.early_attacker_kills else None
    )
    early_def = jnp.asarray(stats.early_defender_kills, dtype=jnp.float32) if stats.early_defender_kills else None
    early_def_scale = (
        jnp.float32(max(float(np.mean(stats.early_defender_kills)), 1.0)) if stats.early_defender_kills else None
    )
    contact_d = (
        jnp.asarray(stats.initial_contact_distances, dtype=jnp.float32) if stats.initial_contact_distances else None
    )
    contact_scale = (
        jnp.float32(max(float(np.mean(stats.initial_contact_distances)), 1.0))
        if stats.initial_contact_distances
        else None
    )
    spread_d = (
        jnp.asarray(stats.defender_spread_distances, dtype=jnp.float32) if stats.defender_spread_distances else None
    )
    spread_scale = (
        jnp.float32(max(float(np.mean(stats.defender_spread_distances)), 1.0))
        if stats.defender_spread_distances
        else None
    )
    return _MapTargetArrays(
        durations_s=dur,
        duration_scale=jnp.float32(max(dur_scale, 1.0)),
        attacker_survival=surv,
        attacker_kills=kls,
        kills_scale=jnp.float32(max(kills_scale, 1.0)),
        objective_progress=prog,
        win_rate=win,
        defender_kills=def_kls,
        defender_kills_scale=def_kls_scale,
        early_attacker_kills=early_att,
        early_attacker_kills_scale=early_att_scale,
        early_defender_kills=early_def,
        early_defender_kills_scale=early_def_scale,
        initial_contact_distances=contact_d,
        initial_contact_scale=contact_scale,
        defender_spread_distances=spread_d,
        defender_spread_scale=spread_scale,
    )


def _map_loss_jax(sim: SimMapMetrics, target: _MapTargetArrays, weights: LossWeights) -> jax.Array:
    """Compute dimensionless weighted Wasserstein-1 + win-rate loss for one map."""
    total = jnp.float32(0.0)
    weight_sum = 0.0
    if target.durations_s is not None and weights.duration > 0.0:
        emd_d = gpu_calibrate.wasserstein_1d_samples(sim.durations_s, target.durations_s) / target.duration_scale
        total = total + jnp.float32(weights.duration) * emd_d
        weight_sum += weights.duration
    if target.attacker_survival is not None and weights.survival > 0.0:
        emd_s = gpu_calibrate.wasserstein_1d_samples(sim.attacker_survival, target.attacker_survival)
        total = total + jnp.float32(weights.survival) * emd_s
        weight_sum += weights.survival
    if target.attacker_kills is not None and weights.kills > 0.0:
        emd_k = gpu_calibrate.wasserstein_1d_samples(sim.attacker_kills, target.attacker_kills) / target.kills_scale
        total = total + jnp.float32(weights.kills) * emd_k
        weight_sum += weights.kills
    if target.objective_progress is not None and weights.objective_progress > 0.0:
        emd_p = gpu_calibrate.wasserstein_1d_samples(sim.objective_progress, target.objective_progress)
        total = total + jnp.float32(weights.objective_progress) * emd_p
        weight_sum += weights.objective_progress
    if target.win_rate is not None and weights.win_rate > 0.0:
        err_w = jnp.abs(sim.win_rate - target.win_rate)
        total = total + jnp.float32(weights.win_rate) * err_w
        weight_sum += weights.win_rate
    if target.defender_kills is not None and target.defender_kills_scale is not None and weights.defender_kills > 0.0:
        emd_dk = (
            gpu_calibrate.wasserstein_1d_samples(sim.defender_kills, target.defender_kills)
            / target.defender_kills_scale
        )
        total = total + jnp.float32(weights.defender_kills) * emd_dk
        weight_sum += weights.defender_kills
    if (
        target.early_attacker_kills is not None
        and target.early_attacker_kills_scale is not None
        and weights.early_attacker_kills > 0.0
    ):
        emd_eak = (
            gpu_calibrate.wasserstein_1d_samples(sim.early_attacker_kills, target.early_attacker_kills)
            / target.early_attacker_kills_scale
        )
        total = total + jnp.float32(weights.early_attacker_kills) * emd_eak
        weight_sum += weights.early_attacker_kills
    if (
        target.early_defender_kills is not None
        and target.early_defender_kills_scale is not None
        and weights.early_defender_kills > 0.0
    ):
        emd_edk = (
            gpu_calibrate.wasserstein_1d_samples(sim.early_defender_kills, target.early_defender_kills)
            / target.early_defender_kills_scale
        )
        total = total + jnp.float32(weights.early_defender_kills) * emd_edk
        weight_sum += weights.early_defender_kills
    if (
        target.initial_contact_distances is not None
        and target.initial_contact_scale is not None
        and weights.initial_contact_distance > 0.0
    ):
        emd_ic = (
            gpu_calibrate.wasserstein_1d_samples(sim.initial_contact_distances, target.initial_contact_distances)
            / target.initial_contact_scale
        )
        total = total + jnp.float32(weights.initial_contact_distance) * emd_ic
        weight_sum += weights.initial_contact_distance
    if (
        target.defender_spread_distances is not None
        and target.defender_spread_scale is not None
        and weights.defender_spread_distance > 0.0
    ):
        emd_ds = (
            gpu_calibrate.wasserstein_1d_samples(sim.defender_spread_distances, target.defender_spread_distances)
            / target.defender_spread_scale
        )
        total = total + jnp.float32(weights.defender_spread_distance) * emd_ds
        weight_sum += weights.defender_spread_distance
    if weight_sum <= 0.0:
        return jnp.float32(0.0)
    return (total / jnp.float32(weight_sum)).astype(jnp.float32)


def _emd_1d_optional(sim_vals: jax.Array, eng_vals: tuple[float, ...]) -> float | None:
    if not eng_vals or sim_vals.size == 0:
        return None
    val = gpu_calibrate.wasserstein_1d_samples(sim_vals, jnp.asarray(eng_vals, dtype=jnp.float32))
    out = float(val)
    return out if math.isfinite(out) else None


def compute_kendall_tau(
    sim_values: Sequence[float | None],
    engine_values: Sequence[float | None],
) -> float | None:
    """Compute Kendall tau-b ranking agreement over paired finite map metrics."""
    paired_a: list[float] = []
    paired_b: list[float] = []
    for a, b in zip(sim_values, engine_values, strict=True):
        if a is None or b is None:
            continue
        if math.isfinite(a) and math.isfinite(b):
            paired_a.append(a)
            paired_b.append(b)
    if len(paired_a) < 2:
        return None
    stat = float(kendalltau(paired_a, paired_b, variant="b").statistic)
    return None if math.isnan(stat) else stat


def _split_map_names(
    all_names: Sequence[str],
    *,
    fit_maps: Sequence[str] | None,
    held_out_maps: Sequence[str] | None,
    held_out_count: int | None,
    split_seed: int,
) -> tuple[list[str], list[str]]:
    available = set(all_names)
    if fit_maps is not None or held_out_maps is not None:
        held_list = sorted(held_out_maps or ())
        fit_list = sorted(fit_maps) if fit_maps is not None else sorted(n for n in all_names if n not in set(held_list))
        missing = [n for n in (*fit_list, *held_list) if n not in available]
        if missing:
            raise ValueError(f"requested maps not present in both cache and engine dataset: {missing}")
        overlap = set(fit_list) & set(held_list)
        if overlap:
            raise ValueError(f"fit_maps and held_out_maps must be disjoint, overlap: {sorted(overlap)}")
        if not fit_list:
            raise ValueError("fit_maps must contain at least one map")
        return fit_list, held_list

    ordered = sorted(all_names)
    if len(ordered) == 1:
        return ordered, []
    count = max(1, len(ordered) // 3) if held_out_count is None else max(0, min(int(held_out_count), len(ordered) - 1))
    rng = np.random.default_rng(split_seed)
    perm = [str(n) for n in rng.permutation(ordered)]
    return sorted(perm[count:]), sorted(perm[:count])


def _evaluate_single_map_row(
    theta: jax.Array,
    map_key: jax.Array,
    source: MapSpecSource,
    stats: EngineMapStats,
    target: _MapTargetArrays,
    *,
    batch_size: int,
    horizon: int,
    weights: LossWeights,
    param_names: tuple[str, ...] = _DEFAULT_PARAM_NAMES,
) -> tuple[dict[str, float | None], bool]:
    spec, owned = _resolve_map_spec(source)
    metrics = _JIT_EVAL_MAP(theta, map_key, spec.tables, spec.config, spec.rules, batch_size, horizon, param_names)
    loss_val = float(_map_loss_jax(metrics, target, weights))

    s_dur_m = float(jnp.mean(metrics.durations_s))
    e_dur_m = float(np.mean(stats.durations_s)) if stats.durations_s else None
    s_surv_m = float(jnp.mean(metrics.attacker_survival))
    e_surv_m = float(np.mean(stats.attacker_survival)) if stats.attacker_survival else None
    s_kills_m = float(jnp.mean(metrics.attacker_kills))
    e_kills_m = float(np.mean(stats.attacker_kills)) if stats.attacker_kills else None
    s_prog_m = float(jnp.mean(metrics.objective_progress))
    e_prog_m = float(np.mean(stats.objective_progress)) if stats.objective_progress else None
    s_win_m = float(metrics.win_rate)
    e_win_m = stats.win_rate

    s_def_kills_m = float(jnp.mean(metrics.defender_kills))
    e_def_kills_m = float(np.mean(stats.defender_kills)) if stats.defender_kills else None
    s_early_att_m = float(jnp.mean(metrics.early_attacker_kills))
    e_early_att_m = float(np.mean(stats.early_attacker_kills)) if stats.early_attacker_kills else None
    s_early_def_m = float(jnp.mean(metrics.early_defender_kills))
    e_early_def_m = float(np.mean(stats.early_defender_kills)) if stats.early_defender_kills else None
    s_contact_m = float(jnp.mean(metrics.initial_contact_distances))
    e_contact_m = float(np.mean(stats.initial_contact_distances)) if stats.initial_contact_distances else None
    s_spread_m = float(jnp.mean(metrics.defender_spread_distances))
    e_spread_m = float(np.mean(stats.defender_spread_distances)) if stats.defender_spread_distances else None

    row: dict[str, float | None] = {
        "loss": loss_val,
        "sim_mean_duration_s": s_dur_m,
        "engine_mean_duration_s": e_dur_m,
        "emd_duration_s": _emd_1d_optional(metrics.durations_s, stats.durations_s),
        "sim_mean_survival": s_surv_m,
        "engine_mean_survival": e_surv_m,
        "emd_survival": _emd_1d_optional(metrics.attacker_survival, stats.attacker_survival),
        "sim_mean_kills": s_kills_m,
        "engine_mean_kills": e_kills_m,
        "emd_kills": _emd_1d_optional(metrics.attacker_kills, stats.attacker_kills),
        "sim_mean_defender_kills": s_def_kills_m,
        "engine_mean_defender_kills": e_def_kills_m,
        "emd_defender_kills": _emd_1d_optional(metrics.defender_kills, stats.defender_kills),
        "sim_mean_early_attacker_kills": s_early_att_m,
        "engine_mean_early_attacker_kills": e_early_att_m,
        "emd_early_attacker_kills": _emd_1d_optional(metrics.early_attacker_kills, stats.early_attacker_kills),
        "sim_mean_early_defender_kills": s_early_def_m,
        "engine_mean_early_defender_kills": e_early_def_m,
        "emd_early_defender_kills": _emd_1d_optional(metrics.early_defender_kills, stats.early_defender_kills),
        "sim_mean_initial_contact_distance": s_contact_m,
        "engine_mean_initial_contact_distance": e_contact_m,
        "emd_initial_contact_distance": _emd_1d_optional(
            metrics.initial_contact_distances, stats.initial_contact_distances
        ),
        "sim_mean_defender_spread_distance": s_spread_m,
        "engine_mean_defender_spread_distance": e_spread_m,
        "emd_defender_spread_distance": _emd_1d_optional(
            metrics.defender_spread_distances, stats.defender_spread_distances
        ),
        "sim_mean_objective_progress": s_prog_m,
        "engine_mean_objective_progress": e_prog_m,
        "emd_objective_progress": _emd_1d_optional(metrics.objective_progress, stats.objective_progress),
        "sim_win_rate": s_win_m,
        "engine_win_rate": e_win_m,
        "win_rate_abs_err": None if e_win_m is None else abs(s_win_m - e_win_m),
    }
    del metrics, spec
    return row, owned


def _evaluate_map_report(
    theta: jax.Array,
    eval_key: jax.Array,
    names: Sequence[str],
    *,
    map_specs: Mapping[str, MapSpecSource],
    engine_stats: Mapping[str, EngineMapStats],
    targets: Mapping[str, _MapTargetArrays],
    batch_size: int,
    horizon: int,
    weights: LossWeights,
    param_names: tuple[str, ...] = _DEFAULT_PARAM_NAMES,
) -> tuple[dict[str, dict[str, float | None]], dict[str, float | None]]:
    per_map: dict[str, dict[str, float | None]] = {}
    keys = jax.random.split(eval_key, max(len(names), 1))
    sim_dur: list[float | None] = []
    eng_dur: list[float | None] = []
    sim_surv: list[float | None] = []
    eng_surv: list[float | None] = []
    sim_kills: list[float | None] = []
    eng_kills: list[float | None] = []
    sim_prog: list[float | None] = []
    eng_prog: list[float | None] = []
    sim_win: list[float | None] = []
    eng_win: list[float | None] = []

    for idx, name in enumerate(names):
        row, owned = _evaluate_single_map_row(
            theta,
            keys[idx],
            map_specs[name],
            engine_stats[name],
            targets[name],
            batch_size=batch_size,
            horizon=horizon,
            weights=weights,
            param_names=param_names,
        )
        if owned:
            jax.clear_caches()
            gc.collect()
        per_map[name] = row
        sim_dur.append(row["sim_mean_duration_s"])
        eng_dur.append(row["engine_mean_duration_s"])
        sim_surv.append(row["sim_mean_survival"])
        eng_surv.append(row["engine_mean_survival"])
        sim_kills.append(row["sim_mean_kills"])
        eng_kills.append(row["engine_mean_kills"])
        sim_prog.append(row["sim_mean_objective_progress"])
        eng_prog.append(row["engine_mean_objective_progress"])
        sim_win.append(row["sim_win_rate"])
        eng_win.append(row["engine_win_rate"])

    tau_summary: dict[str, float | None] = {
        "duration_s": compute_kendall_tau(sim_dur, eng_dur),
        "attacker_survival": compute_kendall_tau(sim_surv, eng_surv),
        "attacker_kills": compute_kendall_tau(sim_kills, eng_kills),
        "objective_progress": compute_kendall_tau(sim_prog, eng_prog),
        "win_rate": compute_kendall_tau(sim_win, eng_win),
    }
    return per_map, tau_summary


def _eval_population_chunk(
    candidates: jax.Array,
    *,
    chunk_indices: Sequence[int],
    fit_names: Sequence[str],
    map_specs: Mapping[str, MapSpecSource],
    targets: Mapping[str, _MapTargetArrays],
    map_keys: Sequence[jax.Array],
    batch_size: int,
    horizon: int,
    weights: LossWeights,
    param_names: tuple[str, ...] = _DEFAULT_PARAM_NAMES,
) -> tuple[list[jax.Array], bool]:
    loaded: list[tuple[int, MapSpec]] = []
    any_owned = False
    for m_idx in chunk_indices:
        spec, owned = _resolve_map_spec(map_specs[fit_names[m_idx]])
        any_owned = any_owned or owned
        loaded.append((m_idx, spec))
    chunk_losses: list[jax.Array] = []
    for m_idx, spec in loaded:
        raw_losses = _JIT_EVAL_POP_MAP_LOSS(
            candidates,
            map_keys[m_idx],
            spec.tables,
            spec.config,
            spec.rules,
            targets[fit_names[m_idx]],
            batch_size,
            horizon,
            weights,
            param_names,
        )
        chunk_losses.append(jnp.asarray(np.asarray(jax.device_get(raw_losses), dtype=np.float32), dtype=jnp.float32))
    loaded.clear()
    return chunk_losses, any_owned


def _run_optimizer_chunked(
    fit_names: Sequence[str],
    map_specs: Mapping[str, MapSpecSource],
    targets: Mapping[str, _MapTargetArrays],
    map_keys: Sequence[jax.Array],
    bounds: gpu_calibrate.BoundSpec,
    *,
    optimizer: OptimizerKind,
    key: jax.Array,
    generations: int,
    lam: int,
    sigma0: float,
    batch_size: int,
    horizon: int,
    weights: LossWeights,
    chunk_size: int,
    param_names: tuple[str, ...] = _DEFAULT_PARAM_NAMES,
) -> tuple[jax.Array, float]:
    """Run CMA-ES / Sep-CMA-ES while keeping at most ``chunk_size`` fit maps loaded at once."""
    chunks = [
        list(range(start, min(start + chunk_size, len(fit_names)))) for start in range(0, len(fit_names), chunk_size)
    ]
    rotating = len(chunks) > 1

    def _eval_candidates(candidates: jax.Array) -> jax.Array:
        per_map_losses: list[jax.Array] = []
        for chunk_indices in chunks:
            chunk_losses, any_owned = _eval_population_chunk(
                candidates,
                chunk_indices=chunk_indices,
                fit_names=fit_names,
                map_specs=map_specs,
                targets=targets,
                map_keys=map_keys,
                batch_size=batch_size,
                horizon=horizon,
                weights=weights,
                param_names=param_names,
            )
            per_map_losses.extend(chunk_losses)
            if rotating:
                jax.clear_caches()
            if rotating or any_owned:
                gc.collect()
        return jnp.mean(jnp.stack(per_map_losses, axis=0), axis=0)

    k = key
    if optimizer == "cma":
        cma_state = gpu_calibrate.init_cma(bounds.low, bounds.high, popsize=lam, sigma0=sigma0)
        for _ in range(generations):
            k, k_ask = jax.random.split(k)
            candidates = _JIT_CMA_ASK(k_ask, cma_state, bounds.low, bounds.high, popsize=lam)
            losses = _eval_candidates(candidates)
            cma_state = _JIT_CMA_TELL(cma_state, candidates, losses, bounds.low, bounds.high)
        return cma_state.best_x, float(cma_state.best_loss)
    if optimizer == "sep_cma":
        sep_state = gpu_calibrate.init_sep_cma(bounds.low, bounds.high, popsize=lam, sigma0=sigma0)
        for _ in range(generations):
            k, k_ask = jax.random.split(k)
            candidates = _JIT_SEP_CMA_ASK(k_ask, sep_state, bounds.low, bounds.high, popsize=lam)
            losses = _eval_candidates(candidates)
            sep_state = _JIT_SEP_CMA_TELL(sep_state, candidates, losses, bounds.low, bounds.high)
        return sep_state.best_x, float(sep_state.best_loss)
    raise ValueError(f"unsupported optimizer {optimizer!r}; expected 'cma' or 'sep_cma'")


def _run_optimizer(
    loss_fn: Callable[[jax.Array], jax.Array],
    bounds: gpu_calibrate.BoundSpec,
    *,
    optimizer: OptimizerKind,
    key: jax.Array,
    generations: int,
    lam: int,
    sigma0: float,
    donate_state: bool,
) -> tuple[jax.Array, float]:
    if optimizer == "cma":
        final_cma = gpu_calibrate.minimize_batched(
            loss_fn,
            bounds.low,
            bounds.high,
            key=key,
            generations=generations,
            popsize=lam,
            sigma0=sigma0,
            donate_state=donate_state,
        )
        return final_cma.best_x, float(final_cma.best_loss)
    if optimizer == "sep_cma":
        state0 = gpu_calibrate.init_sep_cma(bounds.low, bounds.high, popsize=lam, sigma0=sigma0)
        compiled = _JIT_SEP_CMA_DONATED if donate_state else _JIT_SEP_CMA_KEPT
        final_sep = compiled(loss_fn, state0, key, bounds.low, bounds.high, generations, lam)
        return final_sep.best_x, float(final_sep.best_loss)
    raise ValueError(f"unsupported optimizer {optimizer!r}; expected 'cma' or 'sep_cma'")


def _fit_and_eval_single_chunk(
    fit_names: Sequence[str],
    map_specs: Mapping[str, MapSpecSource],
    engine_stats: Mapping[str, EngineMapStats],
    targets: Mapping[str, _MapTargetArrays],
    *,
    init_theta: jax.Array,
    bounds: gpu_calibrate.BoundSpec,
    k_opt: jax.Array,
    k_eval_init: jax.Array,
    k_eval_fit: jax.Array,
    map_keys: Sequence[jax.Array],
    optimizer: OptimizerKind,
    generations: int,
    lam: int,
    sigma0: float,
    batch_size: int,
    horizon: int,
    weights: LossWeights,
    donate_state: bool,
    param_names: tuple[str, ...] = _DEFAULT_PARAM_NAMES,
) -> tuple[float, jax.Array, float, dict[str, dict[str, float | None]], dict[str, float | None], bool]:
    loaded_fit: dict[str, MapSpec] = {}
    any_fit_owned = False
    for name in fit_names:
        spec, owned = _resolve_map_spec(map_specs[name])
        any_fit_owned = any_fit_owned or owned
        loaded_fit[name] = spec
        del spec
    fit_specs_tuple = tuple(loaded_fit[n] for n in fit_names)
    fit_targets_tuple = tuple(targets[n] for n in fit_names)

    def _fit_loss(theta: jax.Array) -> jax.Array:
        per_map_losses = [
            _map_loss_jax(
                _rollout_map_metrics(
                    theta,
                    mk,
                    spec.tables,
                    spec.config,
                    spec.rules,
                    batch_size=batch_size,
                    horizon=horizon,
                    param_names=param_names,
                ),
                tgt,
                weights,
            )
            for spec, tgt, mk in zip(fit_specs_tuple, fit_targets_tuple, map_keys, strict=True)
        ]
        return jnp.mean(jnp.stack(per_map_losses))

    init_per_map, _ = _evaluate_map_report(
        init_theta,
        k_eval_init,
        fit_names,
        map_specs=loaded_fit,
        engine_stats=engine_stats,
        targets=targets,
        batch_size=batch_size,
        horizon=horizon,
        weights=weights,
        param_names=param_names,
    )
    initial_loss = float(np.mean([row["loss"] for row in init_per_map.values() if row["loss"] is not None]))

    best_x, best_loss_raw = _run_optimizer(
        _fit_loss,
        bounds,
        optimizer=optimizer,
        key=k_opt,
        generations=generations,
        lam=lam,
        sigma0=sigma0,
        donate_state=donate_state,
    )
    fit_per_map, fit_tau = _evaluate_map_report(
        best_x,
        k_eval_fit,
        fit_names,
        map_specs=loaded_fit,
        engine_stats=engine_stats,
        targets=targets,
        batch_size=batch_size,
        horizon=horizon,
        weights=weights,
        param_names=param_names,
    )
    loaded_fit.clear()
    return initial_loss, best_x, best_loss_raw, fit_per_map, fit_tau, any_fit_owned


def _fit_and_eval_chunked(
    fit_names: Sequence[str],
    map_specs: Mapping[str, MapSpecSource],
    engine_stats: Mapping[str, EngineMapStats],
    targets: Mapping[str, _MapTargetArrays],
    *,
    init_theta: jax.Array,
    bounds: gpu_calibrate.BoundSpec,
    k_opt: jax.Array,
    k_eval_init: jax.Array,
    k_eval_fit: jax.Array,
    map_keys: Sequence[jax.Array],
    optimizer: OptimizerKind,
    generations: int,
    lam: int,
    sigma0: float,
    batch_size: int,
    horizon: int,
    weights: LossWeights,
    chunk_size: int,
    param_names: tuple[str, ...] = _DEFAULT_PARAM_NAMES,
) -> tuple[float, jax.Array, float, dict[str, dict[str, float | None]], dict[str, float | None]]:
    init_per_map, _ = _evaluate_map_report(
        init_theta,
        k_eval_init,
        fit_names,
        map_specs=map_specs,
        engine_stats=engine_stats,
        targets=targets,
        batch_size=batch_size,
        horizon=horizon,
        weights=weights,
        param_names=param_names,
    )
    initial_loss = float(np.mean([row["loss"] for row in init_per_map.values() if row["loss"] is not None]))
    best_x, best_loss_raw = _run_optimizer_chunked(
        fit_names,
        map_specs,
        targets,
        map_keys,
        bounds,
        optimizer=optimizer,
        key=k_opt,
        generations=generations,
        lam=lam,
        sigma0=sigma0,
        batch_size=batch_size,
        horizon=horizon,
        weights=weights,
        chunk_size=chunk_size,
        param_names=param_names,
    )
    fit_per_map, fit_tau = _evaluate_map_report(
        best_x,
        k_eval_fit,
        fit_names,
        map_specs=map_specs,
        engine_stats=engine_stats,
        targets=targets,
        batch_size=batch_size,
        horizon=horizon,
        weights=weights,
        param_names=param_names,
    )
    return initial_loss, best_x, best_loss_raw, fit_per_map, fit_tau


def _validate_calibrate_args(
    *,
    generations: int,
    batch_size: int,
    horizon: int,
    fit_maps_at_once: int | None,
    param_specs: Sequence[CalibrationParamSpec],
) -> None:
    if generations < 0:
        raise ValueError(f"generations must be non-negative, got {generations}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if fit_maps_at_once is not None and fit_maps_at_once < 1:
        raise ValueError(f"fit_maps_at_once must be >= 1, got {fit_maps_at_once}")
    if not param_specs:
        raise ValueError("param_specs must be non-empty")
    names = [p.name for p in param_specs]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate calibration parameter names: {names}")
    unknown = [n for n in names if n not in _SUPPORTED_PARAM_NAMES]
    if unknown:
        raise ValueError(f"unsupported calibration parameter names: {unknown}")


def calibrate_maps_gpu(
    map_specs: Mapping[str, MapSpecSource],
    engine_stats: Mapping[str, EngineMapStats],
    *,
    fit_maps: Sequence[str] | None = None,
    held_out_maps: Sequence[str] | None = None,
    held_out_count: int | None = None,
    split_seed: int = 0,
    param_specs: Sequence[CalibrationParamSpec] = DEFAULT_PARAM_SPECS,
    weights: LossWeights = DEFAULT_LOSS_WEIGHTS,
    optimizer: OptimizerKind = "cma",
    generations: int = 8,
    popsize: int | None = None,
    sigma0: float = 0.3,
    batch_size: int = 8,
    horizon: int = 300,
    seed: int = 0,
    donate_state: bool = False,
    fit_maps_at_once: int | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Fit combat and scripted-policy scalars on GPU across multiple real ``MapSpec``s.

    Accepts either pre-loaded :class:`MapSpec` instances or lazy ``Path`` / loader callables.
    When ``fit_maps_at_once`` is smaller than the number of fit maps (or defaults to 1 for lazy
    sources), loads at most ``fit_maps_at_once`` maps at a time and clears JAX caches and Python
    garbage when rotating maps. When all fit maps fit in one chunk, executes the entire CMA-ES /
    separable CMA-ES loop inside a single ``jax.jit`` + ``jax.lax.scan`` with zero host syncs.
    """
    _validate_calibrate_args(
        generations=generations,
        batch_size=batch_size,
        horizon=horizon,
        fit_maps_at_once=fit_maps_at_once,
        param_specs=param_specs,
    )

    common = sorted(set(map_specs) & set(engine_stats))
    if not common:
        raise ValueError("no overlapping maps between map_specs and engine_stats")
    fit_names, held_names = _split_map_names(
        common,
        fit_maps=fit_maps,
        held_out_maps=held_out_maps,
        held_out_count=held_out_count,
        split_seed=split_seed,
    )

    t0 = time.perf_counter()
    param_names = tuple(spec.name for spec in param_specs)
    targets = {name: _prepare_target_arrays(engine_stats[name]) for name in (*fit_names, *held_names)}

    low = jnp.asarray([p.low for p in param_specs], dtype=jnp.float32)
    high = jnp.asarray([p.high for p in param_specs], dtype=jnp.float32)
    bounds = gpu_calibrate.BoundSpec.from_arrays(low, high)
    lam = gpu_calibrate.default_popsize(bounds.dim) if popsize is None else int(popsize)
    if lam < 2:
        raise ValueError(f"popsize must be at least 2, got {lam}")

    root_key = jax.random.key(seed)
    k_opt, k_eval_init, k_eval_fit, k_eval_held = jax.random.split(root_key, 4)
    map_keys = tuple(jax.random.split(k_eval_init, len(fit_names)))

    any_lazy = any(_is_lazy_source(map_specs[n]) for n in (*fit_names, *held_names))
    if fit_maps_at_once is not None:
        effective_chunk = min(int(fit_maps_at_once), len(fit_names))
    else:
        effective_chunk = 1 if any_lazy else len(fit_names)

    init_theta = bounds.from_unit(jnp.full((bounds.dim,), 0.5, dtype=jnp.float32))
    if effective_chunk >= len(fit_names):
        initial_loss, best_x, best_loss_raw, fit_per_map, fit_tau, any_fit_owned = _fit_and_eval_single_chunk(
            fit_names,
            map_specs,
            engine_stats,
            targets,
            init_theta=init_theta,
            bounds=bounds,
            k_opt=k_opt,
            k_eval_init=k_eval_init,
            k_eval_fit=k_eval_fit,
            map_keys=map_keys,
            optimizer=optimizer,
            generations=generations,
            lam=lam,
            sigma0=sigma0,
            batch_size=batch_size,
            horizon=horizon,
            weights=weights,
            donate_state=donate_state,
            param_names=param_names,
        )
        if any_fit_owned:
            jax.clear_caches()
            gc.collect()
    else:
        initial_loss, best_x, best_loss_raw, fit_per_map, fit_tau = _fit_and_eval_chunked(
            fit_names,
            map_specs,
            engine_stats,
            targets,
            init_theta=init_theta,
            bounds=bounds,
            k_opt=k_opt,
            k_eval_init=k_eval_init,
            k_eval_fit=k_eval_fit,
            map_keys=map_keys,
            optimizer=optimizer,
            generations=generations,
            lam=lam,
            sigma0=sigma0,
            batch_size=batch_size,
            horizon=horizon,
            weights=weights,
            chunk_size=effective_chunk,
            param_names=param_names,
        )

    best_x_np = np.asarray(jax.device_get(best_x), dtype=np.float32)
    best_loss = best_loss_raw if math.isfinite(best_loss_raw) else initial_loss

    held_per_map, held_tau = _evaluate_map_report(
        best_x,
        k_eval_held,
        held_names,
        map_specs=map_specs,
        engine_stats=engine_stats,
        targets=targets,
        batch_size=batch_size,
        horizon=horizon,
        weights=weights,
        param_names=param_names,
    )
    elapsed = time.perf_counter() - t0
    fitted_params_dict = {spec.name: float(best_x_np[i]) for i, spec in enumerate(param_specs)}
    fitted_policy = scripted_policy_params_from_calibration(fitted_params_dict)

    report: dict[str, Any] = {
        "fit": {
            "optimizer": optimizer,
            "generations": int(generations),
            "popsize": int(lam),
            "sigma0": float(sigma0),
            "seed": int(seed),
            "batch_size": int(batch_size),
            "horizon": int(horizon),
            "initial_loss": initial_loss,
            "best_loss": best_loss,
            "params": fitted_params_dict,
            "bounds": {spec.name: [spec.low, spec.high] for spec in param_specs},
        },
        "scripted_policy_params": _serialize_scripted_policy_params(fitted_policy),
        "fit_maps": fit_names,
        "held_out_maps": held_names,
        "kendall_tau": held_tau,
        "fit_kendall_tau": fit_tau,
        "per_map": {
            "fit": fit_per_map,
            "held_out": held_per_map,
        },
        "elapsed_seconds": float(elapsed),
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def calibrate_scripted_defenders_from_parquet(
    map_specs: Mapping[str, MapSpecSource],
    trace_root: Path,
    *,
    map_names: Sequence[str] | None = None,
    attacking_team: int | None = None,
    fit_maps: Sequence[str] | None = None,
    held_out_maps: Sequence[str] | None = None,
    held_out_count: int | None = None,
    split_seed: int = 0,
    param_specs: Sequence[CalibrationParamSpec] = SCRIPTED_DEFENDER_PARAM_SPECS,
    weights: LossWeights = DEFAULT_LOSS_WEIGHTS,
    optimizer: OptimizerKind = "sep_cma",
    generations: int = 8,
    popsize: int | None = None,
    sigma0: float = 0.3,
    batch_size: int = 8,
    horizon: int = 300,
    seed: int = 0,
    donate_state: bool = False,
    fit_maps_at_once: int | None = None,
    out_path: Path | None = None,
) -> tuple[ScriptedPolicyParams, dict[str, Any]]:
    """Fit scripted defender :class:`ScriptedPolicyParams` directly from ingested Parquet traces."""
    all_targets = load_parquet_trace_distributions(trace_root, attacking_team=attacking_team)
    if map_names is not None:
        selected = set(map_names)
        targets = {name: stats for name, stats in all_targets.items() if name in selected}
    else:
        targets = all_targets
    if not targets:
        raise FileNotFoundError(f"no usable parquet traces found under {trace_root}")

    report = calibrate_maps_gpu(
        map_specs,
        targets,
        fit_maps=fit_maps,
        held_out_maps=held_out_maps,
        held_out_count=held_out_count,
        split_seed=split_seed,
        param_specs=param_specs,
        weights=weights,
        optimizer=optimizer,
        generations=generations,
        popsize=popsize,
        sigma0=sigma0,
        batch_size=batch_size,
        horizon=horizon,
        seed=seed,
        donate_state=donate_state,
        fit_maps_at_once=fit_maps_at_once,
        out_path=out_path,
    )
    fitted_policy = scripted_policy_params_from_calibration(report)
    return fitted_policy, report


def _parse_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return items or None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mapgen.sim.core.calibrator",
        description="Pure-GPU multi-map calibrator over core MapSpec and scripted policy.",
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--engine-dir",
        type=Path,
        default=None,
        help="Directory containing <map>/<run>/summary.json",
    )
    source_group.add_argument(
        "--parquet-dir",
        type=Path,
        default=None,
        help="Directory containing ingested v2 Parquet round trace triplets",
    )
    parser.add_argument("--sim-cache", type=Path, required=True, help="Directory containing pre-exported *.simmap.json")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON report path")
    parser.add_argument(
        "--param-profile",
        choices=("default", "defender"),
        default="default",
        help="Parameter space to optimize: default combat+policy or scripted defender profile",
    )
    parser.add_argument(
        "--attacking-team",
        type=int,
        default=None,
        help="Explicit attacking team id override for Parquet traces (default: infer from human team)",
    )
    parser.add_argument("--fit-maps", type=str, default=None, help="Comma-separated map names to fit on")
    parser.add_argument("--held-out-maps", type=str, default=None, help="Comma-separated map names to hold out")
    parser.add_argument("--held-out-count", type=int, default=None, help="Held-out map count when using random split")
    parser.add_argument("--split-seed", type=int, default=0, help="Random seed for train/held-out split")
    parser.add_argument("--optimizer", choices=("cma", "sep_cma"), default="cma", help="GPU CMA-ES variant")
    parser.add_argument("--generations", type=int, default=16, help="Number of optimizer generations")
    parser.add_argument("--popsize", type=int, default=None, help="Population size per generation")
    parser.add_argument("--sigma0", type=float, default=0.3, help="Initial normalized step size")
    parser.add_argument("--batch-size", type=int, default=16, help="Parallel rollout lanes per map")
    parser.add_argument("--horizon", type=int, default=600, help="Rollout length in simulator ticks")
    parser.add_argument("--num-agents", type=int, default=12, help="Agent pool capacity per map (default 6v6)")
    parser.add_argument("--num-rays", type=int, default=DEFAULT_RAYS, help="SDF ray ring capacity per agent")
    parser.add_argument(
        "--fit-maps-at-once",
        type=int,
        default=None,
        help="Maximum fit maps resident in memory at once",
    )
    parser.add_argument("--seed", type=int, default=0, help="PRNG seed for rollouts and optimization")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for pure-GPU multi-map calibration."""
    args = _build_parser().parse_args(argv)
    fit_maps = _parse_csv(args.fit_maps)
    held_maps = _parse_csv(args.held_out_maps)
    selected_maps = sorted(set(fit_maps) | set(held_maps)) if (fit_maps and held_maps) else None

    map_paths = discover_map_paths_from_cache(args.sim_cache, selected_maps)
    num_stages_by_map = read_cache_num_stages(map_paths)
    map_loaders = make_map_spec_loaders_from_cache(
        args.sim_cache,
        list(map_paths),
        num_agents=args.num_agents,
        num_rays=args.num_rays,
    )
    if args.parquet_dir is not None:
        engine_stats = load_parquet_trace_distributions(
            args.parquet_dir,
            attacking_team=args.attacking_team,
        )
    else:
        assert args.engine_dir is not None
        engine_stats = load_engine_dataset(
            args.engine_dir,
            list(map_paths),
            num_stages_by_map=num_stages_by_map,
        )

    param_specs = SCRIPTED_DEFENDER_PARAM_SPECS if args.param_profile == "defender" else DEFAULT_PARAM_SPECS
    report = calibrate_maps_gpu(
        map_loaders,
        engine_stats,
        fit_maps=fit_maps,
        held_out_maps=held_maps,
        held_out_count=args.held_out_count,
        split_seed=args.split_seed,
        param_specs=param_specs,
        optimizer=args.optimizer,
        generations=args.generations,
        popsize=args.popsize,
        sigma0=args.sigma0,
        batch_size=args.batch_size,
        horizon=args.horizon,
        seed=args.seed,
        fit_maps_at_once=args.fit_maps_at_once,
        out_path=args.out,
    )
    print(
        f"calibrated {len(report['fit_maps'])} fit / {len(report['held_out_maps'])} held-out maps "
        f"in {report['elapsed_seconds']:.2f}s | loss {report['fit']['initial_loss']:.4f} -> "
        f"{report['fit']['best_loss']:.4f} | out={args.out}"
    )
    return 0


__all__ = [
    "DEFAULT_PARAM_SPECS",
    "SCRIPTED_DEFENDER_PARAM_SPECS",
    "CalibrationParamSpec",
    "DefenderEngagementSummary",
    "EngineMapStats",
    "LossWeights",
    "MapSpecLoader",
    "MapSpecSource",
    "OptimizerKind",
    "SimMapMetrics",
    "calibrate_maps_gpu",
    "calibrate_scripted_defenders_from_parquet",
    "compute_kendall_tau",
    "discover_map_paths_from_cache",
    "load_engine_dataset",
    "load_engine_map_stats",
    "load_map_spec_from_path",
    "load_map_specs_from_cache",
    "load_parquet_trace_distributions",
    "load_parquet_trace_map_stats",
    "main",
    "make_map_spec_loaders_from_cache",
    "read_cache_num_stages",
    "scripted_policy_params_from_calibration",
    "summarize_defender_engagement_from_parquet",
]


if __name__ == "__main__":
    raise SystemExit(main())
