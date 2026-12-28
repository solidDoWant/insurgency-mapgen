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


@dataclass(frozen=True, slots=True)
class LossWeights:
    """Non-negative per-metric weights for the multi-map calibration objective."""

    duration: float = 1.0
    survival: float = 1.0
    kills: float = 0.5
    objective_progress: float = 1.0
    win_rate: float = 1.0


DEFAULT_LOSS_WEIGHTS: Final = LossWeights()


@dataclass(frozen=True, slots=True)
class EngineMapStats:
    """Empirical round-level distributions parsed from engine summaries and telemetry."""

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


class _MapTargetArrays(NamedTuple):
    """Pre-uploaded device target arrays and scale normalizers for one map."""

    durations_s: jax.Array | None
    duration_scale: jax.Array
    attacker_survival: jax.Array | None
    attacker_kills: jax.Array | None
    kills_scale: jax.Array
    objective_progress: jax.Array | None
    win_rate: jax.Array | None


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
        "durations",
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
        self.progress: list[float] = []
        self.wins: list[float] = []
        self.attacker_counts: list[int] = []
        self.defender_counts: list[int] = []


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


def _scan_parquet_round_events(
    events: pa.Table,
    player_meta: Mapping[str, tuple[bool, int]],
    eff_att_team: int,
) -> tuple[float | None, float | None, str | None, float | None, int, set[int]]:
    """Scan minimal event columns for timing, attacker kills, completed stages, and outcome."""
    round_start_t: float | None = None
    round_end_t: float | None = None
    round_end_reason: str | None = None
    max_event_t: float | None = None
    att_kills = 0
    completed_stages: set[int] = set()

    for t_raw, ev_type, att_pid, vic_pid, stage_val, reason in zip(
        events.column("t").to_pylist(),
        events.column("type").to_pylist(),
        events.column("attacker").to_pylist(),
        events.column("victim").to_pylist(),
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
            ev_type == "kill"
            and isinstance(att_pid, str)
            and isinstance(vic_pid, str)
            and att_pid in player_meta
            and vic_pid in player_meta
            and player_meta[att_pid][1] == eff_att_team
            and player_meta[vic_pid][1] != eff_att_team
        ):
            att_kills += 1
        elif (
            ev_type in {"capture_end", "cache_destroyed"}
            and not isinstance(stage_val, bool)
            and isinstance(stage_val, int)
        ):
            completed_stages.add(stage_val)
    return round_start_t, round_end_t, round_end_reason, max_event_t, att_kills, completed_stages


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


def _parse_parquet_round_metrics(
    triplet: _ParquetTriplet,
    meta: Mapping[str, Any],
    *,
    attacking_team: int | None,
) -> (
    tuple[
        float | None,
        float | None,
        float,
        float | None,
        float | None,
        int | None,
        int | None,
    ]
    | None
):
    """Extract round-level metrics from one validated Parquet triplet."""
    players_out = _read_parquet_players(triplet.players)
    if players_out is None:
        return None
    player_meta, last_life = players_out
    eff_att_team = _infer_attacking_team(player_meta, attacking_team)

    try:
        events = pq.read_table(
            triplet.events,
            columns=["t", "type", "attacker", "victim", "stage", "reason"],
        )
    except (OSError, pa.ArrowException, KeyError):
        return None

    round_start_t, round_end_t, round_end_reason, max_event_t, att_kills, completed_stages = _scan_parquet_round_events(
        events, player_meta, eff_att_team
    )

    start_ref = 0.0 if round_start_t is None else round_start_t
    meta_round_s = _as_finite_float(meta.get("round_seconds"))
    end_ref = round_end_t
    if end_ref is None and meta_round_s is not None and meta_round_s > start_ref:
        end_ref = meta_round_s
    if end_ref is None and max_event_t is not None and max_event_t > start_ref:
        end_ref = max_event_t
    duration_s = (end_ref - start_ref) if (end_ref is not None and end_ref > start_ref) else None

    spawned_attackers = [pid for pid, (_, team) in player_meta.items() if team == eff_att_team and pid in last_life]
    spawned_defenders = [pid for pid, (_, team) in player_meta.items() if team != eff_att_team and pid in last_life]
    survival = _compute_parquet_attacker_survival(spawned_attackers, last_life, end_ref)

    num_stages = _as_pos_int(meta.get("stages"))
    progress: float | None = None
    if num_stages is not None:
        progress = max(0.0, min(1.0, float(len(completed_stages)) / float(num_stages)))
    elif completed_stages:
        progress = 1.0

    win = 1.0 if round_end_reason == "capture" else (0.0 if round_end_reason in {"wipe", "time"} else None)
    att_count = len(spawned_attackers) if spawned_attackers else None
    def_count = len(spawned_defenders) if spawned_defenders else None
    return duration_s, survival, float(att_kills), progress, win, att_count, def_count


def load_parquet_trace_distributions(
    trace_root: Path,
    *,
    map_name: str | None = None,
    attacking_team: int | None = None,
) -> dict[str, EngineMapStats]:
    """Load round-level target distributions from ingested v2 Parquet traces.

    Recursively discovers ``<round>.samples.parquet`` / ``<round>.events.parquet`` /
    ``<round>.players.parquet`` triplets under ``trace_root``, reads only the minimal
    metadata and columns needed (skipping the bulk ``samples`` rows), and returns
    :class:`EngineMapStats` grouped by map name for direct use with :func:`calibrate_maps_gpu`.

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
        parsed = _parse_parquet_round_metrics(triplet, meta, attacking_team=attacking_team)
        if parsed is None:
            continue
        duration_s, survival, kills, progress, win, att_count, def_count = parsed
        acc = accumulators.setdefault(round_map, _ParquetMapAccumulator())
        acc.num_rounds += 1
        session_id = meta.get("session")
        if isinstance(session_id, str) and session_id:
            acc.sessions.add(session_id)
        if duration_s is not None:
            acc.durations.append(duration_s)
        if survival is not None:
            acc.survivals.append(survival)
        acc.kills.append(kills)
        if progress is not None:
            acc.progress.append(progress)
        if win is not None:
            acc.wins.append(win)
        if att_count is not None:
            acc.attacker_counts.append(att_count)
        if def_count is not None:
            acc.defender_counts.append(def_count)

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
        )
    return results


def load_parquet_trace_map_stats(
    trace_root: Path,
    map_name: str,
    *,
    attacking_team: int | None = None,
) -> EngineMapStats:
    """Load :class:`EngineMapStats` for a single map from ingested v2 Parquet traces."""
    dataset = load_parquet_trace_distributions(trace_root, map_name=map_name, attacking_team=attacking_team)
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


def _apply_params_to_tables(tables: SimStaticTables, theta: jax.Array) -> SimStaticTables:
    """Scale ``BallisticsTables`` combat fields from parameter vector ``theta``."""
    base_wt = (
        tables.weapon_tables if isinstance(tables.weapon_tables, BallisticsTables) else default_ballistics_tables()
    )
    dmg_scale = theta[0].astype(jnp.float32)
    spread_scale = theta[1].astype(jnp.float32)
    recoil_scale = theta[2].astype(jnp.float32)
    cadence_scale = theta[3].astype(jnp.float32)
    supp_scale = theta[4].astype(jnp.float32)
    def_dmg_scale = theta[8].astype(jnp.float32)
    def_spread_scale = theta[9].astype(jnp.float32)
    tuned_wt = base_wt._replace(
        base_damage=base_wt.base_damage * dmg_scale,
        min_damage=base_wt.min_damage * dmg_scale,
        spread_hip=base_wt.spread_hip * spread_scale,
        spread_ads=base_wt.spread_ads * spread_scale,
        spread_per_shot=base_wt.spread_per_shot * spread_scale,
        recoil_pitch_per_shot=base_wt.recoil_pitch_per_shot * recoil_scale,
        recoil_yaw_per_shot=base_wt.recoil_yaw_per_shot * recoil_scale,
        fire_interval=base_wt.fire_interval * cadence_scale,
        suppression_increment=base_wt.suppression_increment * supp_scale,
        defender_damage_scale=def_dmg_scale,
        defender_spread_scale=def_spread_scale,
    )
    return tables._replace(weapon_tables=tuned_wt)


def _apply_params_to_policy(base_params: ScriptedPolicyParams, theta: jax.Array) -> ScriptedPolicyParams:
    """Attach tunable scalar fields from ``theta`` onto :class:`ScriptedPolicyParams`."""
    return base_params._replace(
        fire_angle_deg=cast(float, theta[5].astype(jnp.float32)),
        cover_health_threshold=cast(float, theta[6].astype(jnp.float32)),
        max_yaw_step_deg=cast(float, theta[7].astype(jnp.float32)),
    )


def _rollout_map_metrics(
    theta: jax.Array,
    key: jax.Array,
    tables: SimStaticTables,
    config: SimConfig,
    rules: ObjectiveRules,
    *,
    batch_size: int,
    horizon: int,
) -> SimMapMetrics:
    """Run a pure-JAX ``lax.scan`` rollout for one map and return per-lane distribution arrays."""
    tables_t = _apply_params_to_tables(tables, theta)
    policy_params = _apply_params_to_policy(default_scripted_params(tables_t, rules), theta)
    k_reset, k_scan = jax.random.split(key)
    init_state, _ = sim_reset(k_reset, tables_t, config, batch_size=batch_size, rules=rules)
    init_att_kills = jnp.zeros((batch_size,), dtype=jnp.float32)

    def _scan_body(
        carry: tuple[Any, jax.Array, jax.Array],
        _: None,
    ) -> tuple[tuple[Any, jax.Array, jax.Array], None]:
        state, att_kills, k = carry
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
        )
        att_mask = next_state.agents.active_mask & (next_state.agents.team == rules.attacking_team)
        step_kills = jnp.sum(step_out.info["kills"].astype(jnp.float32) * att_mask.astype(jnp.float32), axis=-1)
        return (next_state, att_kills + step_kills, k_next), None

    (final_state, total_att_kills, _), _ = jax.lax.scan(
        _scan_body,
        (init_state, init_att_kills, k_scan),
        None,
        length=horizon,
    )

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
    )


def _eval_map_metrics_entry(  # noqa: PLR0917 - positional for jax.jit static_argnums
    theta: jax.Array,
    key: jax.Array,
    tables: SimStaticTables,
    config: SimConfig,
    rules: ObjectiveRules,
    batch_size: int,
    horizon: int,
) -> SimMapMetrics:
    return _rollout_map_metrics(theta, key, tables, config, rules, batch_size=batch_size, horizon=horizon)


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
        )
        return _map_loss_jax(metrics, target, weights)

    return jax.vmap(_one)(candidates)


_JIT_EVAL_MAP = jax.jit(_eval_map_metrics_entry, static_argnums=(3, 4, 5, 6))
_JIT_EVAL_POP_MAP_LOSS = jax.jit(_eval_pop_map_loss_entry, static_argnums=(3, 4, 6, 7, 8))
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
    return _MapTargetArrays(
        durations_s=dur,
        duration_scale=jnp.float32(max(dur_scale, 1.0)),
        attacker_survival=surv,
        attacker_kills=kls,
        kills_scale=jnp.float32(max(kills_scale, 1.0)),
        objective_progress=prog,
        win_rate=win,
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
) -> tuple[dict[str, float | None], bool]:
    spec, owned = _resolve_map_spec(source)
    metrics = _JIT_EVAL_MAP(theta, map_key, spec.tables, spec.config, spec.rules, batch_size, horizon)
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
                    theta, mk, spec.tables, spec.config, spec.rules, batch_size=batch_size, horizon=horizon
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
    if len(param_specs) != len(DEFAULT_PARAM_SPECS):
        raise ValueError(f"expected {len(DEFAULT_PARAM_SPECS)} parameter specs, got {len(param_specs)}")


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
    )
    elapsed = time.perf_counter() - t0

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
            "params": {spec.name: float(best_x_np[i]) for i, spec in enumerate(param_specs)},
            "bounds": {spec.name: [spec.low, spec.high] for spec in param_specs},
        },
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
    parser.add_argument("--engine-dir", type=Path, required=True, help="Directory containing <map>/<run>/summary.json")
    parser.add_argument("--sim-cache", type=Path, required=True, help="Directory containing pre-exported *.simmap.json")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON report path")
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
    engine_stats = load_engine_dataset(
        args.engine_dir,
        list(map_paths),
        num_stages_by_map=num_stages_by_map,
    )

    report = calibrate_maps_gpu(
        map_loaders,
        engine_stats,
        fit_maps=fit_maps,
        held_out_maps=held_maps,
        held_out_count=args.held_out_count,
        split_seed=args.split_seed,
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
    "CalibrationParamSpec",
    "DefenderEngagementSummary",
    "EngineMapStats",
    "LossWeights",
    "MapSpecLoader",
    "MapSpecSource",
    "OptimizerKind",
    "SimMapMetrics",
    "calibrate_maps_gpu",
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
    "summarize_defender_engagement_from_parquet",
]


if __name__ == "__main__":
    raise SystemExit(main())
