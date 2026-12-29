"""Unit tests for v2 Parquet trace ingestion in the core GPU calibrator."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mapgen.sim.core import (
    SCRIPTED_DEFENDER_PARAM_SPECS,
    CalibrationParamSpec,
    DefenderEngagementSummary,
    ScriptedPolicyParams,
    calibrate_maps_gpu,
    calibrate_scripted_defenders_from_parquet,
    load_parquet_trace_distributions,
    load_parquet_trace_map_stats,
    map_spec_from_simmap,
    scripted_policy_params_from_calibration,
    summarize_defender_engagement_from_parquet,
)
from mapgen.sim.core.calibrator import _build_parser, main
from mapgen.sim.core.state import TEAM_INSURGENT, TEAM_SECURITY
from mapgen.sim.map import (
    SimArea,
    SimEdge,
    SimMap,
    SimObjective,
    SimStage,
    SimZone,
    visibility_matrix,
    write_sim_map,
)
from mapgen.sim.trace import convert_trace

FIXTURE_V2 = Path(__file__).resolve().parents[1] / "fixtures" / "human_trace" / "round_v2.json.gz"

_KIT: dict[str, Any] = {
    "class": "template_rifleman_security",
    "primary": "weapon_m4a1",
    "primary_attachments": [],
    "secondary": "",
    "explosives": {},
    "armor": "",
}


def _make_sample(x: float, y: float, z: float) -> list[float | int | str]:
    return [x, y, z, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, "weapon_m4a1", 30, 100]


def _make_static_samples(start: float, end: float, rate: int, pos: tuple[float, float, float]) -> list[list[Any]]:
    n = round((end - start) * rate) + 1
    return [_make_sample(*pos) for _ in range(max(n, 1))]


def _write_trace_parquet(doc: dict[str, Any], out_prefix: Path) -> Path:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    gz_path = out_prefix.with_name(out_prefix.name + ".trace.json.gz")
    gz_path.write_bytes(gzip.compress(json.dumps(doc, sort_keys=True).encode("utf-8"), mtime=0))
    convert_trace(gz_path, out_prefix)
    gz_path.unlink()
    return out_prefix


def _base_v2_doc(
    *,
    round_id: str,
    session_id: str,
    map_name: str,
    round_seconds: float,
    stages: int,
    players: list[dict[str, Any]],
    events: list[dict[str, Any]],
    rate_hz: int = 16,
    bot_rate_hz: int = 8,
) -> dict[str, Any]:
    return {
        "schema": "human-trace",
        "version": 2,
        "round": round_id,
        "session": session_id,
        "map": map_name,
        "mode": "checkpoint",
        "started_at": "2026-01-02T03:04:05Z",
        "rate_hz": rate_hz,
        "bot_rate_hz": bot_rate_hz,
        "round_seconds": round_seconds,
        "stages": stages,
        "settings": {
            "cvars": {"mp_cp_capture_time": "30"},
            "theater": {"name": "fixture_theater", "sha256": "ab" * 32},
            "tickrate": 64,
        },
        "players": players,
        "events": events,
    }


def _tiny_simmap(name: str) -> SimMap:
    xs = (0.0, 160.0, 320.0, 480.0)
    areas = []
    for idx in range(3):
        x0, x1 = xs[idx], xs[idx + 1]
        corners = ((x0, 0.0, 0.0), (x1, 0.0, 0.0), (x1, 160.0, 0.0), (x0, 160.0, 0.0))
        areas.append(
            SimArea(
                id=10 + idx,
                center=(0.5 * (x0 + x1), 80.0, 0.0),
                attributes=0,
                corners=corners,
                place=f"{name}_{idx}",
            )
        )
    edges = (
        SimEdge(source=10, target=11, distance=160.0, seconds=1.0, kind="walk"),
        SimEdge(source=11, target=10, distance=160.0, seconds=1.0, kind="walk"),
        SimEdge(source=11, target=12, distance=160.0, seconds=1.0, kind="walk"),
        SimEdge(source=12, target=11, distance=160.0, seconds=1.0, kind="walk"),
    )
    vis = visibility_matrix([10, 11, 12], {10: [10, 11, 12], 11: [10, 11, 12], 12: [10, 11, 12]})
    stage = SimStage(
        index=0,
        objective=SimObjective(kind="capture_zone", position=areas[1].center, nav_areas=(11,)),
        attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=(areas[0].center,), nav_areas=(10,)),
        defender_spawn=SimZone(name="def", team=TEAM_INSURGENT, spawn_points=(areas[2].center,), nav_areas=(12,)),
    )
    return SimMap(
        map_name=name,
        attacking_team=TEAM_SECURITY,
        areas=tuple(areas),
        edges=edges,
        visibility=vis,
        stages=(stage,),
    )


def test_load_parquet_distributions_from_v2_fixture(tmp_path: Path) -> None:
    prefix = tmp_path / "2026" / "01" / "round_fixture"
    prefix.parent.mkdir(parents=True)
    convert_trace(FIXTURE_V2, prefix)

    dataset = load_parquet_trace_distributions(tmp_path)
    assert list(dataset) == ["fixture_checkpoint"]

    stats = dataset["fixture_checkpoint"]
    assert stats.map_name == "fixture_checkpoint"
    assert stats.num_runs == 1
    assert stats.num_rounds == 1
    assert stats.durations_s == (20.0,)
    assert stats.attacker_survival == (0.5,)
    assert stats.attacker_kills == (1.0,)
    assert stats.objective_progress == (1.0,)
    assert stats.win_rate == 1.0
    assert stats.attacker_count == 2
    assert stats.defender_count == 1

    single = load_parquet_trace_map_stats(tmp_path, "fixture_checkpoint")
    assert single == stats

    assert load_parquet_trace_distributions(tmp_path, map_name="missing_map") == {}
    with pytest.raises(FileNotFoundError, match="no usable parquet traces"):
        load_parquet_trace_map_stats(tmp_path, "missing_map")
    with pytest.raises(FileNotFoundError, match="trace directory not found"):
        load_parquet_trace_distributions(tmp_path / "does_not_exist")


def test_load_parquet_distributions_multi_map_grouping_and_metrics(tmp_path: Path) -> None:
    att1 = "1" * 32
    att2 = "2" * 32
    def1 = "3" * 32
    def2 = "4" * 32

    # Map alpha, round 1 (session s1): freeze ends at t=10, round ends at t=70 (duration 60s),
    # 1 of 2 stages captured, 1 of 2 attackers survives, 2 attacker kills, defender win (time).
    doc_alpha_1 = _base_v2_doc(
        round_id="a" * 32,
        session_id="e" * 32,
        map_name="alpha_coop",
        round_seconds=70.0,
        stages=2,
        players=[
            {
                "id": att1,
                "bot": False,
                "team": TEAM_SECURITY,
                "lives": [{"start": 0.0, "end": 40.0, "died": True, "kit": _KIT, "samples": [], "mags": []}],
            },
            {
                "id": att2,
                "bot": False,
                "team": TEAM_SECURITY,
                "lives": [{"start": 0.0, "end": 70.0, "died": False, "kit": _KIT, "samples": [], "mags": []}],
            },
            {
                "id": def1,
                "bot": True,
                "team": TEAM_INSURGENT,
                "lives": [{"start": 10.0, "end": 30.0, "died": True, "kit": _KIT, "samples": [], "mags": []}],
            },
            {
                "id": def2,
                "bot": True,
                "team": TEAM_INSURGENT,
                "lives": [{"start": 10.0, "end": 50.0, "died": True, "kit": _KIT, "samples": [], "mags": []}],
            },
        ],
        events=[
            {"t": 10.0, "type": "round_start"},
            {"t": 25.0, "type": "capture_end", "stage": 0, "attackers_alive": 2},
            {"t": 30.0, "type": "kill", "attacker": att1, "victim": def1, "weapon": "weapon_m4a1"},
            {"t": 40.0, "type": "kill", "attacker": def2, "victim": att1, "weapon": "weapon_akm"},
            {"t": 50.0, "type": "kill", "attacker": att2, "victim": def2, "weapon": "weapon_m4a1"},
            {"t": 70.0, "type": "round_end", "reason": "time"},
        ],
        rate_hz=16,
        bot_rate_hz=0,
    )
    # Map alpha, round 2 (session s2): freeze ends at t=5, ends at t=35 (duration 30s),
    # 0 of 2 stages captured, 0 of 1 attackers survive, 0 attacker kills, wipe.
    doc_alpha_2 = _base_v2_doc(
        round_id="b" * 32,
        session_id="f" * 32,
        map_name="alpha_coop",
        round_seconds=35.0,
        stages=2,
        players=[
            {
                "id": att1,
                "bot": False,
                "team": TEAM_SECURITY,
                "lives": [{"start": 0.0, "end": 35.0, "died": True, "kit": _KIT, "samples": [], "mags": []}],
            },
            {
                "id": def1,
                "bot": True,
                "team": TEAM_INSURGENT,
                "lives": [{"start": 5.0, "end": 35.0, "died": False, "kit": _KIT, "samples": [], "mags": []}],
            },
        ],
        events=[
            {"t": 5.0, "type": "round_start"},
            {"t": 35.0, "type": "kill", "attacker": def1, "victim": att1, "weapon": "weapon_akm"},
            {"t": 35.0, "type": "round_end", "reason": "wipe"},
        ],
        rate_hz=16,
        bot_rate_hz=0,
    )
    # Map beta, round 1: Insurgents attacking (explicit override test).
    doc_beta = _base_v2_doc(
        round_id="c" * 32,
        session_id="d" * 32,
        map_name="beta_coop",
        round_seconds=50.0,
        stages=1,
        players=[
            {
                "id": att1,
                "bot": False,
                "team": TEAM_INSURGENT,
                "lives": [{"start": 0.0, "end": 50.0, "died": False, "kit": _KIT, "samples": [], "mags": []}],
            },
            {
                "id": def1,
                "bot": True,
                "team": TEAM_SECURITY,
                "lives": [{"start": 0.0, "end": 20.0, "died": True, "kit": _KIT, "samples": [], "mags": []}],
            },
        ],
        events=[
            {"t": 0.0, "type": "round_start"},
            {"t": 20.0, "type": "kill", "attacker": att1, "victim": def1, "weapon": "weapon_akm"},
            {"t": 45.0, "type": "cache_destroyed", "stage": 0, "by": att1, "weapon": "weapon_c4"},
            {"t": 50.0, "type": "round_end", "reason": "capture"},
        ],
        rate_hz=16,
        bot_rate_hz=0,
    )

    _write_trace_parquet(doc_alpha_1, tmp_path / "day1" / "r1")
    _write_trace_parquet(doc_alpha_2, tmp_path / "day2" / "r2")
    _write_trace_parquet(doc_beta, tmp_path / "day2" / "r3")

    dataset = load_parquet_trace_distributions(tmp_path)
    assert sorted(dataset) == ["alpha_coop", "beta_coop"]

    alpha = dataset["alpha_coop"]
    assert alpha.num_runs == 2
    assert alpha.num_rounds == 2
    assert alpha.durations_s == (60.0, 30.0)
    assert alpha.attacker_survival == (0.5, 0.0)
    assert alpha.attacker_kills == (2.0, 0.0)
    assert alpha.objective_progress == (0.5, 0.0)
    assert alpha.win_rate == 0.0

    beta = dataset["beta_coop"]
    assert beta.num_rounds == 1
    assert beta.durations_s == (50.0,)
    assert beta.attacker_survival == (1.0,)
    assert beta.attacker_kills == (1.0,)
    assert beta.objective_progress == (1.0,)
    assert beta.win_rate == 1.0

    # Explicit attacking_team=TEAM_SECURITY flips perspective on beta_coop.
    beta_sec = load_parquet_trace_map_stats(tmp_path, "beta_coop", attacking_team=TEAM_SECURITY)
    assert beta_sec.attacker_survival == (0.0,)
    assert beta_sec.attacker_kills == (0.0,)


def test_load_parquet_skips_malformed_and_incomplete_triplets(tmp_path: Path) -> None:
    # 1. Valid triplet from fixture.
    valid_prefix = tmp_path / "good" / "valid_round"
    valid_prefix.parent.mkdir(parents=True)
    convert_trace(FIXTURE_V2, valid_prefix)

    # 2. Incomplete triplet (missing events.parquet).
    incomplete_prefix = tmp_path / "incomplete" / "missing_events"
    incomplete_prefix.parent.mkdir(parents=True)
    convert_trace(FIXTURE_V2, incomplete_prefix)
    incomplete_prefix.with_name(incomplete_prefix.name + ".events.parquet").unlink()

    # 3. Corrupt Parquet file (invalid bytes in samples.parquet).
    corrupt_prefix = tmp_path / "corrupt" / "bad_samples"
    corrupt_prefix.parent.mkdir(parents=True)
    convert_trace(FIXTURE_V2, corrupt_prefix)
    corrupt_prefix.with_name(corrupt_prefix.name + ".samples.parquet").write_bytes(b"not a parquet file")

    # 4. Parquet triplet with missing trace metadata.
    no_meta_dir = tmp_path / "nometa"
    no_meta_dir.mkdir(parents=True)
    empty_tbl = pa.table({"x": [1]})
    for suffix in (".samples.parquet", ".events.parquet", ".players.parquet"):
        pq.write_table(empty_tbl, no_meta_dir / f"round{suffix}")

    dataset = load_parquet_trace_distributions(tmp_path)
    assert list(dataset) == ["fixture_checkpoint"]
    assert dataset["fixture_checkpoint"].num_rounds == 1

    # Summary helper also skips all broken triplets without raising.
    summary = summarize_defender_engagement_from_parquet(tmp_path)
    assert summary.num_rounds == 1


def test_summarize_defender_engagement_from_parquet(tmp_path: Path) -> None:
    att = "1" * 32
    bot_def = "2" * 32

    # Round 1: bot defender has samples at (300, 400, 64), attacker at (0, 0, 64) -> distance = 500.0.
    # round_start at t=5.0, first damage at t=11.0 (first_contact = 6.0s), kill at t=12.0.
    doc1 = _base_v2_doc(
        round_id="1" * 32,
        session_id="a" * 32,
        map_name="engage_map",
        round_seconds=15.0,
        stages=1,
        rate_hz=16,
        bot_rate_hz=8,
        players=[
            {
                "id": att,
                "bot": False,
                "team": TEAM_SECURITY,
                "lives": [
                    {
                        "start": 0.0,
                        "end": 12.0,
                        "died": True,
                        "kit": _KIT,
                        "samples": _make_static_samples(0.0, 12.0, 16, (0.0, 0.0, 64.0)),
                        "mags": [],
                    }
                ],
            },
            {
                "id": bot_def,
                "bot": True,
                "team": TEAM_INSURGENT,
                "lives": [
                    {
                        "start": 0.0,
                        "end": 15.0,
                        "died": False,
                        "kit": _KIT,
                        "samples": _make_static_samples(0.0, 15.0, 8, (300.0, 400.0, 64.0)),
                        "mags": [],
                    }
                ],
            },
        ],
        events=[
            {"t": 5.0, "type": "round_start"},
            {
                "t": 11.0,
                "type": "damage",
                "attacker": bot_def,
                "victim": att,
                "weapon": "weapon_akm",
                "hitgroup": 2,
                "amount": 40.0,
            },
            {"t": 12.0, "type": "kill", "attacker": bot_def, "victim": att, "weapon": "weapon_akm"},
            {"t": 15.0, "type": "round_end", "reason": "wipe"},
        ],
    )

    # Round 2: bot_rate_hz=0 (no bot samples), defender shot origin at (1000, 0, 64),
    # attacker at (0, 0, 64) -> distance = 1000.0 via shot-origin fallback.
    # round_start at t=10.0, first contact (kill) at t=20.0 -> first_contact = 10.0s.
    doc2 = _base_v2_doc(
        round_id="2" * 32,
        session_id="a" * 32,
        map_name="engage_map",
        round_seconds=22.0,
        stages=1,
        rate_hz=16,
        bot_rate_hz=0,
        players=[
            {
                "id": att,
                "bot": False,
                "team": TEAM_SECURITY,
                "lives": [
                    {
                        "start": 0.0,
                        "end": 20.0,
                        "died": True,
                        "kit": _KIT,
                        "samples": _make_static_samples(0.0, 20.0, 16, (0.0, 0.0, 64.0)),
                        "mags": [],
                    }
                ],
            },
            {
                "id": bot_def,
                "bot": True,
                "team": TEAM_INSURGENT,
                "lives": [
                    {
                        "start": 0.0,
                        "end": 22.0,
                        "died": False,
                        "kit": _KIT,
                        "samples": [],
                        "mags": [],
                    }
                ],
            },
        ],
        events=[
            {"t": 10.0, "type": "round_start"},
            {
                "t": 19.9,
                "type": "shot",
                "player": bot_def,
                "weapon": "weapon_akm",
                "origin": [1000.0, 0.0, 64.0],
                "dir": [180.0, 0.0],
                "spread": 0.5,
            },
            {"t": 20.0, "type": "kill", "attacker": bot_def, "victim": att, "weapon": "weapon_akm"},
            {"t": 22.0, "type": "round_end", "reason": "wipe"},
        ],
    )

    _write_trace_parquet(doc1, tmp_path / "r1")
    _write_trace_parquet(doc2, tmp_path / "r2")

    summary = summarize_defender_engagement_from_parquet(tmp_path, map_name="engage_map")
    assert isinstance(summary, DefenderEngagementSummary)
    assert summary.map_name == "engage_map"
    assert summary.num_rounds == 2
    assert summary.num_defender_kills == 2
    assert summary.kill_distance_p25 is not None
    assert summary.kill_distance_median is not None
    assert summary.kill_distance_p75 is not None
    assert math.isclose(summary.kill_distance_p25, 625.0, abs_tol=1e-6)
    assert math.isclose(summary.kill_distance_median, 750.0, abs_tol=1e-6)
    assert math.isclose(summary.kill_distance_p75, 875.0, abs_tol=1e-6)
    assert summary.num_first_contacts == 2
    assert summary.first_contact_p25_s is not None
    assert summary.first_contact_median_s is not None
    assert summary.first_contact_p75_s is not None
    assert math.isclose(summary.first_contact_p25_s, 7.0, abs_tol=1e-6)
    assert math.isclose(summary.first_contact_median_s, 8.0, abs_tol=1e-6)
    assert math.isclose(summary.first_contact_p75_s, 9.0, abs_tol=1e-6)

    empty_summary = summarize_defender_engagement_from_parquet(tmp_path, map_name="other_map")
    assert empty_summary.num_rounds == 0
    assert empty_summary.num_defender_kills == 0
    assert empty_summary.kill_distance_median is None
    assert empty_summary.first_contact_median_s is None


def test_parquet_distributions_plug_into_calibrate_maps_gpu(tmp_path: Path) -> None:
    prefix = tmp_path / "fixture_round"
    convert_trace(FIXTURE_V2, prefix)

    targets = load_parquet_trace_distributions(tmp_path)
    specs = {
        "fixture_checkpoint": map_spec_from_simmap(
            _tiny_simmap("fixture_checkpoint"),
            num_agents=4,
            num_rays=0,
        )
    }

    report = calibrate_maps_gpu(
        specs,
        targets,
        fit_maps=["fixture_checkpoint"],
        held_out_maps=[],
        optimizer="sep_cma",
        generations=1,
        popsize=4,
        batch_size=2,
        horizon=4,
        seed=0,
    )
    assert report["fit_maps"] == ["fixture_checkpoint"]
    assert np.isfinite(report["fit"]["best_loss"])


def test_load_parquet_live_reference_metrics_contact_early_kills_and_spread(tmp_path: Path) -> None:
    att1 = "1" * 32
    att2 = "2" * 32
    def1 = "3" * 32
    def2 = "4" * 32

    # Round 1: round_start at t=5.0.
    # Defenders at (300, 0, 0) and (500, 0, 0) -> centroid (400, 0, 0), mean spread = 100.0u.
    # Attacker 1 at (0, 0, 0). First contact at t=10.0 between att1 and def1 -> dist = 300.0u.
    # Early-20s window is [5.0, 25.0]:
    # - t=12.0: att1 kills def1 (early attacker kill #1)
    # - t=18.0: def2 kills att1 (early defender kill #1)
    # - t=30.0: att2 kills def2 (late attacker kill, outside 20s window)
    doc1 = _base_v2_doc(
        round_id="a" * 32,
        session_id="b" * 32,
        map_name="metrics_map",
        round_seconds=35.0,
        stages=1,
        rate_hz=16,
        bot_rate_hz=8,
        players=[
            {
                "id": att1,
                "bot": False,
                "team": TEAM_SECURITY,
                "lives": [
                    {
                        "start": 0.0,
                        "end": 18.0,
                        "died": True,
                        "kit": _KIT,
                        "samples": _make_static_samples(0.0, 18.0, 16, (0.0, 0.0, 0.0)),
                        "mags": [],
                    }
                ],
            },
            {
                "id": att2,
                "bot": False,
                "team": TEAM_SECURITY,
                "lives": [
                    {
                        "start": 0.0,
                        "end": 35.0,
                        "died": False,
                        "kit": _KIT,
                        "samples": _make_static_samples(0.0, 35.0, 16, (50.0, 0.0, 0.0)),
                        "mags": [],
                    }
                ],
            },
            {
                "id": def1,
                "bot": True,
                "team": TEAM_INSURGENT,
                "lives": [
                    {
                        "start": 0.0,
                        "end": 12.0,
                        "died": True,
                        "kit": _KIT,
                        "samples": _make_static_samples(0.0, 12.0, 8, (300.0, 0.0, 0.0)),
                        "mags": [],
                    }
                ],
            },
            {
                "id": def2,
                "bot": True,
                "team": TEAM_INSURGENT,
                "lives": [
                    {
                        "start": 0.0,
                        "end": 30.0,
                        "died": True,
                        "kit": _KIT,
                        "samples": _make_static_samples(0.0, 30.0, 8, (500.0, 0.0, 0.0)),
                        "mags": [],
                    }
                ],
            },
        ],
        events=[
            {"t": 5.0, "type": "round_start"},
            {
                "t": 10.0,
                "type": "damage",
                "attacker": att1,
                "victim": def1,
                "weapon": "weapon_m4a1",
                "hitgroup": 2,
                "amount": 35.0,
            },
            {"t": 12.0, "type": "kill", "attacker": att1, "victim": def1, "weapon": "weapon_m4a1"},
            {"t": 18.0, "type": "kill", "attacker": def2, "victim": att1, "weapon": "weapon_akm"},
            {"t": 30.0, "type": "kill", "attacker": att2, "victim": def2, "weapon": "weapon_m4a1"},
            {"t": 35.0, "type": "round_end", "reason": "capture"},
        ],
    )
    _write_trace_parquet(doc1, tmp_path / "round_1")

    stats = load_parquet_trace_map_stats(tmp_path, "metrics_map")
    assert stats.attacker_kills == (2.0,)
    assert stats.defender_kills == (1.0,)
    assert stats.early_attacker_kills == (1.0,)
    assert stats.early_defender_kills == (1.0,)
    assert len(stats.initial_contact_distances) == 1
    assert math.isclose(stats.initial_contact_distances[0], 300.0, abs_tol=1e-6)
    assert len(stats.defender_spread_distances) == 1
    assert math.isclose(stats.defender_spread_distances[0], 100.0, abs_tol=1e-6)

    # Events-only fast mode skips sample-derived spatial distributions while keeping kill metrics.
    stats_no_samples = load_parquet_trace_map_stats(tmp_path, "metrics_map", include_sample_metrics=False)
    assert stats_no_samples.attacker_kills == (2.0,)
    assert stats_no_samples.defender_kills == (1.0,)
    assert stats_no_samples.early_attacker_kills == (1.0,)
    assert stats_no_samples.early_defender_kills == (1.0,)
    assert stats_no_samples.initial_contact_distances == ()
    assert stats_no_samples.defender_spread_distances == ()


def test_calibrate_scripted_defenders_from_parquet_and_policy_conversion(tmp_path: Path) -> None:
    prefix = tmp_path / "traces" / "fixture_round"
    prefix.parent.mkdir(parents=True)
    convert_trace(FIXTURE_V2, prefix)

    specs = {
        "fixture_checkpoint": map_spec_from_simmap(
            _tiny_simmap("fixture_checkpoint"),
            num_agents=4,
            num_rays=0,
        )
    }

    fitted_policy, report = calibrate_scripted_defenders_from_parquet(
        specs,
        tmp_path / "traces",
        fit_maps=["fixture_checkpoint"],
        held_out_maps=[],
        optimizer="sep_cma",
        generations=1,
        popsize=4,
        batch_size=2,
        horizon=4,
        seed=3,
    )
    assert isinstance(fitted_policy, ScriptedPolicyParams)
    assert set(report["fit"]["params"]) == {p.name for p in SCRIPTED_DEFENDER_PARAM_SPECS}
    assert "defender_anchor_frac" in report["fit"]["params"]
    assert "defender_patrol_enabled" in report["fit"]["params"]
    assert "aim_error_deg" in report["fit"]["params"]
    assert 0.0 <= fitted_policy.defender_anchor_frac <= 1.0
    assert 1.0 <= fitted_policy.aim_error_deg <= 15.0
    assert isinstance(fitted_policy.defender_patrol_enabled, bool)
    assert np.isfinite(report["fit"]["best_loss"])
    assert "scripted_policy_params" in report
    assert math.isclose(
        report["scripted_policy_params"]["defender_anchor_frac"],
        fitted_policy.defender_anchor_frac,
        abs_tol=1e-6,
    )

    # Per-map diagnostics include the new engagement/kill/spread metrics.
    fit_row = report["per_map"]["fit"]["fixture_checkpoint"]
    for key in (
        "sim_mean_defender_kills",
        "sim_mean_early_attacker_kills",
        "sim_mean_early_defender_kills",
        "sim_mean_initial_contact_distance",
        "sim_mean_defender_spread_distance",
    ):
        assert key in fit_row
        assert fit_row[key] is not None
        assert math.isfinite(fit_row[key])

    # Direct conversion handles bool/float/tick rounding cleanly.
    converted = scripted_policy_params_from_calibration(
        {
            "defender_anchor_frac": 0.65,
            "defender_patrol_enabled": 0.2,
            "aim_error_deg": 7.5,
            "defender_patrol_period_ticks": 420.4,
            "defender_investigate_ticks": 95.6,
        }
    )
    assert math.isclose(converted.defender_anchor_frac, 0.65, abs_tol=1e-6)
    assert converted.defender_patrol_enabled is False
    assert math.isclose(converted.aim_error_deg, 7.5, abs_tol=1e-6)
    assert converted.defender_patrol_period_ticks == 420
    assert converted.defender_investigate_ticks == 96


def test_custom_param_specs_validation(tmp_path: Path) -> None:
    prefix = tmp_path / "fixture_round"
    convert_trace(FIXTURE_V2, prefix)
    targets = load_parquet_trace_distributions(tmp_path)
    specs = {
        "fixture_checkpoint": map_spec_from_simmap(
            _tiny_simmap("fixture_checkpoint"),
            num_agents=4,
            num_rays=0,
        )
    }

    with pytest.raises(ValueError, match="non-empty"):
        calibrate_maps_gpu(specs, targets, param_specs=())
    with pytest.raises(ValueError, match="duplicate"):
        calibrate_maps_gpu(
            specs,
            targets,
            param_specs=(
                CalibrationParamSpec("aim_error_deg", 1.0, 10.0),
                CalibrationParamSpec("aim_error_deg", 2.0, 12.0),
            ),
        )
    with pytest.raises(ValueError, match="unsupported"):
        calibrate_maps_gpu(
            specs,
            targets,
            param_specs=(CalibrationParamSpec("not_a_real_param", 0.0, 1.0),),
        )

    subset_report = calibrate_maps_gpu(
        specs,
        targets,
        fit_maps=["fixture_checkpoint"],
        held_out_maps=[],
        param_specs=(
            CalibrationParamSpec("defender_anchor_frac", 0.0, 1.0),
            CalibrationParamSpec("aim_error_deg", 2.0, 12.0),
        ),
        optimizer="sep_cma",
        generations=1,
        popsize=4,
        batch_size=2,
        horizon=2,
        seed=0,
    )
    assert sorted(subset_report["fit"]["params"]) == ["aim_error_deg", "defender_anchor_frac"]
    assert np.isfinite(subset_report["fit"]["best_loss"])


def test_cli_parquet_dir_and_defender_profile_roundtrip(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    parquet_dir = tmp_path / "parquet"
    out_file = tmp_path / "out" / "defender_report.json"

    write_sim_map(_tiny_simmap("fixture_checkpoint"), cache_dir)
    prefix = parquet_dir / "round_0"
    prefix.parent.mkdir(parents=True)
    convert_trace(FIXTURE_V2, prefix)

    # Mutually exclusive check: cannot pass both --engine-dir and --parquet-dir.
    with pytest.raises(SystemExit):
        _build_parser().parse_args(
            [
                "--engine-dir",
                str(tmp_path),
                "--parquet-dir",
                str(parquet_dir),
                "--sim-cache",
                str(cache_dir),
                "--out",
                str(out_file),
            ]
        )

    rc = main(
        [
            "--parquet-dir",
            str(parquet_dir),
            "--sim-cache",
            str(cache_dir),
            "--out",
            str(out_file),
            "--param-profile",
            "defender",
            "--fit-maps",
            "fixture_checkpoint",
            "--optimizer",
            "sep_cma",
            "--generations",
            "1",
            "--popsize",
            "4",
            "--batch-size",
            "2",
            "--horizon",
            "2",
            "--num-agents",
            "4",
            "--num-rays",
            "0",
        ]
    )
    assert rc == 0
    doc = json.loads(out_file.read_text(encoding="utf-8"))
    assert doc["fit_maps"] == ["fixture_checkpoint"]
    assert set(doc["fit"]["params"]) == {p.name for p in SCRIPTED_DEFENDER_PARAM_SPECS}
    assert "scripted_policy_params" in doc
