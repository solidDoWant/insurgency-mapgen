"""Unit tests for the pure-GPU multi-map calibrator over core MapSpec and scripted policy."""

from __future__ import annotations

import gc
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core import (
    DEFAULT_PARAM_SPECS,
    EngineMapStats,
    MapSpec,
    calibrate_maps_gpu,
    compute_kendall_tau,
    discover_map_paths_from_cache,
    load_engine_dataset,
    load_engine_map_stats,
    load_map_spec_from_path,
    load_map_specs_from_cache,
    map_spec_from_simmap,
    read_cache_num_stages,
)
from mapgen.sim.core import calibrator as core_calibrator
from mapgen.sim.core.calibrator import _JIT_EVAL_MAP, OptimizerKind, _build_parser, main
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


def _synthetic_simmap(name: str, *, obj_x: float) -> SimMap:
    """Build a minimal 3-area corridor SimMap sharing fixed outer bounds with varied objective distance."""
    total_len = 480.0
    split_1 = max(80.0, min(total_len - 160.0, obj_x - 60.0))
    split_2 = max(split_1 + 80.0, min(total_len - 80.0, obj_x + 60.0))
    xs = (0.0, split_1, split_2, total_len)
    areas = []
    for idx in range(3):
        x0, x1 = xs[idx], xs[idx + 1]
        y0, y1 = 0.0, 160.0
        corners = ((x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0))
        areas.append(
            SimArea(
                id=10 + idx,
                center=(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0),
                attributes=0,
                corners=corners,
                place=f"{name}_{idx}",
            )
        )
    d01 = abs(areas[1].center[0] - areas[0].center[0])
    d12 = abs(areas[2].center[0] - areas[1].center[0])
    edges = (
        SimEdge(source=10, target=11, distance=d01, seconds=1.0, kind="walk"),
        SimEdge(source=11, target=10, distance=d01, seconds=1.0, kind="walk"),
        SimEdge(source=11, target=12, distance=d12, seconds=1.0, kind="walk"),
        SimEdge(source=12, target=11, distance=d12, seconds=1.0, kind="walk"),
    )
    sees = {a.id: [b.id for b in areas] for a in areas}
    vis = visibility_matrix([a.id for a in areas], sees)
    stages = (
        SimStage(
            index=0,
            objective=SimObjective(kind="capture_zone", position=areas[1].center, nav_areas=(11,)),
            attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=(areas[0].center,), nav_areas=(10,)),
            defender_spawn=SimZone(name="def", team=TEAM_INSURGENT, spawn_points=(areas[2].center,), nav_areas=(12,)),
        ),
    )
    return SimMap(
        map_name=name,
        attacking_team=TEAM_SECURITY,
        areas=tuple(areas),
        edges=edges,
        visibility=vis,
        stages=stages,
    )


def _synthetic_map_spec(name: str, *, obj_x: float) -> MapSpec:
    return map_spec_from_simmap(
        _synthetic_simmap(name, obj_x=obj_x),
        num_agents=4,
        num_rays=0,
    )


_FOUR_MAP_OBJ_POSITIONS: dict[str, float] = {
    "map_a": 160.0,
    "map_b": 220.0,
    "map_c": 280.0,
    "map_d": 340.0,
}


@pytest.fixture(scope="module")
def synthetic_four_map_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cache_dir = tmp_path_factory.mktemp("core_calibrator_cache")
    for name, pos in _FOUR_MAP_OBJ_POSITIONS.items():
        write_sim_map(_synthetic_simmap(name, obj_x=pos), cache_dir)
    return cache_dir


@pytest.fixture(scope="module")
def synthetic_four_map_specs(synthetic_four_map_cache: Path) -> dict[str, MapSpec]:
    return load_map_specs_from_cache(synthetic_four_map_cache, num_agents=4, num_rays=0)


def test_engine_summary_and_telemetry_parser_handles_optional_fields(tmp_path: Path) -> None:
    map_dir = tmp_path / "alpha"
    run_good = map_dir / "run_001"
    run_good.mkdir(parents=True)
    summary_good = {
        "stages": 2,
        "security_bots": 4,
        "insurgent_bots": 6,
        "rounds": [
            {
                "minutes": 2.0,
                "winner": "security",
                "captures": [{"t": 30.0}, {"t": 95.0}],
                "attacker_kills": 8,
            },
            {
                "captures": [{"t": 40.0}],
                "winner": "insurgents",
            },
        ],
    }
    (run_good / "summary.json").write_text(json.dumps(summary_good), encoding="utf-8")
    # Round 1: two attackers, one dies early and one survives to end (120s).
    tel_1 = "\n".join(
        [
            json.dumps({"uid": 1, "team": TEAM_SECURITY, "x": 0.0, "y": 0.0, "t": 1.0}),
            json.dumps({"uid": 2, "team": TEAM_SECURITY, "x": 0.0, "y": 0.0, "t": 1.0}),
            json.dumps({"uid": 3, "team": TEAM_INSURGENT, "x": 100.0, "y": 0.0, "t": 1.0}),
            "not valid json",
            json.dumps({"uid": 1, "team": TEAM_SECURITY, "x": 10.0, "y": 0.0, "t": 20.0}),
            json.dumps({"uid": 2, "team": TEAM_SECURITY, "x": 50.0, "y": 0.0, "t": 118.0}),
        ]
    )
    (run_good / "telemetry-1.jsonl").write_text(tel_1 + "\n", encoding="utf-8")
    # Round 2 omits minutes in summary so duration falls back to telemetry span (50 - 5 = 45s).
    tel_2 = "\n".join(
        [
            json.dumps({"uid": 10, "team": TEAM_SECURITY, "x": 0.0, "y": 0.0, "t": 5.0}),
            json.dumps({"uid": 10, "team": TEAM_SECURITY, "x": 20.0, "y": 0.0, "t": 50.0}),
        ]
    )
    (run_good / "telemetry-2.jsonl").write_text(tel_2 + "\n", encoding="utf-8")

    # Unreadable run folder should be skipped gracefully.
    run_bad = map_dir / "run_002"
    run_bad.mkdir()
    (run_bad / "summary.json").write_text("{corrupt", encoding="utf-8")

    # Optional empty/missing fields in a second map folder.
    beta_run = tmp_path / "beta" / "run_001"
    beta_run.mkdir(parents=True)
    (beta_run / "summary.json").write_text(json.dumps({"rounds": [{}]}), encoding="utf-8")

    stats = load_engine_map_stats(tmp_path, "alpha")
    assert stats.num_runs == 1
    assert stats.num_rounds == 2
    assert stats.attacker_count == 4
    assert stats.defender_count == 6
    assert stats.durations_s == (120.0, 45.0)
    assert stats.attacker_survival == (0.5, 1.0)
    assert stats.attacker_kills == (8.0,)
    assert stats.objective_progress == (1.0, 0.5)
    assert stats.win_rate == 0.5

    dataset = load_engine_dataset(tmp_path)
    assert sorted(dataset) == ["alpha", "beta"]
    assert dataset["beta"].durations_s == ()
    assert dataset["beta"].attacker_survival == ()
    assert dataset["beta"].attacker_kills == ()
    assert dataset["beta"].win_rate is None


def test_compute_kendall_tau_variants() -> None:
    assert compute_kendall_tau([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == 1.0
    assert compute_kendall_tau([1.0, 2.0, 3.0], [30.0, 20.0, 10.0]) == -1.0
    assert compute_kendall_tau([1.0, None], [2.0, 3.0]) is None
    assert compute_kendall_tau([1.0, 1.0], [2.0, 2.0]) is None


def test_synthetic_four_map_calibration_fit_and_held_out_tau(
    tmp_path: Path,
    synthetic_four_map_specs: dict[str, MapSpec],
) -> None:
    specs = synthetic_four_map_specs

    # Generate distinct synthetic targets from a non-midpoint parameter vector so loss can drop.
    target_theta = jnp.asarray([2.4, 0.4, 0.5, 0.5, 2.0, 40.0, 0.2, 40.0, 0.5, 2.5], dtype=jnp.float32)
    keys = jax.random.split(jax.random.key(99), len(specs))
    engine_stats: dict[str, EngineMapStats] = {}
    for idx, name in enumerate(sorted(specs)):
        spec = specs[name]
        metrics = _JIT_EVAL_MAP(target_theta, keys[idx], spec.tables, spec.config, spec.rules, 2, 2)
        dur = tuple(float(v) for v in np.asarray(metrics.durations_s))
        surv = tuple(float(v) for v in np.asarray(metrics.attacker_survival))
        kills = tuple(float(v) for v in np.asarray(metrics.attacker_kills))
        prog = tuple(float(v) for v in np.asarray(metrics.objective_progress))
        # Give each map a cleanly ordered synthetic survival/progress target for tau verification.
        spread = float(idx) * 0.2
        engine_stats[name] = EngineMapStats(
            map_name=name,
            num_runs=1,
            num_rounds=len(dur),
            durations_s=dur,
            attacker_survival=tuple(max(0.0, min(1.0, v - 0.1 * spread)) for v in surv),
            attacker_kills=tuple(v + 2.0 * (idx + 1) for v in kills),
            objective_progress=tuple(max(0.0, min(1.0, v + 0.1 * spread)) for v in prog),
            win_rate=float(np.clip(float(metrics.win_rate) + 0.15 * idx, 0.0, 1.0)),
        )

    out_json = tmp_path / "cal_report.json"
    report = calibrate_maps_gpu(
        specs,
        engine_stats,
        fit_maps=["map_a", "map_b"],
        held_out_maps=["map_c", "map_d"],
        optimizer="cma",
        generations=3,
        popsize=4,
        batch_size=2,
        horizon=2,
        seed=7,
        out_path=out_json,
    )

    assert report["fit_maps"] == ["map_a", "map_b"]
    assert report["held_out_maps"] == ["map_c", "map_d"]
    assert report["elapsed_seconds"] >= 0.0
    assert len(DEFAULT_PARAM_SPECS) == 10
    assert set(report["fit"]["params"]) == {p.name for p in DEFAULT_PARAM_SPECS}
    assert "defender_damage_scale" in report["fit"]["params"]
    assert "defender_spread_scale" in report["fit"]["params"]
    assert np.isfinite(report["fit"]["initial_loss"])
    assert np.isfinite(report["fit"]["best_loss"])
    assert report["fit"]["best_loss"] < report["fit"]["initial_loss"]

    tau_map = report["kendall_tau"]
    assert set(tau_map) == {"duration_s", "attacker_survival", "attacker_kills", "objective_progress", "win_rate"}
    for val in tau_map.values():
        assert val is None or (-1.0 <= val <= 1.0)

    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["fit_maps"] == ["map_a", "map_b"]
    assert loaded["held_out_maps"] == ["map_c", "map_d"]

    # Separable CMA-ES path also executes cleanly in a single jit + scan.
    sep_report = calibrate_maps_gpu(
        specs,
        engine_stats,
        fit_maps=["map_a", "map_b"],
        held_out_maps=["map_c", "map_d"],
        optimizer="sep_cma",
        generations=2,
        popsize=4,
        batch_size=2,
        horizon=2,
        seed=11,
    )
    assert sep_report["fit"]["optimizer"] == "sep_cma"
    assert np.isfinite(sep_report["fit"]["best_loss"])
    assert sep_report["fit"]["best_loss"] <= sep_report["fit"]["initial_loss"]


def test_cache_loader_and_cli_roundtrip(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    engine_dir = tmp_path / "engine"
    out_file = tmp_path / "out" / "report.json"

    for name, pos in (("m1", 180.0), ("m2", 300.0)):
        write_sim_map(_synthetic_simmap(name, obj_x=pos), cache_dir)
        run_dir = engine_dir / name / "run_0"
        run_dir.mkdir(parents=True)
        (run_dir / "summary.json").write_text(
            json.dumps(
                {
                    "stages": 1,
                    "rounds": [
                        {"minutes": 0.5, "winner": "security", "captures": [{"t": 20.0}]},
                        {"minutes": 0.6, "winner": "insurgents", "captures": []},
                    ],
                }
            ),
            encoding="utf-8",
        )

    loaded_specs = load_map_specs_from_cache(cache_dir, num_agents=4, num_rays=0)
    assert sorted(loaded_specs) == ["m1", "m2"]

    rc = main(
        [
            "--engine-dir",
            str(engine_dir),
            "--sim-cache",
            str(cache_dir),
            "--out",
            str(out_file),
            "--fit-maps",
            "m1",
            "--held-out-maps",
            "m2",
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
    assert doc["fit_maps"] == ["m1"]
    assert doc["held_out_maps"] == ["m2"]
    assert "kendall_tau" in doc

    parsed_defaults = _build_parser().parse_args(
        ["--engine-dir", str(engine_dir), "--sim-cache", str(cache_dir), "--out", str(out_file)]
    )
    assert parsed_defaults.num_agents == 12
    assert parsed_defaults.fit_maps_at_once is None


def _synthetic_engine_stats(specs: dict[str, MapSpec]) -> dict[str, EngineMapStats]:
    target_theta = jnp.asarray([2.2, 0.5, 0.6, 0.6, 1.8, 36.0, 0.25, 36.0, 0.6, 2.2], dtype=jnp.float32)
    keys = jax.random.split(jax.random.key(41), len(specs))
    engine_stats: dict[str, EngineMapStats] = {}
    for idx, name in enumerate(sorted(specs)):
        spec = specs[name]
        metrics = _JIT_EVAL_MAP(target_theta, keys[idx], spec.tables, spec.config, spec.rules, 2, 2)
        dur = tuple(float(v) for v in np.asarray(metrics.durations_s))
        engine_stats[name] = EngineMapStats(
            map_name=name,
            num_runs=1,
            num_rounds=len(dur),
            durations_s=dur,
            attacker_survival=tuple(float(v) for v in np.asarray(metrics.attacker_survival)),
            attacker_kills=tuple(float(v) for v in np.asarray(metrics.attacker_kills)),
            objective_progress=tuple(float(v) for v in np.asarray(metrics.objective_progress)),
            win_rate=float(metrics.win_rate),
        )
    return engine_stats


@pytest.mark.parametrize("optimizer", ["cma", "sep_cma"])
def test_lazy_path_calibration_peak_resident_maps_and_score_parity(
    synthetic_four_map_cache: Path,
    synthetic_four_map_specs: dict[str, MapSpec],
    monkeypatch: pytest.MonkeyPatch,
    optimizer: OptimizerKind,
) -> None:
    """Lazy path-based calibration with fit_maps_at_once=1 keeps <=1 MapSpec resident and matches eager."""
    cache_dir = synthetic_four_map_cache
    map_paths = discover_map_paths_from_cache(cache_dir)
    assert sorted(map_paths) == ["map_a", "map_b", "map_c", "map_d"]
    assert read_cache_num_stages(map_paths) == dict.fromkeys(_FOUR_MAP_OBJ_POSITIONS, 1)

    engine_stats = _synthetic_engine_stats(synthetic_four_map_specs)
    eager_report = calibrate_maps_gpu(
        synthetic_four_map_specs,
        engine_stats,
        fit_maps=["map_a", "map_b"],
        held_out_maps=["map_c"],
        optimizer=optimizer,
        generations=1,
        popsize=4,
        batch_size=2,
        horizon=2,
        seed=13,
    )

    created_ids: set[int] = set()
    peak_resident = 0
    load_calls = 0
    clear_cache_calls = 0

    def _counting_clear_caches() -> None:
        nonlocal clear_cache_calls
        clear_cache_calls += 1

    def _tracking_load(map_path: Path, **_kwargs: Any) -> MapSpec:
        nonlocal peak_resident, load_calls
        gc.collect()
        currently_alive = sum(1 for obj in gc.get_objects() if isinstance(obj, MapSpec) and id(obj) in created_ids)
        spec = load_map_spec_from_path(map_path, num_agents=4, num_rays=0)
        created_ids.add(id(spec))
        load_calls += 1
        peak_resident = max(peak_resident, currently_alive + 1)
        return spec

    monkeypatch.setattr(jax, "clear_caches", _counting_clear_caches)
    monkeypatch.setattr(core_calibrator, "load_map_spec_from_path", _tracking_load)

    lazy_report = calibrate_maps_gpu(
        map_paths,
        engine_stats,
        fit_maps=["map_a", "map_b"],
        held_out_maps=["map_c"],
        optimizer=optimizer,
        generations=1,
        popsize=4,
        batch_size=2,
        horizon=2,
        seed=13,
        fit_maps_at_once=1,
    )

    gc.collect()
    still_alive = sum(1 for obj in gc.get_objects() if isinstance(obj, MapSpec) and id(obj) in created_ids)
    assert peak_resident == 1
    assert still_alive == 0
    assert load_calls >= 6
    assert clear_cache_calls > 0

    np.testing.assert_allclose(lazy_report["fit"]["initial_loss"], eager_report["fit"]["initial_loss"], atol=1e-5)
    np.testing.assert_allclose(lazy_report["fit"]["best_loss"], eager_report["fit"]["best_loss"], atol=1e-5)
    for param_name in eager_report["fit"]["params"]:
        np.testing.assert_allclose(
            lazy_report["fit"]["params"][param_name],
            eager_report["fit"]["params"][param_name],
            atol=1e-5,
            rtol=1e-5,
        )
    for split in ("fit", "held_out"):
        for map_name, eager_row in eager_report["per_map"][split].items():
            lazy_row = lazy_report["per_map"][split][map_name]
            assert eager_row["loss"] is not None
            assert lazy_row["loss"] is not None
            np.testing.assert_allclose(lazy_row["loss"], eager_row["loss"], atol=1e-5)


def test_lazy_calibration_chunk_size_two_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chunk size 2 loads at most 2 fit maps simultaneously and invalid fit_maps_at_once raises."""
    clear_cache_calls = 0

    def _counting_clear_caches() -> None:
        nonlocal clear_cache_calls
        clear_cache_calls += 1

    monkeypatch.setattr(jax, "clear_caches", _counting_clear_caches)
    names = ("m1", "m2", "m3")
    engine_stats = {
        name: EngineMapStats(
            map_name=name,
            num_runs=1,
            num_rounds=2,
            durations_s=(1.0, 2.0),
            attacker_survival=(0.5, 1.0),
            attacker_kills=(1.0, 2.0),
            objective_progress=(0.5, 1.0),
            win_rate=0.5,
        )
        for name in names
    }
    created_ids: set[int] = set()
    peak_resident = 0

    def _make_loader(name: str, pos: float) -> Callable[[], MapSpec]:
        def _load() -> MapSpec:
            nonlocal peak_resident
            gc.collect()
            currently_alive = sum(1 for obj in gc.get_objects() if isinstance(obj, MapSpec) and id(obj) in created_ids)
            spec = _synthetic_map_spec(name, obj_x=pos)
            created_ids.add(id(spec))
            peak_resident = max(peak_resident, currently_alive + 1)
            return spec

        return _load

    loaders = {
        "m1": _make_loader("m1", 160.0),
        "m2": _make_loader("m2", 240.0),
        "m3": _make_loader("m3", 320.0),
    }

    with pytest.raises(ValueError, match="fit_maps_at_once"):
        calibrate_maps_gpu(loaders, engine_stats, fit_maps=names, held_out_maps=[], fit_maps_at_once=0)

    report = calibrate_maps_gpu(
        loaders,
        engine_stats,
        fit_maps=names,
        held_out_maps=[],
        optimizer="sep_cma",
        generations=1,
        popsize=4,
        batch_size=2,
        horizon=2,
        seed=5,
        fit_maps_at_once=2,
    )
    gc.collect()
    still_alive = sum(1 for obj in gc.get_objects() if isinstance(obj, MapSpec) and id(obj) in created_ids)
    assert peak_resident <= 2
    assert still_alive == 0
    assert clear_cache_calls > 0
    assert np.isfinite(report["fit"]["best_loss"])
