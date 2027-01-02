"""Unit tests for the MapSpec disk cache, single-item prefetcher, and exam-gated early stopping."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import foliage
from mapgen.sim.core import (
    DEFAULT_EARLY_STOP_CONFIG,
    MAPSPEC_CACHE_ENV_VAR,
    MAPSPEC_CACHE_SCHEMA_VERSION,
    CoreTrainConfig,
    EarlyStopConfig,
    EarlyStopDecision,
    EarlyStopTracker,
    MapSpec,
    MapSpecPrefetcher,
    default_training_map_spec,
    evaluate_l0_combat_on_map,
    load_core_policy,
    load_map_spec_cache,
    load_or_build_map_spec,
    map_spec_cache_key,
    map_spec_from_simmap,
    resolve_map_cache_dir,
    save_map_spec_cache,
    train_level0_core,
)
from mapgen.sim.core import map_cache as map_cache_mod
from mapgen.sim.core.adapters import FLAT_ACTION_DIM, make_level0_env, make_level2_env
from mapgen.sim.core.exams import CoreExamConfig
from mapgen.sim.core.exams_eval import _BASELINE_IDLE, _BASELINE_SCRIPTED, _exam_reset_scripted_mask
from mapgen.sim.core.explosives import default_explosives_tables
from mapgen.sim.core.map_bridge import pad_map_specs_to_common_shape
from mapgen.sim.core.scripted_policy import is_scripted_npc_policy, scripted_sim_action
from mapgen.sim.core.sight import FOLIAGE_SCRIPTED_RANGE
from mapgen.sim.core.state import STANCE_STAND, TEAM_INSURGENT, TEAM_SECURITY, BucketCaps, SimConfig, init_empty_state
from mapgen.sim.core.step import sim_step
from mapgen.sim.core.step_actions import idle_sim_action
from mapgen.sim.core.train_runner_pfsp import make_pfsp_defender_npc_policy
from mapgen.sim.map import (
    SimArea,
    SimDoor,
    SimEdge,
    SimMap,
    SimObjective,
    SimStage,
    SimZone,
    source_stamp_path,
    visibility_matrix,
    write_sim_map,
)


def _make_synthetic_sim_map(name: str = "cache_corridor", *, offset_x: float = 0.0) -> SimMap:
    """Build a small walkable 4-area SimMap with a door, breakable, and two stages."""
    areas: list[SimArea] = []
    for i in range(4):
        x0 = offset_x + i * 160.0
        x1 = x0 + 160.0
        y0 = 0.0
        y1 = 160.0
        corners = (
            (x0, y0, 0.0),
            (x1, y0, 0.0),
            (x1, y1, 0.0),
            (x0, y1, 0.0),
        )
        areas.append(
            SimArea(
                id=100 + i,
                center=(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0),
                attributes=0,
                corners=corners,
                place=f"hall_{i}",
            )
        )
    edges = tuple(
        edge
        for i in range(3)
        for edge in (
            SimEdge(source=100 + i, target=100 + i + 1, distance=160.0, seconds=0.8, kind="walk"),
            SimEdge(source=100 + i + 1, target=100 + i, distance=160.0, seconds=0.8, kind="walk"),
        )
    )
    sees = {a.id: [b.id for b in areas if abs(a.id - b.id) < 3] for a in areas}
    vis = visibility_matrix([a.id for a in areas], sees)
    stages = (
        SimStage(
            index=0,
            objective=SimObjective(kind="capture_zone", position=areas[2].center, nav_areas=(102,)),
            attacker_spawn=SimZone(name="att1", team=TEAM_SECURITY, spawn_points=(areas[0].center,), nav_areas=(100,)),
            defender_spawn=SimZone(name="def1", team=TEAM_INSURGENT, spawn_points=(areas[2].center,), nav_areas=(102,)),
        ),
        SimStage(
            index=1,
            objective=SimObjective(kind="cache", position=areas[3].center, nav_areas=(103,)),
            attacker_spawn=SimZone(name="att2", team=TEAM_SECURITY, spawn_points=(areas[1].center,), nav_areas=(101,)),
            defender_spawn=SimZone(name="def2", team=TEAM_INSURGENT, spawn_points=(areas[3].center,), nav_areas=(103,)),
        ),
    )
    doors = (
        SimDoor(
            entity=42,
            kind="door",
            mins=(offset_x + 150.0, 40.0, 0.0),
            maxs=(offset_x + 170.0, 120.0, 96.0),
            opening_mode="touch",
            locked=False,
            closed=True,
            crossings=((100, 101),),
        ),
        SimDoor(
            entity=43,
            kind="breakable",
            mins=(offset_x + 310.0, 40.0, 0.0),
            maxs=(offset_x + 330.0, 120.0, 96.0),
            opening_mode="none",
            locked=False,
            closed=True,
            crossings=((101, 102),),
        ),
    )
    return SimMap(
        map_name=name,
        attacking_team=TEAM_SECURITY,
        areas=tuple(areas),
        edges=edges,
        visibility=vis,
        stages=stages,
        doors=doors,
    )


def _assert_arrays_bit_exact(a: jax.Array, b: jax.Array, label: str) -> None:
    arr_a = np.ascontiguousarray(np.asarray(jax.device_get(a)))
    arr_b = np.ascontiguousarray(np.asarray(jax.device_get(b)))
    assert arr_a.shape == arr_b.shape, f"{label}: shape {arr_a.shape} != {arr_b.shape}"
    assert arr_a.dtype == arr_b.dtype, f"{label}: dtype {arr_a.dtype} != {arr_b.dtype}"
    assert np.array_equal(arr_a.view(np.uint8), arr_b.view(np.uint8)), f"{label}: raw bytes differ"


def _assert_map_specs_bit_exact(expected: MapSpec, actual: MapSpec) -> None:
    assert actual.map_name == expected.map_name
    assert actual.config == expected.config
    assert actual.rules == expected.rules
    assert actual.cell_size == expected.cell_size
    assert actual.valid_area_count == expected.valid_area_count
    assert actual.valid_edge_count == expected.valid_edge_count
    assert actual.valid_door_count == expected.valid_door_count
    assert actual.valid_breakable_count == expected.valid_breakable_count
    _assert_arrays_bit_exact(expected.origin_xy, actual.origin_xy, "origin_xy")
    _assert_arrays_bit_exact(expected.wall_flags, actual.wall_flags, "wall_flags")
    _assert_arrays_bit_exact(expected.cover_flags, actual.cover_flags, "cover_flags")

    exp_leaves, exp_treedef = jax.tree_util.tree_flatten_with_path(expected.tables)
    act_leaves, act_treedef = jax.tree_util.tree_flatten_with_path(actual.tables)
    assert act_treedef == exp_treedef
    for (p_exp, v_exp), (p_act, v_act) in zip(exp_leaves, act_leaves, strict=True):
        assert p_exp == p_act
        if isinstance(v_exp, jax.Array):
            assert isinstance(v_act, jax.Array)
            _assert_arrays_bit_exact(v_exp, v_act, jax.tree_util.keystr(p_exp))
        else:
            assert v_act == v_exp


def test_map_spec_npz_cache_roundtrip_is_bit_exact(tmp_path: Path) -> None:
    """Round-tripping a full MapSpec through .mapspec.npz + .mapspec.json is bit-exact."""
    sim_map = _make_synthetic_sim_map("bit_exact_map")
    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=8)
    spec = spec._replace(tables=spec.tables._replace(explosive_tables=default_explosives_tables()))

    prefix = tmp_path / "bit_exact_entry"
    npz_path, meta_path = save_map_spec_cache(spec, prefix, cache_key="deadbeef")
    assert npz_path.is_file()
    assert meta_path.is_file()

    loaded = load_map_spec_cache(prefix, expected_cache_key="deadbeef")
    _assert_map_specs_bit_exact(spec, loaded)

    # No 64-bit leaves are introduced on reload.
    for leaf in jax.tree_util.tree_leaves(loaded.tables):
        if isinstance(leaf, jax.Array):
            assert leaf.dtype not in (jnp.float64, jnp.int64, jnp.uint64)


def test_map_spec_cache_rejects_wrong_schema_and_key(tmp_path: Path) -> None:
    """Schema version or expected cache key mismatches raise ValueError on direct load."""
    spec = default_training_map_spec(num_agents=4, num_rays=8)
    prefix = tmp_path / "schema_check"
    _, meta_path = save_map_spec_cache(spec, prefix, cache_key="key-a")

    with pytest.raises(ValueError, match="cache key mismatch"):
        load_map_spec_cache(prefix, expected_cache_key="key-b")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["schema_version"] = MAPSPEC_CACHE_SCHEMA_VERSION + 99
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_map_spec_cache(prefix)


def test_map_spec_cache_key_changes_when_weapon_switch_table_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing weapon_switch.json content changes the MapSpec cache key."""
    sim_map = _make_synthetic_sim_map("switch_digest_map")
    map_path = write_sim_map(sim_map, tmp_path)

    sw_a = tmp_path / "weapon_switch_a.json"
    sw_b = tmp_path / "weapon_switch_b.json"
    sw_a.write_text(json.dumps({"schema_version": 1, "coop_bot_draw_rate": 3.0, "weapons": {}}), encoding="utf-8")
    sw_b.write_text(
        json.dumps({"schema_version": 1, "coop_bot_draw_rate": 3.0, "weapons": {"weapon_akm": {"draw": 0.99}}}),
        encoding="utf-8",
    )

    monkeypatch.setattr(map_cache_mod, "DEFAULT_WEAPON_SWITCH_PATH", sw_a)
    key_a = map_spec_cache_key(map_path, num_agents=4, num_rays=8)
    monkeypatch.setattr(map_cache_mod, "DEFAULT_WEAPON_SWITCH_PATH", sw_b)
    key_b = map_spec_cache_key(map_path, num_agents=4, num_rays=8)
    assert key_a != key_b


def test_load_or_build_map_spec_hits_cache_and_invalidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disk cache skips read_sim_map on hit and invalidates on mtime, sidecar, or caps change."""
    sim_dir = tmp_path / "sim_maps"
    cache_dir = tmp_path / "mapspec_cache"
    sim_map = _make_synthetic_sim_map("invalidate_arena")
    map_path = write_sim_map(sim_map, sim_dir)

    # First call builds and writes the cache entry.
    first = load_or_build_map_spec(map_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True)
    cached_npz = list(cache_dir.glob("*.mapspec.npz"))
    assert len(cached_npz) == 1

    # Second call must hit disk cache without invoking read_sim_map.
    def _fail_read_sim_map(_path: Path) -> SimMap:
        raise AssertionError("read_sim_map should not be called on a cache hit")

    monkeypatch.setattr(map_cache_mod, "read_sim_map", _fail_read_sim_map)
    second = load_or_build_map_spec(map_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True)
    _assert_map_specs_bit_exact(first, second)
    monkeypatch.undo()

    # Invalidation on mtime change produces a new cache key and rebuilds.
    key_before = map_spec_cache_key(map_path, num_agents=4, num_rays=8, enable_rays=True)
    st = map_path.stat()
    os.utime(map_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    key_after_mtime = map_spec_cache_key(map_path, num_agents=4, num_rays=8, enable_rays=True)
    assert key_after_mtime != key_before

    # Invalidation on sidecar (.simvis.npy) modification.
    vis_path = sim_dir / "invalidate_arena.simvis.npy"
    assert vis_path.is_file()
    vis_st = vis_path.stat()
    os.utime(vis_path, ns=(vis_st.st_atime_ns, vis_st.st_mtime_ns + 5_000_000_000))
    key_after_sidecar = map_spec_cache_key(map_path, num_agents=4, num_rays=8, enable_rays=True)
    assert key_after_sidecar != key_after_mtime

    # Invalidation on num_agents, num_rays, enable_rays, and weapon_stats_doc changes.
    assert map_spec_cache_key(map_path, num_agents=8, num_rays=8, enable_rays=True) != key_after_sidecar
    assert map_spec_cache_key(map_path, num_agents=4, num_rays=32, enable_rays=True) != key_after_sidecar
    assert map_spec_cache_key(map_path, num_agents=4, num_rays=8, enable_rays=False) != key_after_sidecar
    assert (
        map_spec_cache_key(map_path, num_agents=4, num_rays=8, enable_rays=True, weapon_stats_doc=None)
        != key_after_sidecar
    )

    rebuilt_no_rays = load_or_build_map_spec(map_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=False)
    assert rebuilt_no_rays.config.enable_rays is False


def test_load_or_build_recovers_from_corrupt_cache_entry(tmp_path: Path) -> None:
    """Corrupt cache metadata triggers a clean rebuild instead of crashing."""
    sim_dir = tmp_path / "sim_maps"
    cache_dir = tmp_path / "cache"
    map_path = write_sim_map(_make_synthetic_sim_map("corrupt_recovery"), sim_dir)

    expected = load_or_build_map_spec(map_path, cache_dir=cache_dir, num_agents=4, num_rays=8)
    meta_files = list(cache_dir.glob("*.mapspec.json"))
    assert len(meta_files) == 1
    meta_files[0].write_text("{not valid json", encoding="utf-8")

    recovered = load_or_build_map_spec(map_path, cache_dir=cache_dir, num_agents=4, num_rays=8)
    _assert_map_specs_bit_exact(expected, recovered)


def test_env_var_cache_dir_resolution_and_train_runner_integration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MAPGEN_CORE_MAPSPEC_CACHE resolves automatically and integrates with train_level0_core."""
    env_cache = tmp_path / "env_cache"
    explicit_cache = tmp_path / "explicit_cache"
    monkeypatch.delenv(MAPSPEC_CACHE_ENV_VAR, raising=False)
    assert resolve_map_cache_dir(None) is None
    assert resolve_map_cache_dir(explicit_cache) == explicit_cache

    monkeypatch.setenv(MAPSPEC_CACHE_ENV_VAR, str(env_cache))
    assert resolve_map_cache_dir(None) == env_cache
    assert resolve_map_cache_dir(explicit_cache) == explicit_cache

    sim_dir = tmp_path / "maps"
    map_path = write_sim_map(_make_synthetic_sim_map("train_cached_map"), sim_dir)
    run_dir = tmp_path / "run"
    cfg = CoreTrainConfig(
        iterations=1,
        batch_size=2,
        horizon=2,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        checkpoint_every=0,
        map_cache_dir=explicit_cache,
    )
    res = train_level0_core(map_path, run_dir, cfg)
    assert res.steps_completed == 1
    assert len(list(explicit_cache.glob("*.mapspec.npz"))) == 1
    assert len(list(explicit_cache.glob("*.mapspec.json"))) == 1


def test_map_spec_prefetcher_ram_safety_and_opt_in_prefetch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default prefetcher releases previous MapSpec before loading next; opt-in prefetch overlaps."""
    sim_dir = tmp_path / "maps"
    cache_dir = tmp_path / "cache"
    paths = [
        write_sim_map(_make_synthetic_sim_map(f"prefetch_map_{i}", offset_x=float(i * 100.0)), sim_dir)
        for i in range(3)
    ]

    events: list[str] = []
    orig_release = map_cache_mod.release_map_spec
    orig_load = map_cache_mod.load_or_build_map_spec

    def _tracked_release(prev_spec: MapSpec | None, *args: Any, **kwargs: Any) -> bool:
        if prev_spec is not None:
            events.append(f"release:{prev_spec.map_name}")
        return orig_release(prev_spec, *args, **kwargs)

    def _tracked_load(map_path: Path, *args: Any, **kwargs: Any) -> MapSpec:
        spec = orig_load(map_path, *args, **kwargs)
        events.append(f"load:{spec.map_name}")
        return spec

    monkeypatch.setattr(map_cache_mod, "release_map_spec", _tracked_release)
    monkeypatch.setattr(map_cache_mod, "load_or_build_map_spec", _tracked_load)

    # Default prefetch=False: strictly release previous before loading next.
    with MapSpecPrefetcher(paths, cache_dir=cache_dir, num_agents=4, num_rays=8) as loader:
        assert loader.prefetch_enabled is False
        seen_names = [spec.map_name for spec in loader]
    assert seen_names == ["prefetch_map_0", "prefetch_map_1", "prefetch_map_2"]
    assert events == [
        "load:prefetch_map_0",
        "release:prefetch_map_0",
        "load:prefetch_map_1",
        "release:prefetch_map_1",
        "load:prefetch_map_2",
        "release:prefetch_map_2",
    ]

    # Opt-in prefetch=True yields identical specs in order and releases cleanly on exit.
    monkeypatch.undo()
    with MapSpecPrefetcher(paths, cache_dir=cache_dir, num_agents=4, num_rays=8, prefetch=True) as loader:
        assert loader.prefetch_enabled is True
        prefetched = [(spec.map_name, int(spec.valid_area_count)) for spec in loader]
        assert loader.current is None or loader.current.map_name == "prefetch_map_2"
    assert prefetched == [("prefetch_map_0", 4), ("prefetch_map_1", 4), ("prefetch_map_2", 4)]
    assert loader.current is None


def test_early_stop_config_validation() -> None:
    """EarlyStopConfig rejects invalid patience, negative deltas, NaN/Inf, and negative min_steps."""
    assert DEFAULT_EARLY_STOP_CONFIG.patience_exams == 2
    assert DEFAULT_EARLY_STOP_CONFIG.min_reward_delta == 0.01
    assert DEFAULT_EARLY_STOP_CONFIG.stop_on_pass_and_plateau is True
    assert DEFAULT_EARLY_STOP_CONFIG.min_steps == 0

    with pytest.raises(ValueError, match="patience_exams"):
        EarlyStopConfig(patience_exams=0)
    with pytest.raises(ValueError, match="min_reward_delta"):
        EarlyStopConfig(min_reward_delta=-0.01)
    with pytest.raises(ValueError, match="min_reward_delta"):
        EarlyStopConfig(min_reward_delta=float("nan"))
    with pytest.raises(ValueError, match="min_steps"):
        EarlyStopConfig(min_steps=-1)
    with pytest.raises(ValueError, match="min_win_rate_delta"):
        EarlyStopConfig(min_win_rate_delta=-0.1)


def test_early_stop_tracker_pass_and_plateau_flow() -> None:
    """Tracker stops only once the exam passes AND reward plateaus for patience_exams."""
    tracker = EarlyStopTracker(
        EarlyStopConfig(
            patience_exams=2,
            min_reward_delta=0.05,
            stop_on_pass_and_plateau=True,
            min_steps=0,
        )
    )
    assert tracker.should_stop is False
    assert tracker.exams_seen == 0

    # Failing exams never trigger stop even after plateauing.
    d1 = tracker.record(passed=False, mean_reward=1.0, win_rate=0.2, step=100)
    assert isinstance(d1, EarlyStopDecision)
    assert d1.should_stop is False
    assert d1.stale_exams == 0
    assert d1.reason == "not_passed"

    d2 = tracker.record(passed=False, mean_reward=1.01, win_rate=0.2, step=200)
    assert d2.should_stop is False
    assert d2.stale_exams == 1

    d3 = tracker.record(passed=False, mean_reward=1.02, win_rate=0.2, step=300)
    assert d3.should_stop is False
    assert d3.stale_exams == 2
    assert d3.reason == "not_passed"

    # Passing with improvement resets stale_exams to 0 and keeps training.
    d4 = tracker.record(passed=True, mean_reward=1.5, win_rate=0.6, step=400)
    assert d4.should_stop is False
    assert d4.stale_exams == 0
    assert d4.reason == "passed_improving"
    assert d4.best_mean_reward == pytest.approx(1.5)

    # First stale passing exam waits for patience.
    d5 = tracker.record(passed=True, mean_reward=1.52, win_rate=0.61, step=500)
    assert d5.should_stop is False
    assert d5.stale_exams == 1
    assert d5.reason == "passed_waiting_patience"

    # Second consecutive stale passing exam triggers early stop.
    d6 = tracker.record(passed=True, mean_reward=1.54, win_rate=0.62, step=600)
    assert d6.should_stop is True
    assert d6.stale_exams == 2
    assert d6.reason == "passed_and_plateaued"
    assert tracker.should_stop is True

    summary = tracker.to_dict()
    assert summary["exams_seen"] == 6
    assert summary["stale_exams"] == 2
    assert summary["should_stop"] is True
    assert summary["reason"] == "passed_and_plateaued"


def test_early_stop_tracker_min_steps_and_plateau_only_mode() -> None:
    """min_steps blocks early stop until reached; stop_on_pass_and_plateau=False stops on plateau alone."""
    tracker = EarlyStopTracker(
        EarlyStopConfig(
            patience_exams=2,
            min_reward_delta=0.01,
            stop_on_pass_and_plateau=False,
            min_steps=500,
        )
    )
    tracker.record(passed=False, mean_reward=2.0, step=100)
    tracker.record(passed=False, mean_reward=2.0, step=200)
    d_early = tracker.record(passed=False, mean_reward=2.0, step=400)
    assert d_early.stale_exams == 2
    assert d_early.should_stop is False
    assert d_early.reason == "below_min_steps"

    d_stop = tracker.record(passed=False, mean_reward=2.0, step=500)
    assert d_stop.stale_exams == 3
    assert d_stop.should_stop is True
    assert d_stop.reason == "plateaued"

    tracker.reset()
    assert tracker.exams_seen == 0
    assert tracker.stale_exams == 0
    assert tracker.should_stop is False


def test_early_stop_tracker_record_exam_and_win_rate_delta() -> None:
    """record_exam accepts run_core_exam entries and respects min_win_rate_delta."""
    tracker = EarlyStopTracker(
        EarlyStopConfig(
            patience_exams=1,
            min_reward_delta=0.1,
            min_win_rate_delta=0.05,
            stop_on_pass_and_plateau=True,
        )
    )
    entry_1: dict[str, Any] = {"passed": True, "scores": {"mean_reward": 1.0, "win_rate": 0.50}}
    entry_2: dict[str, Any] = {"passed": True, "scores": {"mean_reward": 1.02, "win_rate": 0.60}}
    entry_3: dict[str, Any] = {"passed": True, "scores": {"mean_reward": 1.03, "win_rate": 0.61}}

    assert tracker.record_exam(entry_1, step=100).should_stop is False
    # Reward did not improve by 0.1, but win_rate improved by 0.10 >= 0.05 -> resets patience.
    d2 = tracker.record_exam(entry_2, step=200)
    assert d2.should_stop is False
    assert d2.stale_exams == 0
    # Neither reward nor win_rate improved enough -> stops with patience_exams=1.
    d3 = tracker.record_exam(entry_3, step=300)
    assert d3.should_stop is True
    assert d3.reason == "passed_and_plateaued"


def test_map_spec_cache_invalidates_on_builder_hash_and_source_stamp_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing code builder hash, simmap schema version, or .simsrc.json stamp invalidates the spec cache."""
    sim_dir = tmp_path / "sim_maps"
    cache_dir = tmp_path / "mapspec_cache"
    map_path = write_sim_map(_make_synthetic_sim_map("builder_hash_arena"), sim_dir)
    stamp_path = source_stamp_path(map_path)
    stamp_v1 = {
        "bsp_sha256": "a" * 64,
        "nav_sha256": "b" * 64,
        "heights": "mesh-ground-props-clip-lod-bbox",
        "build": "inferred-links-props",
        "builder": "builder-hash-v1",
    }
    stamp_path.write_text(json.dumps(stamp_v1), encoding="utf-8")

    monkeypatch.setattr(map_cache_mod, "running_builder", lambda: "builder-hash-v1")
    key_v1 = map_spec_cache_key(map_path, num_agents=4, num_rays=8, enable_rays=True)

    read_calls: list[Path] = []
    orig_read = map_cache_mod.read_sim_map

    def _counting_read(path: Path) -> SimMap:
        read_calls.append(path)
        return orig_read(path)

    monkeypatch.setattr(map_cache_mod, "read_sim_map", _counting_read)

    # First load builds and populates cache.
    first = load_or_build_map_spec(map_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True)
    assert len(read_calls) == 1

    # Second load with identical builder hash and stamp hits cache without reading .simmap.json.
    second = load_or_build_map_spec(map_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True)
    assert len(read_calls) == 1
    _assert_map_specs_bit_exact(first, second)

    # Changing running_builder() (code builder hash) invalidates cache even when map file mtime/size are unchanged.
    monkeypatch.setattr(map_cache_mod, "running_builder", lambda: "builder-hash-v2")
    key_v2 = map_spec_cache_key(map_path, num_agents=4, num_rays=8, enable_rays=True)
    assert key_v2 != key_v1

    rebuilt_code = load_or_build_map_spec(map_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True)
    assert len(read_calls) == 2
    _assert_map_specs_bit_exact(first, rebuilt_code)

    # Changing the map's .simmap.simsrc.json builder stamp invalidates cache even if .simmap.json mtime/size match.
    monkeypatch.setattr(map_cache_mod, "running_builder", lambda: "builder-hash-v1")
    stamp_v3 = {**stamp_v1, "builder": "builder-hash-v3"}
    stamp_path.write_text(json.dumps(stamp_v3), encoding="utf-8")
    key_stamp_v3 = map_spec_cache_key(map_path, num_agents=4, num_rays=8, enable_rays=True)
    assert key_stamp_v3 != key_v1

    rebuilt_stamp = load_or_build_map_spec(map_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True)
    assert len(read_calls) == 3
    _assert_map_specs_bit_exact(first, rebuilt_stamp)

    # Changing SIMMAP_SCHEMA_VERSION also invalidates the cache key.
    monkeypatch.setattr(map_cache_mod, "SIMMAP_SCHEMA_VERSION", map_cache_mod.SIMMAP_SCHEMA_VERSION + 1)
    key_schema_bump = map_spec_cache_key(map_path, num_agents=4, num_rays=8, enable_rays=True)
    assert key_schema_bump != key_stamp_v3


def test_map_spec_cache_persists_source_digest_and_loads_directly_to_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """source_digest round-trips via .mapspec.json, legacy files default to None, and device=cpu places directly."""
    from mapgen.sim.core.train_runner_config import _compute_single_map_digest, _resolve_map_specs  # noqa: PLC0415

    sim_map = _make_synthetic_sim_map("digest_and_cpu_map")
    spec = map_spec_from_simmap(sim_map, num_agents=4, num_rays=8)
    expected_digest = _compute_single_map_digest(spec)
    assert spec.source_digest is None

    prefix = tmp_path / "digest_entry"
    _, meta_path = save_map_spec_cache(spec, prefix, cache_key="digest-key")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["source_digest"] == expected_digest

    cpu_dev = jax.devices("cpu")[0]
    device_put_targets: list[jax.Device] = []
    orig_device_put = jax.device_put

    def _tracking_device_put(x: Any, device: Any = None, *args: Any, **kwargs: Any) -> Any:
        if isinstance(device, jax.Device):
            device_put_targets.append(device)
        return orig_device_put(x, device, *args, **kwargs)

    monkeypatch.setattr(jax, "device_put", _tracking_device_put)
    loaded_cpu = load_map_spec_cache(prefix, expected_cache_key="digest-key", device=cpu_dev)
    monkeypatch.undo()

    assert loaded_cpu.source_digest == expected_digest
    assert _compute_single_map_digest(loaded_cpu) == expected_digest
    assert device_put_targets
    assert all(d == cpu_dev for d in device_put_targets)
    for leaf in jax.tree_util.tree_leaves(loaded_cpu.tables):
        if isinstance(leaf, jax.Array):
            assert leaf.devices() == {cpu_dev}

    # Older cache metadata without source_digest falls back cleanly to None.
    meta.pop("source_digest")
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    loaded_legacy = load_map_spec_cache(prefix, expected_cache_key="digest-key", device=cpu_dev)
    assert loaded_legacy.source_digest is None
    assert _compute_single_map_digest(loaded_legacy) == expected_digest

    # Multi-map path resolution loads cached maps in parallel on CPU while preserving exact order.
    sim_dir = tmp_path / "multi_maps"
    cache_dir = tmp_path / "multi_cache"
    paths = [
        write_sim_map(_make_synthetic_sim_map(f"par_map_{i}", offset_x=float(i * 64.0)), sim_dir) for i in range(3)
    ]
    for p in paths:
        load_or_build_map_spec(p, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True, device=cpu_dev)

    resolved = _resolve_map_specs(
        paths,
        num_agents=4,
        num_rays=8,
        enable_rays=True,
        map_cache_dir=cache_dir,
    )
    assert [s.map_name for s in resolved] == ["par_map_0", "par_map_1", "par_map_2"]
    for s in resolved:
        assert s.source_digest is not None
        assert s.origin_xy.devices() == {cpu_dev}


def test_map_spec_sparse_walk_and_packed_bool_roundtrip_and_size(tmp_path: Path) -> None:
    """Large sparse walk tables and bool sight tables compress >10x and round-trip bit-exact with digest parity."""
    from mapgen.sim.core.train_runner_config import _compute_single_map_digest  # noqa: PLC0415

    n = 2048
    rng = np.random.default_rng(12345)

    walk_next = np.full((n, n), -1, dtype=np.int32)
    walk_dist = np.full((n, n), np.float32(np.inf), dtype=np.float32)
    diag = np.arange(n, dtype=np.int32)
    walk_next[diag, diag] = diag
    walk_dist[diag, diag] = np.float32(0.0)

    # Populate 20 target columns + direct neighbor edges (~1% density, mirroring large real maps).
    target_cols = np.linspace(0, n - 1, 20, dtype=np.int32)
    walk_next[:, target_cols] = rng.integers(0, n, size=(n, target_cols.size), dtype=np.int32)
    walk_dist[:, target_cols] = rng.uniform(1.0, 5000.0, size=(n, target_cols.size)).astype(np.float32)
    walk_next[diag[:-1], diag[1:]] = diag[1:]
    walk_dist[diag[:-1], diag[1:]] = np.float32(128.5)

    # Exercise tricky IEEE-754 bit patterns in non-sentinel entries: -0.0, negative float, -inf, NaN.
    walk_dist[0, 5] = np.float32(-0.0)
    walk_dist[1, 5] = np.float32(-42.25)
    walk_dist[2, 5] = np.float32(-np.inf)
    walk_dist[3, 5] = np.float32(np.nan)
    walk_next[0, 5] = np.int32(0)
    walk_next[1, 5] = np.int32(-2)

    sight_table = rng.random((n, n)) < 0.15

    base = map_spec_from_simmap(_make_synthetic_sim_map("sparse_2048"), num_agents=4, num_rays=8)
    spec = base._replace(
        tables=base.tables._replace(
            walk_next=jnp.asarray(walk_next, dtype=jnp.int32),
            walk_dist=jnp.asarray(walk_dist, dtype=jnp.float32),
            sight_table=jnp.asarray(sight_table, dtype=jnp.bool_),
        ),
        source_digest=None,
    )
    expected_digest = _compute_single_map_digest(spec)

    prefix = tmp_path / "sparse_2048_entry"
    npz_path, meta_path = save_map_spec_cache(spec, prefix, cache_key="sparse-2048-key")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["schema_version"] == MAPSPEC_CACHE_SCHEMA_VERSION
    table_fields = meta["tables"]["fields"]
    assert "$sparse_2d" in table_fields["walk_next"]
    assert "$sparse_2d" in table_fields["walk_dist"]
    assert table_fields["walk_next"]["fill"] == -1
    assert table_fields["walk_dist"]["fill"] == "inf"
    assert "$packed_bool" in table_fields["sight_table"]

    raw_dense_bytes = walk_next.nbytes + walk_dist.nbytes + sight_table.nbytes
    npz_bytes = npz_path.stat().st_size
    assert npz_bytes * 10 < raw_dense_bytes, (
        f"Expected >10x compression on sparse 2048x2048 MapSpec, got {npz_bytes} vs {raw_dense_bytes}"
    )

    loaded = load_map_spec_cache(prefix, expected_cache_key="sparse-2048-key")
    _assert_map_specs_bit_exact(spec, loaded)
    assert loaded.source_digest == expected_digest
    assert _compute_single_map_digest(loaded) == expected_digest


def test_map_spec_sparse_dense_fallback_and_non_multiple_of_8_packed_bool(tmp_path: Path) -> None:
    """Dense >=25% matrices stay $leaf, all-sentinel sparse and odd-sized packed bools round-trip bit-exact."""
    rng = np.random.default_rng(7)
    base = map_spec_from_simmap(_make_synthetic_sim_map("edge_cases"), num_agents=4, num_rays=8)

    # Case 1: Dense 512x512 walk tables (>= 25% non-sentinel) fall back to $leaf; 513x513 bool uses $packed_bool.
    dense_next = rng.integers(0, 512, size=(512, 512), dtype=np.int32)
    dense_dist = rng.uniform(0.0, 100.0, size=(512, 512)).astype(np.float32)
    odd_sight = rng.random((513, 513)) < 0.5
    spec_dense = base._replace(
        tables=base.tables._replace(
            walk_next=jnp.asarray(dense_next, dtype=jnp.int32),
            walk_dist=jnp.asarray(dense_dist, dtype=jnp.float32),
            sight_table=jnp.asarray(odd_sight, dtype=jnp.bool_),
        ),
    )
    prefix_dense = tmp_path / "dense_and_odd_bool"
    _, meta_dense_path = save_map_spec_cache(spec_dense, prefix_dense, cache_key="dense-key")
    meta_dense = json.loads(meta_dense_path.read_text(encoding="utf-8"))
    assert "$leaf" in meta_dense["tables"]["fields"]["walk_next"]
    assert "$leaf" in meta_dense["tables"]["fields"]["walk_dist"]
    assert "$packed_bool" in meta_dense["tables"]["fields"]["sight_table"]
    _assert_map_specs_bit_exact(spec_dense, load_map_spec_cache(prefix_dense, expected_cache_key="dense-key"))

    # Case 2: All-sentinel 512x512 walk tables (0 non-zeros) use $sparse_2d and round-trip cleanly.
    empty_next = np.full((512, 512), -1, dtype=np.int32)
    empty_dist = np.full((512, 512), np.float32(np.inf), dtype=np.float32)
    spec_empty = base._replace(
        tables=base.tables._replace(
            walk_next=jnp.asarray(empty_next, dtype=jnp.int32),
            walk_dist=jnp.asarray(empty_dist, dtype=jnp.float32),
        ),
    )
    prefix_empty = tmp_path / "all_sentinel"
    _, meta_empty_path = save_map_spec_cache(spec_empty, prefix_empty, cache_key="empty-key")
    meta_empty = json.loads(meta_empty_path.read_text(encoding="utf-8"))
    assert "$sparse_2d" in meta_empty["tables"]["fields"]["walk_next"]
    assert "$sparse_2d" in meta_empty["tables"]["fields"]["walk_dist"]
    _assert_map_specs_bit_exact(spec_empty, load_map_spec_cache(prefix_empty, expected_cache_key="empty-key"))


def _make_large_chain_sim_map(num_areas: int) -> SimMap:
    """Build a synthetic ``num_areas``-area chain SimMap with non-multiple-of-8 bit-packed visibility."""
    rng = np.random.default_rng(42)
    packed_vis = np.packbits((rng.random((num_areas, num_areas)) < 0.2).astype(np.uint8), axis=1)
    areas = tuple(
        SimArea(
            id=i + 1,
            center=(float(i * 64), 0.0, 0.0),
            attributes=0,
            corners=(
                (float(i * 64), 0.0, 0.0),
                (float((i + 1) * 64), 0.0, 0.0),
                (float((i + 1) * 64), 64.0, 0.0),
                (float(i * 64), 64.0, 0.0),
            ),
            place=None,
        )
        for i in range(num_areas)
    )
    edges = tuple(
        SimEdge(source=i + 1, target=i + 2, distance=64.0, seconds=0.4, kind="walk") for i in range(num_areas - 1)
    )
    stages = (
        SimStage(
            index=0,
            objective=SimObjective(kind="capture_zone", position=areas[-1].center, nav_areas=(num_areas,)),
            attacker_spawn=SimZone(name="att", team=TEAM_SECURITY, spawn_points=(areas[0].center,), nav_areas=(1,)),
            defender_spawn=SimZone(
                name="def", team=TEAM_INSURGENT, spawn_points=(areas[-1].center,), nav_areas=(num_areas,)
            ),
        ),
    )
    return SimMap(
        map_name=f"cold_hint_{num_areas}",
        attacking_team=TEAM_SECURITY,
        areas=areas,
        edges=edges,
        visibility=packed_vis,
        stages=stages,
    )


def test_cold_build_cpu_walk_and_packed_sight_hints_match_dense_roundtrip_bit_exact(tmp_path: Path) -> None:
    """Large-map CPU walk hints, packed sight hints, and cold cache build match dense fallback byte-for-byte."""
    from mapgen.sim.core.map_bridge import _build_sight_table_with_packed  # noqa: PLC0415
    from mapgen.sim.core.map_bridge_nav import (  # noqa: PLC0415
        _compute_walk_matrices,
        _compute_walk_matrices_with_hints,
    )

    num_areas = 300
    area_cap = 512
    cpu_dev = jax.devices("cpu")[0]
    src_list = [*range(num_areas - 1), *range(1, num_areas), 0, 0]
    dst_list = [*range(1, num_areas), *range(num_areas - 1), 1, 1]
    dist_list = [64.0] * (2 * (num_areas - 1)) + [999.0, 32.0]
    edge_src = np.asarray(src_list, dtype=np.int32)
    edge_dst = np.asarray(dst_list, dtype=np.int32)
    edge_dist = np.asarray(dist_list, dtype=np.float32)
    targets = [0, 150, 299]

    ref_next, ref_dist = _compute_walk_matrices(
        num_areas,
        edge_src,
        edge_dst,
        edge_dist,
        area_cap,
        max_all_pairs_areas=64,
        target_indices=targets,
    )
    got_next_j, got_dist_j, next_hint, dist_hint = _compute_walk_matrices_with_hints(
        num_areas,
        edge_src,
        edge_dst,
        edge_dist,
        area_cap,
        max_all_pairs_areas=64,
        target_indices=targets,
        device=cpu_dev,
        collect_hints=True,
    )
    assert got_next_j.devices() == {cpu_dev}
    assert got_dist_j.devices() == {cpu_dev}
    assert np.array_equal(np.asarray(got_next_j), ref_next)
    assert np.array_equal(np.asarray(got_dist_j), ref_dist)
    assert next_hint is not None
    assert dist_hint is not None

    r_n, c_n = np.nonzero(ref_next != np.int32(-1))
    assert np.array_equal(next_hint.rows, r_n.astype(np.int32))
    assert np.array_equal(next_hint.cols, c_n.astype(np.int32))
    assert np.array_equal(next_hint.vals, ref_next[r_n, c_n])

    r_d, c_d = np.nonzero(ref_dist != np.float32(np.inf))
    assert np.array_equal(dist_hint.rows, r_d.astype(np.int32))
    assert np.array_equal(dist_hint.cols, c_d.astype(np.int32))
    assert np.array_equal(dist_hint.vals, ref_dist[r_d, c_d])

    large_map = _make_large_chain_sim_map(num_areas)
    sight_out, sight_hint = _build_sight_table_with_packed(large_map, num_areas, area_cap)
    assert sight_hint is not None
    assert np.array_equal(sight_hint.packed, np.packbits(sight_out.ravel()))

    map_path = write_sim_map(large_map, tmp_path / "sim_maps")
    cache_dir = tmp_path / "cache"
    built_cold = load_or_build_map_spec(map_path, cache_dir=cache_dir, num_agents=4, num_rays=8, device=cpu_dev)
    for leaf in jax.tree_util.tree_leaves(built_cold.tables):
        if isinstance(leaf, jax.Array):
            assert leaf.devices() == {cpu_dev}

    meta_files = list(cache_dir.glob("*.mapspec.json"))
    assert len(meta_files) == 1
    cold_meta = json.loads(meta_files[0].read_text(encoding="utf-8"))
    assert built_cold.tables.walk_target_col is not None
    assert (built_cold.tables.walk_next.shape, built_cold.tables.walk_dist.shape) == ((area_cap, 512), (area_cap, 512))
    assert built_cold.tables.sight_table is not None
    assert (built_cold.tables.sight_table.dtype, built_cold.tables.sight_table.shape) == (
        jnp.uint8,
        (area_cap, area_cap // 8),
    )

    _, fallback_meta_path = save_map_spec_cache(
        built_cold,
        tmp_path / "fallback_save",
        cache_key=cold_meta["cache_key"],
    )
    assert cold_meta == json.loads(fallback_meta_path.read_text(encoding="utf-8"))

    reloaded = load_or_build_map_spec(map_path, cache_dir=cache_dir, num_agents=4, num_rays=8, device=cpu_dev)
    _assert_map_specs_bit_exact(built_cold, reloaded)


def test_mapspec_builder_code_digest_is_deterministic_and_path_independent(tmp_path: Path) -> None:
    """Table-builder code digest depends on module names and raw bytes, never absolute directory paths."""
    live_a = map_cache_mod.compute_mapspec_builder_code_digest()
    live_b = map_cache_mod.compute_mapspec_builder_code_digest()
    assert len(live_a) == 64
    assert live_a == live_b
    assert map_cache_mod._mapspec_builder_code_digest() == live_a

    # Identical module trees under two different absolute directories produce the same digest.
    sample_modules = ("mapgen.sim.core.map_bridge", "mapgen.sim.core.map_cache")
    root_a = tmp_path / "checkout_alpha" / "src" / "mapgen"
    root_b = tmp_path / "other" / "nested" / "checkout_beta" / "mapgen"
    for root in (root_a, root_b):
        core_dir = root / "sim" / "core"
        core_dir.mkdir(parents=True)
        (core_dir / "map_bridge.py").write_bytes(b"def build():\n    return 1\n")
        (core_dir / "map_cache.py").write_bytes(b"SCHEMA = 1\n")

    digest_a = map_cache_mod.compute_mapspec_builder_code_digest(package_root=root_a, modules=sample_modules)
    digest_b = map_cache_mod.compute_mapspec_builder_code_digest(
        package_root=root_b,
        modules=tuple(reversed(sample_modules)),
    )
    assert digest_a == digest_b

    # Editing a single byte in any builder module changes the digest.
    (root_b / "sim" / "core" / "map_bridge.py").write_bytes(b"def build():\n    return 2\n")
    digest_modified = map_cache_mod.compute_mapspec_builder_code_digest(package_root=root_b, modules=sample_modules)
    assert digest_modified != digest_a


def test_map_spec_cache_invalidates_when_builder_code_digest_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing the table-builder code digest changes the cache key and forces a cache rebuild."""
    sim_dir = tmp_path / "sim_maps"
    cache_dir = tmp_path / "mapspec_cache"
    map_path = write_sim_map(_make_synthetic_sim_map("code_digest_arena"), sim_dir)

    read_calls: list[Path] = []
    orig_read = map_cache_mod.read_sim_map

    def _counting_read(path: Path) -> SimMap:
        read_calls.append(path)
        return orig_read(path)

    monkeypatch.setattr(map_cache_mod, "read_sim_map", _counting_read)
    monkeypatch.setattr(map_cache_mod, "_mapspec_builder_code_digest", lambda: "1" * 64)

    key_v1 = map_spec_cache_key(map_path, num_agents=4, num_rays=8, enable_rays=True)
    first = load_or_build_map_spec(map_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True)
    assert len(read_calls) == 1

    # Same digest hits disk cache without re-reading the source map.
    second = load_or_build_map_spec(map_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True)
    assert len(read_calls) == 1
    _assert_map_specs_bit_exact(first, second)

    # A changed builder code digest invalidates the stale cache entry without any schema version bump.
    monkeypatch.setattr(map_cache_mod, "_mapspec_builder_code_digest", lambda: "2" * 64)
    key_v2 = map_spec_cache_key(map_path, num_agents=4, num_rays=8, enable_rays=True)
    assert key_v2 != key_v1

    rebuilt = load_or_build_map_spec(map_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True)
    assert len(read_calls) == 2
    _assert_map_specs_bit_exact(first, rebuilt)


def test_map_spec_foliage_sidecar_load_pad_and_cache_invalidation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """MapSpec loads .simfoliage.json shifted to map-local coords, warns if missing, and pads across maps."""
    sim_dir = tmp_path / "sim_maps"
    cache_dir = tmp_path / "mapspec_cache"
    map_a_path = write_sim_map(_make_synthetic_sim_map("foliage_arena"), sim_dir)
    map_b_path = write_sim_map(_make_synthetic_sim_map("bare_arena"), sim_dir)
    map_c_path = write_sim_map(_make_synthetic_sim_map("empty_foliage_arena"), sim_dir)

    digest = "a" * 64
    (sim_dir / "foliage_arena.simmap.simsrc.json").write_text(json.dumps({"bsp_sha256": digest}), encoding="utf-8")
    foliage_path = sim_dir / f"foliage_arena{foliage.SUFFIX}"
    plant_v1 = foliage.foliage_of([[120.0, 80.0, 42.62, 55.44, 1.0]])
    foliage.write_foliage(plant_v1, digest, foliage_path)

    # Empty .simfoliage.json (plantless map) loads with no warning and foliage_spheres=None.
    (sim_dir / "empty_foliage_arena.simmap.simsrc.json").write_text(
        json.dumps({"bsp_sha256": digest}), encoding="utf-8"
    )
    foliage.write_foliage(foliage.foliage_of(), digest, sim_dir / f"empty_foliage_arena{foliage.SUFFIX}")

    key_v1 = map_spec_cache_key(map_a_path, num_agents=4, num_rays=8, enable_rays=True)
    with caplog.at_level(logging.WARNING, logger="mapgen.sim.core.map_bridge"):
        spec_a = load_or_build_map_spec(map_a_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True)
        spec_c = load_or_build_map_spec(map_c_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True)
        assert not caplog.records
        spec_b = load_or_build_map_spec(map_b_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True)
    assert any("bare_arena" in r.getMessage() for r in caplog.records)
    assert spec_a.tables.foliage_spheres is not None
    assert spec_b.tables.foliage_spheres is None
    # Plantless map with .simfoliage.json ("balls": []) stores an empty (0, 4) array, distinct from missing (None).
    assert spec_c.tables.foliage_spheres is not None
    assert spec_c.tables.foliage_spheres.shape == (0, 4)
    origin = np.asarray(spec_a.origin_xy, dtype=np.float32)
    np.testing.assert_allclose(
        np.asarray(spec_a.tables.foliage_spheres),
        [[120.0 - origin[0], 80.0 - origin[1], 42.62, 55.44]],
        atol=1e-3,
    )

    # Cached reload is bit-exact.
    spec_a_cached = load_or_build_map_spec(map_a_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True)
    _assert_map_specs_bit_exact(spec_a, spec_a_cached)

    # Multi-map padding gives both maps identical (1, 4) foliage_spheres with inert zeros on bare_arena.
    padded_a, padded_b = pad_map_specs_to_common_shape([spec_a, spec_b])
    assert padded_a.tables.foliage_spheres is not None
    assert padded_b.tables.foliage_spheres is not None
    assert padded_a.tables.foliage_spheres.shape == (1, 4)
    assert padded_b.tables.foliage_spheres.shape == (1, 4)
    np.testing.assert_allclose(np.asarray(padded_b.tables.foliage_spheres), np.zeros((1, 4), dtype=np.float32))

    # Updating .simfoliage.json invalidates the cache key and reloads the new spheres.
    plant_v2 = foliage.foliage_of([[120.0, 80.0, 42.62, 55.44, 1.0], [200.0, 90.0, 28.05, 39.51, 1.0]])
    foliage.write_foliage(plant_v2, digest, foliage_path)
    key_v2 = map_spec_cache_key(map_a_path, num_agents=4, num_rays=8, enable_rays=True)
    assert key_v2 != key_v1
    spec_a_v2 = load_or_build_map_spec(map_a_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True)
    assert spec_a_v2.tables.foliage_spheres is not None
    assert spec_a_v2.tables.foliage_spheres.shape == (2, 4)

    # Mismatched bsp_sha256 raises FoliageError.
    foliage.write_foliage(plant_v2, "b" * 64, foliage_path)
    with pytest.raises(foliage.FoliageError):
        load_or_build_map_spec(map_a_path, cache_dir=None, num_agents=4, num_rays=8, enable_rays=True)

    # Missing .simmap.simsrc.json (and no BSP) refuses unverified .simfoliage.json.
    (sim_dir / "foliage_arena.simmap.simsrc.json").unlink()
    with pytest.raises(foliage.FoliageError):
        load_or_build_map_spec(map_a_path, cache_dir=None, num_agents=4, num_rays=8, enable_rays=True)


def test_map_spec_require_foliage_raises_even_on_warm_cache(tmp_path: Path) -> None:
    """require_foliage=True raises FoliageError on warm cache if missing, but allows verified empty sidecars."""
    sim_dir = tmp_path / "sim_maps"
    cache_dir = tmp_path / "mapspec_cache"
    bare_path = write_sim_map(_make_synthetic_sim_map("bare_req_arena"), sim_dir)
    empty_path = write_sim_map(_make_synthetic_sim_map("empty_req_arena"), sim_dir)

    digest = "c" * 64
    (sim_dir / "empty_req_arena.simmap.simsrc.json").write_text(json.dumps({"bsp_sha256": digest}), encoding="utf-8")
    foliage.write_foliage(foliage.foliage_of(), digest, sim_dir / f"empty_req_arena{foliage.SUFFIX}")

    # Populate warm caches first with require_foliage=False.
    bare_spec = load_or_build_map_spec(bare_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True)
    empty_spec = load_or_build_map_spec(empty_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True)
    assert bare_spec.tables.foliage_spheres is None
    assert empty_spec.tables.foliage_spheres is not None
    assert empty_spec.tables.foliage_spheres.shape == (0, 4)

    # Warm-cache reload with require_foliage=True rejects missing sidecar, accepts verified empty sidecar.
    with pytest.raises(foliage.FoliageError):
        load_or_build_map_spec(
            bare_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True, require_foliage=True
        )
    reloaded = load_or_build_map_spec(
        empty_path, cache_dir=cache_dir, num_agents=4, num_rays=8, enable_rays=True, require_foliage=True
    )
    assert reloaded.tables.foliage_spheres is not None
    assert reloaded.tables.foliage_spheres.shape == (0, 4)


def test_foliage_adapter_and_exam_scripted_viewer_mask_wiring() -> None:
    """Adapters and exams set SimState.scripted_viewer_mask accurately for scripted vs learned policies."""
    base_spec = default_training_map_spec(num_agents=2, num_rays=16)
    caps = BucketCaps(agents=2, rays=16)
    config = SimConfig(caps=caps, enable_rays=False, enable_objectives=False, enable_explosives=False)
    state = init_empty_state(jax.random.PRNGKey(30), 1, caps)
    n_areas = int(base_spec.tables.area_centers.shape[0])
    vis = jnp.ones((n_areas, n_areas), dtype=jnp.bool_)

    # Place players 200u apart (< FOLIAGE_SCRIPTED_RANGE = 250u) with bush100medium between them.
    assert FOLIAGE_SCRIPTED_RANGE == 250.0
    bush = jnp.asarray([[100.0, 0.0, 42.62, 55.44]], dtype=jnp.float32)
    spawn_zones = jnp.asarray([[[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]]], dtype=jnp.float32)
    tables = base_spec.tables._replace(
        sight_table=vis,
        foliage_spheres=bush,
        spawn_zones=spawn_zones,
    )
    agents = state.agents._replace(
        pos=jnp.asarray([[[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]]], dtype=jnp.float32),
        yaw=jnp.asarray([[0.0, 180.0]], dtype=jnp.float32),
        stance=jnp.full((1, 2), STANCE_STAND, dtype=jnp.int8),
        alive=jnp.ones((1, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        area_idx=jnp.asarray([[0, 1]], dtype=jnp.int32),
    )

    # Direct sim_step without explicit scripted_viewer_mask blocks both viewers even if controlled_mask is set.
    sim_state = state._replace(agents=agents, controlled_mask=jnp.asarray([[True, False]], dtype=jnp.bool_))
    next_learned, _ = sim_step(
        jax.random.PRNGKey(31),
        sim_state,
        idle_sim_action(1, caps.agents),
        tables,
        config,
        skip_obs=True,
    )
    assert not bool(next_learned.perception.sight_matrix[0, 0, 1])
    assert not bool(next_learned.perception.sight_matrix[0, 1, 0])

    # Standard make_level0_env with npc_policy=scripted_sim_action has controlled_mask=None,
    # yet sets scripted_viewer_mask on both tick-0 reset and step.
    l0_config = SimConfig(caps=caps, enable_rays=True, enable_objectives=False, enable_explosives=False)
    _, reset_fn, step_fn = make_level0_env(
        tables,
        l0_config,
        batch_size=1,
        controlled_agent=0,
        npc_policy=scripted_sim_action,
        auto_reset=False,
    )
    env_state, _ = reset_fn(jax.random.PRNGKey(32), tables)
    assert env_state.controlled_mask is None
    assert not bool(env_state.perception.sight_matrix[0, 0, 1])
    assert bool(env_state.perception.sight_matrix[0, 1, 0])

    stepped_state, _ = step_fn(
        jax.random.PRNGKey(33),
        env_state,
        jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32),
        tables,
    )
    assert not bool(stepped_state.perception.sight_matrix[0, 0, 1])
    assert bool(stepped_state.perception.sight_matrix[0, 1, 0])

    # A learned checkpoint passed as npc_policy is NOT scripted: both sides stay blocked at 200u.
    def _learned_npc_stub(
        key: jax.Array, state_in: object, params_in: object, cfg_in: object, *, rules: object = None
    ) -> object:
        del key, state_in, params_in, cfg_in, rules
        return idle_sim_action(1, caps.agents)

    assert is_scripted_npc_policy(scripted_sim_action) is True
    assert is_scripted_npc_policy(_learned_npc_stub) is False
    _, learned_reset_fn, learned_step_fn = make_level0_env(
        tables,
        l0_config,
        batch_size=1,
        controlled_agent=0,
        npc_policy=_learned_npc_stub,  # ty: ignore[invalid-argument-type]
        auto_reset=False,
    )
    learned_state, _ = learned_reset_fn(jax.random.PRNGKey(34), tables)
    assert not bool(learned_state.perception.sight_matrix[0, 0, 1])
    assert not bool(learned_state.perception.sight_matrix[0, 1, 0])
    learned_after, _ = learned_step_fn(
        jax.random.PRNGKey(35),
        learned_state,
        jnp.zeros((1, FLAT_ACTION_DIM), dtype=jnp.float32),
        tables,
    )
    assert not bool(learned_after.perception.sight_matrix[0, 0, 1])
    assert not bool(learned_after.perception.sight_matrix[0, 1, 0])

    # controlled_mask_fn picking defender (agent 1) makes agent 1 trained (blocked at 200u)
    # and agent 0 scripted (sees through bush at 200u) right at tick 0.
    _, def_ctrl_reset, _ = make_level2_env(
        tables,
        config,
        batch_size=1,
        controlled_agent=1,
        controlled_mask_fn=lambda key, state, tables, config: jnp.asarray([[False, True]], dtype=jnp.bool_),
        npc_policy=scripted_sim_action,
        auto_reset=False,
    )
    def_ctrl_state, _ = def_ctrl_reset(jax.random.PRNGKey(36), tables)
    assert bool(def_ctrl_state.perception.sight_matrix[0, 0, 1])
    assert not bool(def_ctrl_state.perception.sight_matrix[0, 1, 0])

    # Scripted exam baseline marks ALL slots scripted; idle baseline marks only non-controlled slots.
    scripted_bl = _exam_reset_scripted_mask(
        1,
        2,
        controlled_agent=0,
        control_full_team=False,
        all_scripted=(jnp.int32(_BASELINE_SCRIPTED) == jnp.int32(_BASELINE_SCRIPTED)),
    )
    assert bool(jnp.all(scripted_bl))
    idle_bl = _exam_reset_scripted_mask(
        1,
        2,
        controlled_agent=0,
        control_full_team=False,
        all_scripted=(jnp.int32(_BASELINE_IDLE) == jnp.int32(_BASELINE_SCRIPTED)),
    )
    assert not bool(idle_bl[0, 0])
    assert bool(idle_bl[0, 1])


def test_l0_combat_exam_all_modes_and_mixed_pfsp_per_lane_foliage(tmp_path: Path) -> None:
    """L0 combat exam runs cleanly in policy/scripted/idle modes, and mixed PFSP sets per-lane scripted sight."""
    base_spec = default_training_map_spec(num_agents=2, num_rays=16)
    bush = jnp.asarray([[100.0, 0.0, 42.62, 55.44]], dtype=jnp.float32)
    spec_with_bush = base_spec._replace(tables=base_spec.tables._replace(foliage_spheres=bush))

    run_dir = tmp_path / "tiny_l0_run"
    cfg = CoreTrainConfig(
        iterations=1,
        horizon=2,
        batch_size=2,
        num_minibatches=2,
        num_epochs=1,
        hidden_dim=16,
        max_ticks=8,
        seed=13,
    )
    train_level0_core([spec_with_bush], run_dir, cfg)
    policy = load_core_policy(run_dir / "checkpoints" / "latest")

    # 1. L0 combat exam completes without pytree mismatch in every mode (policy, scripted, idle).
    exam_cfg = CoreExamConfig(episodes_per_map=2, seed=21)
    for mode in ("policy", "scripted", "idle"):
        metrics = evaluate_l0_combat_on_map(
            spec_with_bush,
            policy if mode == "policy" else None,
            cfg=exam_cfg,
            mode=mode,
            max_ticks=4,
        )
        assert np.isfinite(metrics.win_rate)

    # 2. Mixed PFSP defender policy (scripted_weight=0.5) sets per-lane scripted_viewer_mask:
    # lanes 0..1 are scripted (defender sees through bush at 200u), lanes 2..3 are learned (blocked at 200u).
    mixed_npc = make_pfsp_defender_npc_policy(policy, scripted_weight=0.5)
    caps = base_spec.config.caps
    l0_cfg = SimConfig(caps=caps, enable_rays=True, enable_objectives=False, enable_explosives=False)
    vis = jnp.ones((caps.areas, caps.areas), dtype=jnp.bool_)
    spawn_zones = jnp.asarray([[[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]]], dtype=jnp.float32)
    duel_tables = base_spec.tables._replace(
        sight_table=vis,
        sight_bvh=None,
        foliage_spheres=bush,
        spawn_zones=spawn_zones,
        spawn_points=None,
    )
    _, reset_fn, step_fn = make_level0_env(
        duel_tables,
        l0_cfg,
        batch_size=4,
        controlled_agent=0,
        npc_policy=mixed_npc,
        auto_reset=False,
    )
    st0, _ = reset_fn(jax.random.PRNGKey(40), duel_tables)
    assert st0.scripted_viewer_mask is not None
    np.testing.assert_array_equal(
        np.asarray(st0.scripted_viewer_mask),
        [[False, True], [False, True], [False, False], [False, False]],
    )
    # Controlled attacker (agent 0) blocked on all 4 lanes; defender (agent 1) sees ONLY on scripted lanes 0..1.
    np.testing.assert_array_equal(np.asarray(st0.perception.sight_matrix[:, 0, 1]), [False, False, False, False])
    np.testing.assert_array_equal(np.asarray(st0.perception.sight_matrix[:, 1, 0]), [True, True, False, False])

    st1, _ = step_fn(jax.random.PRNGKey(41), st0, jnp.zeros((4, FLAT_ACTION_DIM), dtype=jnp.float32), duel_tables)
    np.testing.assert_array_equal(np.asarray(st1.perception.sight_matrix[:, 0, 1]), [False, False, False, False])
    np.testing.assert_array_equal(np.asarray(st1.perception.sight_matrix[:, 1, 0]), [True, True, False, False])
