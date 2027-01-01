"""Regression tests for multi-map unified-core training, real weapon tables, and weapon observations."""

from __future__ import annotations

import gc
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen import cli
from mapgen.sim import jaxcache
from mapgen.sim.core import (
    OBS_LAYOUT_VERSION,
    WEAPON_OBS_DIM,
    CoreTrainConfig,
    MapSpec,
    SimConfig,
    SimStaticTables,
    bucket_caps_for,
    build_obs,
    default_game_weapon_stats_doc,
    default_training_map_spec,
    load_core_policy,
    map_spec_from_simmap,
    obs_dim,
    release_map_spec,
    sim_reset,
    sim_step,
    train_level0_core,
)
from mapgen.sim.core import map_bridge as map_bridge_mod
from mapgen.sim.core import train_runner as runner_mod
from mapgen.sim.core import train_runner_loop as loop_mod
from mapgen.sim.core.ballistics import BallisticsTables, default_ballistics_tables
from mapgen.sim.core.map_bridge import (
    WEAPON_OBS_COLUMNS as MAP_BRIDGE_WEAPON_OBS_COLUMNS,
)
from mapgen.sim.core.map_bridge import (
    _build_ballistics_from_weapon_stats,
    _extract_weapon_row,
    _pad_nd_jax,
    default_game_weapon_timings_doc,
    extract_weapon_row,
)
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.rays_pallas import HULL_RAY_PACKED_NAN
from mapgen.sim.core.state import NO_INDEX, TEAM_INSURGENT, TEAM_SECURITY
from mapgen.sim.core.step import BASE_OBS_DIM, TACTICAL_OBS_DIM, WEAPON_OBS_COLUMNS, idle_sim_action
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix


def _make_two_area_spec(
    name: str,
    *,
    num_agents: int = 4,
    num_rays: int = 8,
    extra_areas: int = 0,
    obj_x: float = 200.0,
    origin_xy: tuple[float, float] = (0.0, 0.0),
    weapon_stats_doc: dict[str, Any] | None = None,
) -> MapSpec:
    """Build a minimal walkable MapSpec with configurable area count and objective position."""
    n_areas = 2 + extra_areas
    n_edges = 2
    caps = bucket_caps_for(areas=n_areas, edges=n_edges, agents=num_agents, rays=num_rays)
    centers = jnp.zeros((caps.areas, 3), dtype=jnp.float32)
    centers = centers.at[0].set(jnp.asarray([-obj_x, 0.0, 0.0], dtype=jnp.float32))
    centers = centers.at[1].set(jnp.asarray([obj_x, 0.0, 0.0], dtype=jnp.float32))
    rects = jnp.zeros((caps.areas, 4), dtype=jnp.float32)
    rects = rects.at[0].set(jnp.asarray([-obj_x - 100.0, -100.0, -obj_x + 100.0, 100.0], dtype=jnp.float32))
    rects = rects.at[1].set(jnp.asarray([obj_x - 100.0, -100.0, obj_x + 100.0, 100.0], dtype=jnp.float32))
    for i in range(2, n_areas):
        centers = centers.at[i].set(jnp.asarray([0.0, 100.0 * float(i), 0.0], dtype=jnp.float32))
    edge_src = jnp.zeros((caps.edges,), dtype=jnp.int32).at[0].set(0).at[1].set(1)
    edge_dst = jnp.zeros((caps.edges,), dtype=jnp.int32).at[0].set(1).at[1].set(0)
    edge_flags = jnp.zeros((caps.edges,), dtype=jnp.int16).at[0].set(1).at[1].set(1)
    walk_next = jnp.full((caps.areas, caps.areas), -1, dtype=jnp.int32)
    walk_next = walk_next.at[0, 0].set(0).at[0, 1].set(1).at[1, 0].set(0).at[1, 1].set(1)
    walk_dist = jnp.full((caps.areas, caps.areas), jnp.inf, dtype=jnp.float32)
    walk_dist = walk_dist.at[0, 0].set(0.0).at[0, 1].set(2.0 * obj_x).at[1, 0].set(2.0 * obj_x).at[1, 1].set(0.0)
    wt = _build_ballistics_from_weapon_stats(weapon_stats_doc)
    tables = SimStaticTables(
        area_centers=centers,
        area_rects=rects,
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_flags=edge_flags,
        walk_next=walk_next,
        walk_dist=walk_dist,
        num_areas=jnp.asarray(n_areas, dtype=jnp.int32),
        num_edges=jnp.asarray(n_edges, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        weapon_tables=wt,
        objective_zones=jnp.asarray([[obj_x, 0.0, 0.0, 96.0, 0.0]], dtype=jnp.float32),
        spawn_zones=jnp.asarray([[[-obj_x, 0.0, 0.0], [obj_x, 0.0, 0.0]]], dtype=jnp.float32),
    )
    config = SimConfig(caps=caps, enable_rays=True)
    rules = ObjectiveRules(num_stages=1, stage_is_cache=(False,), attacking_team=TEAM_SECURITY)
    return MapSpec(
        map_name=name,
        tables=tables,
        config=config,
        rules=rules,
        origin_xy=jnp.asarray(origin_xy, dtype=jnp.float32),
        cell_size=16.0,
        wall_flags=jnp.zeros((4, 4), dtype=jnp.bool_),
        cover_flags=jnp.zeros((4, 4), dtype=jnp.bool_),
        valid_area_count=n_areas,
        valid_edge_count=n_edges,
        valid_door_count=0,
        valid_breakable_count=0,
    )


def _minimal_simmap(name: str) -> SimMap:
    """Build a minimal valid SimMap suitable for map_spec_from_simmap tests."""
    a0 = SimArea(
        id=0,
        center=(-160.0, 0.0, 0.0),
        attributes=0,
        corners=((-260.0, -80.0, 0.0), (-60.0, -80.0, 0.0), (-60.0, 80.0, 0.0), (-260.0, 80.0, 0.0)),
        place="room_0",
    )
    a1 = SimArea(
        id=1,
        center=(160.0, 0.0, 0.0),
        attributes=0,
        corners=((60.0, -80.0, 0.0), (260.0, -80.0, 0.0), (260.0, 80.0, 0.0), (60.0, 80.0, 0.0)),
        place="room_1",
    )
    vis = visibility_matrix([0, 1], {0: [0, 1], 1: [0, 1]})
    return SimMap(
        map_name=name,
        areas=(a0, a1),
        edges=(
            SimEdge(source=0, target=1, distance=320.0, seconds=1.0, kind="walk"),
            SimEdge(source=1, target=0, distance=320.0, seconds=1.0, kind="walk"),
        ),
        visibility=vis,
        attacking_team=TEAM_SECURITY,
        stages=(
            SimStage(
                index=0,
                objective=SimObjective(kind="capture_zone", position=(160.0, 0.0, 0.0), nav_areas=(1,)),
                attacker_spawn=SimZone(
                    name="att", team=TEAM_SECURITY, spawn_points=((-160.0, 0.0, 0.0),), nav_areas=(0,)
                ),
                defender_spawn=SimZone(
                    name="def", team=TEAM_INSURGENT, spawn_points=((160.0, 0.0, 0.0),), nav_areas=(1,)
                ),
            ),
        ),
    )


def _two_gun_weapon_doc(*, gun_b_damage: float, gun_b_rpm: float = 400.0, gun_b_clip: float = 12.0) -> dict[str, Any]:
    """Build a minimal two-gun weapon_stats mapping where gun B is parameterized."""
    return {
        "ammo": {
            "ammo_a": {
                "damage/100": 40.0,
                "damage/2000": 20.0,
                "damagehitgroups/hitgroup_chest": 1.0,
                "damagehitgroups/hitgroup_head": 4.0,
                "damagehitgroups/hitgroup_leftarm": 0.7,
                "penetrationpower/10": 150.0,
                "suppressionincrement": 25.0,
                "magsize": 30.0,
            },
            "ammo_b": {
                "damage/250": gun_b_damage,
                "damage/4000": max(1.0, gun_b_damage * 0.5),
                "damagehitgroups/hitgroup_chest": 1.0,
                "damagehitgroups/hitgroup_head": 3.0,
                "damagehitgroups/hitgroup_leftarm": 0.8,
                "penetrationpower/10": 600.0,
                "suppressionincrement": 75.0,
                "magsize": gun_b_clip,
            },
        },
        "weapons": {
            "weapon_alpha": {
                "ammo": "ammo_a",
                "values": {
                    "rounds_per_minute": 700.0,
                    "ammo_clip/clip_max_rounds": 30.0,
                    "ballistics/spread": [0.15, 0.15, 0.15],
                    "recoil/recoil_vertical_range": [1.5, 2.5],
                    "recoil/recoil_lateral_range": [-0.6, 0.8],
                    "recoil/recoil_rest_rate": 5.0,
                },
            },
            "weapon_beta": {
                "ammo": "ammo_b",
                "values": {
                    "rounds_per_minute": gun_b_rpm,
                    "ammo_clip/clip_max_rounds": gun_b_clip,
                    "ballistics/spread": [0.5, 0.5, 0.5],
                    "recoil/recoil_vertical_range": [4.0, 6.0],
                    "recoil/recoil_lateral_range": [-1.5, 2.0],
                    "recoil/recoil_rest_rate": 8.0,
                },
            },
        },
    }


def _flat_params_vector(params: Any) -> np.ndarray:
    """Flatten all array leaves of a parameter PyTree into one float32 vector."""
    leaves = jax.tree.leaves(params)
    return np.concatenate([np.asarray(leaf, dtype=np.float32).reshape(-1) for leaf in leaves])


@pytest.fixture(scope="module")
def two_area_spec_alpha() -> MapSpec:
    return _make_two_area_spec("alpha_arena", num_agents=4, num_rays=8, extra_areas=0, obj_x=150.0)


@pytest.fixture(scope="module")
def two_area_spec_bravo() -> MapSpec:
    return _make_two_area_spec("bravo_arena", num_agents=4, num_rays=8, extra_areas=70, obj_x=1400.0)


def test_multimap_training_uses_all_maps_and_records_metadata(
    tmp_path: Path,
    two_area_spec_alpha: MapSpec,
    two_area_spec_bravo: MapSpec,
) -> None:
    """Training on [map_a, map_b] (with distinct bucket sizes) uses both maps and records both names."""
    map_a = two_area_spec_alpha
    map_b = two_area_spec_bravo
    assert map_a.config.caps.areas != map_b.config.caps.areas

    cfg = CoreTrainConfig(
        iterations=2,
        batch_size=2,
        horizon=2,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        decision_stride=1,
        checkpoint_every=0,
        seed=23,
    )
    meta_only_cfg = CoreTrainConfig(
        iterations=0,
        batch_size=2,
        horizon=2,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        decision_stride=1,
        checkpoint_every=0,
        seed=23,
    )
    res_single = train_level0_core([map_a], tmp_path / "single", cfg)
    res_multi = train_level0_core([map_a, map_b], tmp_path / "multi", cfg)
    res_multi_repeat = train_level0_core([map_a, map_b], tmp_path / "multi_repeat", meta_only_cfg)
    res_reversed = train_level0_core([map_b, map_a], tmp_path / "reversed", meta_only_cfg)

    assert res_single.checkpoint_path is not None
    assert res_multi.checkpoint_path is not None
    assert res_multi_repeat.checkpoint_path is not None
    assert res_reversed.checkpoint_path is not None

    pol_single = load_core_policy(res_single.checkpoint_path)
    pol_multi = load_core_policy(res_multi.checkpoint_path)
    pol_repeat = load_core_policy(res_multi_repeat.checkpoint_path)
    pol_rev = load_core_policy(res_reversed.checkpoint_path)

    # Second map must measurably alter trained weights and metrics (not ignored after map_a).
    w_single = _flat_params_vector(pol_single.params)
    w_multi = _flat_params_vector(pol_multi.params)
    assert float(np.max(np.abs(w_multi - w_single))) > 1e-6

    rows_multi = [
        json.loads(line) for line in res_multi.metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert [int(r["map_idx"]) for r in rows_multi] == [0, 1]

    # Checkpoint extra_meta and run.json record all trained maps and deterministic combined digest.
    extra_single = pol_single.meta["extra_meta"]
    extra_multi = pol_multi.meta["extra_meta"]
    extra_repeat = pol_repeat.meta["extra_meta"]
    extra_rev = pol_rev.meta["extra_meta"]
    assert extra_single["maps"] == ["alpha_arena"]
    assert extra_multi["maps"] == ["alpha_arena", "bravo_arena"]
    assert extra_multi["map_digest"] == extra_repeat["map_digest"]
    assert extra_multi["map_digest"] != extra_single["map_digest"]
    assert extra_multi["map_digest"] != extra_rev["map_digest"]

    run_info = json.loads(res_multi.run_info_path.read_text(encoding="utf-8"))
    assert run_info["maps"] == ["alpha_arena", "bravo_arena"]
    assert run_info["map_digest"] == extra_multi["map_digest"]


def test_multimap_training_rejects_mismatched_agent_or_ray_caps(tmp_path: Path) -> None:
    """Mixing maps with different agent/ray capacities raises a clear ValueError."""
    map_r8 = _make_two_area_spec("r8_map", num_agents=4, num_rays=8)
    map_r32 = _make_two_area_spec("r32_map", num_agents=4, num_rays=32)
    cfg = CoreTrainConfig(iterations=1, batch_size=2, horizon=2, hidden_dim=8, num_minibatches=1, num_epochs=1)
    with pytest.raises(ValueError, match="agent/ray capacities"):
        train_level0_core([map_r8, map_r32], tmp_path / "mismatch", cfg)


def test_cli_sim_train_passes_all_sim_cache_maps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """mapgen sim train --sim-cache DIR forwards every sorted *.simmap.json file to core train_runner."""
    captured_maps: list[list[Path]] = []

    from mapgen.sim import trainer  # noqa: PLC0415
    from mapgen.sim.core import CoreTrainResult, train_runner  # noqa: PLC0415

    def _fake_train(maps: Any, run_dir: Path, cfg: Any) -> CoreTrainResult:
        captured_maps.append(list(maps))
        return CoreTrainResult(
            level="level0",
            run_dir=run_dir,
            steps_completed=1,
            final_metrics={"mean_reward": 0.0},
            run_info_path=run_dir / "run.json",
            metrics_path=run_dir / "metrics.jsonl",
            elapsed_seconds=0.01,
        )

    monkeypatch.setattr(train_runner, "train_level0_core", _fake_train)
    monkeypatch.setattr(cli, "_require_checks", lambda run_dir, curriculum: None)
    monkeypatch.setattr(trainer, "read_config", trainer.read_config)

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "zeta.simmap.json").write_text("{}", encoding="utf-8")
    (cache_dir / "alpha.simmap.json").write_text("{}", encoding="utf-8")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("seed: 1\nppo_iterations: 1\nrollout_episodes: 2\n", encoding="utf-8")

    rc = cli.main(
        ["sim", "train", "--config", str(cfg_path), "--run-dir", str(tmp_path / "run"), "--sim-cache", str(cache_dir)]
    )
    assert rc == 0
    assert len(captured_maps) == 1
    assert [p.name for p in captured_maps[0]] == ["alpha.simmap.json", "zeta.simmap.json"]


def test_real_weapon_table_loaded_by_default_and_fallback_when_none() -> None:
    """default_training_map_spec and map_spec_from_simmap load the real multi-gun game table by default."""
    doc = default_game_weapon_stats_doc()
    assert len(doc["weapons"]) > 1

    train_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    wt = train_spec.tables.weapon_tables
    assert isinstance(wt, BallisticsTables)
    assert int(wt.clip_size.shape[0]) > 10
    assert len(np.unique(np.asarray(wt.base_damage))) > 1
    assert len(np.unique(np.asarray(wt.spread_hip))) > 1
    assert len(np.unique(np.asarray(wt.spread_ads))) > 1
    assert len(np.unique(np.asarray(wt.recoil_pitch_per_shot))) > 1
    assert len(np.unique(np.asarray(wt.falloff_start))) > 1
    assert len(np.unique(np.asarray(wt.falloff_end))) > 1
    for leaf in jax.tree.leaves(wt):
        arr = np.asarray(leaf)
        assert arr.dtype not in (np.dtype("float64"), np.dtype("int64"), np.dtype("uint64"))
        assert bool(np.all(np.isfinite(arr)))

    sim_spec = map_spec_from_simmap(_minimal_simmap("gun_check"), num_agents=4, num_rays=8)
    assert isinstance(sim_spec.tables.weapon_tables, BallisticsTables)
    assert int(sim_spec.tables.weapon_tables.clip_size.shape[0]) == int(wt.clip_size.shape[0])

    # Explicit weapon_stats_doc=None falls back cleanly to the single synthetic default table.
    synth_spec = default_training_map_spec(num_agents=4, num_rays=8, weapon_stats_doc=None)
    assert isinstance(synth_spec.tables.weapon_tables, BallisticsTables)
    assert int(synth_spec.tables.weapon_tables.clip_size.shape[0]) == int(
        default_ballistics_tables().clip_size.shape[0]
    )
    assert int(synth_spec.tables.weapon_tables.clip_size.shape[0]) == 1


def test_sim_reset_assigns_distinct_weapons_across_agents() -> None:
    """When multiple weapons exist, sim_reset assigns distinct guns per lane from the real table."""
    spec = default_training_map_spec(num_agents=8, num_rays=8, enable_rays=True)
    state, obs = sim_reset(jax.random.key(9), spec.tables, spec.config, batch_size=2, rules=spec.rules)
    wids = np.asarray(state.agents.weapon.weapon_id)
    assert wids.shape == (2, 8)
    for b in range(2):
        assert len({int(x) for x in wids[b]}) == 8
    # Different lanes rotate across the arsenal instead of all starting at index 0.
    assert len({int(wids[b, 0]) for b in range(2)}) > 1
    wt = spec.tables.weapon_tables
    assert isinstance(wt, BallisticsTables)
    expected_clips = np.asarray(wt.clip_size)[wids]
    np.testing.assert_array_equal(np.asarray(state.agents.weapon.ammo_in_clip), expected_clips)
    assert obs.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(obs)))


def test_weapon_stats_in_obs_and_second_gun_mutation_changes_rollout_and_training(tmp_path: Path) -> None:
    """Changing the second gun's stats measurably changes obs, rollout behavior, and trained weights."""
    assert OBS_LAYOUT_VERSION == 8
    assert WEAPON_OBS_DIM == 10

    doc_low = _two_gun_weapon_doc(gun_b_damage=35.0, gun_b_rpm=300.0, gun_b_clip=10.0)
    doc_high = _two_gun_weapon_doc(gun_b_damage=180.0, gun_b_rpm=900.0, gun_b_clip=60.0)
    spec_low = _make_two_area_spec("arena_w", num_agents=4, num_rays=8, weapon_stats_doc=doc_low)
    spec_high = _make_two_area_spec("arena_w", num_agents=4, num_rays=8, weapon_stats_doc=doc_high)

    w_start = BASE_OBS_DIM + spec_low.config.caps.rays * 3 + TACTICAL_OBS_DIM
    w_sl = slice(w_start, w_start + WEAPON_OBS_DIM)
    state_low, obs_low = sim_reset(
        jax.random.key(5), spec_low.tables, spec_low.config, batch_size=2, rules=spec_low.rules
    )
    state_high, obs_high = sim_reset(
        jax.random.key(5), spec_high.tables, spec_high.config, batch_size=2, rules=spec_high.rules
    )
    assert obs_low.shape[-1] == obs_dim(spec_low.config.caps)

    wids = np.asarray(state_low.agents.weapon.weapon_id)
    has_gun_b = wids == 1
    assert bool(np.any(has_gun_b))
    assert bool(np.any(wids == 0))

    # Gun 0 observation features match; gun 1 features change according to exact normalization formulas.
    obs_low_np = np.asarray(obs_low)
    obs_high_np = np.asarray(obs_high)
    np.testing.assert_allclose(obs_low_np[wids == 0][:, w_sl], obs_high_np[wids == 0][:, w_sl], atol=1e-6)
    wt_high = spec_high.tables.weapon_tables
    assert isinstance(wt_high, BallisticsTables)
    expected_b_feats = np.asarray(
        [
            float(wt_high.base_damage[1]) / 100.0,
            float(wt_high.fire_interval[1]),
            float(wt_high.clip_size[1]) / 100.0,
            float(wt_high.reload_time_tactical[1]) / 5.0,
            float(wt_high.reload_time_dry[1]) / 5.0,
            float(wt_high.spread_hip[1]) * 10.0,
            float(wt_high.spread_ads[1]) * 100.0,
            float(wt_high.recoil_pitch_per_shot[1]) / 5.0,
            float(wt_high.falloff_start[1]) / 2500.0,
            float(wt_high.falloff_end[1]) / 5000.0,
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(obs_high_np[has_gun_b][0, w_sl], expected_b_feats, atol=1e-5)

    # Agents with weapon_id < 0 emit all-zero weapon features.
    unarmed_state = state_high._replace(
        agents=state_high.agents._replace(
            weapon=state_high.agents.weapon._replace(weapon_id=jnp.full_like(state_high.agents.weapon.weapon_id, -1))
        )
    )
    unarmed_obs = np.asarray(build_obs(unarmed_state, spec_high.config, max_ticks=100, tables=spec_high.tables))
    np.testing.assert_array_equal(unarmed_obs[:, :, w_sl], np.zeros((2, 4, WEAPON_OBS_DIM), dtype=np.float32))

    # Firing one tick produces different cooldowns/obs for gun 1 holders.
    act = idle_sim_action(2, 4)
    act = act._replace(combat=act.combat._replace(fire=jnp.ones((2, 4), dtype=jnp.bool_)))
    next_low, out_low = sim_step(jax.random.key(6), state_low, act, spec_low.tables, spec_low.config)
    next_high, out_high = sim_step(jax.random.key(6), state_high, act, spec_high.tables, spec_high.config)
    cd_diff = np.abs(
        np.asarray(next_high.agents.weapon.fire_cooldown) - np.asarray(next_low.agents.weapon.fire_cooldown)
    )
    assert float(np.max(cd_diff[has_gun_b])) > 0.05
    assert float(np.max(np.abs(np.asarray(out_high.obs) - np.asarray(out_low.obs)))) > 0.1

    # Training on the two tables produces different learned parameters.
    cfg = CoreTrainConfig(
        iterations=1,
        batch_size=2,
        horizon=2,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        decision_stride=1,
        checkpoint_every=0,
        seed=31,
    )
    res_low = train_level0_core(spec_low, tmp_path / "train_low", cfg)
    res_high = train_level0_core(spec_high, tmp_path / "train_high", cfg)
    assert res_low.checkpoint_path is not None
    assert res_high.checkpoint_path is not None
    w_low = _flat_params_vector(load_core_policy(res_low.checkpoint_path).params)
    w_high = _flat_params_vector(load_core_policy(res_high.checkpoint_path).params)
    assert float(np.max(np.abs(w_high - w_low))) > 1e-6


def test_bolt_action_and_pump_shotguns_included_with_positive_intervals() -> None:
    """All bolt-action rifles and pump shotguns appear in core's weapon table with full cycle intervals."""
    assert extract_weapon_row is _extract_weapon_row
    assert len(WEAPON_OBS_COLUMNS) == WEAPON_OBS_DIM
    assert len(set(WEAPON_OBS_COLUMNS)) == WEAPON_OBS_DIM
    assert MAP_BRIDGE_WEAPON_OBS_COLUMNS == WEAPON_OBS_COLUMNS

    doc = default_game_weapon_stats_doc()
    timings = default_game_weapon_timings_doc()
    cocking = timings["cocking"]
    weapons = doc["weapons"]
    ammo_map = doc["ammo"]

    expected_manual_weapons = (
        "weapon_doi2ins_m1897",
        "weapon_enfield",
        "weapon_gol",
        "weapon_kar98",
        "weapon_ksg",
        "weapon_m40a1",
        "weapon_m500",
        "weapon_m590",
        "weapon_mosin",
        "weapon_nova",
        "weapon_remingtonmsr",
        "weapon_spas12",
        "weapon_toz",
    )

    loaded_names = [
        name
        for name in sorted(weapons)
        if isinstance(weapons[name], dict)
        and extract_weapon_row(weapons[name], ammo_map, weapon_name=name, cocking_map=cocking) is not None
    ]
    for name in expected_manual_weapons:
        assert name in loaded_names, f"{name} missing from core weapon table"

    # Melee weapons and launchers stay excluded.
    for excluded in ("weapon_kabar", "weapon_gurkha", "weapon_defib", "weapon_rpg7", "weapon_at4"):
        assert excluded not in loaded_names

    wt = _build_ballistics_from_weapon_stats(doc)
    assert int(wt.clip_size.shape[0]) == len(loaded_names)
    name_to_idx = {name: i for i, name in enumerate(loaded_names)}

    for name in expected_manual_weapons:
        idx = name_to_idx[name]
        interval = float(wt.fire_interval[idx])
        damage = float(wt.base_damage[idx])
        clip = int(wt.clip_size[idx])
        assert np.isfinite(interval)
        assert interval > 0.5, f"{name} interval too short: {interval}"
        assert np.isfinite(damage)
        assert damage > 0.0
        assert clip > 0

    # Weapons with committed cocking timings combine fire_cycle + cocking time.
    for name in ("weapon_mosin", "weapon_kar98", "weapon_m40a1", "weapon_m590"):
        idx = name_to_idx[name]
        expected_interval = float(weapons[name]["values"]["fire_cycle"]) + float(cocking[name][""])
        assert np.isclose(float(wt.fire_interval[idx]), expected_interval, atol=1e-5)

    # Fallback when cocking timing is absent (weapon_ksg has fire_cycle and pump mode only).
    ksg_idx = name_to_idx["weapon_ksg"]
    assert float(wt.fire_interval[ksg_idx]) > float(weapons["weapon_ksg"]["values"]["fire_cycle"])


def test_multimap_cache_clear_guard_only_clears_when_bucket_caps_differ(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    two_area_spec_alpha: MapSpec,
    two_area_spec_bravo: MapSpec,
) -> None:
    """Multi-map rotation reclaims host RAM via gc.collect() and only clears XLA caches when BucketCaps differ."""
    map_same_a = two_area_spec_alpha
    map_same_b = _make_two_area_spec("same_b", num_agents=4, num_rays=8, extra_areas=0, obj_x=220.0)
    map_diff = two_area_spec_bravo
    assert map_same_a.config.caps == map_same_b.config.caps
    assert map_same_a.config.caps != map_diff.config.caps

    clear_calls = 0
    gc_calls = 0
    orig_gc_collect = gc.collect

    def _counting_clear() -> None:
        nonlocal clear_calls
        clear_calls += 1

    def _counting_gc() -> int:
        nonlocal gc_calls
        gc_calls += 1
        return orig_gc_collect()

    monkeypatch.setattr(jax, "clear_caches", _counting_clear)
    monkeypatch.setattr(gc, "collect", _counting_gc)

    # Direct release_map_spec guard checks.
    assert release_map_spec(map_same_a, map_same_b.config.caps) is False
    assert clear_calls == 0
    assert gc_calls == 1

    assert release_map_spec(map_same_a, map_diff.config.caps) is True
    assert clear_calls == 1
    assert gc_calls == 2

    assert release_map_spec(map_same_a, map_same_b.config.caps, force_clear_caches=True) is True
    assert clear_calls == 2
    assert gc_calls == 3

    # End-to-end rotating training across matching BucketCaps skips both jax.clear_caches() and gc.collect().
    clear_calls = 0
    gc_calls = 0
    cfg = CoreTrainConfig(
        iterations=2,
        batch_size=2,
        horizon=2,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        decision_stride=1,
        checkpoint_every=0,
        map_rotate_every=1,
        seed=17,
    )
    res_same = train_level0_core([map_same_a, map_same_b], tmp_path / "rot_same", cfg)
    assert res_same.steps_completed == 2
    assert clear_calls == 0
    assert gc_calls == 0

    # Rotating across differing BucketCaps triggers jax.clear_caches() and gc.collect() on map swap.
    clear_calls = 0
    gc_calls = 0
    res_diff = train_level0_core([map_same_a, map_diff], tmp_path / "rot_diff", cfg)
    assert res_diff.steps_completed == 2
    assert clear_calls == 1
    assert gc_calls == 1


@pytest.mark.parametrize(
    ("raw_arr", "target_shape", "fill_value"),
    [
        (np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), (4, 5), float("nan")),
        (np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), (4, 5), float("inf")),
        (np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), (4, 5), -16.0),
        (np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), (4, 5), 0.0),
        (np.array([[0, 1], [1, 0]], dtype=np.int32), (5, 5), NO_INDEX),
        (np.array([1, 2, 3], dtype=np.int16), (8,), 0),
        (np.array([1, 2], dtype=np.int8), (6,), 0),
        (np.array([1, 2], dtype=np.uint32), (6,), False),
        (np.array([[True, False]], dtype=np.bool_), (3, 4), False),
        (np.array([[[1, 2]]], dtype=np.int32), (2, 3, 4), HULL_RAY_PACKED_NAN),
    ],
)
def test_pad_nd_jax_device_side_matches_cpu_bit_exact(
    raw_arr: np.ndarray,
    target_shape: tuple[int, ...],
    fill_value: float | int | bool,
) -> None:
    """Device-side hoisted jnp.pad matches CPU np.pad bit-for-bit across dtypes and sentinel fills."""
    cpu_dev = jax.devices("cpu")[0]
    arr_j = jax.device_put(raw_arr, cpu_dev)
    cpu_padded = np.asarray(
        jax.device_get(_pad_nd_jax(arr_j, target_shape, fill_value=fill_value, use_device_pad=False))
    )
    dev_padded = np.asarray(
        jax.device_get(_pad_nd_jax(arr_j, target_shape, fill_value=fill_value, use_device_pad=True))
    )
    assert dev_padded.shape == target_shape
    assert dev_padded.dtype == cpu_padded.dtype == raw_arr.dtype
    assert np.array_equal(dev_padded, cpu_padded, equal_nan=True)
    assert dev_padded.tobytes() == cpu_padded.tobytes()


def test_pad_nd_jax_noop_fast_path_and_non_cpu_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """No-op shapes skip padding entirely, and non-CPU targets upload compact arrays then pad on device."""
    cpu_dev = jax.devices("cpu")[0]
    arr = jax.device_put(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), cpu_dev)

    # Matching shape takes the direct device_put fast path without calling np.pad or _jit_pad_nd_device.
    def _forbid_np_pad(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("np.pad should not be called")

    def _forbid_jit_pad(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("_jit_pad_nd_device should not be called")

    monkeypatch.setattr(map_bridge_mod.np, "pad", _forbid_np_pad)
    monkeypatch.setattr(map_bridge_mod, "_jit_pad_nd_device", _forbid_jit_pad)
    noop_out = _pad_nd_jax(arr, (2, 2), fill_value=float("nan"), device=cpu_dev)
    assert np.array_equal(np.asarray(jax.device_get(noop_out)), np.asarray(jax.device_get(arr)))

    # Non-CPU platform uploads only the compact unpadded array and invokes _jit_pad_nd_device without np.pad.
    monkeypatch.undo()
    monkeypatch.setattr(map_bridge_mod.np, "pad", _forbid_np_pad)

    class _FakeGpuDevice:
        platform = "gpu"

    fake_gpu = _FakeGpuDevice()
    uploaded_shapes: list[tuple[int, ...]] = []
    orig_device_put = jax.device_put

    def _spy_device_put(x: Any, device: Any = None, *args: Any, **kwargs: Any) -> Any:
        if device is fake_gpu:
            uploaded_shapes.append(tuple(int(d) for d in np.asarray(x).shape))
            return orig_device_put(x, cpu_dev, *args, **kwargs)
        return orig_device_put(x, device, *args, **kwargs)

    monkeypatch.setattr(jax, "device_put", _spy_device_put)
    out_gpu = _pad_nd_jax(arr, (4, 5), fill_value=float("nan"), device=cast(Any, fake_gpu))
    assert uploaded_shapes == [(2, 2), ()]
    assert out_gpu.shape == (4, 5)
    assert np.isnan(np.asarray(jax.device_get(out_gpu))[3, 4])

    # Repeated calls with NaN fill values reuse the compiled _jit_pad_nd_device executable (0 extra compiles).
    jaxcache.count_compiles()
    _pad_nd_jax(arr, (4, 5), fill_value=float("nan"), device=cast(Any, fake_gpu))
    after_first = jaxcache.compiles_so_far()
    _pad_nd_jax(arr, (4, 5), fill_value=float("nan"), device=cast(Any, fake_gpu))
    assert jaxcache.compiles_so_far() == after_first


@pytest.mark.parametrize("pad_to_common_shape", [True, False])
def test_lazy_map_carries_skips_unvisited_padding_and_matches_eager_bit_exact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pad_to_common_shape: bool,
) -> None:
    """Lazy per-map carry init skips redundant startup staging and matches eager init bit-for-bit."""
    specs = [
        _make_two_area_spec("lazy_a", num_agents=4, num_rays=8, extra_areas=0),
        _make_two_area_spec("lazy_b", num_agents=4, num_rays=8, extra_areas=2),
        _make_two_area_spec("lazy_c", num_agents=4, num_rays=8, extra_areas=4),
    ]
    tables_to_idx = {id(s.tables): idx for idx, s in enumerate(specs)}
    padded_indices: list[int] = []
    orig_pad = map_bridge_mod.pad_sim_static_tables

    def _spy_pad(tables: Any, pad_target: Any, *, device: Any = None) -> Any:
        if (idx := tables_to_idx.get(id(tables))) is not None:
            padded_indices.append(idx)
        return orig_pad(tables, pad_target, device=device)

    monkeypatch.setattr(runner_mod, "pad_sim_static_tables", _spy_pad)
    monkeypatch.setattr(loop_mod, "pad_sim_static_tables", _spy_pad)

    base_cfg = CoreTrainConfig(
        iterations=1,
        batch_size=2,
        horizon=2,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        decision_stride=1,
        checkpoint_every=0,
        map_rotate_every=1,
        seed=29,
    )

    # 1-iteration run visits only map 0: maps 1 and 2 must never be padded at startup.
    train_level0_core(
        specs, tmp_path / f"unvisited_{pad_to_common_shape}", base_cfg, pad_to_common_shape=pad_to_common_shape
    )
    if pad_to_common_shape:
        assert set(padded_indices).isdisjoint({1, 2})

    # 4-iteration run visits maps 0, 1, 2, 0: maps 1 and 2 are each padded only once (on first rotation).
    padded_indices.clear()
    cfg_rot = replace(base_cfg, iterations=4)
    res_lazy = train_level0_core(
        specs, tmp_path / f"lazy_{pad_to_common_shape}", cfg_rot, pad_to_common_shape=pad_to_common_shape
    )
    if pad_to_common_shape:
        assert (padded_indices.count(1), padded_indices.count(2)) == (1, 1)

    # Compare against eager initialization of all map_carries[1:] before entering _run_training_loop.
    monkeypatch.undo()
    orig_init = runner_mod._init_train_state_and_steps

    def _eager_init(*args: Any, **kwargs: Any) -> Any:
        train_state, train_steps, map_carries, init_carry_fn, loop_key, start_step = orig_init(*args, **kwargs)
        assert map_carries is not None
        assert init_carry_fn is not None
        assert map_carries[0] is not None
        assert all(c is None for c in map_carries[1:])
        pad_target = kwargs.get("pad_target")
        default_dev = jax.devices()[0]
        for idx in range(1, len(map_carries)):
            tables_i = (
                orig_pad(specs[idx].tables, pad_target, device=default_dev)
                if pad_target is not None
                else specs[idx].tables
            )
            map_carries[idx] = init_carry_fn(idx, tables_i)
        return train_state, train_steps, map_carries, None, loop_key, start_step

    monkeypatch.setattr(runner_mod, "_init_train_state_and_steps", _eager_init)
    res_eager = train_level0_core(
        specs, tmp_path / f"eager_{pad_to_common_shape}", cfg_rot, pad_to_common_shape=pad_to_common_shape
    )

    assert res_lazy.final_metrics == res_eager.final_metrics
    assert res_lazy.metrics_path.read_text(encoding="utf-8") == res_eager.metrics_path.read_text(encoding="utf-8")
    assert res_lazy.checkpoint_path is not None
    assert res_eager.checkpoint_path is not None
    with (
        np.load(res_lazy.checkpoint_path / "weights.npz") as lazy_w,
        np.load(res_eager.checkpoint_path / "weights.npz") as eager_w,
    ):
        assert sorted(lazy_w.files) == sorted(eager_w.files)
        for key in lazy_w.files:
            np.testing.assert_array_equal(lazy_w[key], eager_w[key])
