"""Rule-validity invariant tests for uniform initial-state and stage randomization."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core.adapters import (
    make_level1_env,
    make_level1_env_from_map_spec,
    make_level2_env_from_map_spec,
)
from mapgen.sim.core.ballistics import BallisticsTables, default_ballistics_tables
from mapgen.sim.core.exams import (
    _LOW_AMMO_MAX_ROUNDS,
    _apply_low_ammo_reset,
    make_l0_combat_env_from_map_spec,
)
from mapgen.sim.core.explosives import sample_kit_frag_stock
from mapgen.sim.core.hierarchy import make_level2_commander_env_from_map_spec
from mapgen.sim.core.map_bridge import MapSpec
from mapgen.sim.core.movement import (
    CROUCH_EYE_HEIGHT,
    MAX_PRONE_ENTER_PITCH,
    MAX_VIEW_PITCH,
    PRONE_EYE_HEIGHT,
    STAND_EYE_HEIGHT,
    WEAPON_RAISE_SECONDS,
)
from mapgen.sim.core.objectives import ObjectiveRules, counterattack_defender_spawn_stage
from mapgen.sim.core.state import (
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    SimConfig,
    SimState,
    SimStaticTables,
    bucket_caps_for,
)
from mapgen.sim.core.step import randomize_episode_stage, sim_reset
from mapgen.sim.core.train_runner import CoreTrainConfig, _prepare_core_env, default_training_map_spec
from mapgen.sim.core.train_runner_config import _build_checkpoint_extra_meta
from mapgen.sim.hullfield import CELL
from mapgen.sim.jaxsuppression import MAX_LEVEL
from mapgen.sim.limits import MAX_CROUCH_SPEED, MAX_SPEED
from mapgen.sim.movement import PRONE_SPEED
from mapgen.sim.rl_trainer_core import TrainerConfig


def _make_two_weapon_tables() -> BallisticsTables:
    """Build a two-weapon BallisticsTables with primary (30-round) and secondary (15-round) slots."""
    base = default_ballistics_tables()
    scalar_fields = {
        "armour_loss",
        "armour_hitgroup_mult",
        "armour_pen_damage_scale",
        "friendly_fire_scale",
        "friendly_fire_spawn_scale",
    }
    updates: dict[str, jax.Array | None] = {}
    for field in base._fields:
        val = getattr(base, field)
        if val is not None and field not in scalar_fields and val.ndim >= 1 and int(val.shape[0]) == 1:
            updates[field] = jnp.concatenate([val, val], axis=0)
    updates["clip_size"] = jnp.asarray([30, 15], dtype=jnp.int16)
    updates["slot_weapon_id"] = jnp.asarray([0, 1], dtype=jnp.int32)
    return base._replace(**updates)  # ty: ignore[invalid-argument-type]


def _make_multi_stage_map_spec(
    *,
    num_stages: int = 4,
    num_agents: int = 4,
    num_rays: int = 0,
    enable_rays: bool = False,
    with_secondary_slot: bool = False,
    counterattack_disable: bool = False,
) -> MapSpec:
    """Build a compact walkable multi-stage MapSpec with distinct per-stage spawns and zones."""
    n_areas = max(4, num_stages * 2)
    caps = bucket_caps_for(areas=n_areas, edges=n_areas * 2, agents=num_agents, rays=num_rays)

    centers_np = np.zeros((caps.areas, 3), dtype=np.float32)
    rects_np = np.zeros((caps.areas, 4), dtype=np.float32)
    heights_np = np.zeros((caps.areas, 2), dtype=np.float32)
    for i in range(n_areas):
        x = float(i) * 400.0
        centers_np[i] = (x, 0.0, 0.0)
        rects_np[i] = (x - 100.0, -100.0, x + 100.0, 100.0)
        heights_np[i] = (0.0, 128.0)

    walk_dist_np = np.full((caps.areas, caps.areas), np.inf, dtype=np.float32)
    walk_next_np = np.full((caps.areas, caps.areas), -1, dtype=np.int32)
    for i in range(n_areas):
        for j in range(n_areas):
            walk_dist_np[i, j] = abs(float(i - j)) * 400.0
            if i == j:
                walk_next_np[i, j] = i
            else:
                walk_next_np[i, j] = i + (1 if j > i else -1)

    sight_np = np.ones((caps.areas, caps.areas), dtype=np.bool_)

    stage_is_cache = tuple(bool(s % 2 == 1) for s in range(num_stages))
    spawn_zones_np = np.zeros((num_stages, 2, 3), dtype=np.float32)
    obj_zones_np = np.zeros((num_stages, 5), dtype=np.float32)
    for s in range(num_stages):
        att_x = float(2 * s) * 400.0
        def_x = float(2 * s + 1) * 400.0
        spawn_zones_np[s, 0] = (att_x, 0.0, 0.0)
        spawn_zones_np[s, 1] = (def_x, 0.0, 0.0)
        obj_zones_np[s] = (def_x, 0.0, 0.0, 128.0, 1.0 if stage_is_cache[s] else 0.0)

    wt = _make_two_weapon_tables() if with_secondary_slot else default_ballistics_tables()

    tables = SimStaticTables(
        area_centers=jnp.asarray(centers_np),
        area_rects=jnp.asarray(rects_np),
        area_heights=jnp.asarray(heights_np),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.asarray(walk_next_np),
        walk_dist=jnp.asarray(walk_dist_np),
        num_areas=jnp.int32(n_areas),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        sight_table=jnp.asarray(sight_np),
        weapon_tables=wt,
        objective_zones=jnp.asarray(obj_zones_np),
        spawn_zones=jnp.asarray(spawn_zones_np),
    )
    config = SimConfig(caps=caps, enable_rays=enable_rays)
    rules = ObjectiveRules(
        num_stages=num_stages,
        stage_is_cache=stage_is_cache,
        attacking_team=TEAM_SECURITY,
        counterattack_disable=counterattack_disable,
        counterattack_duration_ticks=650,
        round_time_ticks=9000,
        initial_cache_health=100.0,
    )
    return MapSpec(
        map_name="synthetic_multistage",
        tables=tables,
        config=config,
        rules=rules,
        origin_xy=jnp.zeros((2,), dtype=jnp.float32),
        cell_size=16.0,
        wall_flags=jnp.zeros((4, 4), dtype=jnp.bool_),
        cover_flags=jnp.zeros((4, 4), dtype=jnp.bool_),
        valid_area_count=n_areas,
        valid_edge_count=0,
        valid_door_count=0,
        valid_breakable_count=0,
    )


def _collect_l0_random_samples(spec: MapSpec, *, num_seeds: int = 12) -> dict[str, np.ndarray]:
    """Run ``num_seeds`` jitted L0 combat resets with randomization enabled and concatenate fields."""
    _, reset_fn, _ = make_l0_combat_env_from_map_spec(
        spec,
        engagement_range=(200.0, 800.0),
        batch_size=8,
        controlled_agent=0,
        randomize_initial_state=True,
    )
    jitted_reset = jax.jit(reset_fn)
    buckets: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "stance",
            "pitch",
            "yaw",
            "speed",
            "eye_h",
            "crouch_f",
            "w_ready",
            "health",
            "stamina",
            "stamina_max",
            "suppression",
            "slot",
            "wid",
            "clip",
            "est",
            "reserve",
            "spare_sum",
        )
    }
    for seed in range(num_seeds):
        state, obs = jitted_reset(jax.random.PRNGKey(seed), spec.tables)
        assert bool(jnp.all(jnp.isfinite(obs)))
        a = state.agents
        buckets["stance"].append(np.asarray(a.stance[:, 0]))
        buckets["pitch"].append(np.asarray(a.pitch[:, 0]))
        buckets["yaw"].append(np.asarray(a.yaw[:, 0]))
        buckets["speed"].append(np.linalg.norm(np.asarray(a.vel[:, 0, :2]), axis=-1))
        buckets["eye_h"].append(np.asarray(a.motor.eye_height[:, 0]))
        buckets["crouch_f"].append(np.asarray(a.motor.crouch_frac[:, 0]))
        buckets["w_ready"].append(np.asarray(a.motor.weapon_ready_timer[:, 0]))
        buckets["health"].append(np.asarray(a.health[:, 0]))
        buckets["stamina"].append(np.asarray(a.stamina[:, 0]))
        buckets["stamina_max"].append(np.asarray(a.motor.stamina_max[:, 0]))
        buckets["suppression"].append(np.asarray(state.perception.suppression[:, 0]))
        buckets["slot"].append(np.asarray(a.weapon.slot[:, 0]))
        buckets["wid"].append(np.asarray(a.weapon.weapon_id[:, 0]))
        buckets["clip"].append(np.asarray(a.weapon.ammo_in_clip[:, 0]))
        buckets["est"].append(np.asarray(a.weapon.ammo_estimate[:, 0]))
        buckets["reserve"].append(np.asarray(a.weapon.ammo_reserve[:, 0]))
        buckets["spare_sum"].append(np.asarray(jnp.sum(a.weapon.spare_mags[:, 0, :].astype(jnp.int32), axis=-1)))
    return {k: np.concatenate(v) for k, v in buckets.items()}


def _assert_stance_and_motor_invariants(s: dict[str, np.ndarray]) -> None:
    """Assert stance-coupled pitch, velocity, eye-height, crouch, and weapon-lowering rules."""
    stance, pitch, speed = s["stance"], s["pitch"], s["speed"]
    eye_h, crouch_f, w_ready = s["eye_h"], s["crouch_f"], s["w_ready"]
    prone = stance == STANCE_PRONE
    crouch = stance == STANCE_CROUCH
    stand = stance == STANCE_STAND
    assert int(np.sum(prone)) > 0
    assert int(np.sum(crouch)) > 0
    assert int(np.sum(stand)) > 0

    assert np.all(pitch[prone] <= MAX_PRONE_ENTER_PITCH + 1e-4)
    assert np.all(speed[prone] <= PRONE_SPEED + 1e-3)
    assert np.allclose(eye_h[prone], PRONE_EYE_HEIGHT, atol=1e-4)
    assert np.allclose(crouch_f[prone], 0.0, atol=1e-4)

    crawling = prone & (speed > 1.0)
    assert int(np.sum(crawling)) > 0
    assert np.allclose(w_ready[crawling], WEAPON_RAISE_SECONDS, atol=1e-4)
    assert np.allclose(w_ready[~crawling], 0.0, atol=1e-4)

    assert np.all(speed[crouch] <= MAX_CROUCH_SPEED + 1e-3)
    assert np.allclose(eye_h[crouch], CROUCH_EYE_HEIGHT, atol=1e-4)
    assert np.allclose(crouch_f[crouch], 1.0, atol=1e-4)

    assert np.all(speed[stand] <= MAX_SPEED + 1e-3)
    assert np.allclose(eye_h[stand], STAND_EYE_HEIGHT, atol=1e-4)
    assert np.allclose(crouch_f[stand], 0.0, atol=1e-4)


def test_l0_combat_initial_state_randomization_obeys_all_game_rules() -> None:
    """Uniform L0 combat initial-state randomization satisfies every game rule and spreads across states."""
    spec = _make_multi_stage_map_spec(
        num_stages=2,
        num_agents=4,
        num_rays=8,
        enable_rays=True,
        with_secondary_slot=True,
    )
    s = _collect_l0_random_samples(spec)
    _assert_stance_and_motor_invariants(s)

    pitch, yaw = s["pitch"], s["yaw"]
    health, stamina, stamina_max, suppression = s["health"], s["stamina"], s["stamina_max"], s["suppression"]
    slot, wid, clip, est, reserve, spare_sum = s["slot"], s["wid"], s["clip"], s["est"], s["reserve"], s["spare_sum"]

    assert np.all((pitch >= -MAX_VIEW_PITCH - 1e-4) & (pitch <= MAX_VIEW_PITCH + 1e-4))
    assert np.all((yaw >= -180.0 - 1e-4) & (yaw <= 180.0 + 1e-4))
    assert float(np.min(pitch)) < -40.0
    assert float(np.max(pitch)) > 40.0
    assert float(np.max(yaw) - np.min(yaw)) > 200.0

    assert np.all((health >= 15.0 - 1e-4) & (health <= FULL_HEALTH + 1e-4))
    assert float(np.min(health)) < 40.0
    assert float(np.max(health)) > 75.0
    assert np.all((stamina >= -1e-4) & (stamina <= stamina_max + 1e-4))
    assert float(np.min(stamina)) < 0.3 * float(stamina_max[0])
    assert float(np.max(stamina)) > 0.7 * float(stamina_max[0])
    assert np.all((suppression >= -1e-4) & (suppression <= MAX_LEVEL + 1e-4))
    assert float(np.min(suppression)) < 25.0
    assert float(np.max(suppression)) > 75.0

    assert int(np.sum(slot == 0)) > 0
    assert int(np.sum(slot == 1)) > 0
    clip_cap = np.where(wid == 1, 15, 30)
    assert np.all((clip >= 0) & (clip <= clip_cap))
    assert np.allclose(est, clip.astype(np.float32), atol=1e-5)
    assert np.all(reserve >= 0)
    assert np.array_equal(reserve, spare_sum)
    assert int(np.max(clip) - np.min(clip)) >= 10
    assert int(np.max(reserve) - np.min(reserve)) >= 50


def test_l0_combat_randomize_initial_state_false_is_bit_identical_to_default() -> None:
    """Explicit randomize_initial_state=False matches default behavior bit-for-bit."""
    spec = _make_multi_stage_map_spec(num_stages=2, num_agents=4, num_rays=8, enable_rays=True)
    _, reset_default, _ = make_l0_combat_env_from_map_spec(
        spec,
        engagement_range=(200.0, 800.0),
        batch_size=2,
        controlled_agent=0,
    )
    _, reset_false, _ = make_l0_combat_env_from_map_spec(
        spec,
        engagement_range=(200.0, 800.0),
        batch_size=2,
        controlled_agent=0,
        randomize_initial_state=False,
    )
    key = jax.random.PRNGKey(42)
    state_def, obs_def = jax.jit(reset_default)(key, spec.tables)
    state_off, obs_off = jax.jit(reset_false)(key, spec.tables)

    assert np.array_equal(np.asarray(obs_def), np.asarray(obs_off))
    for leaf_a, leaf_b in zip(jax.tree_util.tree_leaves(state_def), jax.tree_util.tree_leaves(state_off), strict=True):
        assert np.array_equal(np.asarray(leaf_a), np.asarray(leaf_b), equal_nan=True)


def _assert_stage_batch_invariants(
    state: SimState,
    spec: MapSpec,
    spawn_zones: np.ndarray,
    stage_is_cache: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate per-lane stage, cache health, counterattack timer, spawns, and area indices."""
    stage = np.asarray(state.objectives.stage, dtype=np.int32)
    cache_hp = np.asarray(state.objectives.cache_health, dtype=np.float32)
    ctr = np.asarray(state.objectives.counterattack, dtype=np.bool_)
    ctr_ticks = np.asarray(state.objectives.counter_ticks, dtype=np.int32)
    cap_prog = np.asarray(state.objectives.capture_progress, dtype=np.float32)
    pos = np.asarray(state.agents.pos, dtype=np.float32)
    area_idx = np.asarray(state.agents.area_idx, dtype=np.int32)
    team = np.asarray(state.agents.team, dtype=np.int8)

    assert np.all((stage >= 0) & (stage < spec.rules.num_stages))
    is_cache = stage_is_cache[stage]
    assert np.allclose(cache_hp, np.where(is_cache, spec.rules.initial_cache_health, 0.0), atol=1e-5)
    assert not np.any(ctr & is_cache)
    if np.any(ctr):
        assert np.allclose(cap_prog[ctr], 1.0, atol=1e-5)
        assert np.all(ctr_ticks[ctr] == spec.rules.counterattack_duration_ticks)
    if np.any(~ctr):
        assert np.allclose(cap_prog[~ctr], 0.0, atol=1e-5)
        assert np.all(ctr_ticks[~ctr] == spec.rules.round_time_ticks)

    def_stages = np.asarray(
        jnp.where(
            jnp.asarray(ctr),
            counterattack_defender_spawn_stage(jnp.asarray(stage), spec.rules.num_stages),
            jnp.asarray(stage),
        ),
        dtype=np.int32,
    )
    for b in range(stage.shape[0]):
        s = int(stage[b])
        ds = int(def_stages[b])
        for a_i in range(pos.shape[1]):
            is_att = int(team[b, a_i]) == TEAM_SECURITY
            spawn_s = s if is_att else ds
            expected_xy = spawn_zones[spawn_s, 0 if is_att else 1, :2]
            assert float(np.max(np.abs(pos[b, a_i, :2] - expected_xy))) <= 100.0
            assert int(area_idx[b, a_i]) == (2 * spawn_s if is_att else 2 * spawn_s + 1)
    return stage, ctr, is_cache


def test_l1_l2_stage_randomization_obeys_invariants_and_covers_all_stages() -> None:
    """Multi-stage episode reset samples all stages with valid spawns, cache health, and counterattack timers."""
    spec = _make_multi_stage_map_spec(num_stages=4, num_agents=4, num_rays=0, enable_rays=False)
    _, reset_l1, _ = make_level1_env_from_map_spec(spec, batch_size=8, controlled_agent=0, randomize_stage=True)
    jitted_l1 = jax.jit(reset_l1)

    spawn_zones = np.asarray(spec.tables.spawn_zones)
    stage_is_cache = np.asarray(spec.rules.stage_is_cache, dtype=np.bool_)
    stages_all: list[np.ndarray] = []
    ctr_all: list[np.ndarray] = []
    cache_stage_flags: list[np.ndarray] = []

    for seed in range(10):
        state, obs = jitted_l1(jax.random.PRNGKey(seed), spec.tables)
        assert bool(jnp.all(jnp.isfinite(obs)))
        stage, ctr, is_cache = _assert_stage_batch_invariants(state, spec, spawn_zones, stage_is_cache)
        stages_all.append(stage)
        ctr_all.append(ctr)
        cache_stage_flags.append(is_cache)

    stages_cat = np.concatenate(stages_all)
    ctr_cat = np.concatenate(ctr_all)
    is_cache_cat = np.concatenate(cache_stage_flags)
    assert set(stages_cat.tolist()) == {0, 1, 2, 3}
    assert int(np.sum(stages_cat > 0)) > 0
    assert int(np.sum(ctr_cat & ~is_cache_cat)) > 0
    assert int(np.sum((~ctr_cat) & ~is_cache_cat)) > 0

    _, reset_l2_flat, _ = make_level2_env_from_map_spec(spec, batch_size=8, randomize_stage=True)
    state_l2_flat, obs_l2_flat = jax.jit(reset_l2_flat)(jax.random.PRNGKey(99), spec.tables)
    assert bool(jnp.all(jnp.isfinite(obs_l2_flat)))
    assert bool(jnp.any(state_l2_flat.objectives.stage > 0))

    _, reset_l2_cmd, _ = make_level2_commander_env_from_map_spec(spec, batch_size=8, randomize_stage=True)
    hier_state, obs_l2_cmd = jax.jit(reset_l2_cmd)(jax.random.PRNGKey(99), spec.tables)
    assert bool(jnp.all(jnp.isfinite(obs_l2_cmd)))
    assert bool(jnp.any(hier_state.sim_state.objectives.stage > 0))


def test_stage_randomization_false_is_bit_identical_and_single_stage_is_noop() -> None:
    """Explicit randomize_stage=False matches default bit-for-bit, and num_stages=1 is a no-op."""
    spec = _make_multi_stage_map_spec(num_stages=4, num_agents=4, num_rays=0, enable_rays=False)
    _, reset_def, _ = make_level1_env(spec.tables, spec.config, batch_size=2, rules=spec.rules)
    _, reset_off, _ = make_level1_env(
        spec.tables,
        spec.config,
        batch_size=2,
        rules=spec.rules,
        randomize_stage=False,
    )
    key = jax.random.PRNGKey(7)
    s_def, o_def = jax.jit(reset_def)(key, spec.tables)
    s_off, o_off = jax.jit(reset_off)(key, spec.tables)
    assert np.all(np.asarray(s_def.objectives.stage) == 0)
    assert np.array_equal(np.asarray(o_def), np.asarray(o_off))
    for leaf_a, leaf_b in zip(jax.tree_util.tree_leaves(s_def), jax.tree_util.tree_leaves(s_off), strict=True):
        assert np.array_equal(np.asarray(leaf_a), np.asarray(leaf_b), equal_nan=True)

    single_spec = _make_multi_stage_map_spec(num_stages=1, num_agents=4, num_rays=0, enable_rays=False)
    _, reset_single, _ = make_level1_env_from_map_spec(single_spec, batch_size=2, randomize_stage=True)
    s_single, o_single = jax.jit(reset_single)(key, single_spec.tables)
    assert np.all(np.asarray(s_single.objectives.stage) == 0)
    assert bool(jnp.all(jnp.isfinite(o_single)))

    cfg_default = CoreTrainConfig()
    cfg_enabled = CoreTrainConfig(randomize_stage=True)
    assert cfg_default.randomize_stage is False
    assert cfg_enabled.randomize_stage is True


def test_randomize_episode_stage_with_spawn_points_and_hull_floor_snapping() -> None:
    """randomize_episode_stage places teams on per-stage spawn_points snapped to hull_grid floors."""
    num_stages = 4
    num_agents = 4
    spec = _make_multi_stage_map_spec(num_stages=num_stages, num_agents=num_agents, num_rays=0, enable_rays=False)

    # Build a walkable hull_grid with distinct floor elevations per stage.
    grid_w = int((2 * num_stages * 400.0 + 64.0) // CELL) + 4
    grid_h = int(128.0 // CELL) + 4
    floor_z_by_stage = np.asarray([0.0, 64.0, 128.0, 192.0], dtype=np.float32)
    hull_np = np.full((grid_w, grid_h), np.nan, dtype=np.float32)
    spawn_points_np = np.zeros((num_stages, 2, 2, 3), dtype=np.float32)
    for s in range(num_stages):
        fz = float(floor_z_by_stage[s])
        att_x = float(2 * s) * 400.0 + 32.0
        def_x = float(2 * s + 1) * 400.0 + 32.0
        for slot_i, y_off in enumerate((48.0, 112.0)):
            spawn_points_np[s, 0, slot_i] = (att_x, y_off, fz + 18.0)
            spawn_points_np[s, 1, slot_i] = (def_x, y_off, fz + 18.0)
            for px in (att_x, def_x):
                gx = int(px // CELL)
                gy = int(y_off // CELL)
                hull_np[gx, gy] = fz

    tables_with_sp = spec.tables._replace(
        spawn_points=jnp.asarray(spawn_points_np),
        hull_grid=jnp.asarray(hull_np),
    )
    tables_sp_only = tables_with_sp._replace(spawn_zones=None)

    jitted_rand = jax.jit(
        lambda k, st, tbl: randomize_episode_stage(k, st, tbl, spec.rules, config=spec.config),
    )
    base_state, _ = sim_reset(jax.random.PRNGKey(0), tables_with_sp, spec.config, batch_size=64, rules=spec.rules)

    for tbl in (tables_with_sp, tables_sp_only):
        out = jitted_rand(jax.random.PRNGKey(17), base_state, tbl)
        stage = np.asarray(out.objectives.stage, dtype=np.int32)
        ctr = np.asarray(out.objectives.counterattack, dtype=np.bool_)
        def_stages = np.asarray(
            jnp.where(
                jnp.asarray(ctr),
                counterattack_defender_spawn_stage(jnp.asarray(stage), num_stages),
                jnp.asarray(stage),
            ),
            dtype=np.int32,
        )
        pos = np.asarray(out.agents.pos, dtype=np.float32)
        team = np.asarray(out.agents.team, dtype=np.int8)
        alive = np.asarray(out.agents.alive, dtype=np.bool_)
        cache_hp = np.asarray(out.objectives.cache_health, dtype=np.float32)

        assert set(stage.tolist()) == {0, 1, 2, 3}
        assert np.all(alive)
        expected_cache = np.where(np.asarray(spec.rules.stage_is_cache, dtype=np.bool_)[stage], 100.0, 0.0)
        assert np.allclose(cache_hp, expected_cache, atol=1e-5)
        for b in range(stage.shape[0]):
            s = int(stage[b])
            ds = int(def_stages[b])
            att_slot = 0
            def_slot = 0
            for a_i in range(num_agents):
                is_att = int(team[b, a_i]) == TEAM_SECURITY
                slot_idx = att_slot if is_att else def_slot
                if is_att:
                    att_slot += 1
                else:
                    def_slot += 1
                spawn_s = s if is_att else ds
                expected_xy = spawn_points_np[spawn_s, 0 if is_att else 1, slot_idx, :2]
                assert np.allclose(pos[b, a_i, :2], expected_xy, atol=1e-4)
                assert np.isclose(pos[b, a_i, 2], floor_z_by_stage[spawn_s], atol=1e-4)


def test_pfsp_level1_randomize_stage_enabled_and_disabled() -> None:
    """PFSP Level-1 resets honor CoreTrainConfig.randomize_stage while Level-0 stays at stage 0."""
    spec = _make_multi_stage_map_spec(num_stages=4, num_agents=4, num_rays=0, enable_rays=False)
    rl_cfg = TrainerConfig(hidden_dim=16, horizon=4, num_minibatches=1, num_epochs=1)
    k_opp = jax.random.PRNGKey(1)
    k_reset = jax.random.PRNGKey(23)

    cfg_on = CoreTrainConfig(batch_size=16, hidden_dim=16, use_pfsp=True, randomize_stage=True)
    _, reset_on, _ = _prepare_core_env(
        "level1", spec, cfg_on, rl_cfg, stride=2, k_opp=k_opp, resolved_npc=None, track_pickups=False
    )
    carry_on, obs_on = jax.jit(reset_on)(k_reset, spec.tables)
    stages_on = np.asarray(carry_on.env_state.objectives.stage, dtype=np.int32)
    assert bool(jnp.all(jnp.isfinite(obs_on)))
    assert set(stages_on.tolist()) == {0, 1, 2, 3}

    cfg_off = CoreTrainConfig(batch_size=16, hidden_dim=16, use_pfsp=True, randomize_stage=False)
    _, reset_off, _ = _prepare_core_env(
        "level1", spec, cfg_off, rl_cfg, stride=2, k_opp=k_opp, resolved_npc=None, track_pickups=False
    )
    carry_off_a, obs_off_a = jax.jit(reset_off)(k_reset, spec.tables)
    carry_off_b, obs_off_b = jax.jit(reset_off)(k_reset, spec.tables)
    assert np.all(np.asarray(carry_off_a.env_state.objectives.stage) == 0)
    assert np.array_equal(np.asarray(obs_off_a), np.asarray(obs_off_b))
    for leaf_a, leaf_b in zip(
        jax.tree_util.tree_leaves(carry_off_a.env_state),
        jax.tree_util.tree_leaves(carry_off_b.env_state),
        strict=True,
    ):
        assert np.array_equal(np.asarray(leaf_a), np.asarray(leaf_b), equal_nan=True)

    spec_l0 = _make_multi_stage_map_spec(num_stages=4, num_agents=4, num_rays=8, enable_rays=True)
    _, reset_l0, _ = _prepare_core_env(
        "level0", spec_l0, cfg_on, rl_cfg, stride=1, k_opp=k_opp, resolved_npc=None, track_pickups=False
    )
    carry_l0, obs_l0 = jax.jit(reset_l0)(k_reset, spec_l0.tables)
    assert bool(jnp.all(jnp.isfinite(obs_l0)))
    assert np.all(np.asarray(carry_l0.env_state.objectives.stage) == 0)


def test_randomize_episode_stage_respects_counterattack_disable() -> None:
    """randomize_episode_stage never starts counterattacks when rules.counterattack_disable is True."""
    batch_size = 256
    spec_disabled = _make_multi_stage_map_spec(
        num_stages=4, num_agents=4, num_rays=0, enable_rays=False, counterattack_disable=True
    )
    base_disabled, _ = sim_reset(
        jax.random.PRNGKey(0),
        spec_disabled.tables,
        spec_disabled.config,
        batch_size=batch_size,
        rules=spec_disabled.rules,
    )
    for prob in (None, 1.0):
        out = (
            randomize_episode_stage(
                jax.random.PRNGKey(42),
                base_disabled,
                spec_disabled.tables,
                spec_disabled.rules,
                config=spec_disabled.config,
            )
            if prob is None
            else randomize_episode_stage(
                jax.random.PRNGKey(42),
                base_disabled,
                spec_disabled.tables,
                spec_disabled.rules,
                counterattack_prob=prob,
                config=spec_disabled.config,
            )
        )
        assert int(np.sum(np.asarray(out.objectives.counterattack, dtype=np.bool_))) == 0
        assert np.allclose(np.asarray(out.objectives.capture_progress, dtype=np.float32), 0.0, atol=1e-5)
        assert np.all(np.asarray(out.objectives.counter_ticks, dtype=np.int32) == spec_disabled.rules.round_time_ticks)

    spec_enabled = _make_multi_stage_map_spec(
        num_stages=4, num_agents=4, num_rays=0, enable_rays=False, counterattack_disable=False
    )
    base_enabled, _ = sim_reset(
        jax.random.PRNGKey(0),
        spec_enabled.tables,
        spec_enabled.config,
        batch_size=batch_size,
        rules=spec_enabled.rules,
    )
    out_enabled = randomize_episode_stage(
        jax.random.PRNGKey(42),
        base_enabled,
        spec_enabled.tables,
        spec_enabled.rules,
        config=spec_enabled.config,
    )
    ctr_enabled = np.asarray(out_enabled.objectives.counterattack, dtype=np.bool_)
    stage_enabled = np.asarray(out_enabled.objectives.stage, dtype=np.int32)
    is_cache_enabled = np.asarray(spec_enabled.rules.stage_is_cache, dtype=np.bool_)[stage_enabled]
    assert int(np.sum(ctr_enabled)) > 0
    assert not np.any(ctr_enabled & is_cache_enabled)


def test_apply_low_ammo_reset_empty_clip_and_secondary_split() -> None:
    """Low-ammo resets split 50/50 between empty and low clips, and 50/50 on secondary clip when empty."""
    batch_size = 512
    spec = _make_multi_stage_map_spec(
        num_stages=2,
        num_agents=4,
        num_rays=0,
        enable_rays=False,
        with_secondary_slot=True,
    )
    state, _ = sim_reset(
        jax.random.PRNGKey(0),
        spec.tables,
        spec.config,
        batch_size=batch_size,
        rules=spec.rules,
    )
    # Give every agent a loaded secondary clip and spare mags so we can verify exact preservation.
    base_weapon = state.agents.weapon._replace(
        other_slot_clip=jnp.full_like(state.agents.weapon.other_slot_clip, jnp.int16(15)),
    )
    state = state._replace(agents=state.agents._replace(weapon=base_weapon))

    is_ctrl = jnp.zeros((batch_size, 4), dtype=jnp.bool_).at[:, 0].set(True)
    updated = _apply_low_ammo_reset(
        jax.random.PRNGKey(7),
        state,
        is_ctrl,
        low_ammo_prob=1.0,
    )

    ctrl_clip = np.asarray(updated.ammo_in_clip[:, 0])
    ctrl_est = np.asarray(updated.ammo_estimate[:, 0])
    ctrl_other = np.asarray(updated.other_slot_clip[:, 0])

    # 50% empty clip, 50% in [1, _LOW_AMMO_MAX_ROUNDS].
    empty_mask = ctrl_clip == 0
    nonzero_mask = (ctrl_clip >= 1) & (ctrl_clip <= _LOW_AMMO_MAX_ROUNDS)
    assert bool(np.all(empty_mask | nonzero_mask))
    empty_frac = float(np.mean(empty_mask))
    assert 0.40 <= empty_frac <= 0.60
    np.testing.assert_array_equal(ctrl_est, ctrl_clip.astype(np.float32))

    # Among empty-clip lanes, ~50% keep other_slot_clip loaded and ~50% clear it to 0.
    other_on_empty = ctrl_other[empty_mask]
    empty_other_frac = float(np.mean(other_on_empty == 0))
    assert 0.35 <= empty_other_frac <= 0.65
    assert bool(np.any(other_on_empty > 0))
    assert bool(np.any(other_on_empty == 0))

    # Non-empty low-ammo lanes keep other_slot_clip loaded.
    assert bool(np.all(ctrl_other[nonzero_mask] == 15))

    # Spare mags and reserve ammo are preserved intact for both active and inactive slots.
    np.testing.assert_array_equal(np.asarray(updated.ammo_reserve), np.asarray(base_weapon.ammo_reserve))
    np.testing.assert_array_equal(np.asarray(updated.spare_mags), np.asarray(base_weapon.spare_mags))
    np.testing.assert_array_equal(np.asarray(updated.other_slot_reserve), np.asarray(base_weapon.other_slot_reserve))
    np.testing.assert_array_equal(
        np.asarray(updated.other_slot_spare_mags),
        np.asarray(base_weapon.other_slot_spare_mags),
    )

    # Non-controlled agents are untouched.
    np.testing.assert_array_equal(np.asarray(updated.ammo_in_clip[:, 1:]), np.asarray(base_weapon.ammo_in_clip[:, 1:]))
    np.testing.assert_array_equal(
        np.asarray(updated.other_slot_clip[:, 1:]),
        np.asarray(base_weapon.other_slot_clip[:, 1:]),
    )


def test_l0_combat_full_reset_preserves_empty_mag_starts_with_randomize_initial_state() -> None:
    """Full L0 reset with randomize_initial_state=True preserves empty-mag curriculum starts and spare ammo."""
    batch_size = 512
    spec = _make_multi_stage_map_spec(
        num_stages=2,
        num_agents=4,
        num_rays=8,
        enable_rays=True,
        with_secondary_slot=True,
    )
    _, reset_half, _ = make_l0_combat_env_from_map_spec(
        spec,
        engagement_range=(200.0, 800.0),
        batch_size=batch_size,
        controlled_agent=0,
        randomize_initial_state=True,
        low_ammo_prob=0.5,
    )
    state_half, obs_half = jax.jit(reset_half)(jax.random.PRNGKey(19), spec.tables)
    assert bool(jnp.all(jnp.isfinite(obs_half)))
    w_half = state_half.agents.weapon
    clip_half = np.asarray(w_half.ammo_in_clip[:, 0])
    est_half = np.asarray(w_half.ammo_estimate[:, 0])
    res_half = np.asarray(w_half.ammo_reserve[:, 0])
    spares_half = np.asarray(w_half.spare_mags[:, 0, :])
    other_half = np.asarray(w_half.other_slot_clip[:, 0])

    np.testing.assert_allclose(est_half, clip_half.astype(np.float32), atol=1e-5)
    np.testing.assert_array_equal(res_half, np.sum(spares_half.astype(np.int32), axis=-1))

    # low_ammo_prob=0.5 -> ~25% empty from curriculum (+ ~1-3% from uniform randomization on the other 50%).
    empty_half = clip_half == 0
    empty_frac = float(np.mean(empty_half))
    assert 0.20 <= empty_frac <= 0.36
    # Nearly all empty starts have spare ammo; ~half of curriculum empty starts also clear other_slot_clip.
    assert float(np.mean(res_half[empty_half] > 0)) >= 0.95
    other_empty_frac = float(np.mean(other_half[empty_half] == 0))
    assert 0.32 <= other_empty_frac <= 0.65
    assert bool(np.any(other_half[empty_half] > 0))
    assert bool(np.any(other_half[empty_half] == 0))

    # With low_ammo_prob=1.0 and randomize_initial_state=True, 100% of empty starts have a filled spare mag.
    _, reset_all, _ = make_l0_combat_env_from_map_spec(
        spec,
        engagement_range=(200.0, 800.0),
        batch_size=batch_size,
        controlled_agent=0,
        randomize_initial_state=True,
        low_ammo_prob=1.0,
    )
    state_all, _ = jax.jit(reset_all)(jax.random.PRNGKey(23), spec.tables)
    w_all = state_all.agents.weapon
    clip_all = np.asarray(w_all.ammo_in_clip[:, 0])
    wid_all = np.asarray(w_all.weapon_id[:, 0])
    res_all = np.asarray(w_all.ammo_reserve[:, 0])
    spares_all = np.asarray(w_all.spare_mags[:, 0, :])
    other_all = np.asarray(w_all.other_slot_clip[:, 0])
    clip_cap = np.where(wid_all == 1, 15, 30)

    empty_all = clip_all == 0
    assert 0.40 <= float(np.mean(empty_all)) <= 0.60
    assert bool(np.all(res_all >= 1))
    assert bool(np.all(np.max(spares_all, axis=-1) >= 1))
    assert bool(np.all(res_all <= np.maximum(clip_cap, res_all)))
    np.testing.assert_array_equal(res_all, np.sum(spares_all.astype(np.int32), axis=-1))
    assert 0.35 <= float(np.mean(other_all[empty_all] == 0)) <= 0.65


def test_randomize_episode_stage_cache_stage_prob_curriculum() -> None:
    """cache_stage_prob=1.0 always selects cache stages; 0.0 keeps uniform sampling; no-cache maps fall back."""
    spec = default_training_map_spec(num_agents=4, num_rays=8)
    obj_zones = jnp.asarray(
        [
            [0.0, 0.0, 0.0, 150.0, 0.0],
            [200.0, 0.0, 0.0, 150.0, 1.0],
            [400.0, 0.0, 0.0, 150.0, 0.0],
            [600.0, 0.0, 0.0, 150.0, 1.0],
        ],
        dtype=jnp.float32,
    )
    tables = spec.tables._replace(objective_zones=obj_zones)
    rules = ObjectiveRules(num_stages=4, stage_is_cache=(False, True, False, True))
    base, _ = sim_reset(jax.random.PRNGKey(3), tables, spec.config, batch_size=64, rules=rules)

    always_cache = randomize_episode_stage(
        jax.random.PRNGKey(11), base, tables, rules, cache_stage_prob=1.0, config=spec.config
    )
    assert set(np.asarray(always_cache.objectives.stage).tolist()) == {1, 3}
    np.testing.assert_allclose(np.asarray(always_cache.objectives.cache_health), 200.0, atol=1e-5)

    uniform = randomize_episode_stage(
        jax.random.PRNGKey(11), base, tables, rules, cache_stage_prob=0.0, config=spec.config
    )
    assert set(np.asarray(uniform.objectives.stage).tolist()) == {0, 1, 2, 3}

    no_cache_tables = spec.tables._replace(objective_zones=obj_zones.at[:, 4].set(0.0))
    no_cache_rules = ObjectiveRules(num_stages=4, stage_is_cache=(False, False, False, False))
    fallback = randomize_episode_stage(
        jax.random.PRNGKey(11), base, no_cache_tables, no_cache_rules, cache_stage_prob=1.0, config=spec.config
    )
    assert set(np.asarray(fallback.objectives.stage).tolist()) == {0, 1, 2, 3}
    np.testing.assert_allclose(np.asarray(fallback.objectives.cache_health), 0.0, atol=1e-5)


def test_attacker_frag_stock_max_and_min_order_hold_ticks_meta() -> None:
    """attacker_frag_stock_max=2 samples {0,1,2} with Support slot 6 <= 1; 0 keeps legacy; meta stores hold ticks."""
    spec = default_training_map_spec(num_agents=16, num_rays=8)
    teams = jnp.broadcast_to(
        jnp.asarray([TEAM_SECURITY] * 8 + [TEAM_INSURGENT] * 8, dtype=jnp.int8)[None, :],
        (256, 16),
    )

    stock_max2 = np.asarray(
        sample_kit_frag_stock(
            jax.random.PRNGKey(19),
            teams,
            spec.tables,
            attacking_team=TEAM_SECURITY,
            attacker_frag_stock_max=2,
        )
    )
    non_support_att = np.concatenate([stock_max2[:, :6], stock_max2[:, 7:8]], axis=-1)
    assert set(non_support_att.ravel().tolist()) == {0, 1, 2}
    assert set(stock_max2[:, 6].tolist()) == {0, 1}

    stock_legacy = np.asarray(
        sample_kit_frag_stock(
            jax.random.PRNGKey(19),
            teams,
            spec.tables,
            attacking_team=TEAM_SECURITY,
            attacker_frag_stock_max=0,
        )
    )
    assert set(stock_legacy[:, :8].ravel().tolist()).issubset({0, 1})

    with pytest.raises(ValueError, match="attacker_frag_stock_max"):
        ObjectiveRules(attacker_frag_stock_max=-1)
    with pytest.raises(ValueError, match="attacker_frag_stock_max"):
        CoreTrainConfig(attacker_frag_stock_max=-1)

    cfg = CoreTrainConfig(min_order_hold_ticks=75, attacker_frag_stock_max=2)
    extra = _build_checkpoint_extra_meta([spec], stride=10, max_ticks=6000, level="level2", cfg=cfg)
    assert extra["min_order_hold_ticks"] == 75
    assert extra["attacker_frag_stock_max"] == 2


def test_randomize_episode_stage_cache_near_spawn_prob_curriculum() -> None:
    """cache_near_spawn_prob relocates attackers near cache, faces cache, guarantees frags, and falls back."""
    spec = default_training_map_spec(num_agents=16, num_rays=8)
    cache_center = np.array([1000.0, 0.0, 0.0], dtype=np.float32)
    area_centers = np.zeros_like(np.asarray(spec.tables.area_centers))
    # Area 0: attacker far spawn; Area 1 & 2: inside [150, 320] of cache; Area 3: defender far spawn.
    area_centers[0] = [0.0, 0.0, 0.0]
    area_centers[1] = [800.0, 0.0, 0.0]  # 200u from cache
    area_centers[2] = [1000.0, 260.0, 0.0]  # 260u from cache
    area_centers[3] = [1800.0, 0.0, 0.0]  # 800u from cache
    obj_zones = jnp.asarray(
        [
            [200.0, 0.0, 0.0, 150.0, 0.0],
            [cache_center[0], cache_center[1], cache_center[2], 150.0, 1.0],
        ],
        dtype=jnp.float32,
    )
    tables = spec.tables._replace(
        area_centers=jnp.asarray(area_centers, dtype=jnp.float32),
        num_areas=jnp.int32(4),
        objective_zones=obj_zones,
    )
    rules = ObjectiveRules(num_stages=2, stage_is_cache=(False, True), attacker_frag_stock_max=2)
    base, _ = sim_reset(jax.random.PRNGKey(21), tables, spec.config, batch_size=16, rules=rules)
    # Zero out attacker frag_stock to verify near-cache lanes top up frag_stock >= min(2, slot_cap).
    base_zero_frags = base._replace(
        agents=base.agents._replace(frag_stock=jnp.zeros_like(base.agents.frag_stock)),
    )

    ref = randomize_episode_stage(
        jax.random.PRNGKey(29),
        base_zero_frags,
        tables,
        rules,
        cache_stage_prob=1.0,
        cache_near_spawn_prob=0.0,
        config=spec.config,
    )
    near = randomize_episode_stage(
        jax.random.PRNGKey(29),
        base_zero_frags,
        tables,
        rules,
        cache_stage_prob=1.0,
        cache_near_spawn_prob=1.0,
        config=spec.config,
    )

    att_pos = np.asarray(near.agents.pos[:, :8, :])
    att_dist = np.linalg.norm(att_pos - cache_center[None, None, :], axis=-1)
    assert bool(np.all((att_dist >= 150.0 - 1e-3) & (att_dist <= 320.0 + 1e-3)))

    # Attackers face generally toward the cache (within +/-15 deg jitter).
    to_cache = cache_center[None, None, :2] - att_pos[..., :2]
    expected_yaw = np.rad2deg(np.arctan2(to_cache[..., 1], to_cache[..., 0]))
    yaw_diff = ((np.asarray(near.agents.yaw[:, :8]) - expected_yaw + 180.0) % 360.0) - 180.0
    assert float(np.max(np.abs(yaw_diff))) <= 15.0 + 1e-3

    # Attackers guaranteed >= 2 frags for non-Support slots and >= 1 for Support slot 6.
    att_frags = np.asarray(near.agents.frag_stock[:, :8])
    non_support = np.concatenate([att_frags[:, :6], att_frags[:, 7:8]], axis=-1)
    assert bool(np.all(non_support >= 2))
    assert bool(np.all(att_frags[:, 6] >= 1))

    # Defenders keep exact original spawn and frag stock.
    np.testing.assert_allclose(np.asarray(near.agents.pos[:, 8:, :]), np.asarray(ref.agents.pos[:, 8:, :]), atol=1e-5)
    np.testing.assert_array_equal(np.asarray(near.agents.frag_stock[:, 8:]), np.asarray(ref.agents.frag_stock[:, 8:]))

    # Fallback band: no nav area in [150, 320], closest within 450u is at 400u.
    fb_centers = area_centers.copy()
    fb_centers[1] = [600.0, 0.0, 0.0]  # 400u from cache
    fb_centers[2] = [1420.0, 0.0, 0.0]  # 420u from cache
    fb_tables = tables._replace(area_centers=jnp.asarray(fb_centers, dtype=jnp.float32))
    fb_near = randomize_episode_stage(
        jax.random.PRNGKey(29),
        base_zero_frags,
        fb_tables,
        rules,
        cache_stage_prob=1.0,
        cache_near_spawn_prob=1.0,
        config=spec.config,
    )
    fb_dist = np.linalg.norm(np.asarray(fb_near.agents.pos[:, :8, :]) - cache_center[None, None, :], axis=-1)
    np.testing.assert_allclose(fb_dist, 400.0, atol=1e-3)

    # Non-cache stages preserve exact original spawn even when cache_near_spawn_prob=1.0.
    no_cache_tables = tables._replace(objective_zones=obj_zones.at[:, 4].set(0.0))
    no_cache_rules = ObjectiveRules(num_stages=2, stage_is_cache=(False, False))
    nc_ref = randomize_episode_stage(
        jax.random.PRNGKey(31),
        base_zero_frags,
        no_cache_tables,
        no_cache_rules,
        cache_near_spawn_prob=0.0,
        config=spec.config,
    )
    nc_near = randomize_episode_stage(
        jax.random.PRNGKey(31),
        base_zero_frags,
        no_cache_tables,
        no_cache_rules,
        cache_near_spawn_prob=1.0,
        config=spec.config,
    )
    np.testing.assert_allclose(np.asarray(nc_near.agents.pos), np.asarray(nc_ref.agents.pos), atol=1e-6)
    np.testing.assert_array_equal(np.asarray(nc_near.agents.frag_stock), np.asarray(nc_ref.agents.frag_stock))

    # Validation checks in both randomize_episode_stage and CoreTrainConfig.
    for bad_prob in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="cache_near_spawn_prob"):
            randomize_episode_stage(jax.random.PRNGKey(1), base, tables, rules, cache_near_spawn_prob=bad_prob)
        with pytest.raises(ValueError, match="cache_near_spawn_prob"):
            CoreTrainConfig(cache_near_spawn_prob=bad_prob)
