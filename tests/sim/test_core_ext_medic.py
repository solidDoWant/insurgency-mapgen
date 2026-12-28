"""Tests for the pure-JAX medic, revive, and healing server-plugin extension."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core import (
    BucketCaps,
    CombatAction,
    ExtensionState,
    ObjectiveRules,
    ServerProfile,
    SimConfig,
    SimState,
    SimStaticTables,
    extension_state_by_name,
    idle_sim_action,
    sim_reset,
    sim_step,
)
from mapgen.sim.core.ballistics import BallisticsTables, default_ballistics_tables
from mapgen.sim.core.explosives import default_explosives_tables
from mapgen.sim.core.ext_medic import (
    MAX_MEDPACKS,
    MEDIC_OBS_DIM,
    MEDIC_PLUGIN_NAME,
    MEDIC_PLUGIN_VERSION,
    WOUND_CRITICAL,
    WOUND_MINOR,
    WOUND_MODERATE,
    MedicExtState,
    classify_fatal_wound,
    make_medic_extension,
    medic_obs_features,
    place_medpack,
)
from mapgen.sim.core.movement import PRONE_EYE_HEIGHT
from mapgen.sim.core.state import STANCE_PRONE, STANCE_STAND, TEAM_INSURGENT, TEAM_SECURITY

FORBIDDEN_64BIT_DTYPES = {np.dtype("float64"), np.dtype("int64"), np.dtype("uint64")}
FORBIDDEN_PRIMITIVES = {
    "while",
    "while_loop",
    "cond",
    "pure_callback",
    "io_callback",
    "debug_callback",
}


def _zero_spread_ballistics(base_damage: float = 120.0) -> BallisticsTables:
    """Build deterministic zero-spread, zero-recoil weapon tables for exact damage tests."""
    base = default_ballistics_tables()
    return base._replace(
        base_damage=jnp.asarray([base_damage], dtype=jnp.float32),
        min_damage=jnp.asarray([base_damage], dtype=jnp.float32),
        hitgroup_mult=jnp.asarray([[1.0, 1.0, 1.0]], dtype=jnp.float32),
        recoil_pitch_per_shot=jnp.asarray([0.0], dtype=jnp.float32),
        recoil_yaw_per_shot=jnp.asarray([0.0], dtype=jnp.float32),
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
        spread_per_shot=jnp.asarray([0.0], dtype=jnp.float32),
    )


def _make_tables(
    caps: BucketCaps,
    *,
    weapon_tables: BallisticsTables | None = None,
    sight_table: jax.Array | None = None,
) -> SimStaticTables:
    """Build minimal read-only static tables matching ``caps``."""
    centers = jnp.zeros((caps.areas, 3), dtype=jnp.float32)
    centers = centers.at[0].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32))
    centers = centers.at[1].set(jnp.asarray([200.0, 0.0, 0.0], dtype=jnp.float32))
    return SimStaticTables(
        area_centers=centers,
        area_rects=jnp.zeros((caps.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.full((caps.areas, caps.areas), -1, dtype=jnp.int32),
        walk_dist=jnp.full((caps.areas, caps.areas), jnp.inf, dtype=jnp.float32),
        num_areas=jnp.asarray(2, dtype=jnp.int32),
        num_edges=jnp.asarray(0, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
        weapon_tables=_zero_spread_ballistics() if weapon_tables is None else weapon_tables,
        explosive_tables=default_explosives_tables(),
        sight_table=sight_table,
    )


def _make_config(*, agents: int = 4, dt: float = 0.25) -> SimConfig:
    caps = BucketCaps(areas=64, edges=256, doors=16, breakables=16, agents=agents, rays=0, pickups=0)
    return SimConfig(dt=dt, caps=caps, enable_rays=False, enable_explosives=True)


def _collect_primitive_names(closed_jaxpr: Any) -> set[str]:
    """Recursively collect primitive names across a ClosedJaxpr and nested subjaxprs."""
    names: set[str] = set()
    jaxpr = closed_jaxpr.jaxpr if hasattr(closed_jaxpr, "jaxpr") else closed_jaxpr
    for eqn in jaxpr.eqns:
        names.add(eqn.primitive.name)
        for param_val in eqn.params.values():
            if hasattr(param_val, "jaxpr") or hasattr(param_val, "eqns"):
                names.update(_collect_primitive_names(param_val))
            elif isinstance(param_val, (tuple, list)):
                for item in param_val:
                    if hasattr(item, "jaxpr") or hasattr(item, "eqns"):
                        names.update(_collect_primitive_names(item))
    return names


def _set_ext(state: SimState, ext: MedicExtState) -> SimState:
    return state._replace(ext_state=ExtensionState(states=(ext,)))


def _get_ext(state: SimState, ext_spec: Any) -> MedicExtState:
    result = extension_state_by_name(state.ext_state, (ext_spec,), MEDIC_PLUGIN_NAME)
    assert isinstance(result, MedicExtState)
    return result


def _setup_lineup(
    state: SimState,
    *,
    positions: list[list[float]],
    yaws: list[float],
    teams: list[int] | None = None,
    health: list[float] | None = None,
    alive: list[bool] | None = None,
) -> SimState:
    """Place agents deterministically for combat, revive, or healing scenarios."""
    b, a = state.agents.alive.shape
    pos = jnp.broadcast_to(jnp.asarray(positions, dtype=jnp.float32)[None, :, :], (b, a, 3))
    yaw = jnp.broadcast_to(jnp.asarray(yaws, dtype=jnp.float32)[None, :], (b, a))
    pitch = jnp.zeros((b, a), dtype=jnp.float32)
    area_idx = jnp.zeros((b, a), dtype=jnp.int32)
    agents = state.agents._replace(
        pos=pos,
        vel=jnp.zeros((b, a, 3), dtype=jnp.float32),
        yaw=yaw,
        pitch=pitch,
        area_idx=area_idx,
    )
    if teams is not None:
        agents = agents._replace(team=jnp.broadcast_to(jnp.asarray(teams, dtype=jnp.int8)[None, :], (b, a)))
    if health is not None:
        agents = agents._replace(health=jnp.broadcast_to(jnp.asarray(health, dtype=jnp.float32)[None, :], (b, a)))
    if alive is not None:
        agents = agents._replace(alive=jnp.broadcast_to(jnp.asarray(alive, dtype=jnp.bool_)[None, :], (b, a)))
    return state._replace(agents=agents)


def _fire_action(batch_size: int, num_agents: int, shooter_idx: int) -> Any:
    base = idle_sim_action(batch_size, num_agents)
    fire = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_).at[:, shooter_idx].set(True)
    return base._replace(
        combat=CombatAction(
            fire=fire,
            reload=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            switch_slot=jnp.full((batch_size, num_agents), -1, dtype=jnp.int8),
            sights_up=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            aim_group=jnp.full((batch_size, num_agents), 1, dtype=jnp.int8),
        )
    )


@lru_cache(maxsize=16)
def _cached_tables(caps: BucketCaps, base_damage: float = 120.0) -> SimStaticTables:
    return _make_tables(caps, weapon_tables=_zero_spread_ballistics(base_damage))


@lru_cache(maxsize=16)
def _cached_medic_ext(
    profile: Literal["main", "test"] = "main",
    settings_items: tuple[tuple[str, float | int], ...] = (),
) -> Any:
    settings = dict(settings_items) if settings_items else None
    return make_medic_extension(profile=profile, settings=settings)


_JITTED_STEP_CACHE: dict[tuple[SimConfig, ObjectiveRules, int, int], Any] = {}


def _cached_jitted_step(config: SimConfig, active_rules: ObjectiveRules, ext: Any, tables: SimStaticTables) -> Any:
    key = (config, active_rules, id(ext), id(tables))
    fn = _JITTED_STEP_CACHE.get(key)
    if fn is None:

        def _one(k: jax.Array, s: SimState, a: Any) -> SimState:
            nxt, _ = sim_step(k, s, a, tables, config, rules=active_rules, max_ticks=10000, extensions=(ext,))
            return nxt

        fn = jax.jit(_one)
        _JITTED_STEP_CACHE[key] = fn
    return fn


def _run_ticks(
    key: jax.Array,
    state: SimState,
    tables: SimStaticTables,
    config: SimConfig,
    ext: Any,
    *,
    ticks: int,
    rules: ObjectiveRules | None = None,
    use_jit: bool = True,
) -> SimState:
    action = idle_sim_action(int(state.tick.shape[0]), config.caps.agents)
    active_rules = ObjectiveRules(round_time_ticks=10000) if rules is None else rules

    if use_jit:
        step_fn = _cached_jitted_step(config, active_rules, ext, tables)
        cur = state
        for _ in range(ticks):
            key, sub = jax.random.split(key)
            cur = step_fn(sub, cur, action)
        return cur

    cur = state
    for _ in range(ticks):
        key, sub = jax.random.split(key)
        cur, _ = sim_step(sub, cur, action, tables, config, rules=active_rules, max_ticks=10000, extensions=(ext,))
    return cur


def test_profile_and_settings_match_survey() -> None:
    main_ext = make_medic_extension(profile="main")
    test_ext = make_medic_extension(profile="test")
    assert main_ext.name == MEDIC_PLUGIN_NAME == "bm2_respawn"
    assert main_ext.version == MEDIC_PLUGIN_VERSION == "2.7.2"
    assert main_ext.default_settings["heal_amount_paddles"] == 5.0
    assert test_ext.default_settings["heal_amount_paddles"] == 10.0
    assert main_ext.default_settings["medpack_health_amount"] == 500.0
    assert main_ext.default_settings["minor_revive_time"] == 4.0
    assert main_ext.default_settings["moderate_revive_time"] == 6.0
    assert main_ext.default_settings["critical_revive_time"] == 8.0
    assert main_ext.default_settings["non_medic_revive_time"] == 10.0

    profile = ServerProfile(name="main", extensions=(main_ext,))
    assert profile.verify_versions({"bm2_respawn": "2.7.2"}) == []
    assert len(profile.verify_versions({"bm2_respawn": "2.7.1"})) == 1

    with pytest.raises(ValueError, match="Unsupported profile"):
        make_medic_extension(profile=cast(Literal["main", "test"], "invalid"))


def test_classify_fatal_wound_thresholds() -> None:
    zero = jnp.zeros((1,), dtype=jnp.float32)
    # Head >= 200 dmg: 37.5% chance.
    assert bool(classify_fatal_wound(jnp.asarray([0.37]), jnp.asarray([200.0]), zero)[0])
    assert not bool(classify_fatal_wound(jnp.asarray([0.38]), jnp.asarray([200.0]), zero)[0])
    # Chest/stomach >= 170 dmg: 10% chance.
    assert bool(classify_fatal_wound(jnp.asarray([0.09]), jnp.asarray([170.0]), zero)[0])
    assert not bool(classify_fatal_wound(jnp.asarray([0.11]), jnp.asarray([170.0]), zero)[0])
    # Below chest threshold: never fatal.
    assert not bool(classify_fatal_wound(jnp.asarray([0.0]), jnp.asarray([169.0]), zero)[0])
    # Limb >= 180 dmg when chest threshold is raised above it: 10% chance.
    limb_settings = {"respawn_fatal_chest_stomach_dmg": 250.0, "respawn_fatal_limb_dmg": 180.0}
    assert bool(classify_fatal_wound(jnp.asarray([0.09]), jnp.asarray([180.0]), zero, settings=limb_settings)[0])
    assert not bool(classify_fatal_wound(jnp.asarray([0.11]), jnp.asarray([180.0]), zero, settings=limb_settings)[0])
    # Burn >= 80 dmg: 10% chance.
    assert bool(
        classify_fatal_wound(
            jnp.asarray([0.09]),
            zero,
            jnp.asarray([80.0]),
            is_burn=jnp.asarray([True]),
        )[0]
    )
    assert not bool(
        classify_fatal_wound(
            jnp.asarray([0.0]),
            zero,
            jnp.asarray([79.0]),
            is_burn=jnp.asarray([True]),
        )[0]
    )
    # Explosive >= 220 dmg: 10% chance.
    assert bool(classify_fatal_wound(jnp.asarray([0.09]), zero, jnp.asarray([220.0]))[0])
    assert not bool(classify_fatal_wound(jnp.asarray([0.11]), zero, jnp.asarray([220.0]))[0])
    assert not bool(classify_fatal_wound(jnp.asarray([0.0]), zero, jnp.asarray([219.0]))[0])


def test_fatal_wound_blocks_body_creation() -> None:
    cfg = _make_config(agents=4, dt=0.25)
    tables = _make_tables(cfg.caps, weapon_tables=_zero_spread_ballistics(250.0))
    # Ballistics clamps single-shot bullet_damage to FULL_HEALTH (100), so lower the
    # threshold here to exercise the full sim_step fatal-wound -> no-body lifecycle.
    ext = make_medic_extension(
        settings={
            "respawn_fatal_head_dmg": 100.0,
            "respawn_fatal_head_chance": 1.0,
            "initial_free_lives": 0,
            "medic_fraction": 0.25,
        }
    )
    rules = ObjectiveRules(round_time_ticks=10000)
    state, _ = sim_reset(jax.random.PRNGKey(0), tables, cfg, batch_size=1, rules=rules, extensions=(ext,))
    # Attacker team (0, 1) security, defender team (2, 3) insurgent; slot 2 shoots slot 0.
    # Place slot 1 off the bullet line so it does not block the shot.
    state = _setup_lineup(
        state,
        positions=[[0.0, 0.0, 0.0], [0.0, 200.0, 0.0], [50.0, 0.0, 0.0], [400.0, 0.0, 0.0]],
        yaws=[0.0, 180.0, 180.0, 180.0],
    )
    fire_act = _fire_action(1, 4, shooter_idx=2)
    nxt, _ = sim_step(
        jax.random.PRNGKey(1), state, fire_act, tables, cfg, rules=rules, max_ticks=10000, extensions=(ext,)
    )
    assert not bool(nxt.agents.alive[0, 0])
    mext = _get_ext(nxt, ext)
    assert bool(mext.is_fatal[0, 0])
    assert not bool(mext.has_body[0, 0])
    assert float(mext.body_delay[0, 0]) == 0.0

    # Even after 6 seconds, a fatal death never produces a revivable body.
    later = _run_ticks(jax.random.PRNGKey(2), nxt, tables, cfg, ext, ticks=24, rules=rules)
    later_ext = _get_ext(later, ext)
    assert not bool(later_ext.has_body[0, 0])
    assert not bool(later.agents.alive[0, 0])


@pytest.mark.parametrize("use_jit", [True, False])
def test_non_fatal_death_body_delay_and_jit_parity(use_jit: bool) -> None:
    cfg = _make_config(agents=4, dt=0.25)
    tables = _make_tables(cfg.caps, weapon_tables=_zero_spread_ballistics(120.0))
    ext = _cached_medic_ext(
        settings_items=(("initial_free_lives", 0), ("respawn_fatal_chance", 0.0), ("respawn_fatal_head_chance", 0.0))
    )
    rules = ObjectiveRules(round_time_ticks=10000)
    state, _ = sim_reset(jax.random.PRNGKey(10), tables, cfg, batch_size=1, rules=rules, extensions=(ext,))
    # Keep teammate 1 far away (> 75u) so revive does not start during body-delay check.
    state = _setup_lineup(
        state,
        positions=[[0.0, 0.0, 0.0], [200.0, 0.0, 0.0], [50.0, 0.0, 0.0], [400.0, 0.0, 0.0]],
        yaws=[0.0, 180.0, 180.0, 180.0],
    )
    fire_act = _fire_action(1, 4, shooter_idx=2)
    if use_jit:
        nxt = _cached_jitted_step(cfg, rules, ext, tables)(jax.random.PRNGKey(11), state, fire_act)
    else:
        with jax.disable_jit():
            nxt, _ = sim_step(
                jax.random.PRNGKey(11), state, fire_act, tables, cfg, rules=rules, max_ticks=10000, extensions=(ext,)
            )
    assert not bool(nxt.agents.alive[0, 0])
    mext = _get_ext(nxt, ext)
    assert not bool(mext.is_fatal[0, 0])
    assert not bool(mext.has_body[0, 0])
    assert float(mext.body_delay[0, 0]) == pytest.approx(4.75)
    np.testing.assert_allclose(np.asarray(mext.body_pos[0, 0]), np.asarray(nxt.agents.pos[0, 0]), atol=1e-4)

    # After 18 more ticks (19 ticks = 4.75s since death tick) the body is still delayed.
    before = _run_ticks(jax.random.PRNGKey(12), nxt, tables, cfg, ext, ticks=18, rules=rules, use_jit=use_jit)
    before_ext = _get_ext(before, ext)
    assert not bool(before_ext.has_body[0, 0])
    assert float(before_ext.body_delay[0, 0]) == pytest.approx(0.25)

    # On the next tick (20 ticks = 5.0s total) the revivable body appears.
    ready = _run_ticks(jax.random.PRNGKey(13), before, tables, cfg, ext, ticks=1, rules=rules, use_jit=use_jit)
    ready_ext = _get_ext(ready, ext)
    assert bool(ready_ext.has_body[0, 0])
    assert float(ready_ext.body_delay[0, 0]) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("wound_class", "init_time", "expected_hp"),
    [
        (WOUND_MINOR, 4.0, 70.0),
        (WOUND_MODERATE, 6.0, 50.0),
        (WOUND_CRITICAL, 8.0, 35.0),
    ],
)
def test_medic_revive_times_and_hp_by_wound_class(wound_class: int, init_time: float, expected_hp: float) -> None:
    cfg = _make_config(agents=4, dt=1.0)
    tables = _cached_tables(cfg.caps)
    ext = _cached_medic_ext(settings_items=(("initial_free_lives", 0),))
    rules = ObjectiveRules(round_time_ticks=10000)
    state, _ = sim_reset(jax.random.PRNGKey(20), tables, cfg, batch_size=1, rules=rules, extensions=(ext,))
    state = _setup_lineup(
        state,
        positions=[[0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [500.0, 0.0, 0.0], [540.0, 0.0, 0.0]],
        yaws=[0.0, 180.0, 0.0, 0.0],
        health=[0.0, 100.0, 100.0, 100.0],
        alive=[False, True, True, True],
    )
    mext = _get_ext(state, ext)._replace(
        is_medic=jnp.asarray([[False, True, False, False]], dtype=jnp.bool_),
        has_body=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
        body_pos=jnp.asarray([[[10.0, 5.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], jnp.float32),
        wound_class=jnp.asarray([[wound_class, 0, 0, 0]], dtype=jnp.int8),
        medic_revive_rem=jnp.asarray([[init_time, 0.0, 0.0, 0.0]], dtype=jnp.float32),
        non_medic_revive_rem=jnp.asarray([[10.0, 0.0, 0.0, 0.0]], dtype=jnp.float32),
    )
    state = _set_ext(state, mext)

    # After init_time ticks the counter hits 0; the agent is revived on tick init_time + 1.
    almost = _run_ticks(jax.random.PRNGKey(21), state, tables, cfg, ext, ticks=int(init_time), rules=rules)
    assert not bool(almost.agents.alive[0, 0])
    assert float(_get_ext(almost, ext).medic_revive_rem[0, 0]) == pytest.approx(0.0)

    done = _run_ticks(jax.random.PRNGKey(22), almost, tables, cfg, ext, ticks=1, rules=rules)
    assert bool(done.agents.alive[0, 0])
    assert int(done.agents.stance[0, 0]) == STANCE_PRONE
    assert float(done.agents.motor.eye_height[0, 0]) == pytest.approx(PRONE_EYE_HEIGHT)
    assert float(done.agents.health[0, 0]) == pytest.approx(expected_hp)
    np.testing.assert_allclose(np.asarray(done.agents.pos[0, 0]), [10.0, 5.0, 0.0], atol=1e-4)
    done_ext = _get_ext(done, ext)
    assert not bool(done_ext.has_body[0, 0])
    assert int(done_ext.revive_count[0, 1]) == 1


def test_non_medic_revive_and_interruption_persistence() -> None:
    cfg = _make_config(agents=4, dt=1.0)
    tables = _cached_tables(cfg.caps)
    ext = _cached_medic_ext(settings_items=(("initial_free_lives", 0),))
    rules = ObjectiveRules(round_time_ticks=10000)
    state, _ = sim_reset(jax.random.PRNGKey(30), tables, cfg, batch_size=1, rules=rules, extensions=(ext,))
    state = _setup_lineup(
        state,
        positions=[[0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [500.0, 0.0, 0.0], [540.0, 0.0, 0.0]],
        yaws=[0.0, 180.0, 0.0, 0.0],
        health=[0.0, 100.0, 100.0, 100.0],
        alive=[False, True, True, True],
    )
    mext = _get_ext(state, ext)._replace(
        is_medic=jnp.zeros((1, 4), dtype=jnp.bool_),
        has_body=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
        body_pos=jnp.zeros((1, 4, 3), dtype=jnp.float32),
        medic_revive_rem=jnp.asarray([[4.0, 0.0, 0.0, 0.0]], dtype=jnp.float32),
        non_medic_revive_rem=jnp.asarray([[10.0, 0.0, 0.0, 0.0]], dtype=jnp.float32),
    )
    state = _set_ext(state, mext)

    # Progress 4 ticks -> remaining drops to 6.0.
    mid = _run_ticks(jax.random.PRNGKey(31), state, tables, cfg, ext, ticks=4, rules=rules)
    assert float(_get_ext(mid, ext).non_medic_revive_rem[0, 0]) == pytest.approx(6.0)

    # Move reviver out of 75u range for 3 ticks -> progress must persist unchanged at 6.0.
    away = _setup_lineup(
        mid,
        positions=[[0.0, 0.0, 0.0], [200.0, 0.0, 0.0], [500.0, 0.0, 0.0], [540.0, 0.0, 0.0]],
        yaws=[0.0, 180.0, 0.0, 0.0],
    )
    paused = _run_ticks(jax.random.PRNGKey(32), away, tables, cfg, ext, ticks=3, rules=rules)
    assert float(_get_ext(paused, ext).non_medic_revive_rem[0, 0]) == pytest.approx(6.0)

    # Return within 75u: 6 ticks reach 0, 7th tick revives to prone with 25 HP.
    back = _setup_lineup(
        paused,
        positions=[[0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [500.0, 0.0, 0.0], [540.0, 0.0, 0.0]],
        yaws=[0.0, 180.0, 0.0, 0.0],
    )
    almost = _run_ticks(jax.random.PRNGKey(33), back, tables, cfg, ext, ticks=6, rules=rules)
    assert not bool(almost.agents.alive[0, 0])
    done = _run_ticks(jax.random.PRNGKey(34), almost, tables, cfg, ext, ticks=1, rules=rules)
    assert bool(done.agents.alive[0, 0])
    assert int(done.agents.stance[0, 0]) == STANCE_PRONE
    assert float(done.agents.health[0, 0]) == pytest.approx(25.0)


def test_cooperative_revive_and_third_revive_free_life() -> None:
    cfg = _make_config(agents=4, dt=1.0)
    tables = _cached_tables(cfg.caps)
    ext = _cached_medic_ext(settings_items=(("initial_free_lives", 0),))
    rules = ObjectiveRules(round_time_ticks=10000)
    state, _ = sim_reset(jax.random.PRNGKey(40), tables, cfg, batch_size=1, rules=rules, extensions=(ext,))
    # Two medics (slots 1 and 2) 80u apart (> 72u keepapart) and each 40u from body at origin.
    state = _setup_lineup(
        state,
        positions=[[0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [-40.0, 0.0, 0.0], [500.0, 0.0, 0.0]],
        yaws=[0.0, 180.0, 0.0, 0.0],
        teams=[TEAM_SECURITY, TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT],
        health=[0.0, 100.0, 100.0, 100.0],
        alive=[False, True, True, True],
    )
    mext = _get_ext(state, ext)._replace(
        is_medic=jnp.asarray([[False, True, True, False]], dtype=jnp.bool_),
        has_body=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_),
        body_pos=jnp.zeros((1, 4, 3), dtype=jnp.float32),
        wound_class=jnp.asarray([[WOUND_MINOR, 0, 0, 0]], dtype=jnp.int8),
        medic_revive_rem=jnp.asarray([[4.0, 0.0, 0.0, 0.0]], dtype=jnp.float32),
        non_medic_revive_rem=jnp.asarray([[10.0, 0.0, 0.0, 0.0]], dtype=jnp.float32),
        revive_count=jnp.asarray([[0, 2, 0, 0]], dtype=jnp.int32),
        free_lives=jnp.zeros((1, 4), dtype=jnp.int32),
    )
    state = _set_ext(state, mext)

    # Two medics drop 4.0 -> 2.0 -> 0.0 in 2 ticks, reviving on tick 3.
    two = _run_ticks(jax.random.PRNGKey(41), state, tables, cfg, ext, ticks=2, rules=rules)
    assert not bool(two.agents.alive[0, 0])
    assert float(_get_ext(two, ext).medic_revive_rem[0, 0]) == pytest.approx(0.0)
    done = _run_ticks(jax.random.PRNGKey(42), two, tables, cfg, ext, ticks=1, rules=rules)
    assert bool(done.agents.alive[0, 0])
    done_ext = _get_ext(done, ext)
    # Slot 1 reached 3rd revive -> +1 free life; slot 2 reached 1st revive -> 0 free lives.
    assert int(done_ext.revive_count[0, 1]) == 3
    assert int(done_ext.free_lives[0, 1]) == 1
    assert int(done_ext.revive_count[0, 2]) == 1
    assert int(done_ext.free_lives[0, 2]) == 0


@pytest.mark.parametrize(("profile", "expected_delta"), [("main", 5.0), ("test", 10.0)])
def test_direct_healing_caps_and_profile_paddle_delta(profile: str, expected_delta: float) -> None:
    cfg = _make_config(agents=4, dt=0.5)
    tables = _cached_tables(cfg.caps)
    ext = _cached_medic_ext(profile=cast(Literal["main", "test"], profile))
    rules = ObjectiveRules(round_time_ticks=10000)
    state, _ = sim_reset(jax.random.PRNGKey(50), tables, cfg, batch_size=1, rules=rules, extensions=(ext,))
    # Slot 0: medic at 70 HP facing injured teammate slot 1 (at 93 HP) within 80u.
    # Slot 2: non-medic at 78 HP with no teammate nearby (self-heal capped at 80 HP).
    # Slot 3: defender far away at 100 HP.
    # Place slot 0 and slot 1 73u apart (> 72u keepapart, <= 80u heal range).
    state = _setup_lineup(
        state,
        positions=[[0.0, 0.0, 0.0], [73.0, 0.0, 0.0], [300.0, 0.0, 0.0], [600.0, 0.0, 0.0]],
        yaws=[0.0, 180.0, 0.0, 0.0],
        teams=[TEAM_SECURITY, TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT],
        health=[70.0, 93.0, 78.0, 100.0],
        alive=[True, True, True, True],
    )
    mext = _get_ext(state, ext)._replace(is_medic=jnp.asarray([[True, False, False, False]], dtype=jnp.bool_))
    state = _set_ext(state, mext)

    # First 0.5s tick: medic heals slot 1 (+5 main -> 98, +10 test -> capped 100);
    # slot 1 self-heals? No, slot 1 faces slot 0 who is at 70 < 80, so slot 1 heals slot 0 (+3 -> 73).
    # slot 2 self-heals (+3 -> capped at 80).
    t1 = _run_ticks(jax.random.PRNGKey(51), state, tables, cfg, ext, ticks=1, rules=rules)
    assert float(t1.agents.health[0, 1]) == pytest.approx(min(100.0, 93.0 + expected_delta))
    assert float(t1.agents.health[0, 0]) == pytest.approx(73.0)
    assert float(t1.agents.health[0, 2]) == pytest.approx(80.0)

    # Second 0.5s tick: slot 1 reaches 100 HP cap; slot 2 stays capped at 80 HP.
    t2 = _run_ticks(jax.random.PRNGKey(52), t1, tables, cfg, ext, ticks=1, rules=rules)
    assert float(t2.agents.health[0, 1]) == pytest.approx(100.0)
    assert float(t2.agents.health[0, 2]) == pytest.approx(80.0)


def test_medic_self_heal_caps_at_80() -> None:
    cfg = _make_config(agents=2, dt=0.5)
    tables = _cached_tables(cfg.caps)
    ext = _cached_medic_ext(profile="test")
    rules = ObjectiveRules(round_time_ticks=10000)
    state, _ = sim_reset(jax.random.PRNGKey(55), tables, cfg, batch_size=1, rules=rules, extensions=(ext,))
    state = _setup_lineup(
        state,
        positions=[[0.0, 0.0, 0.0], [500.0, 0.0, 0.0]],
        yaws=[0.0, 0.0],
        health=[74.0, 100.0],
        alive=[True, True],
    )
    mext = _get_ext(state, ext)._replace(is_medic=jnp.asarray([[True, False]], dtype=jnp.bool_))
    state = _set_ext(state, mext)
    t1 = _run_ticks(jax.random.PRNGKey(56), state, tables, cfg, ext, ticks=1, rules=rules)
    assert float(t1.agents.health[0, 0]) == pytest.approx(80.0)
    # Does not drop HP already above 80.
    state_high = _setup_lineup(
        t1, positions=[[0.0, 0.0, 0.0], [500.0, 0.0, 0.0]], yaws=[0.0, 0.0], health=[92.0, 100.0]
    )
    t2 = _run_ticks(jax.random.PRNGKey(57), state_high, tables, cfg, ext, ticks=1, rules=rules)
    assert float(t2.agents.health[0, 0]) == pytest.approx(92.0)


def test_thrown_medpack_heals_within_120u_and_drains_pool() -> None:
    cfg = _make_config(agents=4, dt=0.5)
    tables = _cached_tables(cfg.caps)
    ext = _cached_medic_ext(profile="main")
    rules = ObjectiveRules(round_time_ticks=10000)
    state, _ = sim_reset(jax.random.PRNGKey(60), tables, cfg, batch_size=1, rules=rules, extensions=(ext,))
    # Slot 0: non-medic at 40 HP standing on medpack (within 120u).
    # Slot 1: non-medic at 40 HP outside 120u (200u away).
    # Slot 2 & 3: defenders far away.
    state = _setup_lineup(
        state,
        positions=[[0.0, 0.0, 0.0], [200.0, 0.0, 0.0], [600.0, 0.0, 0.0], [650.0, 0.0, 0.0]],
        yaws=[0.0, 0.0, 0.0, 0.0],
        teams=[TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT],
        health=[40.0, 40.0, 100.0, 100.0],
        alive=[True, True, True, True],
    )
    mext = _get_ext(state, ext)._replace(is_medic=jnp.zeros((1, 4), dtype=jnp.bool_))
    mext = place_medpack(mext, jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32), pool=500.0, ttl=360.0)
    state = _set_ext(state, mext)

    t1 = _run_ticks(jax.random.PRNGKey(61), state, tables, cfg, ext, ticks=1, rules=rules)
    t1_ext = _get_ext(t1, ext)
    # Slot 0 gets direct self-heal (+3) plus medpack (+3) -> 46 HP; pool drained by 3 -> 497.
    assert float(t1.agents.health[0, 0]) == pytest.approx(46.0)
    assert float(t1_ext.medpack_pool[0, 0]) == pytest.approx(497.0)
    assert bool(t1_ext.medpack_active[0, 0])
    # Slot 1 only gets direct self-heal (+3) -> 43 HP.
    assert float(t1.agents.health[0, 1]) == pytest.approx(43.0)

    # Low pool (2.0 HP remaining) caps gain and deactivates the medpack cleanly.
    low_pool = t1_ext._replace(medpack_pool=t1_ext.medpack_pool.at[0, 0].set(2.0))
    state_low = _set_ext(t1, low_pool)
    t2 = _run_ticks(jax.random.PRNGKey(62), state_low, tables, cfg, ext, ticks=1, rules=rules)
    t2_ext = _get_ext(t2, ext)
    assert float(t2.agents.health[0, 0]) == pytest.approx(51.0)  # 46 + 3 self + 2 pool
    assert float(t2_ext.medpack_pool[0, 0]) == pytest.approx(0.0)
    assert not bool(t2_ext.medpack_active[0, 0])


def test_free_life_respawn_and_spawn_protection() -> None:
    cfg = _make_config(agents=4, dt=0.25)
    tables = _make_tables(cfg.caps, weapon_tables=_zero_spread_ballistics(120.0))
    ext = make_medic_extension(
        settings={"respawn_fatal_chance": 0.0, "respawn_fatal_head_chance": 0.0, "initial_free_lives": 1}
    )
    rules = ObjectiveRules(round_time_ticks=10000)
    state, _ = sim_reset(jax.random.PRNGKey(70), tables, cfg, batch_size=1, rules=rules, extensions=(ext,))
    state = _setup_lineup(
        state,
        positions=[[0.0, 0.0, 0.0], [300.0, 0.0, 0.0], [50.0, 0.0, 0.0], [400.0, 0.0, 0.0]],
        yaws=[0.0, 180.0, 180.0, 180.0],
    )
    fire_act = _fire_action(1, 4, shooter_idx=2)
    killed, _ = sim_step(
        jax.random.PRNGKey(71), state, fire_act, tables, cfg, rules=rules, max_ticks=10000, extensions=(ext,)
    )
    assert not bool(killed.agents.alive[0, 0])
    k_ext = _get_ext(killed, ext)
    assert int(k_ext.free_lives[0, 0]) == 0
    # on_tick runs on the death tick itself, advancing 5.25s -> 5.0s.
    assert float(k_ext.respawn_timer[0, 0]) == pytest.approx(5.0)

    # 19 more ticks (20 ticks = 5.0s total): still dead (0.25s left).
    wait_20 = _run_ticks(jax.random.PRNGKey(72), killed, tables, cfg, ext, ticks=19, rules=rules)
    assert not bool(wait_20.agents.alive[0, 0])

    # Next tick (21 ticks = 5.25s total): respawned alive, standing, full HP, with 2.0s spawn protection.
    respawned = _run_ticks(jax.random.PRNGKey(73), wait_20, tables, cfg, ext, ticks=1, rules=rules)
    assert bool(respawned.agents.alive[0, 0])
    assert int(respawned.agents.stance[0, 0]) == STANCE_STAND
    assert float(respawned.agents.health[0, 0]) == pytest.approx(FULL_HEALTH)
    r_ext = _get_ext(respawned, ext)
    assert float(r_ext.invuln_timer[0, 0]) == pytest.approx(2.0)

    # While invulnerable, incoming lethal bullet damage is zeroed out completely.
    in_line = _setup_lineup(
        respawned,
        positions=[[0.0, 0.0, 0.0], [300.0, 0.0, 0.0], [50.0, 0.0, 0.0], [400.0, 0.0, 0.0]],
        yaws=[0.0, 180.0, 180.0, 180.0],
    )
    shot_protected, _ = sim_step(
        jax.random.PRNGKey(74), in_line, fire_act, tables, cfg, rules=rules, max_ticks=10000, extensions=(ext,)
    )
    assert bool(shot_protected.agents.alive[0, 0])
    assert float(shot_protected.agents.health[0, 0]) == pytest.approx(FULL_HEALTH)

    # After 2.0s total (7 more ticks since shot_protected ticked once), protection expires.
    unprotected = _run_ticks(jax.random.PRNGKey(75), shot_protected, tables, cfg, ext, ticks=7, rules=rules)
    assert float(_get_ext(unprotected, ext).invuln_timer[0, 0]) == pytest.approx(0.0)
    killed_again, _ = sim_step(
        jax.random.PRNGKey(76), unprotected, fire_act, tables, cfg, rules=rules, max_ticks=10000, extensions=(ext,)
    )
    assert not bool(killed_again.agents.alive[0, 0])


def test_medic_obs_features_and_shape() -> None:
    cfg = _make_config(agents=4, dt=0.25)
    tables = _make_tables(cfg.caps)
    ext = make_medic_extension()
    state, _ = sim_reset(jax.random.PRNGKey(80), tables, cfg, batch_size=1, extensions=(ext,))
    state = _setup_lineup(
        state,
        positions=[[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [500.0, 0.0, 0.0], [550.0, 0.0, 0.0]],
        yaws=[0.0, 0.0, 0.0, 0.0],
        teams=[TEAM_SECURITY, TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT],
        health=[100.0, 0.0, 100.0, 100.0],
        alive=[True, False, True, True],
    )
    mext = _get_ext(state, ext)._replace(
        is_medic=jnp.asarray([[True, False, True, False]], dtype=jnp.bool_),
        has_body=jnp.asarray([[False, True, False, False]], dtype=jnp.bool_),
        body_pos=jnp.asarray([[[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], jnp.float32),
        invuln_timer=jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float32),
        free_lives=jnp.asarray([[2, 0, 1, 1]], dtype=jnp.int32),
    )
    mext = place_medpack(mext, jnp.asarray([0.0, 100.0, 0.0], dtype=jnp.float32), pool=250.0)
    feats = medic_obs_features(mext, state)
    assert feats.shape == (1, 4, MEDIC_OBS_DIM)
    assert feats.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(feats)))

    # Slot 0 faces +X: downed teammate at (+100, 0) is straight ahead (fwd=1, right=0, dist=0.2).
    assert float(feats[0, 0, 0]) == pytest.approx(1.0)
    assert float(feats[0, 0, 1]) == pytest.approx(0.0, abs=1e-5)
    assert float(feats[0, 0, 2]) == pytest.approx(0.2)
    assert float(feats[0, 0, 3]) == pytest.approx(1.0)
    assert float(feats[0, 0, 4]) == pytest.approx(1.0)  # is_medic
    assert float(feats[0, 0, 9]) == pytest.approx(1.0)  # invuln flag
    # Medpack at (0, +100) is to the left (right=-1, dist=0.2, pool=0.5).
    assert float(feats[0, 0, 13]) == pytest.approx(0.0, abs=1e-5)
    assert float(feats[0, 0, 14]) == pytest.approx(-1.0)
    assert float(feats[0, 0, 15]) == pytest.approx(0.2)
    assert float(feats[0, 0, 16]) == pytest.approx(1.0)
    assert float(feats[0, 0, 17]) == pytest.approx(0.5)


def test_no_64bit_leaves_no_forbidden_primitives_and_empty_fast_path() -> None:
    cfg = _make_config(agents=4, dt=0.25)
    tables = _make_tables(cfg.caps)
    ext = make_medic_extension()

    # Empty extensions leave ext_state as None with zero extra state.
    stock_state, _ = sim_reset(jax.random.PRNGKey(90), tables, cfg, batch_size=2, extensions=())
    assert stock_state.ext_state is None
    stock_next, _ = sim_step(
        jax.random.PRNGKey(91), stock_state, idle_sim_action(2, 4), tables, cfg, max_ticks=1000, extensions=()
    )
    assert stock_next.ext_state is None

    # Enabled extension allocates strictly 32-bit or narrower leaves.
    ext_state, _ = sim_reset(jax.random.PRNGKey(92), tables, cfg, batch_size=2, extensions=(ext,))
    mext = _get_ext(ext_state, ext)
    assert mext.medpack_active.shape == (2, MAX_MEDPACKS)
    for leaf in jax.tree.leaves(ext_state):
        assert np.dtype(leaf.dtype) not in FORBIDDEN_64BIT_DTYPES

    # Check traced jaxpr contains zero forbidden control-flow or callback primitives.
    act = idle_sim_action(2, 4)
    closed = jax.make_jaxpr(lambda k, s, a: sim_step(k, s, a, tables, cfg, max_ticks=1000, extensions=(ext,)))(
        jax.random.PRNGKey(93), ext_state, act
    )
    prims = _collect_primitive_names(closed)
    assert not (prims & FORBIDDEN_PRIMITIVES), f"Found forbidden primitives: {prims & FORBIDDEN_PRIMITIVES}"
