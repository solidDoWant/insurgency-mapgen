"""Unit tests for the pure-JAX server-plugin extension hook API on the unified core."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core import (
    BucketCaps,
    CombatAction,
    DamageEvent,
    DeathEvent,
    ExtensionState,
    HookContext,
    ObjectiveRules,
    PluginExtensionSpec,
    ServerProfile,
    SimConfig,
    SimState,
    SimStaticTables,
    SpawnEvent,
    TickEvent,
    compose_extensions,
    extension_state_by_name,
    idle_move_action,
    idle_sim_action,
    init_extension_state,
    sim_reset,
    sim_step,
    state_nbytes,
)
from mapgen.sim.core.ballistics import BallisticsTables, default_ballistics_tables
from mapgen.sim.core.explosives import ORD_FRAG, default_explosives_tables
from mapgen.sim.core.state import (
    OUTCOME_ATTACK_WIN,
    TEAM_INSURGENT,
    TEAM_SECURITY,
)

FORBIDDEN_64BIT_DTYPES = {np.dtype("float64"), np.dtype("int64"), np.dtype("uint64")}
FORBIDDEN_PRIMITIVES = {
    "while",
    "while_loop",
    "cond",
    "pure_callback",
    "io_callback",
    "debug_callback",
}


class _RespawnExtState(NamedTuple):
    pool: jax.Array  # int32[B]
    downed: jax.Array  # bool[B, A]
    body_pos: jax.Array  # float32[B, A, 3]
    spawn_count: jax.Array  # int32[B, A]
    saw_round_start_spawn: jax.Array  # bool[B, A]
    saw_respawn: jax.Array  # bool[B, A]


def _zero_spread_ballistics(base_damage: float = 40.0) -> BallisticsTables:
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
    objective_zones: jax.Array | None = None,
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
        objective_zones=objective_zones,
    )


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


def _assert_no_64bit(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        dtype = getattr(leaf, "dtype", None)
        if dtype is not None:
            assert np.dtype(dtype) not in FORBIDDEN_64BIT_DTYPES, f"Found forbidden 64-bit dtype {dtype}"


def _assert_trees_close(tree_a: Any, tree_b: Any, *, atol: float = 1e-6, rtol: float = 1e-6) -> None:
    leaves_a, treedef_a = jax.tree_util.tree_flatten(tree_a)
    leaves_b, treedef_b = jax.tree_util.tree_flatten(tree_b)
    assert treedef_a == treedef_b
    for a, b in zip(leaves_a, leaves_b, strict=True):
        assert a.dtype == b.dtype
        assert a.shape == b.shape
        if np.issubdtype(a.dtype, np.floating):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=atol, rtol=rtol)
        else:
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def _place_duel(state: SimState) -> SimState:
    """Place agent 0 (security) facing agent 1 (insurgent) across 150 world units."""
    b, a = state.agents.alive.shape
    pos = jnp.zeros((b, a, 3), dtype=jnp.float32)
    pos = pos.at[:, 0, :].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32))
    pos = pos.at[:, 1, :].set(jnp.asarray([150.0, 0.0, 0.0], dtype=jnp.float32))
    yaw = jnp.zeros((b, a), dtype=jnp.float32).at[:, 1].set(jnp.float32(180.0))
    team = jnp.full((b, a), TEAM_INSURGENT, dtype=jnp.int8).at[:, 0].set(jnp.int8(TEAM_SECURITY))
    active = jnp.zeros((b, a), dtype=jnp.bool_).at[:, :2].set(True)
    alive = active
    health = jnp.where(active, jnp.float32(FULL_HEALTH), jnp.float32(0.0))
    agents = state.agents._replace(
        pos=pos,
        yaw=yaw,
        pitch=jnp.zeros((b, a), dtype=jnp.float32),
        team=team,
        active_mask=active,
        alive=alive,
        health=health,
    )
    return state._replace(agents=agents)


def _fire_agent0_action(batch_size: int, num_agents: int) -> Any:
    """Return a SimAction where only agent 0 pulls the trigger."""
    idle = idle_sim_action(batch_size, num_agents)
    fire = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_).at[:, 0].set(True)
    combat = CombatAction(
        fire=fire,
        reload=idle.combat.reload,
        switch_slot=idle.combat.switch_slot,
        sights_up=idle.combat.sights_up,
        aim_group=idle.combat.aim_group,
    )
    return idle._replace(combat=combat)


def _make_damage_scale_ext(name: str = "dmg_scale", scale: float = 0.5) -> PluginExtensionSpec:
    def _on_damage(
        key: jax.Array,
        state: SimState,
        ext_state: Any,
        event: DamageEvent,
        ctx: HookContext,
    ) -> tuple[DamageEvent, Any]:
        del key, state
        factor = jnp.float32(float(ctx.settings["scale"]))
        return event._replace(damage=event.damage * factor), ext_state

    return PluginExtensionSpec(
        name=name,
        version="1.0.0",
        hooks=("on_damage",),
        default_settings={"scale": scale},
        on_damage=_on_damage,
    )


def _make_damage_add_ext(name: str = "dmg_add", bonus: float = 10.0) -> PluginExtensionSpec:
    def _on_damage(
        key: jax.Array,
        state: SimState,
        ext_state: Any,
        event: DamageEvent,
        ctx: HookContext,
    ) -> tuple[DamageEvent, Any]:
        del key, state
        inc = jnp.float32(float(ctx.settings["bonus"]))
        damaged = event.damage > jnp.float32(0.0)
        next_dmg = jnp.where(damaged, event.damage + inc, event.damage)
        return event._replace(damage=next_dmg), ext_state

    return PluginExtensionSpec(
        name=name,
        version="1.0.0",
        hooks=("on_damage",),
        default_settings={"bonus": bonus},
        on_damage=_on_damage,
    )


def _make_cache_protect_ext() -> PluginExtensionSpec:
    def _on_damage(
        key: jax.Array,
        state: SimState,
        ext_state: Any,
        event: DamageEvent,
        ctx: HookContext,
    ) -> tuple[DamageEvent, Any]:
        del key, ctx
        protected = jnp.where(state.objectives.counterattack, jnp.float32(0.0), event.cache_damage)
        return event._replace(cache_damage=protected), ext_state

    return PluginExtensionSpec(
        name="cache_protect",
        version="0.0.1",
        hooks=("on_damage",),
        on_damage=_on_damage,
    )


def _make_respawn_tracking_ext(initial_pool: int = 10) -> PluginExtensionSpec:
    def _init(
        key: jax.Array,
        batch_size: int,
        ctx: HookContext,
    ) -> _RespawnExtState:
        del key
        a = ctx.config.caps.agents
        return _RespawnExtState(
            pool=jnp.full((batch_size,), int(ctx.settings["pool"]), dtype=jnp.int32),
            downed=jnp.zeros((batch_size, a), dtype=jnp.bool_),
            body_pos=jnp.zeros((batch_size, a, 3), dtype=jnp.float32),
            spawn_count=jnp.zeros((batch_size, a), dtype=jnp.int32),
            saw_round_start_spawn=jnp.zeros((batch_size, a), dtype=jnp.bool_),
            saw_respawn=jnp.zeros((batch_size, a), dtype=jnp.bool_),
        )

    def _on_round_start(
        key: jax.Array,
        state: SimState,
        ext_state: Any,
        ctx: HookContext,
    ) -> tuple[SimState, _RespawnExtState]:
        del key
        b = int(state.tick.shape[0])
        pool_val = int(ctx.settings["pool"])
        next_ext = ext_state._replace(pool=jnp.full((b,), pool_val, dtype=jnp.int32))
        next_obj = state.objectives._replace(
            waves_left=state.objectives.waves_left.at[:, 1].set(jnp.int16(pool_val)),
        )
        return state._replace(objectives=next_obj), next_ext

    def _on_death(
        key: jax.Array,
        state: SimState,
        ext_state: Any,
        event: DeathEvent,
        ctx: HookContext,
    ) -> tuple[SimState, _RespawnExtState]:
        del key, ctx
        died = event.died
        next_downed = ext_state.downed | died
        next_body_pos = jnp.where(died[..., None], state.agents.pos, ext_state.body_pos)
        next_pool = jnp.maximum(ext_state.pool - jnp.sum(died.astype(jnp.int32), axis=1), jnp.int32(0))
        return state, ext_state._replace(pool=next_pool, downed=next_downed, body_pos=next_body_pos)

    def _on_spawn(
        key: jax.Array,
        state: SimState,
        ext_state: Any,
        event: SpawnEvent,
        ctx: HookContext,
    ) -> tuple[SimState, _RespawnExtState]:
        del key, ctx
        next_count = ext_state.spawn_count + event.spawned.astype(jnp.int32)
        next_downed = ext_state.downed & (~event.spawned)
        rs = ext_state.saw_round_start_spawn | (event.spawned & event.is_round_start[:, None])
        mr = ext_state.saw_respawn | (event.spawned & (~event.is_round_start[:, None]))
        return state, ext_state._replace(
            spawn_count=next_count,
            downed=next_downed,
            saw_round_start_spawn=rs,
            saw_respawn=mr,
        )

    return PluginExtensionSpec(
        name="respawn_tracker",
        version="2.7.2",
        hooks=("state_init", "on_round_start", "on_death", "on_spawn"),
        default_settings={"pool": initial_pool},
        state_init=_init,
        on_round_start=_on_round_start,
        on_death=_on_death,
        on_spawn=_on_spawn,
    )


def _make_periodic_heal_ext(period_ticks: int = 2, heal_amount: float = 5.0) -> PluginExtensionSpec:
    def _init(
        key: jax.Array,
        batch_size: int,
        ctx: HookContext,
    ) -> dict[str, jax.Array]:
        del key, ctx
        return {
            "timer": jnp.zeros((batch_size,), dtype=jnp.int32),
            "heal_pulses": jnp.zeros((batch_size,), dtype=jnp.int32),
        }

    def _on_tick(
        key: jax.Array,
        state: SimState,
        ext_state: Any,
        event: TickEvent,
        ctx: HookContext,
    ) -> tuple[SimState, dict[str, jax.Array]]:
        del key
        period = jnp.int32(int(ctx.settings["period_ticks"]))
        amt = jnp.float32(float(ctx.settings["heal_amount"]))
        next_timer = ext_state["timer"] + event.active_lane.astype(jnp.int32)
        fire_pulse = event.active_lane & (next_timer >= period)
        wrapped_timer = jnp.where(fire_pulse, jnp.int32(0), next_timer)
        can_heal = fire_pulse[:, None] & state.agents.active_mask & state.agents.alive
        new_hp = jnp.where(
            can_heal,
            jnp.minimum(state.agents.health + amt, jnp.float32(FULL_HEALTH)),
            state.agents.health,
        )
        next_ext = {
            "timer": wrapped_timer,
            "heal_pulses": ext_state["heal_pulses"] + fire_pulse.astype(jnp.int32),
        }
        return state._replace(agents=state.agents._replace(health=new_hp)), next_ext

    return PluginExtensionSpec(
        name="periodic_heal",
        version="1.0.0",
        hooks=("state_init", "on_tick"),
        default_settings={"period_ticks": period_ticks, "heal_amount": heal_amount},
        state_init=_init,
        on_tick=_on_tick,
    )


def test_empty_extensions_matches_stock_bit_for_bit() -> None:
    caps = BucketCaps(agents=4)
    cfg = SimConfig(caps=caps, enable_rays=False)
    tables = _make_tables(caps)
    key = jax.random.PRNGKey(123)
    k_reset, k_step = jax.random.split(key)

    state_default, obs_default = sim_reset(k_reset, tables, cfg, batch_size=2)
    state_empty, obs_empty = sim_reset(k_reset, tables, cfg, batch_size=2, extensions=())
    assert state_default.ext_state is None
    assert state_empty.ext_state is None
    assert jax.tree_util.tree_leaves(ExtensionState(states=())) == []
    assert state_nbytes(ExtensionState(states=())) == 0
    _assert_trees_close(state_default, state_empty, atol=0.0, rtol=0.0)
    _assert_trees_close(obs_default, obs_empty, atol=0.0, rtol=0.0)

    action = _fire_agent0_action(2, caps.agents)
    next_default, out_default = sim_step(k_step, state_default, action, tables, cfg)
    next_empty, out_empty = sim_step(k_step, state_empty, action, tables, cfg, extensions=())
    assert next_default.ext_state is None
    assert next_empty.ext_state is None
    _assert_trees_close(next_default, next_empty, atol=0.0, rtol=0.0)
    _assert_trees_close(out_default, out_empty, atol=0.0, rtol=0.0)

    # Confirm zero extra jaxpr operations on empty extensions vs default.
    def _stock(k: jax.Array, s: SimState, a: Any) -> tuple[SimState, Any]:
        return sim_step(k, s, a, tables, cfg)

    def _empty(k: jax.Array, s: SimState, a: Any) -> tuple[SimState, Any]:
        return sim_step(k, s, a, tables, cfg, extensions=())

    jaxpr_stock = jax.make_jaxpr(_stock)(k_step, state_default, action)
    jaxpr_empty = jax.make_jaxpr(_empty)(k_step, state_empty, action)
    assert len(jaxpr_stock.jaxpr.eqns) == len(jaxpr_empty.jaxpr.eqns)


def test_plugin_spec_validation_and_immutability() -> None:
    ext = _make_damage_scale_ext(scale=0.5)
    assert isinstance(ext.default_settings, Mapping)
    with pytest.raises(TypeError):
        ext.default_settings["scale"] = 2.0  # ty: ignore[invalid-assignment]
    # Hashable so specs can be passed via jax.jit(..., static_argnames=...).
    ext_dup = PluginExtensionSpec(
        name=ext.name,
        version=ext.version,
        hooks=ext.hooks,
        default_settings={"scale": 0.5},
        on_damage=ext.on_damage,
    )
    assert isinstance(hash(ext), int)
    assert hash(ext) == hash(ext_dup)
    assert len({ext, ext_dup}) == 1

    with pytest.raises(ValueError, match="name"):
        PluginExtensionSpec(name="", version="1.0.0")
    with pytest.raises(ValueError, match="version"):
        PluginExtensionSpec(name="bad", version="")
    with pytest.raises(ValueError, match="unknown hooks"):
        PluginExtensionSpec(name="bad", version="1.0.0", hooks=("on_not_a_hook",))

    with pytest.raises(ValueError, match="Duplicate"):
        compose_extensions((ext, _make_damage_scale_ext(name=ext.name, scale=0.25)))


def test_server_profile_verify_versions() -> None:
    ext_a = PluginExtensionSpec(name="respawn_plugin", version="2.7.2", hooks=("on_round_start", "on_death"))
    ext_b = PluginExtensionSpec(name="damage_plugin", version="0.2", hooks=("on_damage",))
    profile = ServerProfile(
        name="coop-test",
        extensions=(ext_a, ext_b),
        expected_versions={"extra_plugin": "1.0.0"},
    )

    assert (
        profile.verify_versions(
            {
                "respawn_plugin": "2.7.2",
                "damage_plugin": "0.2",
                "extra_plugin": "1.0.0",
                "unrelated_admin_plugin": "9.9.9",
            }
        )
        == []
    )

    mismatches = profile.verify_versions(
        {
            "respawn_plugin": "2.7.1",
            "extra_plugin": "1.0.0",
        }
    )
    assert len(mismatches) == 2
    assert "missing plugin 'damage_plugin'" in mismatches[0]
    assert "version mismatch" in mismatches[1]
    assert "respawn_plugin" in mismatches[1]
    assert isinstance(hash(profile), int)

    with pytest.raises(ValueError, match="Duplicate"):
        ServerProfile(name="dup", extensions=(ext_a, ext_a))

    with pytest.raises(ValueError, match="name"):
        ServerProfile(name="")


def test_damage_mitigation_and_deterministic_composition_order() -> None:
    caps = BucketCaps(agents=2)
    cfg = SimConfig(caps=caps, enable_rays=False)
    tables = _make_tables(caps, weapon_tables=_zero_spread_ballistics(base_damage=120.0))
    k_reset, k_step = jax.random.split(jax.random.PRNGKey(7))

    base_state, _ = sim_reset(k_reset, tables, cfg, batch_size=1)
    duel_state = _place_duel(base_state)
    action = _fire_agent0_action(1, caps.agents)

    # Stock hit deals 120 dmg -> kills agent 1.
    stock_next, _ = sim_step(k_step, duel_state, action, tables, cfg)
    assert bool(stock_next.agents.alive[0, 1]) is False
    assert float(stock_next.agents.health[0, 1]) == 0.0

    # Mitigation extension halves capped 100 -> 50 dmg, keeping agent 1 alive at 50 HP
    # and preventing on_death from marking a downed body.
    halve = _make_damage_scale_ext(name="halve", scale=0.5)
    tracker = _make_respawn_tracking_ext(initial_pool=5)
    mitigated_next, _ = sim_step(k_step, duel_state, action, tables, cfg, extensions=(halve, tracker))
    assert bool(mitigated_next.agents.alive[0, 1]) is True
    assert np.isclose(float(mitigated_next.agents.health[0, 1]), 50.0)
    tracker_state = extension_state_by_name(mitigated_next.ext_state, (halve, tracker), "respawn_tracker")
    assert bool(tracker_state.downed[0, 1]) is False
    assert int(tracker_state.pool[0]) == 5

    # Composition order matters deterministically:
    # (halve, add_10): 50 * 0.5 + 10 = 35 dmg -> 65 HP
    # (add_10, halve): (50 + 10) * 0.5 = 30 dmg -> 70 HP
    tables_50 = _make_tables(caps, weapon_tables=_zero_spread_ballistics(base_damage=50.0))
    add_10 = _make_damage_add_ext(name="add_10", bonus=10.0)
    next_ab, _ = sim_step(k_step, duel_state, action, tables_50, cfg, extensions=(halve, add_10))
    next_ba, _ = sim_step(k_step, duel_state, action, tables_50, cfg, extensions=(add_10, halve))
    assert np.isclose(float(next_ab.agents.health[0, 1]), 65.0)
    assert np.isclose(float(next_ba.agents.health[0, 1]), 70.0)


def test_cache_protection_hook_zeroes_damage_in_counterattack() -> None:
    caps = BucketCaps(agents=2)
    cfg = SimConfig(caps=caps, enable_rays=False)
    obj_zones = jnp.asarray([[0.0, 0.0, 0.0, 160.0, 1.0]], dtype=jnp.float32)
    exp_tables = default_explosives_tables()._replace(cache_pos=jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32))
    tables = _make_tables(caps, objective_zones=obj_zones)._replace(explosive_tables=exp_tables)
    k_reset, k_step = jax.random.split(jax.random.PRNGKey(11))

    state, _ = sim_reset(k_reset, tables, cfg, batch_size=2)
    state = state._replace(
        world=state.world._replace(
            ordnance_active=state.world.ordnance_active.at[:, 0].set(True),
            ordnance_pos=state.world.ordnance_pos.at[:, 0, :].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32)),
            ordnance_kind=state.world.ordnance_kind.at[:, 0].set(jnp.int8(ORD_FRAG)),
            ordnance_fuse=state.world.ordnance_fuse.at[:, 0].set(jnp.int16(1)),
            ordnance_owner=state.world.ordnance_owner.at[:, 0].set(jnp.int16(0)),
        ),
        objectives=state.objectives._replace(
            counterattack=jnp.asarray([True, False], dtype=jnp.bool_),
            cache_health=jnp.asarray([100.0, 100.0], dtype=jnp.float32),
        ),
    )
    rules = ObjectiveRules(num_stages=1, stage_is_cache=(True,), initial_cache_health=100.0)
    action = idle_sim_action(2, caps.agents)
    protect = _make_cache_protect_ext()

    next_state, step_out = sim_step(k_step, state, action, tables, cfg, rules=rules, extensions=(protect,))
    assert float(step_out.info["cache_damage"][0]) == 0.0
    assert float(next_state.objectives.cache_health[0]) == 100.0
    assert float(step_out.info["cache_damage"][1]) > 0.0


def test_round_start_death_spawn_and_periodic_tick_hooks() -> None:
    caps = BucketCaps(agents=2)
    cfg = SimConfig(caps=caps, enable_rays=False)
    obj_zones = jnp.asarray(
        [
            [0.0, 0.0, 0.0, 160.0, 0.0],
            [400.0, 0.0, 0.0, 160.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    tables = _make_tables(
        caps,
        weapon_tables=_zero_spread_ballistics(base_damage=120.0),
        objective_zones=obj_zones,
    )
    # Two ticks to capture so tick 1 observes death before tick 2 captures and respawns.
    rules = ObjectiveRules(num_stages=2, capture_time=cfg.dt * 1.5, capture_respawns=True)
    respawn_ext = _make_respawn_tracking_ext(initial_pool=12)
    heal_ext = _make_periodic_heal_ext(period_ticks=2, heal_amount=10.0)
    exts = (respawn_ext, heal_ext)

    k_reset, k1, k2, k3 = jax.random.split(jax.random.PRNGKey(29), 4)
    state, _ = sim_reset(k_reset, tables, cfg, batch_size=1, rules=rules, extensions=exts)
    ext_r = extension_state_by_name(state.ext_state, exts, "respawn_tracker")
    assert int(ext_r.pool[0]) == 12
    assert int(state.objectives.waves_left[0, 1]) == 12
    assert bool(jnp.all(ext_r.saw_round_start_spawn))
    assert not bool(jnp.any(ext_r.saw_respawn))
    assert int(ext_r.spawn_count[0, 0]) == 1

    # Tick 1: lethal hit kills agent 1 -> on_death sets downed flag and decrements pool.
    duel_state = _place_duel(state)
    state1, _ = sim_step(
        k1,
        duel_state,
        _fire_agent0_action(1, caps.agents),
        tables,
        cfg,
        rules=rules,
        extensions=exts,
    )
    ext_r1 = extension_state_by_name(state1.ext_state, exts, "respawn_tracker")
    assert bool(state1.agents.alive[0, 1]) is False
    assert bool(ext_r1.downed[0, 1]) is True
    assert int(ext_r1.pool[0]) == 11
    np.testing.assert_allclose(np.asarray(ext_r1.body_pos[0, 1]), np.array([150.0, 0.0, 0.0], dtype=np.float32))

    # Injure agent 0 so the periodic heal timer pulse is observable on tick 2.
    state1 = state1._replace(
        agents=state1.agents._replace(
            health=state1.agents.health.at[0, 0].set(jnp.float32(50.0)),
        ),
    )

    # Tick 2: agent 0 captures stage 0 -> stage advance respawns agent 1 (on_spawn),
    # and periodic_heal hits period_ticks=2 so it heals living agent 0 by +10 HP.
    state2, out2 = sim_step(
        k2,
        state1,
        idle_sim_action(1, caps.agents),
        tables,
        cfg,
        rules=rules,
        extensions=exts,
    )
    assert bool(out2.info["stage_captured"][0]) is True
    ext_r2 = extension_state_by_name(state2.ext_state, exts, "respawn_tracker")
    ext_h2 = extension_state_by_name(state2.ext_state, exts, "periodic_heal")
    assert bool(ext_r2.saw_respawn[0, 1]) is True
    assert bool(ext_r2.downed[0, 1]) is False
    assert int(ext_r2.spawn_count[0, 1]) == 2
    assert int(ext_h2["heal_pulses"][0]) == 1
    # Stage capture heals half of missing HP (50 -> 75), then periodic_heal adds +10 HP (75 -> 85).
    assert np.isclose(float(state2.agents.health[0, 0]), 85.0)

    # Verify terminal lanes freeze extension state unchanged.
    term_state = state2._replace(
        objectives=state2.objectives._replace(outcome=jnp.asarray([OUTCOME_ATTACK_WIN], dtype=jnp.int8)),
    )
    term_next, _ = sim_step(
        k3,
        term_state,
        idle_sim_action(1, caps.agents),
        tables,
        cfg,
        rules=rules,
        extensions=exts,
    )
    _assert_trees_close(term_state.ext_state, term_next.ext_state, atol=0.0, rtol=0.0)


def test_jit_disable_jit_parity_donation_and_no_forbidden_primitives() -> None:
    caps = BucketCaps(agents=2)
    cfg = SimConfig(caps=caps, enable_rays=False)
    tables = _make_tables(caps, weapon_tables=_zero_spread_ballistics(base_damage=60.0))
    exts = (
        _make_damage_scale_ext(scale=0.5),
        _make_respawn_tracking_ext(initial_pool=8),
        _make_periodic_heal_ext(period_ticks=1, heal_amount=5.0),
    )

    k_reset, k_step = jax.random.split(jax.random.PRNGKey(99))
    state0, _ = sim_reset(k_reset, tables, cfg, batch_size=2, extensions=exts)
    state0 = _place_duel(state0)
    action = _fire_agent0_action(2, caps.agents)

    def _run_step(k: jax.Array, s: SimState, a: Any) -> tuple[SimState, Any]:
        return sim_step(k, s, a, tables, cfg, extensions=exts)

    with jax.disable_jit():
        eager_next, eager_out = _run_step(k_step, state0, action)

    jitted_step = jax.jit(_run_step, donate_argnums=(1,))
    state_for_donate = jax.tree.map(lambda x: x.copy(), state0)
    jit_next, jit_out = jitted_step(k_step, state_for_donate, action)

    _assert_trees_close(eager_next, jit_next)
    _assert_trees_close(eager_out, jit_out)
    _assert_no_64bit(jit_next)
    _assert_no_64bit(jit_out)

    # Confirm agent 1 took 60 * 0.5 = 30 dmg and then periodic heal restored +5 HP -> 75 HP.
    assert np.allclose(np.asarray(jit_next.agents.health[:, 1]), 75.0)

    jaxpr = jax.make_jaxpr(_run_step)(k_step, state0, action)
    prims = _collect_primitive_names(jaxpr)
    forbidden_found = prims & FORBIDDEN_PRIMITIVES
    assert not forbidden_found, f"Found forbidden primitives in extended sim_step: {sorted(forbidden_found)}"


def test_step_initializes_ext_state_from_none_and_handles_missing_names() -> None:
    caps = BucketCaps(agents=2)
    cfg = SimConfig(caps=caps, enable_rays=False)
    tables = _make_tables(caps)
    exts = (_make_periodic_heal_ext(period_ticks=1, heal_amount=2.0),)
    k_reset, k_step = jax.random.split(jax.random.PRNGKey(5))

    # Create a stock state with ext_state=None and pass extensions only to sim_step.
    stock_state, _ = sim_reset(k_reset, tables, cfg, batch_size=1)
    assert stock_state.ext_state is None
    next_state, _ = sim_step(k_step, stock_state, idle_sim_action(1, caps.agents), tables, cfg, extensions=exts)
    assert isinstance(next_state.ext_state, ExtensionState)
    heal_state = extension_state_by_name(next_state.ext_state, exts, "periodic_heal")
    assert int(heal_state["heal_pulses"][0]) == 1

    with pytest.raises(KeyError, match="not found"):
        extension_state_by_name(next_state.ext_state, exts, "nonexistent")

    assert init_extension_state((), k_reset, 1, config=cfg, tables=tables) is None
    assert idle_move_action(1, caps.agents).move_xy.shape == (1, caps.agents, 2)
