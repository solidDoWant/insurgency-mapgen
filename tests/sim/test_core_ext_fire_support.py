"""Integration and unit tests for fire support, fire-spread, damage-mod, and cache-protect extensions."""

from __future__ import annotations

from typing import Any, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core import (
    BucketCaps,
    CombatAction,
    DamageEvent,
    SimConfig,
    SimState,
    SimStaticTables,
    extension_state_by_name,
    idle_sim_action,
    sim_reset,
    sim_step,
    state_nbytes,
)
from mapgen.sim.core.ballistics import BallisticsTables, default_ballistics_tables
from mapgen.sim.core.explosives import default_explosives_tables
from mapgen.sim.core.ext_fire_support import (
    BOMBER_BODY_DAMAGE,
    BOMBER_HEAD_MULT,
    BURN_FLAME_TICK_DAMAGE,
    BURN_IGNITE_DURATION,
    EXT_BURN,
    EXT_CACHE_PROTECT,
    EXT_DAMAGE,
    EXT_FIRE_SUPPORT,
    IED_FALLOFF_DIST_MAIN,
    IED_FALLOFF_DIST_TEST,
    KIND_INSURGENT_SMOKE,
    KIND_SECURITY_SMOKE,
    KIND_SECURITY_WP,
    MAX_BARRAGES,
    ONE_SHOT_DAMAGE,
    SHELL_HE,
    SHELL_TEAM_DAMAGE_MULT,
    SHELL_WP,
    TEAM_DAMAGE_DIVISOR,
    VERSION_BURN,
    VERSION_CACHE_PROTECT,
    VERSION_DAMAGE,
    VERSION_FIRE_SUPPORT,
    WP_ZONE_DAMAGE,
    BurnExtState,
    FireSupportExtState,
    bomber_bullet_damage,
    fire_support_player_cooldown,
    ied_falloff_damage,
    make_burn_extension,
    make_cache_protect_extension,
    make_damage_mod_extension,
    make_fire_support_extension,
    make_server_profile,
    one_shot_weapon_damage,
    request_fire_support,
)
from mapgen.sim.core.extensions import run_on_damage
from mapgen.sim.core.state import (
    STANCE_PRONE,
    STANCE_STAND,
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


def _make_config(
    *,
    num_agents: int = 4,
    dt: float = 0.05,
) -> tuple[SimConfig, SimStaticTables]:
    caps = BucketCaps(agents=num_agents)
    tables = _make_tables(caps)
    config = SimConfig(caps=caps, dt=dt)
    return config, tables


def _fire_agent0_action(batch_size: int, num_agents: int) -> Any:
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


def _set_agents_layout(
    state: SimState,
    positions: list[tuple[float, float, float]],
    teams: list[int],
    stances: list[int] | None = None,
    health: float = FULL_HEALTH,
) -> SimState:
    b, a = state.agents.alive.shape
    pos = jnp.zeros((b, a, 3), dtype=jnp.float32)
    team = jnp.full((b, a), TEAM_INSURGENT, dtype=jnp.int8)
    stance = jnp.full((b, a), STANCE_STAND, dtype=jnp.int8)
    active = jnp.zeros((b, a), dtype=jnp.bool_)
    for i, (xyz, tm) in enumerate(zip(positions, teams, strict=True)):
        pos = pos.at[:, i, :].set(jnp.asarray(xyz, dtype=jnp.float32))
        team = team.at[:, i].set(jnp.int8(tm))
        active = active.at[:, i].set(True)
        if stances is not None:
            stance = stance.at[:, i].set(jnp.int8(stances[i]))
    hp = jnp.where(active, jnp.float32(health), jnp.float32(0.0))
    agents = state.agents._replace(
        pos=pos,
        team=team,
        stance=stance,
        active_mask=active,
        alive=active,
        health=hp,
        yaw=jnp.zeros((b, a), dtype=jnp.float32),
        pitch=jnp.zeros((b, a), dtype=jnp.float32),
    )
    return state._replace(agents=agents)


class TestFireSupportExtension:
    def test_player_cooldown_formula(self) -> None:
        calls = jnp.asarray([1, 2, 5], dtype=jnp.int32)
        smoke_kind = jnp.full((3,), KIND_SECURITY_SMOKE, dtype=jnp.int32)
        wp_kind = jnp.full((3,), KIND_SECURITY_WP, dtype=jnp.int32)

        smoke_cd = np.asarray(fire_support_player_cooldown(calls, smoke_kind))
        expected_smoke = 60.0 * (np.asarray([1.0, 2.0, 5.0]) ** 0.3)
        np.testing.assert_allclose(smoke_cd, expected_smoke, rtol=1e-6, atol=1e-5)

        wp_cd = np.asarray(fire_support_player_cooldown(calls, wp_kind))
        np.testing.assert_allclose(wp_cd, np.full((3,), 60.0), rtol=1e-6, atol=1e-5)

    def test_request_limits_wp_gating_and_sky_refund(self) -> None:
        ext = make_fire_support_extension(profile="main")
        exts = (ext,)
        config, tables = _make_config()
        state, _ = sim_reset(jax.random.PRNGKey(0), tables, config, batch_size=1, extensions=exts)
        fs: FireSupportExtState = extension_state_by_name(state.ext_state, exts, EXT_FIRE_SUPPORT)

        target = jnp.asarray([[100.0, 200.0, 0.0]], dtype=jnp.float32)
        caller = jnp.asarray([0], dtype=jnp.int32)
        team_sec = jnp.asarray([TEAM_SECURITY], dtype=jnp.int8)
        team_ins = jnp.asarray([TEAM_INSURGENT], dtype=jnp.int8)
        human = jnp.asarray([False], dtype=jnp.bool_)
        bot = jnp.asarray([True], dtype=jnp.bool_)

        # WP disabled on main profile.
        fs_wp_denied, ok_wp_main = request_fire_support(
            fs,
            caller_idx=caller,
            caller_team=team_sec,
            is_bot=human,
            kind=jnp.asarray([KIND_SECURITY_WP], dtype=jnp.int32),
            target_pos=target,
            enable_wp=False,
        )
        assert not bool(ok_wp_main[0])
        assert int(fs_wp_denied.kind_calls[0, KIND_SECURITY_WP]) == 0

        # Skybox blocked refunds team count and team wait.
        fs_refund, ok_sky = request_fire_support(
            fs,
            caller_idx=caller,
            caller_team=team_ins,
            is_bot=bot,
            kind=jnp.asarray([KIND_INSURGENT_SMOKE], dtype=jnp.int32),
            target_pos=target,
            has_sky=jnp.asarray([False], dtype=jnp.bool_),
        )
        assert not bool(ok_sky[0])
        assert int(fs_refund.team_calls[0, 1]) == 0
        assert float(fs_refund.team_ready_time[0, 1]) == 0.0
        assert not bool(jnp.any(fs_refund.barrage_active))

        # Accepted insurgent bot smoke commits count, 60 s bot wait, target + 20 z offset, 8 shells.
        fs_ok, ok = request_fire_support(
            fs,
            caller_idx=caller,
            caller_team=team_ins,
            is_bot=bot,
            kind=jnp.asarray([KIND_INSURGENT_SMOKE], dtype=jnp.int32),
            target_pos=target,
            has_sky=jnp.asarray([True], dtype=jnp.bool_),
        )
        assert bool(ok[0])
        assert int(fs_ok.team_calls[0, 1]) == 1
        assert float(fs_ok.team_ready_time[0, 1]) == pytest.approx(60.0)
        assert int(fs_ok.barrage_shells_left[0, 0]) == 8
        assert float(fs_ok.barrage_target[0, 0, 2]) == pytest.approx(20.0)
        assert float(fs_ok.barrage_timer[0, 0]) == pytest.approx(10.0)
        # Player cooldown starts at 60 * 1**0.3 = 60.0 s.
        assert float(fs_ok.player_ready_time[0, 0]) == pytest.approx(60.0)

        # Second call from same caller immediately denied by cooldown.
        _, ok_cd = request_fire_support(
            fs_ok,
            caller_idx=caller,
            caller_team=team_ins,
            is_bot=bot,
            kind=jnp.asarray([KIND_INSURGENT_SMOKE], dtype=jnp.int32),
            target_pos=target,
        )
        assert not bool(ok_cd[0])

    @pytest.mark.parametrize("use_jit", [False, True])
    def test_barrage_delay_delivery_and_friendly_fire_multiplier(self, use_jit: bool) -> None:
        ext = make_fire_support_extension(profile="main")
        exts = (ext,)
        config, tables = _make_config(num_agents=2, dt=0.1)
        state, _ = sim_reset(jax.random.PRNGKey(1), tables, config, batch_size=1, extensions=exts)
        # Agent 0 (security caller) and agent 1 (insurgent enemy) co-located at target.
        state = _set_agents_layout(
            state,
            positions=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
            teams=[TEAM_SECURITY, TEAM_INSURGENT],
        )
        fs: FireSupportExtState = extension_state_by_name(state.ext_state, exts, EXT_FIRE_SUPPORT)
        fs = fs._replace(
            barrage_active=fs.barrage_active.at[0, 0].set(True),
            barrage_target=fs.barrage_target.at[0, 0, :].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32)),
            barrage_shells_left=fs.barrage_shells_left.at[0, 0].set(jnp.int32(2)),
            # Zero spread so shell lands deterministically at (0, 0, 0).
            barrage_spread=fs.barrage_spread.at[0, 0].set(jnp.float32(0.0)),
            barrage_interval=fs.barrage_interval.at[0, 0].set(jnp.float32(1.0)),
            barrage_jitter=fs.barrage_jitter.at[0, 0].set(jnp.float32(0.0)),
            barrage_timer=fs.barrage_timer.at[0, 0].set(jnp.float32(0.25)),
            barrage_shell_kind=fs.barrage_shell_kind.at[0, 0].set(jnp.int8(SHELL_HE)),
            barrage_caller_team=fs.barrage_caller_team.at[0, 0].set(jnp.int8(TEAM_SECURITY)),
            barrage_caller_idx=fs.barrage_caller_idx.at[0, 0].set(jnp.int32(0)),
        )
        state = state._replace(ext_state=state.ext_state._replace(states=(fs,)))

        action = idle_sim_action(1, 2)
        step_fn = (
            jax.jit(lambda k, s, a: sim_step(k, s, a, tables, config, extensions=exts))
            if use_jit
            else (lambda k, s, a: sim_step(k, s, a, tables, config, extensions=exts))
        )
        k_step = jax.random.PRNGKey(10)

        # Wait 2 ticks (0.2 s < 0.25 s delay): no shell yet.
        for _ in range(2):
            k_step, subk = jax.random.split(k_step)
            state, _ = step_fn(subk, state, action)
        assert float(state.agents.health[0, 0]) == pytest.approx(FULL_HEALTH)
        assert float(state.agents.health[0, 1]) == pytest.approx(FULL_HEALTH)

        # Tick 3 (0.3 s >= 0.25 s delay): HE shell (230 dmg) lands with 0.5x friendly fire -> lethal for both.
        k_step, subk = jax.random.split(k_step)
        state, _ = step_fn(subk, state, action)
        fs_after: FireSupportExtState = extension_state_by_name(state.ext_state, exts, EXT_FIRE_SUPPORT)
        assert int(fs_after.barrage_shells_left[0, 0]) == 1
        assert float(state.agents.health[0, 0]) == pytest.approx(0.0)
        assert float(state.agents.health[0, 1]) == pytest.approx(0.0)

        # Verify exact 0.5x friendly-fire ratio with a non-lethal WP shell (50 dmg) on symmetric agents.
        # Symmetric offset along y avoids solid player-player separation pushing agents unevenly.
        state_wp, _ = sim_reset(jax.random.PRNGKey(2), tables, config, batch_size=1, extensions=exts)
        state_wp = _set_agents_layout(
            state_wp,
            positions=[(0.0, -40.0, 0.0), (0.0, 40.0, 0.0)],
            teams=[TEAM_SECURITY, TEAM_INSURGENT],
        )
        fs_wp: FireSupportExtState = extension_state_by_name(state_wp.ext_state, exts, EXT_FIRE_SUPPORT)
        fs_wp = fs_wp._replace(
            barrage_active=fs_wp.barrage_active.at[0, 0].set(True),
            barrage_target=fs_wp.barrage_target.at[0, 0, :].set(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float32)),
            barrage_shells_left=fs_wp.barrage_shells_left.at[0, 0].set(jnp.int32(1)),
            barrage_spread=fs_wp.barrage_spread.at[0, 0].set(jnp.float32(0.0)),
            barrage_interval=fs_wp.barrage_interval.at[0, 0].set(jnp.float32(1.0)),
            barrage_jitter=fs_wp.barrage_jitter.at[0, 0].set(jnp.float32(0.0)),
            barrage_timer=fs_wp.barrage_timer.at[0, 0].set(jnp.float32(0.05)),
            barrage_shell_kind=fs_wp.barrage_shell_kind.at[0, 0].set(jnp.int8(SHELL_WP)),
            barrage_caller_team=fs_wp.barrage_caller_team.at[0, 0].set(jnp.int8(TEAM_SECURITY)),
            barrage_caller_idx=fs_wp.barrage_caller_idx.at[0, 0].set(jnp.int32(0)),
        )
        state_wp = state_wp._replace(ext_state=state_wp.ext_state._replace(states=(fs_wp,)))
        k_step, subk = jax.random.split(k_step)
        state_wp, _ = step_fn(subk, state_wp, action)
        friendly_dmg = FULL_HEALTH - float(state_wp.agents.health[0, 0])
        enemy_dmg = FULL_HEALTH - float(state_wp.agents.health[0, 1])
        expected_wp_dmg = 50.0 * (1.0 - 40.0 / 300.0)
        assert enemy_dmg == pytest.approx(expected_wp_dmg, abs=1e-4)
        assert friendly_dmg == pytest.approx(expected_wp_dmg * SHELL_TEAM_DAMAGE_MULT, abs=1e-4)
        # WP shell also spawns an active WP burn zone that ticks 17 dmg every 0.44 s.
        fs_wp_after: FireSupportExtState = extension_state_by_name(state_wp.ext_state, exts, EXT_FIRE_SUPPORT)
        assert bool(fs_wp_after.wp_zone_active[0, 0])
        hp_before_zone = float(state_wp.agents.health[0, 1])
        for _ in range(4):
            k_step, subk = jax.random.split(k_step)
            state_wp, _ = step_fn(subk, state_wp, action)
        assert float(state_wp.agents.health[0, 1]) == pytest.approx(hp_before_zone - WP_ZONE_DAMAGE, abs=1e-4)


class TestBurnExtension:
    def test_ignition_spread_and_prone_extinguish(self) -> None:
        ext = make_burn_extension()
        exts = (ext,)
        config, tables = _make_config(num_agents=4, dt=0.5)
        state, _ = sim_reset(jax.random.PRNGKey(3), tables, config, batch_size=1, extensions=exts)
        # Separate agents orthogonally so player-player collision separation never pushes them apart.
        # Agent 0 burning at origin; agent 1 non-prone at 75u (in range);
        # agent 2 prone at 75u (exempt); agent 3 non-prone at 150u (out of range).
        state = _set_agents_layout(
            state,
            positions=[
                (0.0, 0.0, 0.0),
                (75.0, 0.0, 0.0),
                (0.0, 75.0, 0.0),
                (-150.0, 0.0, 0.0),
            ],
            teams=[TEAM_SECURITY, TEAM_INSURGENT, TEAM_INSURGENT, TEAM_INSURGENT],
            stances=[STANCE_STAND, STANCE_STAND, STANCE_PRONE, STANCE_STAND],
        )

        # Ignite agent 0 via on_damage blast_damage.
        dmg_ev = DamageEvent(
            damage=jnp.asarray([[10.0, 0.0, 0.0, 0.0]], dtype=jnp.float32),
            bullet_damage=jnp.zeros((1, 4), dtype=jnp.float32),
            blast_damage=jnp.asarray([[10.0, 0.0, 0.0, 0.0]], dtype=jnp.float32),
            cache_damage=jnp.zeros((1,), dtype=jnp.float32),
            pre_health=state.agents.health,
            team_damage=jnp.zeros((1, 4), dtype=jnp.float32),
            damage_dealt=jnp.zeros((1, 4), dtype=jnp.float32),
        )
        _, next_ext = run_on_damage(
            exts,
            jax.random.PRNGKey(4),
            state,
            dmg_ev,
            state.ext_state,
            tables=tables,
            config=config,
        )
        burn: BurnExtState = extension_state_by_name(next_ext, exts, EXT_BURN)
        assert float(burn.burn_remaining[0, 0]) == pytest.approx(BURN_IGNITE_DURATION)

        # Subsequent flame event on already-burning agent 0 is set to 0.5.
        dmg_ev_clamped, next_ext = run_on_damage(
            exts,
            jax.random.PRNGKey(5),
            state,
            dmg_ev,
            next_ext,
            tables=tables,
            config=config,
        )
        assert float(dmg_ev_clamped.damage[0, 0]) == pytest.approx(BURN_FLAME_TICK_DAMAGE)
        assert float(dmg_ev_clamped.blast_damage[0, 0]) == pytest.approx(BURN_FLAME_TICK_DAMAGE)

        state = state._replace(ext_state=next_ext)
        # Pass an action that keeps agent 2 prone (idle_sim_action defaults to STANCE_STAND).
        base_action = idle_sim_action(1, 4)
        stance_action = jnp.asarray([[STANCE_STAND, STANCE_STAND, STANCE_PRONE, STANCE_STAND]], dtype=jnp.int8)
        action = base_action._replace(move=base_action.move._replace(want_stance=stance_action))

        # Step 2 ticks (1.0 s total) triggers the spread check.
        state, _ = sim_step(jax.random.PRNGKey(21), state, action, tables, config, extensions=exts)
        burn_mid: BurnExtState = extension_state_by_name(state.ext_state, exts, EXT_BURN)
        assert float(burn_mid.burn_remaining[0, 1]) == pytest.approx(0.0)

        state, _ = sim_step(jax.random.PRNGKey(22), state, action, tables, config, extensions=exts)
        burn_after: BurnExtState = extension_state_by_name(state.ext_state, exts, EXT_BURN)
        # Agent 0 must NOT self-reignite back to 7.0 s; it counts down to 6.0 s.
        assert float(burn_after.burn_remaining[0, 0]) == pytest.approx(BURN_IGNITE_DURATION - 1.0)
        assert float(burn_after.burn_remaining[0, 1]) == pytest.approx(BURN_IGNITE_DURATION)
        assert float(burn_after.burn_remaining[0, 2]) == pytest.approx(0.0)
        assert float(burn_after.burn_remaining[0, 3]) == pytest.approx(0.0)
        assert float(state.agents.health[0, 0]) < FULL_HEALTH

        # Going prone immediately extinguishes agent 0 on the next tick.
        prone_stance_arr = state.agents.stance.at[0, 0].set(jnp.int8(STANCE_PRONE))
        state = state._replace(agents=state.agents._replace(stance=prone_stance_arr))
        prone_action = action._replace(
            move=action.move._replace(want_stance=stance_action.at[0, 0].set(jnp.int8(STANCE_PRONE)))
        )
        state, _ = sim_step(jax.random.PRNGKey(23), state, prone_action, tables, config, extensions=exts)
        burn_ext: BurnExtState = extension_state_by_name(state.ext_state, exts, EXT_BURN)
        assert float(burn_ext.burn_remaining[0, 0]) == pytest.approx(0.0)


class TestDamageModAndCacheProtect:
    def test_friendly_fire_divisor_through_sim_step(self) -> None:
        ext = make_damage_mod_extension(profile="main")
        exts = (ext,)
        config, tables = _make_config(num_agents=2)
        base_state, _ = sim_reset(jax.random.PRNGKey(6), tables, config, batch_size=1, extensions=exts)
        stock_state, _ = sim_reset(jax.random.PRNGKey(6), tables, config, batch_size=1, extensions=())
        # Same team: agent 0 (security) shoots agent 1 (security).
        base_state = _set_agents_layout(
            base_state,
            positions=[(0.0, 0.0, 0.0), (150.0, 0.0, 0.0)],
            teams=[TEAM_SECURITY, TEAM_SECURITY],
        )
        stock_state = _set_agents_layout(
            stock_state,
            positions=[(0.0, 0.0, 0.0), (150.0, 0.0, 0.0)],
            teams=[TEAM_SECURITY, TEAM_SECURITY],
        )
        action = _fire_agent0_action(1, 2)
        stock_next, _ = sim_step(jax.random.PRNGKey(30), stock_state, action, tables, config, extensions=())
        mod_next, _ = sim_step(jax.random.PRNGKey(30), base_state, action, tables, config, extensions=exts)
        stock_dmg = FULL_HEALTH - float(stock_next.agents.health[0, 1])
        mod_dmg = FULL_HEALTH - float(mod_next.agents.health[0, 1])
        assert stock_dmg > 0.0
        assert mod_dmg == pytest.approx(stock_dmg / TEAM_DAMAGE_DIVISOR, abs=1e-4)

    def test_ied_falloff_main_vs_test_and_helpers(self) -> None:
        dmg = jnp.asarray([200.0, 200.0], dtype=jnp.float32)
        dist = jnp.asarray([0.0, 176.0], dtype=jnp.float32)

        main_out = np.asarray(ied_falloff_damage(dmg, dist, falloff_dist=IED_FALLOFF_DIST_MAIN))
        test_out = np.asarray(ied_falloff_damage(dmg, dist, falloff_dist=IED_FALLOFF_DIST_TEST))

        assert main_out[0] == pytest.approx(200.0)
        assert test_out[0] == pytest.approx(200.0)
        assert main_out[1] == pytest.approx(200.0 / (2.2 ** (176.0 / 75.0)), rel=1e-5)
        assert test_out[1] == pytest.approx(200.0 / 2.2, rel=1e-5)
        assert test_out[1] > main_out[1]

        bomber_dmg = np.asarray(
            bomber_bullet_damage(
                jnp.asarray([10.0, 10.0], dtype=jnp.float32),
                jnp.asarray([True, False], dtype=jnp.bool_),
            )
        )
        assert bomber_dmg[0] == pytest.approx(10.0 * BOMBER_HEAD_MULT)
        assert bomber_dmg[1] == pytest.approx(BOMBER_BODY_DAMAGE)

        os_dmg = np.asarray(
            one_shot_weapon_damage(
                jnp.asarray([25.0, 25.0], dtype=jnp.float32),
                jnp.asarray([True, False], dtype=jnp.bool_),
            )
        )
        assert os_dmg[0] == pytest.approx(ONE_SHOT_DAMAGE)
        assert os_dmg[1] == pytest.approx(25.0)

        ext_main = make_damage_mod_extension(profile="main")
        ext_test = make_damage_mod_extension(profile="test")
        assert ext_main.default_settings["ied_falloff_dist"] == IED_FALLOFF_DIST_MAIN
        assert ext_test.default_settings["ied_falloff_dist"] == IED_FALLOFF_DIST_TEST

    def test_cache_protect_zeroes_damage_only_during_counterattack(self) -> None:
        ext = make_cache_protect_extension()
        exts = (ext,)
        config, tables = _make_config(num_agents=2)
        state, _ = sim_reset(jax.random.PRNGKey(7), tables, config, batch_size=2, extensions=exts)
        # Lane 0 in counterattack, lane 1 normal.
        state = state._replace(
            objectives=state.objectives._replace(
                counterattack=jnp.asarray([True, False], dtype=jnp.bool_),
            )
        )
        ev = DamageEvent(
            damage=jnp.zeros((2, 2), dtype=jnp.float32),
            bullet_damage=jnp.zeros((2, 2), dtype=jnp.float32),
            blast_damage=jnp.zeros((2, 2), dtype=jnp.float32),
            cache_damage=jnp.asarray([50.0, 50.0], dtype=jnp.float32),
            pre_health=state.agents.health,
            team_damage=jnp.zeros((2, 2), dtype=jnp.float32),
            damage_dealt=jnp.zeros((2, 2), dtype=jnp.float32),
        )
        out_ev, _ = run_on_damage(
            exts,
            jax.random.PRNGKey(8),
            state,
            ev,
            state.ext_state,
            tables=tables,
            config=config,
        )
        assert float(out_ev.cache_damage[0]) == pytest.approx(0.0)
        assert float(out_ev.cache_damage[1]) == pytest.approx(50.0)


class TestProfilesAndInvariants:
    @pytest.mark.parametrize("profile_name", ["main", "test"])
    def test_server_profile_versions_dtypes_and_purity(self, profile_name: Literal["main", "test"]) -> None:
        profile = make_server_profile(profile_name)
        mismatches = profile.verify_versions(
            {
                EXT_FIRE_SUPPORT: VERSION_FIRE_SUPPORT,
                EXT_BURN: VERSION_BURN,
                EXT_DAMAGE: VERSION_DAMAGE,
                EXT_CACHE_PROTECT: VERSION_CACHE_PROTECT,
            }
        )
        assert mismatches == []

        config, tables = _make_config(num_agents=4)
        k_reset = jax.random.PRNGKey(9)
        k_step = jax.random.PRNGKey(10)
        with jax.disable_jit():
            state, _ = sim_reset(k_reset, tables, config, batch_size=2, extensions=profile.extensions)
            action = idle_sim_action(2, 4)
            next_state, _ = sim_step(k_step, state, action, tables, config, extensions=profile.extensions)
        _assert_no_64bit(state)
        _assert_no_64bit(next_state)

        # Verify zero forbidden primitives in lowered jaxpr of sim_step.
        def _wrapped(k: jax.Array, s: SimState, a: Any) -> SimState:
            out, _ = sim_step(k, s, a, tables, config, extensions=profile.extensions)
            return out

        closed = jax.make_jaxpr(_wrapped)(k_step, state, action)
        prims = _collect_primitive_names(closed)
        assert prims.isdisjoint(FORBIDDEN_PRIMITIVES), f"Found forbidden primitives: {prims & FORBIDDEN_PRIMITIVES}"

        # Compare against stock empty-extensions zero-overhead baseline.
        stock_state, _ = sim_reset(k_reset, tables, config, batch_size=2, extensions=())
        assert stock_state.ext_state is None
        assert state_nbytes(stock_state) < state_nbytes(next_state)

        # Ensure invalid profile raises ValueError.
        with pytest.raises(ValueError, match="Unknown server profile"):
            make_server_profile(cast(Literal["main", "test"], "invalid"))

        # Smoke-check FireSupport state dimensions.
        fs: FireSupportExtState = extension_state_by_name(next_state.ext_state, profile.extensions, EXT_FIRE_SUPPORT)
        assert fs.barrage_active.shape == (2, MAX_BARRAGES)
        assert int(fs.team_calls.shape[1]) == 2
        assert bool(jnp.all(next_state.agents.health >= 0.0))
