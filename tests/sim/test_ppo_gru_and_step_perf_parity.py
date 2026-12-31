"""Numerical parity tests for fused/unrolled PPO GRU BPTT and step_fn hotspot optimizations."""

from __future__ import annotations

from typing import Any, cast

import jax
import jax.numpy as jnp
import pytest

from mapgen.sim.core.sight import (
    DEFAULT_FIRE_RADIUS,
    _fire_blocks_pairs,
    _fov_cone_mask,
    _smoke_blocks_pairs,
    _smoke_sphere_radius,
    step_perception,
)
from mapgen.sim.core.state import (
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimStaticTables,
)
from mapgen.sim.core.step_obs import (
    ENEMY_SET_K,
    TEAMMATE_OBS_K,
    _build_hearing_obs,
    _build_teammate_obs,
    build_obs,
    build_visible_enemy_set_obs,
)
from mapgen.sim.core.step_reset import sim_reset
from mapgen.sim.env_contract import ArraySpec, EnvSpec
from mapgen.sim.explosive_use import DEFAULT_SMOKE_LIFE_TICKS, DEFAULT_SMOKE_RADIUS
from mapgen.sim.firesight import FLAME_HEIGHT
from mapgen.sim.rl_rnn import (
    GRUCellBlock,
    fused_gru_scan,
    fused_gru_step,
    gru_scan,
    init_gru_carry,
)
from mapgen.sim.rl_trainer_core import (
    ActorCriticParams,
    RecurrentActorCritic,
    TrainerConfig,
    _ppo_chunk_loss,
    _TrajectoryChunks,
)


def _make_tables(caps: BucketCaps) -> SimStaticTables:
    return SimStaticTables(
        area_centers=jnp.zeros((caps.areas, 3), dtype=jnp.float32),
        area_rects=jnp.zeros((caps.areas, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((caps.areas, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.full((caps.areas, caps.areas), -1, dtype=jnp.int32),
        walk_dist=jnp.full((caps.areas, caps.areas), jnp.inf, dtype=jnp.float32),
        num_areas=jnp.asarray(2, dtype=jnp.int32),
        num_edges=jnp.asarray(2, dtype=jnp.int32),
        num_doors=jnp.asarray(0, dtype=jnp.int32),
        num_breakables=jnp.asarray(0, dtype=jnp.int32),
    )


def _max_tree_diff(tree_a: object, tree_b: object) -> float:
    diffs = jax.tree.leaves(
        jax.tree.map(
            lambda a, b: (
                float(jnp.max(jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32))))
                if isinstance(a, jax.Array)
                else 0.0
            ),
            tree_a,
            tree_b,
        )
    )
    return max(diffs) if diffs else 0.0


def test_fused_gru_step_matches_flax_cell_forward_and_grad() -> None:
    """``fused_gru_step`` matches ``GRUCellBlock.apply`` in forward outputs and parameter/input gradients."""
    key = jax.random.PRNGKey(0)
    k_init, k_h, k_x, k_d = jax.random.split(key, 4)
    batch_size, in_dim, hidden_dim = 12, 48, 32

    block = GRUCellBlock(hidden_size=hidden_dim)
    gru_params = block.init(
        k_init,
        init_gru_carry(1, hidden_dim, jnp.float32),
        jnp.zeros((1, in_dim), jnp.float32),
        jnp.zeros((1,), jnp.bool_),
    )
    h0 = jax.random.normal(k_h, (batch_size, hidden_dim), jnp.float32)
    x = jax.random.normal(k_x, (batch_size, in_dim), jnp.float32)
    prev_done = jax.random.bernoulli(k_d, 0.25, (batch_size,))

    ref_h, ref_out = cast(tuple[jax.Array, jax.Array], block.apply(gru_params, h0, x, prev_done))
    opt_h, opt_out = fused_gru_step(gru_params, h0, x, prev_done)
    assert float(jnp.max(jnp.abs(ref_h - opt_h))) < 1e-5
    assert float(jnp.max(jnp.abs(ref_out - opt_out))) < 1e-5

    def ref_loss(p: Any, h: jax.Array, inp: jax.Array) -> jax.Array:
        _, out = cast(tuple[jax.Array, jax.Array], block.apply(p, h, inp, prev_done))
        return jnp.sum(jnp.square(out))

    def opt_loss(p: Any, h: jax.Array, inp: jax.Array) -> jax.Array:
        _, out = fused_gru_step(p, h, inp, prev_done)
        return jnp.sum(jnp.square(out))

    ref_val, ref_grads = jax.value_and_grad(ref_loss, argnums=(0, 1, 2))(gru_params, h0, x)
    opt_val, opt_grads = jax.value_and_grad(opt_loss, argnums=(0, 1, 2))(gru_params, h0, x)
    assert float(jnp.abs(ref_val - opt_val)) < 1e-5
    assert _max_tree_diff(ref_grads, opt_grads) < 1e-5

    # NaN carry on done lanes must be zeroed cleanly without propagating NaNs.
    h_nan = h0.at[0].set(jnp.nan)
    done_nan = prev_done.at[0].set(True)
    nan_h, nan_out = fused_gru_step(gru_params, h_nan, x, done_nan)
    assert bool(jnp.all(jnp.isfinite(nan_h)))
    assert bool(jnp.all(jnp.isfinite(nan_out)))


@pytest.mark.parametrize("seq_len", [1, 3, 16, 32])
def test_fused_gru_scan_matches_reference_forward_and_grad(seq_len: int) -> None:
    """``fused_gru_scan`` matches ``gru_scan(GRUCellBlock.apply, ...)`` for forward and BPTT grads."""
    key = jax.random.PRNGKey(100 + seq_len)
    k_init, k_h, k_x, k_d = jax.random.split(key, 4)
    batch_size, in_dim, hidden_dim = 8, 64, 32

    block = GRUCellBlock(hidden_size=hidden_dim)
    gru_params = block.init(
        k_init,
        init_gru_carry(1, hidden_dim, jnp.float32),
        jnp.zeros((1, in_dim), jnp.float32),
        jnp.zeros((1,), jnp.bool_),
    )
    h0 = jax.random.normal(k_h, (batch_size, hidden_dim), jnp.float32)
    x_seq = jax.random.normal(k_x, (seq_len, batch_size, in_dim), jnp.float32)
    done_seq = jax.random.bernoulli(k_d, 0.2, (seq_len, batch_size))

    ref_c, ref_y = gru_scan(block.apply, gru_params, h0, x_seq, done_seq)
    opt_c, opt_y = fused_gru_scan(gru_params, h0, x_seq, done_seq, unroll=4)
    assert float(jnp.max(jnp.abs(ref_c - opt_c))) < 1e-5
    assert float(jnp.max(jnp.abs(ref_y - opt_y))) < 1e-5

    def ref_loss(p: Any, h: jax.Array, inp: jax.Array) -> jax.Array:
        _, y = gru_scan(block.apply, p, h, inp, done_seq)
        return jnp.mean(jnp.square(y))

    def opt_loss(p: Any, h: jax.Array, inp: jax.Array) -> jax.Array:
        _, y = fused_gru_scan(p, h, inp, done_seq, unroll=4)
        return jnp.mean(jnp.square(y))

    ref_val, ref_grads = jax.value_and_grad(ref_loss, argnums=(0, 1, 2))(gru_params, h0, x_seq)
    opt_val, opt_grads = jax.value_and_grad(opt_loss, argnums=(0, 1, 2))(gru_params, h0, x_seq)
    assert float(jnp.abs(ref_val - opt_val)) < 1e-5
    assert _max_tree_diff(ref_grads, opt_grads) < 1e-5


@pytest.mark.parametrize("with_enemy_attn", [False, True])
def test_ppo_chunk_loss_and_grad_parity_against_step_by_step_reference(with_enemy_attn: bool) -> None:
    """Optimized PPO forward+grad matches step-by-step ``GRUCellBlock.apply`` reference (< 1e-5)."""
    obs_dim = 48 if with_enemy_attn else 24
    act_dim = 5
    seq_len, batch_size, hidden_dim = 16, 6, 32

    cfg = TrainerConfig(
        horizon=seq_len,
        hidden_dim=hidden_dim,
        action_dist="hybrid_bernoulli",
        binary_action_indices=(3, 4),
        enemy_set_k=4 if with_enemy_attn else 0,
        enemy_slot_dim=6 if with_enemy_attn else 0,
        enemy_set_start=24 if with_enemy_attn else None,
        action_mean_hinge_coef=0.05,
        use_bf16=False,
    )
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(act_dim,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=batch_size,
        num_agents=1,
        max_episode_steps=100,
    )
    model = RecurrentActorCritic.from_spec(spec, cfg)
    hp = cfg.ppo_hyperparams()

    key = jax.random.PRNGKey(42 if with_enemy_attn else 41)
    k_p, k_obs, k_act, k_raw, k_lp, k_v, k_adv, k_ret, k_h, k_done = jax.random.split(key, 10)
    params = model.init_params(k_p)
    obs = jax.random.normal(k_obs, (seq_len, batch_size, obs_dim), jnp.float32)
    if with_enemy_attn:
        # Ensure valid present flags in enemy-set slots.
        slots = obs[..., 24:].reshape((seq_len, batch_size, 4, 6))
        slots = slots.at[..., 0].set((slots[..., 0] > 0.0).astype(jnp.float32))
        obs = obs.at[..., 24:].set(slots.reshape((seq_len, batch_size, 24)))
    raw_action = jax.random.normal(k_raw, (seq_len, batch_size, act_dim), jnp.float32) * 0.5
    action = jnp.tanh(raw_action)
    action = action.at[..., 3:].set((jax.random.uniform(k_act, (seq_len, batch_size, 2)) > 0.5).astype(jnp.float32))
    chunk = _TrajectoryChunks(
        obs=obs,
        action=action,
        raw_action=raw_action,
        old_log_prob=jax.random.normal(k_lp, (seq_len, batch_size), jnp.float32),
        old_value=jax.random.normal(k_v, (seq_len, batch_size), jnp.float32),
        advantage=jax.random.normal(k_adv, (seq_len, batch_size), jnp.float32),
        returns=jax.random.normal(k_ret, (seq_len, batch_size), jnp.float32),
        hidden_in=jax.random.normal(k_h, (seq_len, batch_size, hidden_dim), jnp.float32),
        prev_done=jax.random.bernoulli(k_done, 0.15, (seq_len, batch_size)),
        valid_mask=jnp.ones((seq_len, batch_size), dtype=jnp.bool_),
    )

    # Step-by-step reference using Flax GRUCellBlock.apply inside gru_scan.
    def ref_ppo_loss(p: ActorCriticParams) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        h_init = jax.lax.stop_gradient(chunk.hidden_in[0])
        _, feats = gru_scan(model._gru.apply, p.gru, h_init, model.encode(p, chunk.obs), chunk.prev_done)
        pi_raw = feats @ p.pi_w + p.pi_b
        lp, ent = model._action_stats_from_pi_raw(
            p, pi_raw, feats.shape[:-1], chunk.action, raw_action=chunk.raw_action
        )
        v_raw = model._raw_value(p, feats)
        mask = chunk.valid_mask.astype(jnp.float32)
        log_ratio = lp - chunk.old_log_prob
        ratio = jnp.exp(jnp.clip(log_ratio, -20.0, 20.0))
        pg = jnp.mean(
            jnp.maximum(
                -chunk.advantage * ratio,
                -chunk.advantage * jnp.clip(ratio, 1.0 - hp.clip_eps, 1.0 + hp.clip_eps),
            )
            * mask
        )
        v_clip = chunk.old_value + jnp.clip(v_raw - chunk.old_value, -hp.value_clip_eps, hp.value_clip_eps)
        v_loss = 0.5 * jnp.mean(jnp.maximum(jnp.square(v_raw - chunk.returns), jnp.square(v_clip - chunk.returns)))
        ent_mean = jnp.mean(ent)
        cont_idx = jnp.asarray([0, 1, 2], dtype=jnp.int32)
        excess = jnp.maximum(jnp.abs(jnp.take(pi_raw, cont_idx, axis=-1)) - hp.action_mean_hinge_limit, 0.0)
        hinge = jnp.mean(jnp.square(excess))
        total = pg + hp.value_coef * v_loss - hp.entropy_coef * ent_mean + hp.action_mean_hinge_coef * hinge
        return total, (pg, v_loss, ent_mean)

    (opt_loss, opt_aux), opt_grads = jax.value_and_grad(lambda p: _ppo_chunk_loss(p, chunk, model, hp), has_aux=True)(
        params
    )
    (ref_loss, ref_aux), ref_grads = jax.value_and_grad(ref_ppo_loss, has_aux=True)(params)

    assert float(jnp.abs(opt_loss - ref_loss)) < 1e-5
    for o_a, r_a in zip(opt_aux[:3], ref_aux, strict=True):
        assert float(jnp.abs(o_a - r_a)) < 1e-5
    assert _max_tree_diff(opt_grads, ref_grads) < 1e-5


def test_step_obs_top_k_and_hearing_defer_match_reference() -> None:
    """Optimized ``build_obs`` (shared ``diff_aa``, ``top_k``, deferred hearing) matches reference."""
    caps = BucketCaps(agents=16, rays=8, areas=16, ordnance=4, smoke=4, fire=4)
    cfg = SimConfig(caps=caps, enable_sound_perception=True, aim_obs_noise_scale=0.0)
    tables = _make_tables(caps)
    state, _ = sim_reset(jax.random.PRNGKey(7), tables, cfg, batch_size=3)

    k_pos, k_vel, k_yaw, k_sight, k_fire = jax.random.split(jax.random.PRNGKey(8), 5)
    pos = jax.random.uniform(k_pos, (3, 16, 3), minval=-1000.0, maxval=1000.0, dtype=jnp.float32)
    vel = jax.random.uniform(k_vel, (3, 16, 3), minval=-200.0, maxval=200.0, dtype=jnp.float32)
    yaw = jax.random.uniform(k_yaw, (3, 16), minval=-180.0, maxval=180.0, dtype=jnp.float32)
    team = jnp.broadcast_to(
        jnp.where(jnp.arange(16) < 8, jnp.int8(TEAM_SECURITY), jnp.int8(TEAM_INSURGENT))[None, :],
        (3, 16),
    )
    sight = jax.random.bernoulli(k_sight, 0.7, (3, 16, 16)) & (~jnp.eye(16, dtype=jnp.bool_)[None, :, :])
    fired = jax.random.bernoulli(k_fire, 0.35, (3, 16))

    agents = state.agents._replace(
        pos=pos,
        vel=vel,
        yaw=yaw,
        team=team,
        alive=jnp.ones((3, 16), dtype=jnp.bool_),
        active_mask=jnp.ones((3, 16), dtype=jnp.bool_),
        on_ground=jnp.ones((3, 16), dtype=jnp.bool_),
    )
    perc = state.perception._replace(sight_matrix=sight)
    state = state._replace(agents=agents, perception=perc)

    # Verify standalone vs shared-diff_aa calls match identically.
    yaw_rad = jnp.deg2rad(yaw)
    fwd_xy = jnp.stack([jnp.cos(yaw_rad), jnp.sin(yaw_rad)], axis=-1)
    right_xy = jnp.stack([jnp.sin(yaw_rad), -jnp.cos(yaw_rad)], axis=-1)
    enemy_pair = (team[:, :, None] != team[:, None, :]) & agents.alive[:, None, :]
    diff_aa = pos[:, None, :, :] - pos[:, :, None, :]
    dist_sq_aa = jnp.sum(diff_aa * diff_aa, axis=-1)

    en_a = build_visible_enemy_set_obs(state, enemy_pair=enemy_pair, fwd_xy=fwd_xy, right_xy=right_xy, tables=tables)
    en_b = build_visible_enemy_set_obs(
        state, enemy_pair=enemy_pair, fwd_xy=fwd_xy, right_xy=right_xy, tables=tables, dist_sq_aa=dist_sq_aa
    )
    assert float(jnp.max(jnp.abs(en_a - en_b))) == 0.0

    # Verify top_k ordering matches argsort on visible enemies and teammates.
    masked_en = jnp.where(sight & enemy_pair, dist_sq_aa, jnp.float32(jnp.inf))
    ref_en_order = jnp.argsort(masked_en, axis=-1)[..., :ENEMY_SET_K]
    _, opt_en_order = jax.lax.top_k(-masked_en, ENEMY_SET_K)
    ref_en_d = jnp.take_along_axis(masked_en, ref_en_order, axis=-1)
    opt_en_d = jnp.take_along_axis(masked_en, opt_en_order, axis=-1)
    assert bool(jnp.array_equal(jnp.isfinite(ref_en_d), jnp.isfinite(opt_en_d)))
    finite_en = jnp.isfinite(ref_en_d)
    assert float(jnp.max(jnp.abs(jnp.where(finite_en, ref_en_d - opt_en_d, 0.0)))) == 0.0

    ally_pair = (team[:, :, None] == team[:, None, :]) & (~jnp.eye(16, dtype=jnp.bool_)[None, :, :])
    masked_al = jnp.where(sight & ally_pair, dist_sq_aa, jnp.float32(jnp.inf))
    ref_al_order = jnp.argsort(masked_al, axis=-1)[..., :TEAMMATE_OBS_K]
    _, opt_al_order = jax.lax.top_k(-masked_al, TEAMMATE_OBS_K)
    ref_al_d = jnp.take_along_axis(masked_al, ref_al_order, axis=-1)
    opt_al_d = jnp.take_along_axis(masked_al, opt_al_order, axis=-1)
    assert bool(jnp.array_equal(jnp.isfinite(ref_al_d), jnp.isfinite(opt_al_d)))
    finite_al = jnp.isfinite(ref_al_d)
    assert float(jnp.max(jnp.abs(jnp.where(finite_al, ref_al_d - opt_al_d, 0.0)))) == 0.0

    tm_a = _build_teammate_obs(state, fwd_xy=fwd_xy, right_xy=right_xy)
    tm_b = _build_teammate_obs(state, fwd_xy=fwd_xy, right_xy=right_xy, dist_sq_aa=dist_sq_aa)
    assert float(jnp.max(jnp.abs(tm_a - tm_b))) == 0.0

    h_a = _build_hearing_obs(state, cfg, fired=fired, fwd_xy=fwd_xy, right_xy=right_xy)
    h_b = _build_hearing_obs(
        state, cfg, fired=fired, fwd_xy=fwd_xy, right_xy=right_xy, diff_aa=diff_aa, dist_sq_aa=dist_sq_aa
    )
    assert float(jnp.max(jnp.abs(h_a - h_b))) == 0.0

    full_obs = build_obs(state, cfg, max_ticks=100, tables=tables, fired=fired)
    assert bool(jnp.all(jnp.isfinite(full_obs)))


def test_sight_smoke_factored_math_matches_dense_reference() -> None:
    """Factored ``_smoke_blocks_pairs`` and ``_fov_cone_mask`` match dense ``[B, A, A, K, 3]`` reference."""
    caps = BucketCaps(agents=12, rays=0, areas=8, ordnance=4, smoke=4, fire=4)
    cfg = SimConfig(caps=caps, enable_rays=False)
    tables = _make_tables(caps)
    state, _ = sim_reset(jax.random.PRNGKey(19), tables, cfg, batch_size=2)

    k_e, k_s, k_st, k_y, k_p = jax.random.split(jax.random.PRNGKey(20), 5)
    eyes = jax.random.uniform(k_e, (2, 12, 3), minval=-400.0, maxval=400.0, dtype=jnp.float32)
    smoke_pos = jax.random.uniform(k_s, (2, 4, 3), minval=-300.0, maxval=300.0, dtype=jnp.float32)
    smoke_ttl = jax.random.randint(k_st, (2, 4), 1, DEFAULT_SMOKE_LIFE_TICKS, dtype=jnp.int16)
    world = state.world._replace(
        smoke_pos=smoke_pos, smoke_ttl=smoke_ttl, smoke_active=jnp.ones((2, 4), dtype=jnp.bool_)
    )

    a = eyes[:, :, None, None, :]
    line = eyes[:, None, :, None, :] - a
    to_cloud = smoke_pos[:, None, None, :, :] - a
    seg_len_sq = jnp.maximum(jnp.sum(line * line, axis=-1), jnp.float32(1e-6))
    along = jnp.sum(line * to_cloud, axis=-1)
    t = jnp.clip(along / seg_len_sq, jnp.float32(0.0), jnp.float32(1.0))
    dist_sq = jnp.sum(to_cloud * to_cloud, axis=-1) - t * (jnp.float32(2.0) * along - t * seg_len_sq)
    radii = _smoke_sphere_radius(smoke_ttl, DEFAULT_SMOKE_RADIUS, DEFAULT_SMOKE_LIFE_TICKS)
    ref_smoke = jnp.any(dist_sq <= (radii * radii)[:, None, None, :], axis=-1)

    diff = eyes[:, None, :, :] - eyes[:, :, None, :]
    d_sq = jnp.sum(diff * diff, axis=-1)
    opt_smoke = _smoke_blocks_pairs(
        eyes, world, DEFAULT_SMOKE_RADIUS, DEFAULT_SMOKE_LIFE_TICKS, diff=diff, dist_sq=d_sq
    )
    assert bool(jnp.array_equal(ref_smoke, opt_smoke))

    yaw = jax.random.uniform(k_y, (2, 12), minval=-180.0, maxval=180.0)
    pitch = jax.random.uniform(k_p, (2, 12), minval=-45.0, maxval=45.0)
    assert bool(
        jnp.array_equal(
            _fov_cone_mask(eyes, yaw, pitch, 110.0),
            _fov_cone_mask(eyes, yaw, pitch, 110.0, diff=diff, dist_sq=d_sq),
        )
    )


def test_sight_fire_factored_math_matches_dense_reference() -> None:
    """Factored ``_fire_blocks_pairs`` matches dense ``[B, A, A, K, 2]`` reference."""
    caps = BucketCaps(agents=12, rays=0, areas=8, ordnance=4, smoke=4, fire=4)
    cfg = SimConfig(caps=caps, enable_rays=False)
    tables = _make_tables(caps)
    state, _ = sim_reset(jax.random.PRNGKey(29), tables, cfg, batch_size=2)

    k_e, k_f, k_ft = jax.random.split(jax.random.PRNGKey(30), 3)
    eyes = jax.random.uniform(k_e, (2, 12, 3), minval=-400.0, maxval=400.0, dtype=jnp.float32)
    fire_pos = jax.random.uniform(k_f, (2, 4, 3), minval=-300.0, maxval=300.0, dtype=jnp.float32)
    fire_ttl = jax.random.randint(k_ft, (2, 4), 1, 60, dtype=jnp.int16)
    world = state.world._replace(fire_pos=fire_pos, fire_ttl=fire_ttl, fire_active=jnp.ones((2, 4), dtype=jnp.bool_))

    a2 = eyes[:, :, None, None, :2]
    b2 = eyes[:, None, :, None, :2]
    c2 = fire_pos[:, None, None, :, :2]
    d2 = b2 - a2
    f2 = a2 - c2
    dd = jnp.maximum(jnp.sum(d2 * d2, axis=-1), jnp.float32(1e-6))
    r_sq = jnp.float32(DEFAULT_FIRE_RADIUS * DEFAULT_FIRE_RADIUS)
    half = jnp.sum(f2 * d2, axis=-1) / dd
    gap = half * half - (jnp.sum(f2 * f2, axis=-1) - r_sq) / dd
    root = jnp.sqrt(jnp.maximum(gap, jnp.float32(0.0)))
    low = jnp.clip(-half - root, jnp.float32(0.0), jnp.float32(1.0))
    high = jnp.clip(-half + root, jnp.float32(0.0), jnp.float32(1.0))
    crosses = (gap > jnp.float32(0.0)) & (low < high)
    za = eyes[:, :, None, None, 2]
    zb = eyes[:, None, :, None, 2]
    z_low = za + low * (zb - za)
    z_high = za + high * (zb - za)
    floor_z = fire_pos[:, None, None, :, 2]
    in_z = (jnp.maximum(z_low, z_high) >= floor_z) & (jnp.minimum(z_low, z_high) <= floor_z + jnp.float32(FLAME_HEIGHT))
    inside_a = jnp.sum(f2 * f2, axis=-1) < r_sq
    inside_b = jnp.sum((b2 - c2) * (b2 - c2), axis=-1) < r_sq
    ref_fire = jnp.any(crosses & in_z & (~inside_a) & (~inside_b), axis=-1)

    diff = eyes[:, None, :, :] - eyes[:, :, None, :]
    opt_fire = _fire_blocks_pairs(eyes, world, DEFAULT_FIRE_RADIUS, diff=diff)
    assert bool(jnp.array_equal(ref_fire, opt_fire))

    out_perc = step_perception(jax.random.PRNGKey(23), state.agents, state.perception, world, tables, cfg)
    assert out_perc.sight_matrix.shape == (2, 12, 12)
