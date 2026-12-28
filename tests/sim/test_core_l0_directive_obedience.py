"""Tests for L0 synthetic directive obedience shaping, dry-fire/reload shaping, and directive exams."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp

from mapgen.sim.core.adapters import FLAT_ACTION_DIM
from mapgen.sim.core.ballistics import RELOAD_NONE
from mapgen.sim.core.checkpoint import load_core_policy
from mapgen.sim.core.exams import (
    CoreExamConfig,
    _empty_reload_and_dry_fire_shaping,
    evaluate_l0_directive_on_map,
)
from mapgen.sim.core.hierarchy import (
    L1Directive,
    _directive_obedience_shaping,
)
from mapgen.sim.core.state import (
    TEAM_SECURITY,
    BucketCaps,
    init_empty_state,
)
from mapgen.sim.core.train_runner import (
    CoreTrainConfig,
    default_training_map_spec,
    train_level0_core,
)


def test_directive_obedience_shaping_rewards_progress_and_penalizes_pitch_and_stuck() -> None:
    """Directive shaping rewards advancing toward target_xy and penalizes extreme pitch and stuck walking."""
    caps = BucketCaps(agents=4, areas=4, rays=0)
    prev_state = init_empty_state(jax.random.PRNGKey(0), batch_size=2, caps=caps)
    agents = prev_state.agents._replace(
        alive=jnp.ones((2, 4), dtype=jnp.bool_),
        active_mask=jnp.ones((2, 4), dtype=jnp.bool_),
        team=jnp.full((2, 4), jnp.int8(TEAM_SECURITY), dtype=jnp.int8),
        pos=jnp.zeros((2, 4, 3), dtype=jnp.float32),
        vel=jnp.zeros((2, 4, 3), dtype=jnp.float32),
        yaw=jnp.zeros((2, 4), dtype=jnp.float32),
        pitch=jnp.zeros((2, 4), dtype=jnp.float32),
    )
    prev_state = prev_state._replace(agents=agents)
    directive = L1Directive(
        has_directive=jnp.ones((2, 4), dtype=jnp.bool_),
        target_xy=jnp.broadcast_to(jnp.asarray([500.0, 0.0], dtype=jnp.float32), (2, 4, 2)),
        watch_yaw=jnp.zeros((2, 4), dtype=jnp.float32),
        urgency=jnp.ones((2, 4), dtype=jnp.float32),
        utility_intent=jnp.zeros((2, 4), dtype=jnp.bool_),
    )
    # Lane 0 moves 20u toward target with level pitch and 200 u/s; lane 1 moves away, stares at floor, and is stuck.
    next_pos = agents.pos.at[0, 0, 0].set(20.0).at[1, 0, 0].set(-20.0)
    next_vel = agents.vel.at[0, 0, 0].set(200.0).at[1, 0, 0].set(0.0)
    next_pitch = agents.pitch.at[0, 0].set(0.0).at[1, 0].set(-80.0)
    next_state = prev_state._replace(agents=agents._replace(pos=next_pos, vel=next_vel, pitch=next_pitch))
    action = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32).at[:, 0].set(1.0)

    rew = _directive_obedience_shaping(
        prev_state,
        next_state,
        directive,
        action,
        controlled_agent=0,
        scale=1.0,
    )
    assert float(rew[0]) > 0.02
    assert float(rew[1]) < -0.02


def test_empty_reload_and_dry_fire_shaping() -> None:
    """Dry-firing an empty clip is penalized and completing an empty-clip reload is rewarded once."""
    caps = BucketCaps(agents=2, areas=2, rays=0)
    base = init_empty_state(jax.random.PRNGKey(1), batch_size=3, caps=caps)
    w = base.agents.weapon._replace(
        ammo_in_clip=jnp.asarray([[0, 30], [0, 30], [5, 30]], dtype=jnp.int16),
        ammo_reserve=jnp.asarray([[60, 60], [60, 60], [60, 60]], dtype=jnp.int16),
        slot=jnp.zeros((3, 2), dtype=jnp.int8),
        reload_kind=jnp.full((3, 2), jnp.int8(RELOAD_NONE), dtype=jnp.int8),
    )
    prev_state = base._replace(agents=base.agents._replace(alive=jnp.ones((3, 2), dtype=jnp.bool_), weapon=w))
    # Lane 0: dry-fires with empty clip; Lane 1: completes empty reload (0 -> 30); Lane 2: non-empty reload (5 -> 30).
    next_clip = jnp.asarray([[0, 30], [30, 30], [30, 30]], dtype=jnp.int16)
    next_state = prev_state._replace(agents=prev_state.agents._replace(weapon=w._replace(ammo_in_clip=next_clip)))
    action = jnp.zeros((3, FLAT_ACTION_DIM), dtype=jnp.float32).at[0, 9].set(1.0)

    rew = _empty_reload_and_dry_fire_shaping(prev_state, next_state, action, controlled_agent=0)
    assert float(rew[0]) < 0.0
    assert float(rew[1]) > 0.04
    assert float(rew[2]) == 0.0

    # Commanding reload on a nearly full magazine (>= 85% capacity) incurs a small penalty.
    full_prev_w = w._replace(ammo_in_clip=jnp.asarray([[0, 30], [0, 30], [29, 30]], dtype=jnp.int16))
    full_prev_state = prev_state._replace(agents=prev_state.agents._replace(weapon=full_prev_w))
    full_reload_action = action.at[2, 10].set(1.0)
    clip_sizes = jnp.asarray([30], dtype=jnp.int16)
    rew_full = _empty_reload_and_dry_fire_shaping(
        full_prev_state, next_state, full_reload_action, controlled_agent=0, clip_sizes=clip_sizes
    )
    assert float(rew_full[2]) < 0.0


def test_evaluate_l0_directive_on_map_reports_progress_and_stuck_walk(tmp_path: Path) -> None:
    """evaluate_l0_directive_on_map evaluates a goal-conditioned L0 policy with fixed objective directives."""
    map_spec = default_training_map_spec()
    cfg = CoreTrainConfig(
        iterations=1,
        batch_size=4,
        horizon=8,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        checkpoint_every=1,
        include_l1_directive=True,
        seed=7,
    )
    res = train_level0_core([map_spec], tmp_path / "l0", cfg)
    assert res.checkpoint_path is not None
    policy = load_core_policy(res.checkpoint_path)
    metrics = evaluate_l0_directive_on_map(
        map_spec,
        policy,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=20, seed=7),
        control_full_team=True,
    )
    assert metrics.episodes == 2
    assert 0.0 <= metrics.stuck_walk_frac <= 1.0
    assert isinstance(metrics.directive_progress_u, float)
