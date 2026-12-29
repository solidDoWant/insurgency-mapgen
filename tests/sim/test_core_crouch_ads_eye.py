"""Unit tests for crouched ADS eye-height lift in movement, sight, and ballistics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.ballistics import (
    CROUCH_ADS_HEAD_Z_HI,
    CROUCH_ADS_HEAD_Z_LO,
    CombatAction,
    default_ballistics_tables,
    step_ballistics,
)
from mapgen.sim.core.bvh import SightBVH, build_sight_bvh
from mapgen.sim.core.movement import (
    CROUCH_ADS_EYE_LIFT,
    CROUCH_EYE_HEIGHT,
    CROUCH_SECONDS,
    PRONE_EYE_HEIGHT,
    PRONE_TO_CROUCH_SECONDS,
    STAND_EYE_HEIGHT,
    STAND_UP_SECONDS,
    idle_move_action,
    step_movement,
)
from mapgen.sim.core.sight import bake_clearance_sdf, step_perception
from mapgen.sim.core.state import (
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    AgentState,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    init_empty_state,
)

FORBIDDEN_64BIT_DTYPES = frozenset({jnp.float64, jnp.int64, jnp.uint64})


def _box_bvh(bounds: tuple[float, float, float, float, float, float]) -> SightBVH:
    """Build a :class:`SightBVH` for a single axis-aligned solid box."""
    x0, y0, z0, x1, y1, z1 = bounds
    verts = np.asarray(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return build_sight_bvh(verts, faces)


def _open_tables(
    *,
    sight_bvh: SightBVH | None = None,
    hull_sdf_stand: jax.Array | None = None,
) -> SimStaticTables:
    area_cap = 4
    return SimStaticTables(
        area_centers=jnp.asarray(
            [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [200.0, 0.0, 0.0], [300.0, 0.0, 0.0]],
            dtype=jnp.float32,
        ),
        area_rects=jnp.zeros((area_cap, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((area_cap, 2), dtype=jnp.float32),
        edge_src=jnp.zeros((8,), dtype=jnp.int32),
        edge_dst=jnp.zeros((8,), dtype=jnp.int32),
        edge_flags=jnp.zeros((8,), dtype=jnp.int16),
        walk_next=jnp.zeros((area_cap, area_cap), dtype=jnp.int32),
        walk_dist=jnp.zeros((area_cap, area_cap), dtype=jnp.float32),
        num_areas=jnp.int32(area_cap),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        sight_table=jnp.ones((area_cap, area_cap), dtype=jnp.bool_),
        hull_sdf_stand=hull_sdf_stand,
        weapon_tables=default_ballistics_tables(),
        sight_bvh=sight_bvh,
    )


def _make_state(
    *,
    stance: int = STANCE_CROUCH,
    sights_up: float = 0.0,
    eye_height: float = CROUCH_EYE_HEIGHT,
    dt: float = 0.05,
    enable_sights: bool = True,
) -> tuple[SimState, SimConfig]:
    caps = BucketCaps(agents=2, areas=4, rays=0)
    config = SimConfig(dt=dt, caps=caps, enable_sights=enable_sights, enable_rays=False)
    state = init_empty_state(jax.random.PRNGKey(0), 1, caps)
    agents: AgentState = state.agents._replace(
        pos=jnp.asarray([[[144.0, 128.0, 0.0], [260.0, 128.0, 0.0]]], dtype=jnp.float32),
        yaw=jnp.asarray([[0.0, 180.0]], dtype=jnp.float32),
        pitch=jnp.asarray([[0.0, 0.0]], dtype=jnp.float32),
        stance=jnp.asarray([[stance, STANCE_STAND]], dtype=jnp.int8),
        alive=jnp.asarray([[True, True]], dtype=jnp.bool_),
        active_mask=jnp.asarray([[True, True]], dtype=jnp.bool_),
        on_ground=jnp.asarray([[True, True]], dtype=jnp.bool_),
        health=jnp.asarray([[100.0, 100.0]], dtype=jnp.float32),
        area_idx=jnp.asarray([[0, 1]], dtype=jnp.int32),
        team=jnp.asarray([[TEAM_SECURITY, TEAM_INSURGENT]], dtype=jnp.int8),
        motor=state.agents.motor._replace(
            eye_height=jnp.asarray([[eye_height, STAND_EYE_HEIGHT]], dtype=jnp.float32),
            stance_from=jnp.asarray([[stance, STANCE_STAND]], dtype=jnp.int8),
        ),
        weapon=state.agents.weapon._replace(
            weapon_id=jnp.zeros((1, 2), dtype=jnp.int32),
            ammo_in_clip=jnp.full((1, 2), 30, dtype=jnp.int16),
            ammo_reserve=jnp.full((1, 2), 90, dtype=jnp.int16),
            sights_up=jnp.asarray([[sights_up, 0.0]], dtype=jnp.float32),
        ),
    )
    return state._replace(agents=agents), config


def _zero_combat_action(batch_size: int = 1, num_agents: int = 2) -> CombatAction:
    return CombatAction(
        fire=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        reload=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        switch_slot=jnp.full((batch_size, num_agents), -1, dtype=jnp.int8),
        sights_up=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
    )


@pytest.mark.parametrize(
    ("sights_frac", "expected_eye"),
    [
        (0.0, 44.0),
        (0.25, 46.25),
        (0.5, 48.5),
        (0.75, 50.75),
        (1.0, 53.0),
    ],
)
def test_crouched_eye_height_scales_linearly_with_sights_fraction(sights_frac: float, expected_eye: float) -> None:
    """Crouched eye height is ``44 + 9 * sights_fraction`` with no cover trace."""
    state, config = _make_state(stance=STANCE_CROUCH, sights_up=sights_frac, eye_height=CROUCH_EYE_HEIGHT)
    tables = _open_tables()
    act = idle_move_action(1, 2)._replace(
        want_stance=jnp.asarray([[STANCE_CROUCH, STANCE_STAND]], dtype=jnp.int8),
    )
    nxt = step_movement(state.agents, act, tables, config)
    assert float(nxt.motor.eye_height[0, 0]) == pytest.approx(expected_eye, abs=1e-4)
    assert CROUCH_ADS_EYE_LIFT == 9.0
    for leaf in jax.tree_util.tree_leaves(nxt):
        assert leaf.dtype not in FORBIDDEN_64BIT_DTYPES


def test_crouched_eye_height_ignores_sights_when_sights_disabled() -> None:
    """Disabling sights in config keeps crouched eye height at 44u."""
    state, config = _make_state(stance=STANCE_CROUCH, sights_up=1.0, enable_sights=False)
    tables = _open_tables()
    act = idle_move_action(1, 2)._replace(
        want_stance=jnp.asarray([[STANCE_CROUCH, STANCE_STAND]], dtype=jnp.int8),
    )
    nxt = step_movement(state.agents, act, tables, config)
    assert float(nxt.motor.eye_height[0, 0]) == pytest.approx(CROUCH_EYE_HEIGHT, abs=1e-4)


@pytest.mark.parametrize(
    ("stance", "expected_eye"),
    [
        (STANCE_STAND, STAND_EYE_HEIGHT),
        (STANCE_PRONE, PRONE_EYE_HEIGHT),
    ],
)
@pytest.mark.parametrize("sights_frac", [0.0, 0.5, 1.0])
def test_standing_and_prone_eye_heights_unaffected_by_ads(
    stance: int,
    expected_eye: float,
    sights_frac: float,
) -> None:
    """Standing (69u) and prone (16u) eye heights do not change with sights fraction."""
    state, config = _make_state(stance=stance, sights_up=sights_frac, eye_height=expected_eye)
    tables = _open_tables()
    act = idle_move_action(1, 2)._replace(
        want_stance=jnp.asarray([[stance, STANCE_STAND]], dtype=jnp.int8),
    )
    nxt = step_movement(state.agents, act, tables, config)
    assert float(nxt.motor.eye_height[0, 0]) == pytest.approx(expected_eye, abs=1e-4)


@pytest.mark.parametrize(
    ("from_stance", "to_stance", "duration", "from_base", "to_base"),
    [
        (STANCE_STAND, STANCE_CROUCH, CROUCH_SECONDS, STAND_EYE_HEIGHT, CROUCH_EYE_HEIGHT),
        (STANCE_CROUCH, STANCE_STAND, STAND_UP_SECONDS, CROUCH_EYE_HEIGHT, STAND_EYE_HEIGHT),
        (STANCE_PRONE, STANCE_CROUCH, PRONE_TO_CROUCH_SECONDS, PRONE_EYE_HEIGHT, CROUCH_EYE_HEIGHT),
    ],
)
def test_stance_transition_blends_with_crouched_ads_endpoint(
    from_stance: int,
    to_stance: int,
    duration: float,
    from_base: float,
    to_base: float,
) -> None:
    """Mid-transition eye height blends using ``44 + 9 * sights_fraction`` as the crouched endpoint."""
    dt = 0.05
    # Set timer so that after advancing by dt, exactly half the eye blend remains.
    init_timer = 0.5 * duration + 2.0 * dt
    tables = _open_tables()
    act = idle_move_action(1, 2)._replace(
        want_stance=jnp.asarray([[to_stance, STANCE_STAND]], dtype=jnp.int8),
    )

    for sights_frac in (0.0, 0.5, 1.0):
        state, config = _make_state(stance=to_stance, sights_up=sights_frac, dt=dt)
        agents = state.agents._replace(
            motor=state.agents.motor._replace(
                stance_from=jnp.asarray([[from_stance, STANCE_STAND]], dtype=jnp.int8),
                stance_timer=jnp.asarray([[init_timer, 0.0]], dtype=jnp.float32),
            ),
        )
        nxt = step_movement(agents, act, tables, config)
        from_eye = from_base + (CROUCH_ADS_EYE_LIFT * sights_frac if from_stance == STANCE_CROUCH else 0.0)
        to_eye = to_base + (CROUCH_ADS_EYE_LIFT * sights_frac if to_stance == STANCE_CROUCH else 0.0)
        expected_mid = 0.5 * (from_eye + to_eye)
        assert float(nxt.motor.eye_height[0, 0]) == pytest.approx(expected_mid, abs=1e-3)


@pytest.mark.parametrize(
    ("wall_height", "sights_frac", "expect_clear"),
    [
        (48.0, 0.0, False),  # 44u eye blocked by 48u wall
        (48.0, 1.0, True),  # 53u eye clears 48u wall
        (54.0, 0.0, False),  # 44u eye blocked by 54u wall
        (54.0, 1.0, False),  # 53u eye blocked by 54u wall
    ],
)
def test_crouch_ads_sees_and_shoots_over_48u_wall_but_blocked_by_54u_wall(
    wall_height: float,
    sights_frac: float,
    expect_clear: bool,
) -> None:
    """Crouched ADS clears a 48u waist-high wall for sight, barrel check, and shots; 54u blocks both."""
    # Shooter at x=144 (16u from wall face at x=160, inside 22u barrel check); target at x=260.
    # Wall occupies x in [160, 168], y in [64, 192], z in [0, wall_height].
    wall_bvh = _box_bvh((160.0, 64.0, 0.0, 168.0, 192.0, wall_height))

    # Populate a 2D clearance SDF where the wall cells (x in [160, 168]) are solid to ensure
    # the 3D BVH barrel check does not falsely block crouched ADS over waist-high cover.
    walkable = np.ones((40, 32), dtype=np.bool_)
    walkable[20:21, 8:24] = False
    sdf = jnp.asarray(bake_clearance_sdf(walkable), dtype=jnp.float32)
    tables = _open_tables(sight_bvh=wall_bvh, hull_sdf_stand=sdf)

    state, config = _make_state(stance=STANCE_CROUCH, sights_up=sights_frac, eye_height=CROUCH_EYE_HEIGHT)
    # Place target crouched with sights_up=1 (eye=53u) or standing (eye=69u) behind open ground;
    # standing target at x=260 has eye=69u and torso/head up to 75u, so a level shot from z=53u hits it.
    move_act = idle_move_action(1, 2)._replace(
        want_stance=jnp.asarray([[STANCE_CROUCH, STANCE_STAND]], dtype=jnp.int8),
    )
    agents_moved = step_movement(state.agents, move_act, tables, config)

    # Zero spread so level shot from shooter eye hits target center reliably when unobstructed.
    wt = default_ballistics_tables()._replace(
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
    )
    tables = tables._replace(weapon_tables=wt)

    # 1. Perception: eye-to-eye line of sight from shooter (0) to standing target (1).
    # Note: standing target eye is at z=69u; to test level over-cover sight at the shooter's
    # exact eye height, place target's eye at the same height (53u) by using a crouched ADS target.
    agents_level_sight = agents_moved._replace(
        stance=jnp.asarray([[STANCE_CROUCH, STANCE_CROUCH]], dtype=jnp.int8),
        motor=agents_moved.motor._replace(
            eye_height=jnp.asarray(
                [[float(agents_moved.motor.eye_height[0, 0]), CROUCH_EYE_HEIGHT + CROUCH_ADS_EYE_LIFT]],
                dtype=jnp.float32,
            ),
        ),
    )
    perc = step_perception(
        jax.random.PRNGKey(1),
        agents_level_sight,
        state.perception,
        state.world,
        tables,
        config,
    )
    assert bool(perc.sight_matrix[0, 0, 1]) is expect_clear

    # 2. Ballistics: firing level (+X, pitch=0) at standing target (x=260, body top=75u).
    fire_act = _zero_combat_action(1, 2)._replace(
        fire=jnp.asarray([[True, False]], dtype=jnp.bool_),
        sights_up=jnp.asarray([[sights_frac > 0.0, False]], dtype=jnp.bool_),
    )
    combat = step_ballistics(
        jax.random.PRNGKey(2),
        agents_moved,
        state.perception,
        fire_act,
        tables,
        config,
    )
    assert bool(combat.fired[0, 0]) is expect_clear
    assert (float(combat.damage_taken[0, 1]) > 0.0) is expect_clear


@pytest.mark.parametrize(
    ("shot_z", "target_sights_up", "expect_hit"),
    [
        (56.0, 1.0, True),  # crouched ADS head (52..61u) exposed above 50u wall
        (44.0, 1.0, False),  # 44u blocked by 50u wall and below raised head band
        (56.0, 0.0, False),  # crouched hipfire head (<=50u) stays behind 50u wall
        (44.0, 0.0, False),  # crouched hipfire at 44u blocked by 50u wall
    ],
)
def test_crouch_ads_head_hitbox_exposed_over_50u_wall(
    shot_z: float,
    target_sights_up: float,
    expect_hit: bool,
) -> None:
    """Crouched ADS shifts the head hitbox to 52..61u so a bot behind a 50u wall can be headshot at z=56u."""
    assert CROUCH_ADS_HEAD_Z_LO == 52.0
    assert CROUCH_ADS_HEAD_Z_HI == 61.0

    # Target (1) at x=260 crouched behind a 50u wall at x in [236, 244]; shooter (0) at x=144.
    wall_bvh = _box_bvh((236.0, 64.0, 0.0, 244.0, 192.0, 50.0))
    wt = default_ballistics_tables()._replace(
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
    )
    tables = _open_tables(sight_bvh=wall_bvh)._replace(weapon_tables=wt)

    target_eye = CROUCH_EYE_HEIGHT + CROUCH_ADS_EYE_LIFT * target_sights_up
    state, config = _make_state(stance=STANCE_STAND, sights_up=0.0, eye_height=shot_z)
    agents = state.agents._replace(
        stance=jnp.asarray([[STANCE_STAND, STANCE_CROUCH]], dtype=jnp.int8),
        motor=state.agents.motor._replace(
            eye_height=jnp.asarray([[shot_z, target_eye]], dtype=jnp.float32),
        ),
        weapon=state.agents.weapon._replace(
            sights_up=jnp.asarray([[0.0, target_sights_up]], dtype=jnp.float32),
        ),
    )
    fire_act = _zero_combat_action(1, 2)._replace(
        fire=jnp.asarray([[True, False]], dtype=jnp.bool_),
        sights_up=jnp.asarray([[False, target_sights_up > 0.0]], dtype=jnp.bool_),
    )
    combat = step_ballistics(jax.random.PRNGKey(3), agents, state.perception, fire_act, tables, config)
    assert bool(combat.fired[0, 0])
    assert (float(combat.damage_taken[0, 1]) > 0.0) is expect_hit
    if expect_hit:
        # Headshot kills a full-health target in one shot (unlike a chest hit).
        assert not bool(combat.agents.alive[0, 1])


@pytest.mark.parametrize(
    ("shot_z", "expect_hit", "expect_headshot"),
    [
        (30.0, True, False),  # chest/torso band stays unchanged
        (44.0, False, False),  # gap between torso top (38u) and raised head bottom (52u)
        (56.0, True, True),  # raised head band (52..61u) snaps up in a single tick
        (62.0, False, False),  # above raised head top (61u)
    ],
)
def test_crouch_ads_head_band_snaps_on_aim_tick_and_preserves_torso(
    shot_z: float,
    expect_hit: bool,
    expect_headshot: bool,
) -> None:
    """Pressing ADS while crouched snaps the head hitbox to 52..61u on tick 1 while chest/limbs stay unchanged."""
    wt = default_ballistics_tables()._replace(
        spread_hip=jnp.asarray([0.0], dtype=jnp.float32),
        spread_ads=jnp.asarray([0.0], dtype=jnp.float32),
    )
    tables = _open_tables()._replace(weapon_tables=wt)

    # Target (1) starts with sights_up=0.0 and presses sights_up=True on this single tick.
    state, config = _make_state(stance=STANCE_STAND, sights_up=0.0, eye_height=shot_z)
    agents = state.agents._replace(
        stance=jnp.asarray([[STANCE_STAND, STANCE_CROUCH]], dtype=jnp.int8),
        motor=state.agents.motor._replace(
            eye_height=jnp.asarray([[shot_z, CROUCH_EYE_HEIGHT]], dtype=jnp.float32),
        ),
        weapon=state.agents.weapon._replace(
            sights_up=jnp.asarray([[0.0, 0.0]], dtype=jnp.float32),
        ),
    )
    fire_act = _zero_combat_action(1, 2)._replace(
        fire=jnp.asarray([[True, False]], dtype=jnp.bool_),
        sights_up=jnp.asarray([[False, True]], dtype=jnp.bool_),
    )
    combat = step_ballistics(jax.random.PRNGKey(4), agents, state.perception, fire_act, tables, config)
    assert bool(combat.fired[0, 0])
    assert (float(combat.damage_taken[0, 1]) > 0.0) is expect_hit
    if expect_hit:
        assert (not bool(combat.agents.alive[0, 1])) is expect_headshot
