"""Unit tests for Issue #5888: stock-bot-only soft teammate separation push."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core._cuda_ffi import cuda_ffi_available
from mapgen.sim.core.movement import idle_move_action, step_movement
from mapgen.sim.core.state import (
    NO_INDEX,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    AgentState,
    BucketCaps,
    SimConfig,
    SimStaticTables,
    init_empty_state,
)
from mapgen.sim.core.step import idle_sim_action, sim_step
from mapgen.sim.hullfield import CELL, HULL_HALF_WIDTH
from mapgen.sim.keepapart import PUSH as KEEPAPART_PUSH


def _make_multifloor_tables(grid_w: int = 48, grid_h: int = 48, area_cap: int = 4) -> SimStaticTables:
    """Build flat multi-floor + area_grid tables supported by Pure-JAX, Pallas, and CUDA FFI."""
    hull_grid = jnp.zeros((1, grid_w, grid_h), dtype=jnp.float32)
    hull_free = jnp.full((1, grid_w, grid_h), 120.0, dtype=jnp.float32)
    area_centers = jnp.zeros((area_cap, 3), dtype=jnp.float32)
    area_centers = area_centers.at[0].set(jnp.asarray([160.0, 160.0, 0.0], dtype=jnp.float32))
    area_grid = jnp.full((4, 4, 2), NO_INDEX, dtype=jnp.int32).at[:, :, 0].set(0)
    area_grid_meta = jnp.asarray([0.0, 0.0, 1.0 / (12.0 * CELL)], dtype=jnp.float32)
    return SimStaticTables(
        area_centers=area_centers,
        area_rects=jnp.zeros((area_cap, 4), dtype=jnp.float32),
        area_heights=jnp.zeros((area_cap,), dtype=jnp.float32),
        edge_src=jnp.zeros((1,), dtype=jnp.int32),
        edge_dst=jnp.zeros((1,), dtype=jnp.int32),
        edge_flags=jnp.zeros((1,), dtype=jnp.uint8),
        walk_next=jnp.full((area_cap, area_cap), NO_INDEX, dtype=jnp.int32),
        walk_dist=jnp.full((area_cap, area_cap), jnp.inf, dtype=jnp.float32),
        num_areas=jnp.int32(1),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        hull_grid=hull_grid,
        hull_free=hull_free,
        area_grid=area_grid,
        area_grid_meta=area_grid_meta,
    )


def _make_agents(pos: list[list[list[float]]], team: list[list[int]]) -> tuple[SimConfig, AgentState]:
    batch = len(pos)
    num_agents = len(pos[0])
    caps = BucketCaps(agents=num_agents, ordnance=4, smoke=2, fire=2, rays=0)
    config = SimConfig(dt=0.1, caps=caps)
    state = init_empty_state(jax.random.PRNGKey(5888), batch, caps)
    agents = state.agents._replace(
        pos=jnp.asarray(pos, dtype=jnp.float32),
        team=jnp.asarray(team, dtype=jnp.int8),
        alive=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        active_mask=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        on_ground=jnp.ones((batch, num_agents), dtype=jnp.bool_),
        area_idx=jnp.zeros((batch, num_agents), dtype=jnp.int32),
    )
    return config, agents


def _run_backends(
    agents: AgentState,
    tables: SimStaticTables,
    config: SimConfig,
    teammate_push_mask: jax.Array | None,
) -> dict[str, AgentState]:
    """Run Pure-JAX, Pallas interpret, and (when GPU available) CUDA FFI backends."""
    action = idle_move_action(int(agents.pos.shape[0]), int(agents.pos.shape[1]))
    results: dict[str, AgentState] = {
        "jax": step_movement(
            agents,
            action,
            tables,
            config,
            teammate_push_mask=teammate_push_mask,
            use_pallas=False,
        ),
        "pallas_interpret": step_movement(
            agents,
            action,
            tables,
            config,
            teammate_push_mask=teammate_push_mask,
            use_pallas=True,
            pallas_interpret=True,
        ),
    }
    if cuda_ffi_available():
        results["cuda_ffi"] = jax.jit(
            lambda ag: step_movement(
                ag,
                action,
                tables,
                config,
                teammate_push_mask=teammate_push_mask,
            )
        )(agents)
    return results


def test_teammate_push_only_applies_to_stock_bots_across_backends() -> None:
    """Stock bots (mask=True) receive soft teammate push; RL bots (mask=False) do not; enemy hard push stays."""
    tables = _make_multifloor_tables()
    # Lane 0: two teammates 10u apart; agent 0 is RL (False), agent 1 is stock bot (True).
    # Lane 1: two overlapping RL teammates (exact same XY, both False) -> zero movement.
    # Lane 2: two overlapping enemies (both False, 4u apart) -> hard enemy separation still active.
    # Lane 3: stock bot (True) and enemy (False) 50u apart (> 2*radius=32u, < KEEPAPART_REACH=72u) -> zero push.
    config, agents = _make_agents(
        pos=[
            [[160.0, 160.0, 0.0], [170.0, 160.0, 0.0]],
            [[160.0, 160.0, 0.0], [160.0, 160.0, 0.0]],
            [[160.0, 160.0, 0.0], [164.0, 160.0, 0.0]],
            [[160.0, 160.0, 0.0], [210.0, 160.0, 0.0]],
        ],
        team=[
            [TEAM_SECURITY, TEAM_SECURITY],
            [TEAM_SECURITY, TEAM_SECURITY],
            [TEAM_SECURITY, TEAM_INSURGENT],
            [TEAM_SECURITY, TEAM_INSURGENT],
        ],
    )
    push_mask = jnp.asarray(
        [
            [False, True],
            [False, False],
            [False, False],
            [True, False],
        ],
        dtype=jnp.bool_,
    )
    expected_soft_delta = float(KEEPAPART_PUSH * config.dt)

    results = _run_backends(agents, tables, config, push_mask)
    ref_pos = np.asarray(results["jax"].pos)

    for name, out in results.items():
        pos = np.asarray(out.pos)
        np.testing.assert_allclose(pos, ref_pos, atol=1e-4, err_msg=f"backend {name} diverged from jax")

        # Lane 0: RL agent 0 stays put; stock bot 1 is pushed away along +X by KEEPAPART_PUSH * dt.
        assert pos[0, 0, 0] == pytest.approx(160.0, abs=1e-4), f"{name}: RL bot was pushed by teammate"
        assert pos[0, 0, 1] == pytest.approx(160.0, abs=1e-4), f"{name}: RL bot drifted in Y"
        assert pos[0, 1, 0] == pytest.approx(170.0 + expected_soft_delta, abs=1e-4), f"{name}: stock bot not pushed"

        # Lane 1: overlapping RL teammates can overlap with zero push.
        assert pos[1, 0, 0] == pytest.approx(160.0, abs=1e-4), f"{name}: overlapping RL bot 0 moved"
        assert pos[1, 1, 0] == pytest.approx(160.0, abs=1e-4), f"{name}: overlapping RL bot 1 moved"

        # Lane 2: overlapping RL enemies still get hard separation to 2 * HULL_HALF_WIDTH.
        enemy_gap = float(np.linalg.norm(pos[2, 0, :2] - pos[2, 1, :2]))
        assert enemy_gap == pytest.approx(2.0 * HULL_HALF_WIDTH, abs=1e-3), f"{name}: enemy hard sep failed"

        # Lane 3: enemy outside hard hull radius (50u > 32u) produces zero soft push even for stock bot.
        assert pos[3, 0, 0] == pytest.approx(160.0, abs=1e-4), f"{name}: stock bot got soft push from enemy"
        assert pos[3, 1, 0] == pytest.approx(210.0, abs=1e-4), f"{name}: RL enemy moved"


def test_teammate_push_mask_none_defaults_to_all_true() -> None:
    """Standalone step_movement with teammate_push_mask=None keeps backwards-compatible soft teammate push."""
    tables = _make_multifloor_tables()
    config, agents = _make_agents(
        pos=[[[160.0, 160.0, 0.0], [170.0, 160.0, 0.0]]],
        team=[[TEAM_SECURITY, TEAM_SECURITY]],
    )
    expected_soft_delta = float(KEEPAPART_PUSH * config.dt)
    results = _run_backends(agents, tables, config, None)
    for name, out in results.items():
        pos = np.asarray(out.pos)
        assert pos[0, 0, 0] == pytest.approx(160.0 - expected_soft_delta, abs=1e-4), f"{name}: agent 0"
        assert pos[0, 1, 0] == pytest.approx(170.0 + expected_soft_delta, abs=1e-4), f"{name}: agent 1"


def test_sim_step_threads_scripted_viewer_mask_to_teammate_push() -> None:
    """sim_step passes effective scripted_viewer_mask as teammate_push_mask to step_movement."""
    caps = BucketCaps(agents=2, ordnance=4, smoke=2, fire=2, rays=0)
    config = SimConfig(dt=0.1, caps=caps, enable_objectives=False, enable_explosives=False, enable_doors=False)
    tables = _make_multifloor_tables()
    base = init_empty_state(jax.random.PRNGKey(5888), 2, caps)
    agents = base.agents._replace(
        pos=jnp.asarray(
            [
                [[160.0, 160.0, 0.0], [170.0, 160.0, 0.0]],  # Lane 0: RL + stock teammates
                [[160.0, 160.0, 0.0], [164.0, 160.0, 0.0]],  # Lane 1: RL + RL enemies
            ],
            dtype=jnp.float32,
        ),
        team=jnp.asarray(
            [
                [TEAM_SECURITY, TEAM_SECURITY],
                [TEAM_SECURITY, TEAM_INSURGENT],
            ],
            dtype=jnp.int8,
        ),
        alive=jnp.ones((2, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((2, 2), dtype=jnp.bool_),
        on_ground=jnp.ones((2, 2), dtype=jnp.bool_),
        area_idx=jnp.zeros((2, 2), dtype=jnp.int32),
    )
    scripted_mask = jnp.asarray([[False, True], [False, False]], dtype=jnp.bool_)
    state = base._replace(agents=agents, scripted_viewer_mask=scripted_mask)

    nxt, _ = sim_step(
        jax.random.PRNGKey(99),
        state,
        idle_sim_action(2, 2),
        tables,
        config,
        skip_obs=True,
    )
    pos = np.asarray(nxt.agents.pos)
    expected_soft_delta = float(KEEPAPART_PUSH * config.dt)
    assert pos[0, 0, 0] == pytest.approx(160.0, abs=1e-4)
    assert pos[0, 1, 0] == pytest.approx(170.0 + expected_soft_delta, abs=1e-4)
    assert float(np.linalg.norm(pos[1, 0, :2] - pos[1, 1, :2])) == pytest.approx(2.0 * HULL_HALF_WIDTH, abs=1e-3)
