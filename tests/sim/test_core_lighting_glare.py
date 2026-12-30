"""Unit tests for per-area BSP lighting, darkness, flashlight/laser visibility, and glare in core sight."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core.adapters import FLAT_ACTION_DIM
from mapgen.sim.core.map_bridge import map_spec_from_simmap
from mapgen.sim.core.map_cache import load_map_spec_cache, save_map_spec_cache
from mapgen.sim.core.sight import (
    DEFAULT_DARK_MISS_MAX,
    DEFAULT_FULL_LIGHT,
    DEFAULT_GLARE_RANGE,
    flashlight_beam_light,
    glare_miss_chance,
    step_perception,
    weaponlight_shows_to,
)
from mapgen.sim.core.state import (
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    SimConfig,
    SimStaticTables,
    init_empty_state,
    init_gear_state,
)
from mapgen.sim.core.step_obs import OBS_LAYOUT_VERSION, obs_dim
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix


def _make_tables(
    caps: BucketCaps,
    *,
    area_light: jax.Array | None = None,
) -> SimStaticTables:
    return SimStaticTables(
        area_centers=jnp.zeros((caps.areas, 3), dtype=jnp.float32),
        area_rects=jnp.tile(jnp.asarray([-4000.0, -4000.0, 4000.0, 4000.0], dtype=jnp.float32), (caps.areas, 1)),
        area_heights=jnp.tile(jnp.asarray([0.0, 128.0], dtype=jnp.float32), (caps.areas, 1)),
        edge_src=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_dst=jnp.zeros((caps.edges,), dtype=jnp.int32),
        edge_flags=jnp.zeros((caps.edges,), dtype=jnp.int16),
        walk_next=jnp.zeros((caps.areas, caps.areas), dtype=jnp.int32),
        walk_dist=jnp.zeros((caps.areas, caps.areas), dtype=jnp.float32),
        num_areas=jnp.int32(4),
        num_edges=jnp.int32(0),
        num_doors=jnp.int32(0),
        num_breakables=jnp.int32(0),
        sight_table=jnp.ones((caps.areas, caps.areas), dtype=jnp.bool_),
        area_light=area_light,
    )


def _make_sim_map(lights: tuple[float, ...], name: str = "lit_corridor") -> SimMap:
    areas: list[SimArea] = []
    for i, light in enumerate(lights):
        x0 = i * 160.0
        x1 = x0 + 160.0
        corners = ((x0, 0.0, 0.0), (x1, 0.0, 0.0), (x1, 160.0, 0.0), (x0, 160.0, 0.0))
        areas.append(
            SimArea(
                id=10 + i,
                center=(0.5 * (x0 + x1), 80.0, 0.0),
                attributes=0,
                corners=corners,
                place=f"room_{i}",
                light=light,
            )
        )
    edges = tuple(
        edge
        for i in range(len(areas) - 1)
        for edge in (
            SimEdge(source=10 + i, target=11 + i, distance=160.0, seconds=0.8, kind="walk"),
            SimEdge(source=11 + i, target=10 + i, distance=160.0, seconds=0.8, kind="walk"),
        )
    )
    sees = {a.id: [b.id for b in areas] for a in areas}
    vis = visibility_matrix([a.id for a in areas], sees)
    return SimMap(
        map_name=name,
        attacking_team=TEAM_SECURITY,
        areas=tuple(areas),
        edges=edges,
        visibility=vis,
        stages=(),
    )


def test_area_light_propagation_defaults_and_cache_roundtrip(tmp_path: Path) -> None:
    # A map with all-zero area.light (no BSP light data) defaults to full light (300.0).
    unlit_spec = map_spec_from_simmap(_make_sim_map((0.0, 0.0, 0.0), "synthetic_unlit"), num_agents=4, num_rays=16)
    assert unlit_spec.tables.area_light is not None
    assert unlit_spec.tables.area_light.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(unlit_spec.tables.area_light), DEFAULT_FULL_LIGHT)

    # A map with real light values preserves per-area light levels and pads unused slots with 300.0.
    lit_spec = map_spec_from_simmap(_make_sim_map((300.0, 120.0, 0.0), "lit_rooms"), num_agents=4, num_rays=16)
    assert lit_spec.tables.area_light is not None
    arr = np.asarray(lit_spec.tables.area_light)
    assert arr.dtype == np.float32
    np.testing.assert_allclose(arr[:3], [300.0, 120.0, 0.0])
    np.testing.assert_allclose(arr[3:], DEFAULT_FULL_LIGHT)

    # Disk cache round-trip preserves area_light bit-exactly.
    prefix = tmp_path / "lit_rooms"
    save_map_spec_cache(lit_spec, prefix, cache_key="lighting-test")
    loaded = load_map_spec_cache(prefix, expected_cache_key="lighting-test")
    assert loaded.tables.area_light is not None
    np.testing.assert_array_equal(np.asarray(loaded.tables.area_light), arr)


@pytest.mark.parametrize(
    ("target_xy", "expected"),
    [
        ((100.0, 0.0), 1.0),
        ((400.0, 0.0), 130.0 / 400.0),
        ((520.0, 0.0), 0.25),
        ((2080.0, 0.0), 0.0625 * 0.5),
        ((2700.0, 0.0), 0.0),
        ((400.0, 170.0), 130.0 / np.hypot(400.0, 170.0)),
        ((400.0, 190.0), 0.0),
        ((-100.0, 0.0), 0.0),
    ],
)
def test_flashlight_beam_cone_matches_client_constants(target_xy: tuple[float, float], expected: float) -> None:
    eyes = jnp.asarray(
        [[[0.0, 0.0, 64.0], [target_xy[0], target_xy[1], 64.0], [0.0, -5000.0, 64.0]]], dtype=jnp.float32
    )
    yaw = jnp.zeros((1, 3), dtype=jnp.float32)
    pitch = jnp.zeros((1, 3), dtype=jnp.float32)
    sight = jnp.ones((1, 3, 3), dtype=jnp.bool_)
    lit = jnp.asarray([[True, False, False]], dtype=jnp.bool_)
    beam = flashlight_beam_light(eyes, yaw, pitch, sight=sight, lit=lit)
    assert beam.dtype == jnp.float32
    assert float(beam[0, 0, 1]) == pytest.approx(expected, abs=1e-4)

    # Blocked line of sight removes illumination.
    blocked = jnp.eye(3, dtype=jnp.bool_)[None]
    beam_blocked = flashlight_beam_light(eyes, yaw, pitch, sight=blocked, lit=lit)
    assert not bool(jnp.any(beam_blocked > 0.0))


def test_flashlight_splash_for_other_viewers() -> None:
    def _other_sees(*targets: tuple[float, float]) -> list[float]:
        pts = [(0.0, 0.0, 64.0), *((x, y, 64.0) for x, y in targets), (0.0, -5000.0, 64.0)]
        n = len(pts)
        eyes = jnp.asarray([pts], dtype=jnp.float32)
        beam = flashlight_beam_light(
            eyes,
            jnp.zeros((1, n), dtype=jnp.float32),
            jnp.zeros((1, n), dtype=jnp.float32),
            sight=jnp.ones((1, n, n), dtype=jnp.bool_),
            lit=(jnp.arange(n) == 0)[None],
        )
        return np.asarray(beam[0, -1, 1:-1]).tolist()

    assert _other_sees((150.0, 0.0)) == pytest.approx([1.0])
    assert _other_sees((200.0, 50.0)) == pytest.approx([0.5])
    assert _other_sees((250.0, 0.0)) == pytest.approx([0.5])
    assert _other_sees((60.0, 0.0), (200.0, 0.0)) == pytest.approx([1.0, 0.0])
    assert _other_sees((400.0, 0.0)) == [0.0]


@pytest.mark.parametrize(
    ("light_on", "laser_on", "off_deg", "expected"),
    [
        (True, False, 80.0, True),
        (True, False, 100.0, False),
        (False, True, 10.0, True),
        (False, True, 20.0, False),
        (False, False, 0.0, False),
    ],
)
def test_flashlight_and_laser_front_cone_reveal(
    light_on: bool,
    laser_on: bool,
    off_deg: float,
    expected: bool,
) -> None:
    eyes = jnp.asarray([[[0.0, 0.0, 64.0], [100.0, 0.0, 64.0]]], dtype=jnp.float32)
    yaw = jnp.asarray([[0.0, 180.0 + off_deg]], dtype=jnp.float32)
    pitch = jnp.zeros((1, 2), dtype=jnp.float32)
    shown = weaponlight_shows_to(
        eyes,
        yaw,
        pitch,
        light_on=jnp.asarray([[False, light_on]], dtype=jnp.bool_),
        laser_on=jnp.asarray([[False, laser_on]], dtype=jnp.bool_),
    )
    assert bool(shown[0, 0, 1]) is expected
    assert bool(shown[0, 1, 0]) is False


def test_dark_corner_concealment_vs_flashlight_nvg_muzzle_and_front_reveal() -> None:
    batch = 256
    caps = BucketCaps(areas=64, edges=256, agents=2, rays=16)
    area_light = jnp.full((caps.areas,), DEFAULT_FULL_LIGHT, dtype=jnp.float32).at[1].set(0.0)
    tables_dark = _make_tables(caps, area_light=area_light)
    tables_full = _make_tables(caps, area_light=None)

    cfg_on = SimConfig(caps=caps, enable_rays=False, enable_low_light=True, enable_glare=False)
    cfg_off = SimConfig(caps=caps, enable_rays=False, enable_low_light=False, enable_glare=False)

    state = init_empty_state(jax.random.PRNGKey(10), batch, caps)
    # Agent 0 at (0, 0) in lit area 0 facing +X; agent 1 at (100, 0) in dark area 1 facing -X.
    agents = state.agents._replace(
        pos=jnp.broadcast_to(jnp.asarray([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], dtype=jnp.float32), (batch, 2, 3)),
        yaw=jnp.broadcast_to(jnp.asarray([0.0, 180.0], dtype=jnp.float32), (batch, 2)),
        alive=jnp.ones((batch, 2), dtype=jnp.bool_),
        active_mask=jnp.ones((batch, 2), dtype=jnp.bool_),
        area_idx=jnp.broadcast_to(jnp.asarray([0, 1], dtype=jnp.int32), (batch, 2)),
        team=jnp.broadcast_to(jnp.asarray([TEAM_SECURITY, TEAM_INSURGENT], dtype=jnp.int8), (batch, 2)),
    )
    key = jax.random.PRNGKey(11)
    gear_off = init_gear_state(batch, caps)

    # Full light (area_light=None) and enable_low_light=False are 100% deterministic.
    p_full = step_perception(key, agents, state.perception, state.world, tables_full, cfg_on, gear=gear_off)
    assert float(jnp.mean(p_full.sight_matrix[:, 0, 1])) == 1.0
    p_disabled = step_perception(key, agents, state.perception, state.world, tables_dark, cfg_off, gear=gear_off)
    assert float(jnp.mean(p_disabled.sight_matrix[:, 0, 1])) == 1.0

    # Target in dark corner with no lighting has ~50% miss rate (expected seen ~ 1 - DEFAULT_DARK_MISS_MAX).
    p_dark = step_perception(key, agents, state.perception, state.world, tables_dark, cfg_on, gear=gear_off)
    dark_rate = float(jnp.mean(p_dark.sight_matrix[:, 0, 1]))
    assert 0.35 <= dark_rate <= 0.65, f"expected ~{1.0 - DEFAULT_DARK_MISS_MAX}, got {dark_rate}"
    # Agent 1 looking at agent 0 in lit area 0 sees agent 0 100% of the time.
    assert float(jnp.mean(p_dark.sight_matrix[:, 1, 0])) == 1.0

    # Viewer turns on flashlight (at 100u <= 130u full beam): target in dark corner is 100% visible.
    gear_viewer_light = gear_off._replace(light_on=jnp.broadcast_to(jnp.asarray([True, False]), (batch, 2)))
    p_lit = step_perception(key, agents, state.perception, state.world, tables_dark, cfg_on, gear=gear_viewer_light)
    assert float(jnp.mean(p_lit.sight_matrix[:, 0, 1])) == 1.0

    # Viewer wears NVG: 100% visible to wearer, unaffected for enemy if wearer were in dark area.
    gear_nvg = gear_off._replace(nvg_on=jnp.broadcast_to(jnp.asarray([True, False]), (batch, 2)))
    p_nvg = step_perception(key, agents, state.perception, state.world, tables_dark, cfg_on, gear=gear_nvg)
    assert float(jnp.mean(p_nvg.sight_matrix[:, 0, 1])) == 1.0

    # Target's unsuppressed muzzle flash reveals target in dark corner; suppressed fire does not.
    agents_firing = agents._replace(
        weapon=agents.weapon._replace(
            fire_cooldown=jnp.broadcast_to(jnp.asarray([0.0, 0.1], dtype=jnp.float32), (batch, 2)),
            suppressed_weapon=jnp.zeros((batch, 2), dtype=jnp.bool_),
        )
    )
    p_muzzle = step_perception(key, agents_firing, state.perception, state.world, tables_dark, cfg_on, gear=gear_off)
    assert float(jnp.mean(p_muzzle.sight_matrix[:, 0, 1])) == 1.0

    agents_suppressed = agents_firing._replace(
        weapon=agents_firing.weapon._replace(suppressed_weapon=jnp.ones((batch, 2), dtype=jnp.bool_))
    )
    p_supp = step_perception(key, agents_suppressed, state.perception, state.world, tables_dark, cfg_on, gear=gear_off)
    assert float(jnp.mean(p_supp.sight_matrix[:, 0, 1])) == pytest.approx(dark_rate, abs=1e-6)

    # Target's active flashlight facing viewer (within 90 deg) reveals target; facing away does not.
    gear_tgt_light = gear_off._replace(light_on=jnp.broadcast_to(jnp.asarray([False, True]), (batch, 2)))
    p_tgt_front = step_perception(key, agents, state.perception, state.world, tables_dark, cfg_on, gear=gear_tgt_light)
    assert float(jnp.mean(p_tgt_front.sight_matrix[:, 0, 1])) == 1.0

    agents_away = agents._replace(yaw=jnp.broadcast_to(jnp.asarray([0.0, 0.0], dtype=jnp.float32), (batch, 2)))
    p_tgt_back = step_perception(
        key, agents_away, state.perception, state.world, tables_dark, cfg_on, gear=gear_tgt_light
    )
    assert float(jnp.mean(p_tgt_back.sight_matrix[:, 0, 1])) < 0.7

    # Target's active laser aimed at viewer (within 15 deg) reveals target; aimed 30 deg off does not.
    gear_tgt_laser = gear_off._replace(laser_on=jnp.broadcast_to(jnp.asarray([False, True]), (batch, 2)))
    p_laser_on = step_perception(key, agents, state.perception, state.world, tables_dark, cfg_on, gear=gear_tgt_laser)
    assert float(jnp.mean(p_laser_on.sight_matrix[:, 0, 1])) == 1.0

    agents_laser_off = agents._replace(yaw=jnp.broadcast_to(jnp.asarray([0.0, 210.0], dtype=jnp.float32), (batch, 2)))
    p_laser_off = step_perception(
        key, agents_laser_off, state.perception, state.world, tables_dark, cfg_on, gear=gear_tgt_laser
    )
    assert float(jnp.mean(p_laser_off.sight_matrix[:, 0, 1])) == pytest.approx(dark_rate, abs=1e-6)


def test_flashlight_glare_blinding_distance_angle_and_carrier_exemption() -> None:
    # Three agents: viewer 0 at origin facing +X, flashlight carrier 1 at (d, 0) facing -X,
    # target 2 right next to carrier 1 at (d, 10).
    def _miss(dist: float, carrier_yaw: float, target_y: float, viewer_yaw: float = 0.0) -> tuple[float, float]:
        eyes = jnp.asarray([[[0.0, 0.0, 64.0], [dist, 0.0, 64.0], [dist, target_y, 64.0]]], dtype=jnp.float32)
        yaw = jnp.asarray([[viewer_yaw, carrier_yaw, 180.0]], dtype=jnp.float32)
        pitch = jnp.zeros((1, 3), dtype=jnp.float32)
        lit = jnp.asarray([[False, True, False]], dtype=jnp.bool_)
        sight = jnp.ones((1, 3, 3), dtype=jnp.bool_)
        m = glare_miss_chance(eyes, yaw, pitch, lit=lit, sight=sight)
        return float(m[0, 0, 1]), float(m[0, 0, 2])

    # Point-blank (50u) straight-on: carrier is NEVER hidden (0.0), nearby target is strongly blinded.
    carrier_near, tgt_near = _miss(50.0, 180.0, 1.0)
    assert carrier_near == 0.0
    assert tgt_near > 0.9

    # At glare_range (400u) straight-on, aligned target has ~0.5 miss chance.
    carrier_mid, tgt_mid = _miss(DEFAULT_GLARE_RANGE, 180.0, 0.01)
    assert carrier_mid == 0.0
    assert tgt_mid == pytest.approx(0.5, abs=0.02)

    # Off-angle beam (60 deg off straight-on) falls off as cos^4(60 deg) = 0.0625.
    _, tgt_off_beam = _miss(DEFAULT_GLARE_RANGE, 180.0 + 60.0, 0.01)
    assert tgt_off_beam == pytest.approx(0.5 * (0.5**4), abs=0.01)

    # Target > 25 deg away from light in viewer's view is not hidden by glare.
    _, tgt_far_angle = _miss(100.0, 180.0, 60.0)  # atan2(60, 100) = 31 deg > 25 deg
    assert tgt_far_angle == 0.0

    # End-to-end step_perception with enable_glare=True vs enable_glare=False.
    batch = 256
    caps = BucketCaps(areas=64, edges=256, agents=3, rays=16)
    tables = _make_tables(caps, area_light=None)
    cfg_glare = SimConfig(caps=caps, enable_rays=False, enable_low_light=True, enable_glare=True)
    cfg_no_glare = SimConfig(caps=caps, enable_rays=False, enable_low_light=True, enable_glare=False)
    state = init_empty_state(jax.random.PRNGKey(20), batch, caps)
    agents = state.agents._replace(
        pos=jnp.broadcast_to(
            jnp.asarray([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [100.0, 5.0, 0.0]], dtype=jnp.float32),
            (batch, 3, 3),
        ),
        yaw=jnp.broadcast_to(jnp.asarray([0.0, 180.0, 180.0], dtype=jnp.float32), (batch, 3)),
        alive=jnp.ones((batch, 3), dtype=jnp.bool_),
        active_mask=jnp.ones((batch, 3), dtype=jnp.bool_),
        area_idx=jnp.zeros((batch, 3), dtype=jnp.int32),
    )
    gear = init_gear_state(batch, caps)._replace(
        light_on=jnp.broadcast_to(jnp.asarray([False, True, False]), (batch, 3))
    )
    key = jax.random.PRNGKey(21)

    p_no_glare = step_perception(key, agents, state.perception, state.world, tables, cfg_no_glare, gear=gear)
    assert float(jnp.mean(p_no_glare.sight_matrix[:, 0, 2])) == 1.0

    p_glare = step_perception(key, agents, state.perception, state.world, tables, cfg_glare, gear=gear)
    # Carrier (agent 1) is never hidden by its own flashlight; nearby target (agent 2) is mostly hidden.
    assert float(jnp.mean(p_glare.sight_matrix[:, 0, 1])) == 1.0
    assert float(jnp.mean(p_glare.sight_matrix[:, 0, 2])) < 0.25


def test_lighting_and_glare_jit_eager_parity_and_non_breaking_dims() -> None:
    caps = BucketCaps(areas=64, edges=256, agents=4, rays=16)
    assert OBS_LAYOUT_VERSION == 5
    assert FLAT_ACTION_DIM == 16
    assert obs_dim(caps) > 0

    area_light = jnp.full((caps.areas,), DEFAULT_FULL_LIGHT, dtype=jnp.float32).at[1].set(50.0)
    tables = _make_tables(caps, area_light=area_light)
    config = SimConfig(caps=caps, enable_rays=False, enable_low_light=True, enable_glare=True)
    state = init_empty_state(jax.random.PRNGKey(30), 2, caps)
    agents = state.agents._replace(
        pos=jnp.broadcast_to(
            jnp.asarray(
                [[0.0, 0.0, 0.0], [150.0, 0.0, 0.0], [150.0, 10.0, 0.0], [300.0, 50.0, 0.0]],
                dtype=jnp.float32,
            ),
            (2, 4, 3),
        ),
        yaw=jnp.broadcast_to(jnp.asarray([0.0, 180.0, 180.0, 180.0], dtype=jnp.float32), (2, 4)),
        alive=jnp.ones((2, 4), dtype=jnp.bool_),
        active_mask=jnp.ones((2, 4), dtype=jnp.bool_),
        area_idx=jnp.broadcast_to(jnp.asarray([0, 1, 1, 1], dtype=jnp.int32), (2, 4)),
    )
    gear = init_gear_state(2, caps)._replace(
        light_on=jnp.broadcast_to(jnp.asarray([False, True, False, False]), (2, 4))
    )
    key = jax.random.PRNGKey(31)

    fn = lambda k, a, p, w, g: step_perception(k, a, p, w, tables, config, gear=g)  # noqa: E731
    jaxpr = jax.make_jaxpr(fn)(key, agents, state.perception, state.world, gear)
    text = str(jaxpr)
    assert "pure_callback" not in text
    assert "io_callback" not in text
    assert "float64" not in text

    out_jit = jax.jit(fn)(key, agents, state.perception, state.world, gear)
    with jax.disable_jit():
        out_eager = fn(key, agents, state.perception, state.world, gear)
    for l_jit, l_eager in zip(jax.tree_util.tree_leaves(out_jit), jax.tree_util.tree_leaves(out_eager), strict=True):
        assert l_jit.dtype not in (jnp.float64, jnp.int64, jnp.uint64)
        np.testing.assert_allclose(np.asarray(l_jit), np.asarray(l_eager), rtol=1e-5, atol=1e-5)
