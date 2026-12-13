"""The compiled level-0 draw and step keep their temporary memory bounded at the full training batch, with
the table sizes of the biggest map. The programs are compiled, never run."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from mapgen.sim import level0env, positionalexam
from mapgen.sim.level0env import Level0Config

BATCH = 16_384
MIB = 2**20


def _config() -> Level0Config:
    return Level0Config(batch=BATCH, episode_seconds=2.0, min_areas=256, min_degree=21)


def _temp_bytes(compiled: jax.stages.Compiled) -> int:
    analysis = compiled.memory_analysis()
    assert analysis is not None
    return int(analysis.temp_size_in_bytes)


def test_the_positional_draw_stays_within_its_memory_bound_at_the_full_batch() -> None:
    config = _config()
    tables = level0env.map_tables(config)
    kinds = jax.ShapeDtypeStruct((BATCH,), jnp.int32)  # type: ignore[no-untyped-call]
    draw = jax.jit(lambda key, k, t, r: positionalexam._stripped_reset(config, key, k, t, r))
    compiled = draw.lower(jax.random.key(0), kinds, tables, level0env.knob_range_array(config)).compile()
    # The setup attempts run in one loop body, so the program holds one draw's batch x 256 candidate buffers (about
    # 950 MiB); the bound sits just above that. Unrolled, the eight draws held about 5.9 GB.
    assert _temp_bytes(compiled) < 1024 * MIB


def test_the_step_stays_within_its_memory_bound_at_the_full_batch() -> None:
    config = _config()
    tables = level0env.map_tables(config)
    state = jax.eval_shape(
        lambda key, t, r: level0env.reset_counted(key, config, tables=t, knob_ranges=r)[0],
        jax.random.key(0),
        tables,
        level0env.knob_range_array(config),
    )
    action = jax.tree.map(lambda x: jax.ShapeDtypeStruct((x.shape[0], *x.shape[2:]), x.dtype), state.history)  # type: ignore[no-untyped-call]
    compiled = jax.jit(level0env._step_batch).lower(state, action).compile()
    assert _temp_bytes(compiled) < 1024 * MIB


def _step_temp_bytes(batch: int) -> int:
    config = Level0Config(batch=batch, episode_seconds=2.0, min_areas=256, min_degree=21)
    tables = level0env.map_tables(config)
    state = jax.eval_shape(
        lambda key, t, r: level0env.reset_counted(key, config, tables=t, knob_ranges=r)[0],
        jax.random.key(0),
        tables,
        level0env.knob_range_array(config),
    )
    action = jax.tree.map(lambda x: jax.ShapeDtypeStruct((x.shape[0], *x.shape[2:]), x.dtype), state.history)  # type: ignore[no-untyped-call]
    return _temp_bytes(jax.jit(level0env._step_batch).lower(state, action).compile())


def test_the_all_at_once_nav_read_just_under_the_budget_stays_within_it() -> None:
    areas, links, bots = 256, 21, 2
    per_episode = bots * areas * links * level0env.NAV_BYTES_PER_LINK
    batch = level0env.NAV_BUDGET_BYTES // per_episode  # the largest batch the step reads all at once
    assert not level0env.nav_read_is_grouped(batch, bots, areas, links)
    assert level0env.nav_read_is_grouped(batch + 1, bots, areas, links)
    temp = _step_temp_bytes(batch)
    assert temp < level0env.NAV_BUDGET_BYTES


def test_the_nav_bytes_constant_is_the_measured_size_of_the_all_at_once_read() -> None:
    # A batch the learner-only read takes all at once but the learner-and-target read takes in groups: the
    # compiled step's temporary memory is then the learner-only read's, bytes for each area and link.
    areas, links = 256, 21
    batch = level0env.NAV_BUDGET_BYTES // (areas * links * level0env.NAV_BYTES_PER_LINK)
    assert not level0env.nav_read_is_grouped(batch, 1, areas, links)
    assert level0env.nav_read_is_grouped(batch, 2, areas, links)
    measured = _step_temp_bytes(batch) / (batch * areas * links)
    # The constant covers the measure and is within 10% above it, so a batch that fits is not sent to the slow path.
    assert 0.9 * level0env.NAV_BYTES_PER_LINK <= measured <= level0env.NAV_BYTES_PER_LINK
