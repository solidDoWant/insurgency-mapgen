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
    # Eight unrolled draws of batch x 256 candidate points each hold a few hundred MB (about 5.9 GB in all); the
    # bound sits just above that, so one more batch x candidates buffer fails, and an areas or links one is tens of GB.
    assert _temp_bytes(compiled) < 6.5 * 1024 * MIB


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
