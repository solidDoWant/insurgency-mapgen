"""The compiled reset, training and exam programs take the maps' tables as an argument: none of them holds its own
copy of a table as a constant, so one device copy serves every program."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from mapgen.sim import aimexam, level0env, positionalexam
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.level0env import Level0Config, MapTables
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.positionalstage import PositionalEnvironment
from mapgen.sim.shootstage import MoveAndShootEnvironment
from mapgen.sim.trainer import TrainConfig
from tests.sim.test_rehearsal import AIM_WEIGHTS

# The constants a program may hold: the random-number, range-bucket and gun constants take about a kilobyte,
# while one map's sight table alone is several megabytes at these padded sizes (and gigabytes at full size), so
# a program holding any table goes far past this.
MAX_CONSTANT_BYTES = 256 * 1024
AREAS = 128

SMALL = TrainConfig(hidden=8, bc_steps=1, bc_episodes=2, bc_batch=8, rollout_episodes=2, episode_seconds=2.0)


def _constants(traced: Any) -> list[Any]:
    return [c for c in traced.jaxpr.consts if hasattr(c, "nbytes")]


def _assert_holds_no_table(traced: Any, tables: MapTables) -> None:
    constants = _constants(traced)
    table_kinds = {(tuple(t.shape), t.dtype) for t in tables if t.ndim >= 3}
    held = sorted(f"{c.dtype}{tuple(c.shape)}" for c in constants if (tuple(c.shape), c.dtype) in table_kinds)
    assert held == []
    assert sum(int(c.nbytes) for c in constants) <= MAX_CONSTANT_BYTES


def _config(**changes: Any) -> Level0Config:
    return Level0Config(
        batch=4, episode_seconds=2.0, reward_weights=AIM_WEIGHTS, min_areas=AREAS, min_degree=8, **changes
    )


def test_the_tables_are_bigger_than_the_constant_bound() -> None:
    tables = level0env.map_tables(_config())
    assert tables.sight.nbytes > 4 * MAX_CONSTANT_BYTES


def test_the_compiled_reset_holds_no_map_table() -> None:
    config = _config()
    tables = level0env.map_tables(config)
    program: Any = level0env._compiled_reset(config)
    _assert_holds_no_table(program.trace(jax.random.key(0), tables), tables)


def test_a_reset_closing_over_its_config_would_hold_the_tables() -> None:
    config = _config()
    traced = jax.jit(lambda k: level0env.reset(k, config)).trace(jax.random.key(0))
    assert sum(int(c.nbytes) for c in _constants(traced)) > MAX_CONSTANT_BYTES


def test_the_map_tables_are_built_once_for_equal_configs() -> None:
    assert level0env.map_tables(_config()) is level0env.map_tables(_config())


@pytest.mark.parametrize("module", [aimexam, positionalexam])
def test_the_exam_resets_hold_no_map_table(module: Any) -> None:
    config = _config(guns="aim")
    tables = level0env.map_tables(config)
    kinds = jnp.zeros(config.batch, jnp.int32)
    _assert_holds_no_table(module.compiled_reset(config).trace(jax.random.key(0), kinds, tables), tables)


def test_the_ppo_loop_holds_no_map_table(tmp_path: Path) -> None:
    trainer = MovementEnvironment(SMALL, tmp_path).trainer
    tables = level0env.map_tables(trainer.env)
    state = trainer._initial()
    traced = trainer._ppo_steps.trace(state.params, state.opt_state, jax.random.key(0), 1, 2, tables)
    _assert_holds_no_table(traced, tables)


@pytest.mark.parametrize(
    "make",
    [
        lambda folder: MovementEnvironment(SMALL, folder),
        lambda _: AimEnvironment(SMALL),
        lambda _: MoveAndShootEnvironment(SMALL),
        lambda _: PositionalEnvironment(SMALL),
    ],
    ids=["movement", "aim", "move_and_shoot", "positional"],
)
def test_the_stage_resets_hold_no_map_table(make: Any, tmp_path: Path) -> None:
    env = make(tmp_path)
    config = env.episode_config()
    tables = level0env.map_tables(config)
    drawn = env._reset.trace(
        jax.random.key(0),
        tables,
        config.batch,
        config.min_route_points,
        config.min_areas,
        config.min_degree,
        guns=config.guns,
        cells=config.min_hull_cells,
    )
    _assert_holds_no_table(drawn, tables)


def _shares_the_tables(state: level0env.Level0State, tables: MapTables) -> bool:
    return all(
        getattr(state, name).unsafe_buffer_pointer() == getattr(tables, table).unsafe_buffer_pointer()
        for name, table in level0env.TABLE_FIELDS.items()
    )


def test_a_reset_returns_the_one_copy_of_the_tables() -> None:
    config = _config()
    assert _shares_the_tables(level0env.reset(jax.random.key(0), config)[0], level0env.map_tables(config))


@pytest.mark.parametrize("module", [aimexam, positionalexam])
def test_an_exam_reset_returns_the_one_copy_of_the_tables(module: Any) -> None:
    config = _config(guns="aim")
    state = module.reset_kinds(jax.random.key(0), config, jnp.zeros(config.batch, jnp.int32))[0]
    assert _shares_the_tables(state, level0env.map_tables(config))


def test_a_stage_draw_returns_the_one_copy_of_the_tables() -> None:
    env = AimEnvironment(SMALL)
    config = env.episode_config()
    state = env.draw_episodes(jax.random.key(0), config)[0]
    assert _shares_the_tables(state, level0env.map_tables(config))
