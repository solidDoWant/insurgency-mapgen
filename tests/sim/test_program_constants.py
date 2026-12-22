"""The compiled reset, training and exam programs take the maps' tables as an argument: none of them holds its own
copy of a table as a constant, so one device copy serves every program. The exam resets take the knob ranges as an
argument too, so the skill settings share one program."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam, jaxcache, level0env, level0exam, positionalexam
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

SMALL = TrainConfig(hidden=8, rollout_episodes=2, episode_seconds=2.0)


def _constants(traced: Any) -> list[Any]:
    return [c for c in traced.jaxpr.consts if hasattr(c, "nbytes")]


def _assert_holds_no_table(traced: Any, tables: MapTables) -> None:
    constants = _constants(traced)
    table_kinds = {(tuple(t.shape), t.dtype) for t in jax.tree.leaves(tables) if t.ndim >= 3}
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
    _assert_holds_no_table(program.trace(jax.random.key(0), tables, level0env.knob_range_array(config)), tables)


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
    ranges = level0env.knob_range_array(config)
    _assert_holds_no_table(module.compiled_reset(config).trace(jax.random.key(0), kinds, tables, ranges), tables)


def test_the_ppo_loop_holds_no_map_table(tmp_path: Path) -> None:
    trainer = MovementEnvironment(SMALL, tmp_path).trainer
    tables = level0env.map_tables(trainer.env)
    state = trainer._initial()
    skill = jnp.float32(-1.0)
    traced = trainer._ppo_steps.trace(state.params, state.opt_state, jax.random.key(0), 1, 2, tables, skill)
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
        mine.unsafe_buffer_pointer() == kept.unsafe_buffer_pointer()
        for name, table in level0env.TABLE_FIELDS.items()
        # A table can be a pytree, or None on maps that need none.
        for mine, kept in zip(
            jax.tree.leaves(getattr(state, name)), jax.tree.leaves(getattr(tables, table)), strict=True
        )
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


def _exam_configs(module: Any) -> list[Level0Config]:
    training = _config(guns="aim")
    configs = [level0exam.exam_config(training, s, training.batch) for s in level0exam.SETTINGS]
    return [positionalexam.positional_config(c) for c in configs] if module is positionalexam else configs


@pytest.mark.parametrize("module", [aimexam, positionalexam])
def test_the_skill_settings_of_an_exam_share_one_compiled_reset_and_draw_their_own_knobs(module: Any) -> None:
    jaxcache.count_compiles()
    configs = _exam_configs(module)
    kinds = jnp.zeros(configs[0].batch, jnp.int32)
    key = jax.random.key(3)
    noise = {}
    for setting, config in zip(level0exam.SETTINGS, configs, strict=True):
        before = jaxcache.compiles_so_far()
        state = module.reset_counted(key, config, kinds)[0]
        if setting != level0exam.SETTINGS[0]:
            assert jaxcache.compiles_so_far() == before, f"the {setting} setting compiled its own reset"
        noise[setting] = np.asarray(state.decision_noise)
    # Each skill setting pins the knob to one value, and the episodes drawn under it carry that value.
    pinned = {s: c.knob_ranges["decision_noise"][0] for s, c in zip(level0exam.SETTINGS, configs, strict=True)}
    assert pinned["low"] != pinned["high"]
    for setting in level0exam.ORDERED_SETTINGS:
        assert np.allclose(noise[setting], pinned[setting]), setting
