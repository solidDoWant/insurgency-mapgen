"""The scripted commanders are compiled once, whatever map's tables they are built from."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import numpy as np

from mapgen.sim.jaxcache import drain_compiles
from mapgen.sim.jaxscripted import AttackTables
from mapgen.sim.level2env import KNOB_NAMES, SETTING_NAMES, CommanderObs, scripted_commander
from mapgen.sim.level2stage import scripted_defend_commander
from mapgen.sim.routes import DEFAULT_PARAMS
from mapgen.sim.screen import load_sim_map
from tests.sim.test_level2stage import FIXTURE


def _tables(routes: int) -> AttackTables:
    return AttackTables(
        jnp.full((2, routes, 3), 5, jnp.int32),
        jnp.full((2, routes), 3, jnp.int32),
        jnp.zeros((2, 2), jnp.int32),
        jnp.full((2,), 2, jnp.int32),
    )


def _obs() -> CommanderObs:
    rounds, players = 2, 3
    zeros = jnp.zeros
    return CommanderObs(
        zeros(rounds),
        zeros(rounds, jnp.int32),
        zeros(rounds),
        jnp.ones((rounds, players), bool),
        zeros((rounds, players), jnp.int32),
        zeros((rounds, players, 3)),
        zeros((rounds, players), bool),
        zeros(rounds),
        zeros(rounds, bool),
        zeros((rounds, players)),
        zeros(rounds, jnp.int32),
        jnp.ones((rounds, len(KNOB_NAMES))),
        zeros((rounds, len(SETTING_NAMES))),
        jnp.zeros((rounds,), jnp.uint32),
    )


def test_each_scripted_commander_compiles_once_for_tables_of_one_shape() -> None:
    sim = load_sim_map(FIXTURE / "fixture_checkpoint.bsp")
    obs = _obs()
    keys = jnp.asarray(np.zeros((2, 2), np.uint32))
    obs = obs._replace(key=keys, round_key=keys)
    scripted_commander(sim, tables=_tables(2))(obs)
    drain_compiles()
    scripted_commander(sim, tables=_tables(2))(obs)
    scripted_commander(sim, tables=_tables(2)._replace(zone=jnp.ones((2, 2), jnp.int32)))(obs)
    assert drain_compiles() == {}
    scripted_defend_commander(sim)(obs)
    drain_compiles()
    scripted_defend_commander(sim)(obs)
    scripted_defend_commander(sim, replace(DEFAULT_PARAMS, rotate_seconds=10.0))(obs)
    assert drain_compiles() == {}


def test_a_level0_reset_draws_the_same_episodes_and_compiles_once_per_configuration() -> None:
    import jax  # noqa: PLC0415

    from mapgen.sim import aimstage, level0env  # noqa: PLC0415
    from mapgen.sim.trainer import TrainConfig  # noqa: PLC0415

    config = aimstage.AimEnvironment(
        TrainConfig(hidden=8, rollout_episodes=8, exam_episodes=8, episode_seconds=1.0, ppo_iterations=2)
    ).train_config
    jax.clear_caches()
    key = jax.random.key(1)
    drain_compiles()
    level0env.reset(key, config)
    # The draw is one program, not the few hundred small ones that an eager draw compiles on its first call.
    assert drain_compiles().get("compiles", 0) < 40  # ty: ignore[unsupported-operator]
    state, _ = level0env.reset(jax.random.key(2), config)
    assert drain_compiles() == {}
    eager, _, _ = level0env.reset_counted(jax.random.key(2), config)
    assert np.array_equal(np.asarray(state.motors.position), np.asarray(eager.motors.position))
    assert np.array_equal(np.asarray(state.map_id), np.asarray(eager.map_id))
