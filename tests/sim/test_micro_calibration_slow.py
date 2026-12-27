"""Consolidated micro-tests: calibration slow."""

from __future__ import annotations

import json
import random
import tracemalloc
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam, aimstage, level0env, server_settings
from mapgen.sim.calibrate import (
    PARAMETERS,
    MapInput,
    distributions,
    load_engine_runs,
    merge_distributions,
    ranking_metrics,
    reduce_chunk,
    simulate,
)
from mapgen.sim.jaxcache import drain_compiles
from mapgen.sim.jaxscripted import AttackTables
from mapgen.sim.jaxstock import STOCK_CVARS, STOCK_SETTINGS, _owners
from mapgen.sim.level0env import Level0Config, Level0State
from mapgen.sim.level2env import KNOB_NAMES, SETTING_NAMES, CommanderObs, scripted_commander
from mapgen.sim.level2stage import scripted_defend_commander
from mapgen.sim.map import SimObjective, visibility_matrix
from mapgen.sim.rehearsal import mix_episodes
from mapgen.sim.routes import DEFAULT_PARAMS
from mapgen.sim.screen import load_sim_map
from mapgen.sim.trainer import TrainConfig
from mapgen_trace.record import RoundRecord
from tests.sim.support import OPEN_AIR, with_rays_like_nav
from tests.sim.test_level2stage import FIXTURE
from tests.sim.test_rehearsal import AIM_WEIGHTS, MOVEMENT_WEIGHTS, Source, _config
from tests.sim.test_scripted import two_route_map
from tests.sim.trace_only import CALLS, LARGE, trace_only

# --- test_calibrate_memory ---

CHUNK = 8

CHUNKS = 10

CELLS = 2000


def make_chunk(seed: int) -> list[RoundRecord]:
    rng = random.Random(seed)
    return [
        RoundRecord(
            tuple((rng.uniform(-500, 500), rng.uniform(-500, 500)) for _ in range(CELLS)),
            tuple(rng.uniform(1, 300) for _ in range(40)),
            tuple((rng.uniform(-500, 500), rng.uniform(-500, 500)) for _ in range(30)),
            tuple(rng.uniform(10, 200) for _ in range(3)),
            rng.choice([None, 50.0]),
        )
        for _ in range(CHUNK)
    ]


def chunks() -> Iterator[list[RoundRecord]]:
    for i in range(CHUNKS):
        yield make_chunk(i)


def test_reduced_chunks_give_the_same_distributions_and_metrics_as_all_rounds_at_once() -> None:
    everything = [r for c in chunks() for r in c]
    parts, slim = ([], [])
    for c in chunks():
        part, kept = reduce_chunk(c)
        parts.append(part)
        slim += kept
    assert merge_distributions(parts) == distributions(everything)
    assert ranking_metrics(slim) == ranking_metrics(everything)


def test_reducing_chunks_keeps_memory_far_below_holding_every_round() -> None:
    tracemalloc.start()
    held = [r for c in chunks() for r in c]
    held_peak = tracemalloc.get_traced_memory()[1]
    del held
    tracemalloc.stop()
    tracemalloc.start()
    parts, slim = ([], [])
    for c in chunks():
        part, kept = reduce_chunk(c)
        parts.append(part)
        slim += kept
    reduce_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert reduce_peak < held_peak / 3


# --- test_calibrate_stages ---

KILL = '"a<1><[U:1:1]><#Team_Security>" killed "b<2><BOT><#Team_Insurgent>" with "m4a1" at ({x}, 100, 0)'


def _write(root: Path, name: str) -> None:
    """One round of five stages: four captures at 10 s, 20 s, 30 s and 40 s, then 20 s stuck on the fifth; kills
    at 35 s and 50 s."""
    folder = root / name / "run-1"
    folder.mkdir(parents=True)
    rows = [{"area": None, "t": 5.0 * k, "team": 2, "uid": 1, "x": 10 * k, "y": 100, "z": 0} for k in range(12)]
    (folder / "telemetry-1.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    log = [
        "L 12/02/2026 - 10:00:00: mapgen_telemetry pos uid=1 t=0.0",
        f"L 12/02/2026 - 10:00:35: {KILL.format(x=310)}",
        f"L 12/02/2026 - 10:00:50: {KILL.format(x=350)}",
        "L 12/02/2026 - 10:01:00: mapgen_telemetry pos uid=1 t=60.0",
    ]
    (folder / "server-logs.log").write_text("\n".join(log) + "\n")
    captures = [{"stage": stage, "t": 10.0 * (stage + 1)} for stage in range(4)]
    (folder / "summary.json").write_text(json.dumps({"rounds": [{"minutes": 1.0, "captures": captures}]}))


def test_verticality_rounds_are_compared_only_until_its_unreachable_stage_starts(tmp_path: Path) -> None:
    _write(tmp_path, "verticality_coop")
    _write(tmp_path, "market_coop")
    cut = load_engine_runs(tmp_path, "verticality_coop", 5)[0][0].rounds[0]
    whole = load_engine_runs(tmp_path, "market_coop", 5)[0][0].rounds[0]
    assert whole.objective_seconds == (10.0, 10.0, 10.0, 10.0)
    assert whole.censored_seconds == 20.0
    assert len(whole.cells) == 12
    assert whole.kills == ((310.0, 100.0), (350.0, 100.0))
    assert cut.objective_seconds == (10.0, 10.0, 10.0, 10.0)
    assert cut.censored_seconds is None
    assert len(cut.cells) == 9
    assert cut.kills == ((310.0, 100.0),)


def test_simulated_verticality_rounds_are_cut_where_its_unreachable_stage_starts() -> None:
    """Five stages: the first four are taken in the attackers' spawn, which no other area can see, and the
    fifth is held by the defender, so some of a round's kills happen in the fifth stage."""
    sim = two_route_map()
    ids = [a.id for a in sim.areas]
    sim = with_rays_like_nav(
        replace(sim, visibility=visibility_matrix(ids, {i: [j for j in ids if 1 not in {i, j} or i == j] for i in ids}))
    )
    home = SimObjective("capture_zone", (50.0, 100.0, 0.0), (1,))
    first = sim.stages[0]
    sim = replace(sim, stages=(*(replace(first, index=k, objective=home) for k in range(4)), replace(first, index=4)))
    vector = [(low + high) / 2 for _, low, high in PARAMETERS]

    def play(name: str) -> list[RoundRecord]:
        return simulate(MapInput(name, replace(sim, map_name=name), OPEN_AIR, (), 3, 1), vector, rounds=4, seed=12)

    whole, cut = (play("market_coop"), play("verticality_coop"))
    assert any((len(w.objective_seconds) >= 4 and len(c.kills) < len(w.kills) for w, c in zip(whole, cut, strict=True)))
    for w, c in zip(whole, cut, strict=True):
        assert c.objective_seconds == w.objective_seconds[:4]
        assert c.censored_seconds is None or len(w.objective_seconds) < 4
        assert len(c.cells) < len(w.cells) if len(w.objective_seconds) >= 4 else len(c.cells) == len(w.cells)
        assert set(c.kills) <= set(w.kills)


# --- test_env_state_memory ---

GATE_BATCH = 16384

GATE_BUDGET = 3 * 2**30


def _shapes(areas: int) -> dict[str, tuple[int, ...]]:
    config = Level0Config(
        batch=4, episode_seconds=2.0, reward_weights=AIM_WEIGHTS, min_areas=areas, min_degree=areas // 4
    )
    state = jax.eval_shape(lambda k: level0env.reset(k, config)[0], jax.random.key(0))
    shapes = {}
    for name in Level0State._fields:
        if name in level0env.SHARED_FIELDS:
            continue
        for i, leaf in enumerate(jax.tree.leaves(getattr(state, name))):
            shapes[f"{name}.{i}"] = tuple(leaf.shape[1:])
    return shapes


def test_no_per_episode_leaf_scales_with_the_area_count() -> None:
    small, large = (_shapes(64), _shapes(256))
    assert small.keys() == large.keys()
    assert {k: (small[k], large[k]) for k in small if small[k] != large[k]} == {}


def test_a_gate_size_mixed_batch_fits_the_memory_budget() -> None:
    own = Source(_config(AIM_WEIGHTS, batch=GATE_BATCH, min_areas=256, min_degree=21))
    movement = Source(_config(MOVEMENT_WEIGHTS, batch=GATE_BATCH, min_areas=256, min_degree=21))
    state = jax.eval_shape(lambda key: mix_episodes(own, [movement], 0.25, key)[0], jax.random.key(0))
    total = sum(int(np.prod(x.shape)) * x.dtype.itemsize for x in jax.tree.leaves(state))
    assert state.step.shape[0] == GATE_BATCH
    assert total <= GATE_BUDGET


# --- test_exam_compiled_reset ---

CONFIG = TrainConfig(hidden=8, rollout_episodes=8, exam_episodes=8, episode_seconds=1.0, ppo_iterations=2, ppo_epochs=1)


def test_the_compiled_reset_draws_the_episodes_of_the_eager_reset() -> None:
    config = aimstage.AimEnvironment(CONFIG).train_config
    kinds = jnp.arange(config.batch) % len(aimexam.KINDS)
    key = jax.random.key(3)
    state, obs, setups = aimexam.reset_counted(key, config, kinds)
    from mapgen.sim import level0env  # noqa: PLC0415

    eager, _, eager_setups = level0env.reset_counted(key, config, lambda s, k: aimexam.with_kinds(s, kinds, k))
    assert np.array_equal(np.asarray(state.motors.position), np.asarray(eager.motors.position))
    assert np.array_equal(np.asarray(state.map_id), np.asarray(eager.map_id))
    assert level0env.setup_totals(setups) == level0env.setup_totals(eager_setups)
    assert obs is not None


def test_a_configuration_is_compiled_once() -> None:
    config = aimstage.AimEnvironment(CONFIG).train_config
    kinds = jnp.zeros(config.batch, jnp.int32)
    aimexam.reset_counted(jax.random.key(1), config, kinds)
    compiled = dict(aimexam._RESETS)
    aimexam.reset_counted(jax.random.key(2), config, kinds)
    assert aimexam._RESETS.keys() == compiled.keys()
    assert all(aimexam._RESETS[k] is compiled[k] for k in compiled)


# --- test_recompiles ---


def _tables(routes: int) -> AttackTables:
    return AttackTables(
        jnp.full((2, routes, 3), 5, jnp.int32),
        jnp.full((2, routes), 3, jnp.int32),
        jnp.zeros((2, 2), jnp.int32),
        jnp.full((2,), 2, jnp.int32),
    )


def _obs() -> CommanderObs:
    rounds, players = (2, 3)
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
    compiles = drain_compiles().get("compiles", 0)
    assert isinstance(compiles, int)
    assert compiles < 40
    state, _ = level0env.reset(jax.random.key(2), config)
    assert drain_compiles() == {}
    eager, _, _ = level0env.reset_counted(jax.random.key(2), config)
    assert np.array_equal(np.asarray(state.motors.position), np.asarray(eager.motors.position))
    assert np.array_equal(np.asarray(state.map_id), np.asarray(eager.map_id))


# --- test_trace_only ---


def _large(x: jax.Array) -> jax.Array:
    for _ in range(LARGE + 1):
        x = x + 1
    return x


def test_a_play_that_waits_on_a_value_that_is_never_computed_fails() -> None:
    step, x = (jax.jit(_large), jnp.zeros(()))
    made = 0

    def play() -> None:
        nonlocal x, made
        while x < 1 and made <= 2 * CALLS:
            x, made = (step(x), made + 1)

    with trace_only(), pytest.raises(pytest.fail.Exception, match="The play does not end"):
        play()
    assert made == CALLS


# --- test_game_variables ---

VARIABLES = json.loads((Path(__file__).parents[1] / "fixtures" / "game_variables.json").read_text())

_SENSES = (
    "dark_near",
    "light_low",
    "light_medium",
    "turn_fight",
    "turn_idle",
    "look_ahead",
    "newthreat",
    "falloff_suppressed",
    "falloff_combat",
    "falloff_default",
)


def test_each_variable_is_read_from_the_settings_or_named_as_a_fixed_number() -> None:
    both = sorted((n for n, v in VARIABLES.items() if "fixed" in v and n.lower() in server_settings.PLAYED))
    neither = sorted((n for n, v in VARIABLES.items() if "fixed" not in v and n.lower() not in server_settings.PLAYED))
    assert (both, neither) == ([], [])


def test_a_read_variable_of_the_stock_bots_starts_at_the_games_default() -> None:
    defaults = {STOCK_CVARS[n]: pair[0] for n, pair in STOCK_SETTINGS.items()}
    assert {n: defaults[n] for n in VARIABLES if n in defaults} == {
        n: v["default"] for n, v in VARIABLES.items() if n in defaults
    }


def test_a_servers_value_of_each_of_these_variables_reaches_the_stock_bots() -> None:
    server = server_settings.load()
    changed = replace(server, settings={**server.settings, **{STOCK_CVARS[n]: "3" for n in _SENSES}})
    assert {n: _owners(n, changed) for n in _SENSES} == dict.fromkeys(_SENSES, 3.0)


# --- test_urgency_reset_programs ---


def test_resets_at_different_fixed_urgencies_share_one_compiled_program() -> None:
    base = level0env.Level0Config(batch=3, urgency=True)
    before = len(level0env._RESETS)
    for value in (0.25, 0.5, 0.75):
        state, _ = level0env.reset(jax.random.key(1), replace(base, urgency_value=value))
        np.testing.assert_array_equal(np.asarray(state.urgency), np.full(3, value, np.float32))
    assert len(level0env._RESETS) - before == 1
    program: Any = level0env._compiled_reset(replace(base, urgency_value=0.5))
    assert program._cache_size() == 1


def test_a_fixed_urgency_without_its_row_in_the_knob_ranges_is_refused() -> None:
    config = level0env.Level0Config(batch=3, urgency=True, urgency_value=0.5)
    short = level0env.knob_range_array(config)[: len(level0env.KNOBS)]
    with pytest.raises(level0env.Level0EnvError, match="urgency row"):
        level0env.reset_counted(jax.random.key(1), config, knob_ranges=short)
