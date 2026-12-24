"""A level-1 network plays the exam parts with smaller teams than it trained with, and the rows added for it change
nothing else."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim.curriculum import LEVEL1_MANY_V_MANY
from mapgen.sim.level1env import LEARNER_TEAM, Level1Config, Level1Env
from mapgen.sim.level1exam import PolicyFactory, Task, in_one_program, scripted_benchmark
from mapgen.sim.level1learned import ENEMY_ROWS, MATE_ROWS, network_input
from mapgen.sim.level1places import at_trained_size, filled_places
from mapgen.sim.level1policy import Either, Level1Policy
from mapgen.sim.level1progress import play_round_set, progress_under_fire
from mapgen.sim.level1route import GOAL, SAFE_HEIGHT, play_case, route_choice
from mapgen.sim.level1trainer import default_net, initial_params, policy_factory
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.changed_policy import Changed
from tests.sim.level0_shared import quick_compiles
from tests.sim.test_final_configs import TRAINER, read_config, settings_of, stage_mappings
from tests.sim.test_level1trainer import LEVEL1, _sim, _tables

pytestmark = pytest.mark.xdist_group("level1trainer")

CONFIG = replace(
    LEVEL1,
    stage=LEVEL1_MANY_V_MANY.stage,
    contract=True,
    rounds=2,
    episode_seconds=2.0,
    learners=2,
    opponents_count=3,
)
# Every field of the observation that has a row per player is on here. Only its first observation is read: a played
# round of it costs 4 GB of compiled programs. `test_config_traces_level1.py` runs the whole exam with it,
# without compiling.
FINAL = replace(
    settings_of(stage_mappings(read_config(TRAINER / "level1.yaml").level1)[-1])[0], rounds=2, episode_seconds=2.0
)


def _tables_for(_map: Any) -> Any:
    return _tables()


def _watching(rows: set[tuple[int, int]]) -> Any:
    """The scripted player, noting the numbers of teammate and enemy rows it is given."""

    def build(env: Level1Env, task: Any) -> Level1Policy:
        play = scripted_benchmark(env, task)

        def note(obs: Any) -> Any:
            rows.add((np.shape(obs.ally_mask)[2], np.shape(obs.enemy_known)[2]))
            return obs

        return Changed(play, before=note)

    return build


def test_more_places_change_no_result_of_the_progress_part() -> None:
    def played(sized: Callable[[PolicyFactory], PolicyFactory]) -> tuple[Any, set[tuple[int, int]]]:
        rows: set[tuple[int, int]] = set()
        area = min(a.id for a in _sim().areas)
        result = play_round_set(
            _sim(),
            CONFIG,
            sized(_watching(rows)),
            Task("take", area, 1.0),
            11,
            settings=ROUND_SERVER,
            swapped=False,
            tables_for=_tables_for,
        )
        return repr(result), rows

    plain, rows = played(lambda policy: policy)
    assert rows == {(2, 1)}
    assert played(lambda policy: at_trained_size(policy, CONFIG)) == (plain, {(2, 3)})


def test_more_places_change_no_result_of_the_route_part() -> None:
    small = replace(CONFIG, learners=1, opponents_count=1, opponents="goals", rounds=8)

    def played(sized: Callable[[PolicyFactory], PolicyFactory]) -> tuple[Any, set[tuple[int, int]]]:
        rows: set[tuple[int, int]] = set()
        task = Task("move", GOAL, 0.5)
        return play_case(small, sized(_watching(rows)), SAFE_HEIGHT, task, 5, settings=ROUND_SERVER), rows

    plain, rows = played(lambda policy: policy)
    assert rows == {(1, 1)}
    assert played(lambda policy: at_trained_size(policy, CONFIG)) == (plain, {(2, 3)})


def _env(team: int, enemies: int) -> Level1Env:
    return Level1Env(
        _sim(),
        replace(FINAL, learners=team, opponents_count=enemies, opponents="goals"),
        3,
        explosive_tables=_tables(),
    )


def test_an_added_row_reads_as_a_player_dead_from_the_start_that_nobody_saw() -> None:
    env = _env(2, 2)
    dead = np.array([False, True, True, True])  # the teammate and both enemies
    env.batch.state["alive"] = np.asarray(env.batch.state["alive"]) & ~dead
    obs = env.observation(LEARNER_TEAM)
    assert not np.asarray(obs.ally_place_known)[:, 0, 1].any()
    assert not np.asarray(obs.enemy_known)[:, 0].any()
    # One teammate row (the bot itself) and one enemy row are kept, and the others are added again.
    kept = obs._replace(
        **{n: np.asarray(getattr(obs, n))[:, :, :1] for n in (*MATE_ROWS, *ENEMY_ROWS) if getattr(obs, n) is not None}
    )
    again = filled_places(kept, 2, 2)
    for name in (*MATE_ROWS, *ENEMY_ROWS):
        value = getattr(obs, name)
        assert value is not None, name
        np.testing.assert_array_equal(np.asarray(getattr(again, name))[:, 0], np.asarray(value)[:, 0], err_msg=name)


def _network(config: Level1Config = CONFIG) -> PolicyFactory:
    assert config.team_sizes() == (2, 3)
    net = default_net(config)
    return policy_factory(initial_params([_sim()], config, net, 1, None, _tables_for), net)


def _by_name(action: Any) -> dict[str, Any]:
    leaves = jax.tree_util.tree_flatten_with_path(jax.device_get(action))[0]
    return {jax.tree_util.keystr(path): value for path, value in leaves}


def test_a_program_of_two_policies_decides_as_the_one_that_plays() -> None:
    env = Level1Env(_sim(), CONFIG, 3, explosive_tables=_tables())
    task, network = Task("take", env.sim_map.areas[0].id, 1.0), _network()
    obs = env.observation(LEARNER_TEAM)
    policy, benchmark, holder = in_one_program(network)
    assert benchmark == holder
    for both, alone in ((benchmark(env, task), scripted_benchmark(env, task)), (policy(env, task), network(env, task))):
        for _ in range(2):  # the first decision of a network is the scripted one
            got, want = (_by_name(player(obs)) for player in (both, alone))
            for name, value in want.items():
                np.testing.assert_array_equal(got[name], value, err_msg=name)
            assert not any(value.any() for name, value in got.items() if name not in want)
    assert _decide(policy(env, task)) == _decide(benchmark(env, task))
    assert in_one_program(policy, benchmark) == (policy, benchmark, holder)
    assert in_one_program(scripted_benchmark) == (scripted_benchmark,) * 3


def _decide(policy: Any) -> Any:
    return policy.compiled(2)[0]


def test_two_policies_of_one_program_stay_it_and_full_teams_get_no_row() -> None:
    env = Level1Env(_sim(), CONFIG, 3, explosive_tables=_tables())
    task = Task("take", env.sim_map.areas[0].id, 1.0)
    script = scripted_benchmark(env, task)
    larger = replace(CONFIG, learners=3)
    assert _decide(Either((script, scripted_benchmark(env, task)), 1)) == _decide(script)
    assert _decide(at_trained_size(scripted_benchmark, CONFIG)(env, task)) == _decide(script)
    assert _decide(at_trained_size(scripted_benchmark, larger)(env, task)) != _decide(script)


def test_a_network_of_larger_teams_plays_the_progress_part() -> None:
    with quick_compiles():
        report = progress_under_fire(
            _network(), [_sim()], CONFIG, settings=ROUND_SERVER, games=4, seed=11, tables_for=_tables_for
        )
    assert report["urgency"]["1"]["rounds"] == 4


def test_a_network_of_larger_teams_plays_the_route_part() -> None:
    with quick_compiles():
        report = route_choice(_network(), CONFIG, settings=ROUND_SERVER, games=1, seed=5)
    assert report["cases"]["safe_drop"]["rounds"] > 0


def test_every_field_that_is_as_wide_as_a_team_is_filled() -> None:
    small, large = _env(2, 2).observation(LEARNER_TEAM), _env(2, 5).observation(LEARNER_TEAM)
    assert network_input(filled_places(small, 2, 5)).shape == network_input(large).shape


def test_a_network_with_player_slots_gets_no_added_row_and_plays_the_progress_part() -> None:
    config = replace(CONFIG, player_slots=4)
    rows: set[tuple[int, int]] = set()
    network = _network(config)

    def counted(env: Level1Env, task: Any) -> Level1Policy:
        play = network(env, task)

        def note(obs: Any) -> Any:
            rows.add((np.shape(obs.ally_mask)[2], np.shape(obs.enemy_known)[2]))
            return obs

        return Changed(play, before=note)

    with quick_compiles():
        report = progress_under_fire(
            counted, [_sim()], config, settings=ROUND_SERVER, games=4, seed=11, tables_for=_tables_for
        )
    assert report["urgency"]["1"]["rounds"] == 4
    assert rows == {(2, 1)}
