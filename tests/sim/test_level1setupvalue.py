"""The step-0 value measurement: it reads the critic at the first decision, pairs seat-swapped games and repeats."""

from __future__ import annotations

import functools
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim import level1setupvalue as sv
from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.level1areanet import AreaNet
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Config, Level1Env, Level1Episode
from mapgen.sim.level1exam import ExamError, group_inputs, skill_knobs
from mapgen.sim.level1learned import flat_input
from mapgen.sim.map import SimMap
from mapgen.sim.screen import load_sim_map

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
CONFIG = Level1Config(stage=LEVEL1_1V1.stage, rounds=2, episode_seconds=3.0, area_rows=6)

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")


@functools.cache
def _sim() -> SimMap:
    return load_sim_map(BSP)


@functools.cache
def _tables() -> ExplosiveTables:
    return explosives.build_tables(_sim(), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


def _env_obs() -> Any:
    env = Level1Env(_sim(), replace(CONFIG, opponents="goals"), 0, explosive_tables=_tables())
    return env.observation(LEARNER_TEAM)


@functools.cache
def _params() -> Any:
    obs = _env_obs()
    return AreaNet().init(jax.random.PRNGKey(0), obs.area_features, obs.area_mask, flat_input(obs))


@functools.cache
def _cached(setups: int, seed: int) -> dict[str, Any]:
    return sv.measure([_sim()], CONFIG, _params(), setups=setups, seed=seed, tables_for=lambda _m: _tables())


def _measure(setups: int = 3, **kwargs: Any) -> dict[str, Any]:
    return sv.measure([_sim()], CONFIG, _params(), setups=setups, tables_for=lambda _m: _tables(), **kwargs)


def test_step_zero_value_is_the_mean_value_of_the_live_learners() -> None:
    obs = _env_obs()
    moved = jnp.asarray(obs.position).at[1].add(900.0)
    obs = obs._replace(position=moved)
    _, value = AreaNet().apply(_params(), obs.area_features, obs.area_mask, flat_input(obs))
    alive = np.asarray(obs.alive)
    expect = float(np.asarray(value)[alive].mean())
    assert alive.any()
    assert sv.step_zero_value(AreaNet(), _params(), obs) == pytest.approx(expect)
    half = alive.copy()
    half[0] = False
    values = np.asarray(value)
    assert values[0].tolist() != values[1].tolist()
    assert sv.step_zero_value(AreaNet(), _params(), obs._replace(alive=half)) == pytest.approx(
        float(values[half].mean())
    )
    dead = obs._replace(alive=np.zeros_like(alive))
    assert sv.step_zero_value(AreaNet(), _params(), dead) == 0.0


def test_correlation_of_a_followed_series_is_one_and_of_a_flat_one_is_none() -> None:
    assert sv.correlation([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]) == (1.0, 1.0)
    assert sv.correlation([1.0, 2.0, 3.0, 4.0], [-1.0, -2.0, -3.0, -4.0]) == (-1.0, 1.0)
    assert sv.correlation([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]) == (None, None)
    assert sv.correlation([1.0, 2.0], [1.0, 2.0]) == (None, None)


def test_the_pair_value_and_result_are_the_first_seat_minus_the_second_over_two() -> None:
    pair = sv.Pair("r", (("frag", 1),), ("take", "hold"), 0.75, -0.25, 1.0, 0.5)
    assert pair.value == pytest.approx(0.5)
    assert pair.result == pytest.approx(0.25)


def test_the_report_groups_every_pair_by_region_and_kit_pair() -> None:
    document = _measure(setups=2, kits=[sv.parse_kit("frag=1"), sv.parse_kit("frag=1,smoke=1")])
    assert document["schema"] == "level1_setup_value"
    assert document["schema_version"] == 1
    assert document["all"]["pairs"] == 4
    assert sorted(document["by_kit_pair"]) == ["frag=1", "frag=1,smoke=1"]
    assert all(v["pairs"] == 2 for v in document["by_kit_pair"].values())
    assert sum(v["pairs"] for v in document["by_region"].values()) == 4
    assert len(document["pairs"]) == 4
    assert all(p["score_first_seat"] in (0.0, 0.25, 0.5, 0.75, 1.0) for p in document["pairs"])


def test_the_same_inputs_give_the_same_bytes() -> None:
    first = sv.report_bytes(_cached(3, 5))
    assert first == sv.report_bytes(_measure(seed=5))
    json.loads(first)


def test_a_different_seed_plays_different_setups() -> None:
    assert sv.report_bytes(_cached(3, 5)) != sv.report_bytes(_cached(3, 6))


def test_the_value_is_read_from_the_learner_seat_in_each_game() -> None:
    """Different weights give different step-0 values, so the report reads the network, not a constant."""
    other = jax.tree.map(lambda x: x + 0.5, _params())
    a = _measure(2)["pairs"]
    b = sv.measure([_sim()], CONFIG, other, setups=2, tables_for=lambda _m: _tables())["pairs"]
    assert [p["value_first_seat"] for p in a] != [p["value_first_seat"] for p in b]


def test_a_bad_kit_or_no_setups_is_refused() -> None:
    with pytest.raises(ExamError):
        sv.parse_kit("frag")
    with pytest.raises(ExamError):
        sv.parse_kit("frag=-1")
    with pytest.raises(ExamError):
        _measure(setups=0)


def test_each_games_value_is_the_critic_on_the_learners_own_first_observation() -> None:
    config = replace(CONFIG, opponents="goals")
    sim_map, _, seed = group_inputs([_sim()], config, 0, 5)
    learners, opponents = config.team_sizes()
    net = AreaNet()
    expected = []
    for swapped in (False, True):
        mine = skill_knobs("mid", opponents if swapped else learners, seed)
        theirs = skill_knobs("mid", learners if swapped else opponents, seed + 1)
        knobs = (*theirs, *mine) if swapped else (*mine, *theirs)
        env = Level1Env(
            sim_map, config, seed, episode=Level1Episode(knobs, config.settings), explosive_tables=_tables()
        )
        expected.append(sv.step_zero_value(net, _params(), env.observation(OPPONENT_TEAM if swapped else LEARNER_TEAM)))
    pair = _cached(3, 5)["pairs"][0]
    assert pair["value_first_seat"] == pytest.approx(expected[0], abs=1e-5)
    assert pair["value_second_seat"] == pytest.approx(expected[1], abs=1e-5)
    assert expected[0] != pytest.approx(expected[1], abs=1e-5)


def test_the_command_refuses_a_run_folder_without_checkpoints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from mapgen.cli import main  # noqa: PLC0415

    assert main(["sim", "setup-value", str(tmp_path)]) == 1
    assert "level1-N checkpoint" in capsys.readouterr().err
