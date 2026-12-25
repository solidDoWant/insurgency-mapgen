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
from mapgen.sim.level1exam import ExamError, give_orders, scripted_benchmark, skill_knobs
from mapgen.sim.level1learned import critic_input, network_input
from mapgen.sim.level1trainer import policy_factory
from mapgen.sim.map import SimMap
from tests.sim.support import load_world

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
CONFIG = Level1Config(stage=LEVEL1_1V1.stage, rounds=2, episode_seconds=3.0, area_rows=6)
# The net of a training run: its value head also reads when the round ends.
NET = AreaNet(critic_width=CONFIG.critic_width())

pytestmark = [pytest.mark.slow_bench, pytest.mark.usefixtures("free_compiled_loops_each_test")]


@functools.cache
def _sim() -> SimMap:
    return load_world(BSP)


@functools.cache
def _tables() -> ExplosiveTables:
    return explosives.build_tables(_sim(), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


def _env_obs() -> Any:
    env = Level1Env(_sim(), replace(CONFIG, opponents="goals"), 0, explosive_tables=_tables())
    return env.observation(LEARNER_TEAM)


@functools.cache
def _params() -> Any:
    obs = _env_obs()
    return NET.init(jax.random.PRNGKey(0), obs.area_features, obs.area_mask, network_input(obs), critic_input(obs))


def _regions() -> list[SimMap]:
    """Two regions of the fixture map under two names."""
    return [replace(_sim(), map_name="north"), replace(_sim(), map_name="south")]


@functools.cache
def _cached(per_region: int, seed: int) -> dict[str, Any]:
    """One game for each seat of each setup: the run that most tests read."""
    return _measure(per_region, seed=seed, replicates=1)


def _measure(
    per_region: int = 3, *, regions: list[SimMap] | None = None, params: Any = None, **kwargs: Any
) -> dict[str, Any]:
    return sv.measure(
        regions or _regions(),
        CONFIG,
        _params() if params is None else params,
        setups_per_region=per_region,
        tables_for=lambda _m: _tables(),
        **kwargs,
    )


def test_step_zero_value_is_the_mean_value_of_the_live_learners() -> None:
    obs = _env_obs()
    moved = jnp.asarray(obs.position).at[1].add(900.0)
    obs = obs._replace(position=moved)
    _, value = NET.apply(_params(), obs.area_features, obs.area_mask, network_input(obs), critic_input(obs))
    alive = np.asarray(obs.alive)
    expect = float(np.asarray(value)[alive].mean())
    assert alive.any()
    assert sv.step_zero_value(NET, _params(), obs) == pytest.approx(expect)
    half = alive.copy()
    half[0] = False
    values = np.asarray(value)
    assert values[0].tolist() != values[1].tolist()
    assert sv.step_zero_value(NET, _params(), obs._replace(alive=half)) == pytest.approx(float(values[half].mean()))
    dead = obs._replace(alive=np.zeros_like(alive))
    assert sv.step_zero_value(NET, _params(), dead) == 0.0


def test_correlation_of_a_followed_series_is_one_and_of_a_flat_one_is_none() -> None:
    assert sv.correlation([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]) == (1.0, 1.0)
    assert sv.correlation([1.0, 2.0, 3.0, 4.0], [-1.0, -2.0, -3.0, -4.0]) == (-1.0, 1.0)
    assert sv.correlation([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]) == (None, None)
    assert sv.correlation([1.0, 2.0], [1.0, 2.0]) == (None, None)


def test_the_pair_value_and_result_are_the_first_seat_minus_the_second_over_two() -> None:
    pair = sv.Pair("r", (("frag", 1),), ("take", "hold"), (0.75, 0.25), (-0.25, -0.75), (1.0, 0.5), (0.5, 0.5))
    assert pair.value == pytest.approx(0.5)
    assert pair.results == (0.25, 0.0)
    assert pair.result == pytest.approx(0.125)


def test_every_region_gets_the_setups_asked_for_and_a_correlation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sv, "GOALS", (("take", "hold"),))  # one goal pair, so the breakdown has 3 or more pairs
    document = _measure(3, seed=5, replicates=1)
    assert document["schema"] == "level1_setup_value"
    assert document["schema_version"] == 1
    assert document["all"]["pairs"] == 6
    assert sorted(document["by_region"]) == ["north", "south"]
    assert all(v["pairs"] == 3 for v in document["by_region"].values())
    assert list(document["by_goals"]) == ["take vs hold"]
    assert document["by_goals"]["take vs hold"]["pairs"] == 6
    assert document["within_goals"]["pairs"] == 6
    assert len(document["pairs"]) == 6
    assert "by_kit" not in document


def test_every_region_plays_every_goal_order_in_turn() -> None:
    regions = [replace(_sim(), map_name=f"r{i}") for i in range(8)]
    seen: dict[str, set[tuple[str, str]]] = {}
    for group in range(8 * 6):
        sim_map, tasks, _ = sv.setup_inputs(regions, CONFIG, group, 5)
        assert sim_map.map_name == f"r{group % 8}"
        seen.setdefault(sim_map.map_name, set()).add((tasks[0].kind, tasks[1].kind))
    assert all(len(orders) == 6 for orders in seen.values())
    assert len(seen) == 8


def test_replicates_keep_the_starts_and_change_the_play() -> None:
    config = replace(CONFIG, opponents="goals", rounds=4)
    episode = Level1Episode(skill_knobs("mid", 2, 3), config.settings)
    a = Level1Env(_sim(), config, 11, episode=episode, explosive_tables=_tables())
    b = Level1Env(_sim(), config, 11, episode=episode, explosive_tables=_tables(), play_seed=99)
    assert a.batch.paths == b.batch.paths
    assert not np.array_equal(a.batch.keys, b.batch.keys)
    assert a.seed != b.seed  # of the draws of what the players notice
    c = Level1Env(_sim(), config, 12, episode=episode, explosive_tables=_tables())
    assert not np.array_equal(a.batch.keys, c.batch.keys)


def test_each_seat_is_played_once_for_each_replicate() -> None:
    pairs = sv.play_pairs(
        _regions(),
        CONFIG,
        policy_factory(_params(), NET),
        scripted_benchmark,
        NET,
        _params(),
        kit=CONFIG.kit,
        setups=1,
        seed=5,
        replicates=2,
        tables_for=lambda _m: _tables(),
    )
    (pair,) = pairs
    assert len(pair.values_first) == len(pair.values_second) == len(pair.scores_first) == len(pair.scores_second) == 2


def test_a_region_with_fewer_than_three_setups_is_refused() -> None:
    with pytest.raises(ExamError, match="at least 3"):
        _measure(2)


def test_more_than_one_kit_adds_a_breakdown_by_kit() -> None:
    def pair(kit: str, v: float) -> sv.Pair:
        return sv.Pair("r", sv.parse_kit(kit), ("take", "hold"), (v,), (-v,), (0.5 + v,), (0.5 - v,))

    pairs = [pair("frag=1", v) for v in (0.1, 0.2, 0.3)] + [pair("frag=1,smoke=1", v) for v in (0.1, 0.2)]
    document = sv.report(pairs, seed=1, setups_per_region=5, replicates=1, checkpoint="c", config=CONFIG, skill="mid")
    assert {k: v["pairs"] for k, v in document["by_kit"].items()} == {"frag=1": 3, "frag=1,smoke=1": 2}
    assert "by_kit" not in sv.report(
        pairs[:3], seed=1, setups_per_region=3, replicates=1, checkpoint="c", config=CONFIG, skill="mid"
    )


def _pair(goals: tuple[str, str], value: float, results: tuple[float, ...]) -> sv.Pair:
    """A setup with the given results for its replicates and a value difference of `value`."""
    return sv.Pair(
        "r", (("frag", 1),), goals, (value,) * len(results), (-value,) * len(results),
        tuple(0.5 + r for r in results), tuple(0.5 - r for r in results),
    )  # fmt: skip


def test_the_value_that_follows_the_result_has_r_squared_one_and_an_interval_near_one() -> None:
    pairs = [_pair(("take", "hold"), v, (v / 4, v / 4)) for v in (-0.4, -0.2, 0.0, 0.1, 0.3, 0.4)]
    summary = sv.summarise(pairs)
    assert summary["r"] == 1.0
    assert summary["r_squared"] == 1.0
    assert summary["r_squared_interval"][0] == 1.0
    assert summary["variance"]["noise"] == 0.0
    assert summary["variance"]["setup_share"] == 1.0


def test_game_noise_is_split_from_the_setup_variance() -> None:
    # Two setups whose replicates are (0.5, -0.5) and (0.1, -0.1) have means 0 and 0 (no setup part)
    # and a noise variance of 0.5 and 0.02.
    flat = [_pair(("take", "hold"), 0.0, (0.5, -0.5)), _pair(("take", "hold"), 0.0, (0.1, -0.1))]
    split = sv.variance_split(flat)
    assert split["noise"] == pytest.approx((0.5 + 0.02) / 2, abs=1e-6)
    assert split["setup"] == 0.0
    assert split["setup_share"] == 0.0
    # Setup means 0.4 and -0.4 with replicate spread 0.1.
    spread = [_pair(("take", "hold"), 0.0, (0.5, 0.3)), _pair(("take", "hold"), 0.0, (-0.3, -0.5))]
    split = sv.variance_split(spread)
    assert split["noise"] == pytest.approx(0.02, abs=1e-6)
    assert split["setup"] == pytest.approx(0.32 - 0.01, abs=1e-6)
    one = sv.variance_split([_pair(("take", "hold"), 0.0, (0.5,)), _pair(("take", "hold"), 0.0, (0.1,))])
    assert one["noise"] is None


def test_a_value_that_only_reads_the_goal_shows_in_the_goal_breakdown() -> None:
    """The value follows the goal pair, and the results follow the goal pair, so the overall r is high; inside each
    goal pair the value says nothing, and the breakdown shows it."""
    easy, hard = ("take", "hold"), ("hold", "take")
    values = (0.1, 0.3, 0.2, 0.4, 0.0)
    unrelated = (0.2, -0.2, -0.2, 0.2, 0.0)  # uncorrelated with `values`
    pairs = [_pair(easy, 1.0 + v, (0.5 + n,)) for v, n in zip(values, unrelated, strict=True)]
    pairs += [_pair(hard, -1.0 + v, (-0.5 + n,)) for v, n in zip(values, unrelated, strict=True)]
    document = sv.report(pairs, seed=1, setups_per_region=10, replicates=1, checkpoint="c", config=CONFIG, skill="mid")
    assert document["all"]["r_squared"] > 0.8
    low, high = document["all"]["r_interval"]
    assert low < document["all"]["r"] < high
    assert high - low > 0.01
    # With the goal pairs' means taken out, the value says nothing about the result.
    assert document["within_goals"]["r_squared"] < 0.2
    inside = document["by_goals"]["take vs hold"]["r_squared"]
    assert inside is not None
    assert inside < 0.2


def test_the_same_inputs_give_the_same_bytes() -> None:
    first = sv.report_bytes(_cached(3, 5))
    assert first == sv.report_bytes(_measure(3, seed=5, replicates=1))
    json.loads(first)


def test_a_different_seed_plays_different_setups() -> None:
    assert sv.report_bytes(_cached(3, 5)) != sv.report_bytes(_cached(3, 6))


def test_the_value_is_read_from_the_learner_seat_in_each_game() -> None:
    """Different weights give different step-0 values, so the report reads the network, not a constant."""
    other = jax.tree.map(lambda x: x + 0.5, _params())
    a = _cached(3, 5)["pairs"]
    b = _measure(3, seed=5, replicates=1, params=other)["pairs"]
    assert [p["values_first_seat"] for p in a] != [p["values_first_seat"] for p in b]


def test_a_bad_kit_is_refused() -> None:
    with pytest.raises(ExamError):
        sv.parse_kit("frag")
    with pytest.raises(ExamError):
        sv.parse_kit("frag=-1")


def test_each_games_value_is_the_critic_on_the_learners_own_first_observation() -> None:
    config = replace(CONFIG, opponents="goals")
    sim_map, tasks, seed = sv.setup_inputs(_regions(), config, 0, 5)
    learners, opponents = config.team_sizes()
    expected = []
    for swapped in (False, True):
        mine = skill_knobs("mid", opponents if swapped else learners, seed)
        theirs = skill_knobs("mid", learners if swapped else opponents, seed + 1)
        knobs = (*theirs, *mine) if swapped else (*mine, *theirs)
        env = Level1Env(
            sim_map, config, seed, episode=Level1Episode(knobs, config.settings), explosive_tables=_tables()
        )
        give_orders(env, tasks, seed)  # the critic reads the order, and a game starts with one
        expected.append(sv.step_zero_value(NET, _params(), env.observation(OPPONENT_TEAM if swapped else LEARNER_TEAM)))
    pair = _cached(3, 5)["pairs"][0]
    assert pair["values_first_seat"][0] == pytest.approx(expected[0], abs=1e-5)
    assert pair["values_second_seat"][0] == pytest.approx(expected[1], abs=1e-5)
    assert expected[0] != pytest.approx(expected[1], abs=1e-5)


def test_the_command_refuses_a_run_folder_without_checkpoints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from mapgen.cli import main  # noqa: PLC0415

    assert main(["sim", "setup-value", str(tmp_path)]) == 1
    assert "level1-N checkpoint" in capsys.readouterr().err
