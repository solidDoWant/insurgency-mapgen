"""Level-1 training episodes against the league: who plays, frozen checkpoints, the record on disk, repeatable bytes."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.elo import BENCHMARK_NAME
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.league import INITIAL_POLICY_NAME, SELF_PLAY, League, LeagueConfig, LeagueError
from mapgen.sim.level1env import Level1Config, Level1Env
from mapgen.sim.level1exam import PolicyFactory, Task, play_group
from mapgen.sim.level1league import EpisodeResult, run_league_training
from mapgen.sim.level1policy import Level1Policy, ScriptedLevel1Policy
from mapgen.sim.map import SimMap
from mapgen.sim.screen import load_sim_map

# The tests share one module fixture: keep them on one worker under `--dist loadgroup`.
pytestmark = pytest.mark.xdist_group("level1league")


BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
CONFIG = Level1Config(stage=LEVEL1_1V1.stage, rounds=1, episode_seconds=1.0)
SEED = 3
LEARNER_TAG = 100  # the learner's tag at iteration `i` is `LEARNER_TAG + i`
MEMBER_TAGS = {INITIAL_POLICY_NAME: -1, BENCHMARK_NAME: -2}


@functools.cache
def _sim() -> SimMap:
    return load_sim_map(BSP)


@functools.cache
def _tables() -> ExplosiveTables:
    return explosives.build_tables(_sim(), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


class _Run:
    """One training run whose policies log the tag of the parameters they play, in the order they are built."""

    def __init__(self, run_dir: Path | None) -> None:
        self.calls: list[int] = []
        self.params = np.zeros(())  # updated in place at each iteration, as a trainer may do
        self.league = League(LeagueConfig(pool_size=2), seed=SEED)
        self.results = run_league_training(
            self.league,
            [_sim()],
            CONFIG,
            self._learner,
            self._build,
            {INITIAL_POLICY_NAME: self._factory(MEMBER_TAGS[INITIAL_POLICY_NAME]), BENCHMARK_NAME: self._factory(-2)},
            iterations=4,
            episodes_per_iteration=8,
            checkpoint_every=2,
            seed=SEED,
            run_dir=run_dir,
            tables_for=lambda _m: _tables(),
        )

    def _learner(self, iteration: int) -> Any:
        self.params[...] = LEARNER_TAG + iteration
        return self.params

    def _factory(self, tag: Any) -> PolicyFactory:
        def make(env: Level1Env, task: Task) -> Level1Policy:
            self.calls.append(int(np.asarray(tag)))  # read when played, so a moved parameter shows
            return ScriptedLevel1Policy(env, task.area)

        return make

    def _build(self, params: Any) -> PolicyFactory:
        return self._factory(params)


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> _Run:
    return _Run(tmp_path_factory.mktemp("league"))


def _expected_tag(result: EpisodeResult) -> int:
    if result.opponent == SELF_PLAY:
        return LEARNER_TAG + result.iteration
    if result.opponent in MEMBER_TAGS:
        return MEMBER_TAGS[result.opponent]
    return LEARNER_TAG + int(result.opponent.removeprefix("ckpt-"))


def test_each_episode_is_played_by_the_opponent_that_the_league_named(run: _Run) -> None:
    assert len(run.results) == 16
    # Each episode builds the learner's policy, then the opponent's, and again with the seats swapped.
    played = [tuple(run.calls[i : i + 4]) for i in range(0, len(run.calls), 4)]
    assert played == [
        (LEARNER_TAG + r.iteration, _expected_tag(r), _expected_tag(r), LEARNER_TAG + r.iteration) for r in run.results
    ]


def test_each_episode_counts_the_pair_of_games(run: _Run) -> None:
    assert {r.rounds for r in run.results} == {2 * CONFIG.rounds}


def test_all_four_kinds_of_opponent_play_and_the_pool_rolls(run: _Run) -> None:
    names = {r.opponent for r in run.results}
    assert {SELF_PLAY, INITIAL_POLICY_NAME, BENCHMARK_NAME, "ckpt-1"} <= names
    assert run.league.checkpoints == ("ckpt-1", "ckpt-3")


def test_the_first_draws_repeat_in_a_fresh_league(run: _Run) -> None:
    # The pool is fixed until the first checkpoint joins (episode 8).
    twin = League(LeagueConfig(pool_size=2), seed=SEED)
    assert [r.opponent for r in run.results][:8] == [twin.opponent(e) for e in range(8)]


def test_a_run_writes_the_league_record_with_the_pool_members_only(run: _Run, tmp_path_factory: Any) -> None:
    folder = Path(str(tmp_path_factory.getbasetemp())) / "league0"
    document = json.loads((folder / "exams" / "league.json").read_bytes())
    assert document["schema"] == {"name": "league", "version": 1}
    assert document["pool"] == [BENCHMARK_NAME, INITIAL_POLICY_NAME, "ckpt-1", "ckpt-3"]
    assert document["history"]
    for row in document["history"]:
        assert set(row["win_rate"]) <= set(document["pool"])


def test_two_runs_with_the_same_seed_write_the_same_bytes(run: _Run, tmp_path: Path, tmp_path_factory: Any) -> None:
    _Run(tmp_path)
    first = (Path(str(tmp_path_factory.getbasetemp())) / "league0" / "exams" / "league.json").read_bytes()
    assert (tmp_path / "exams" / "league.json").read_bytes() == first


@pytest.mark.parametrize("bad", ["iterations", "episodes_per_iteration", "checkpoint_every"])
def test_a_count_below_one_is_refused(bad: str) -> None:
    counts: dict[str, Any] = {"iterations": 1, "episodes_per_iteration": 2, "checkpoint_every": 1, bad: 0}
    with pytest.raises(LeagueError):
        run_league_training(
            League(),
            [_sim()],
            CONFIG,
            lambda _i: None,
            lambda _p: pytest.fail("no policy should be built"),
            {},
            seed=1,
            **counts,
        )


def test_an_odd_number_of_games_per_iteration_is_refused() -> None:
    with pytest.raises(LeagueError, match="even"):
        run_league_training(
            League(),
            [_sim()],
            CONFIG,
            lambda _i: None,
            lambda _p: pytest.fail("no policy should be built"),
            {},
            iterations=1,
            episodes_per_iteration=3,
            checkpoint_every=1,
            seed=1,
        )


def test_both_games_of_a_pair_reach_the_trainers_play() -> None:
    seen: list[bool] = []
    setups: list[tuple[Any, ...]] = []

    def play(*args: Any, **kwargs: Any) -> Any:
        seen.append(bool(kwargs.get("swapped", False)))
        # The map, learner's and opponent's tasks, episode knobs and seed; the policies differ by game.
        setups.append((args[0], args[4], args[5], args[6]))
        return play_group(*args, **kwargs)

    league = League(LeagueConfig(pool_size=2), seed=SEED)
    results = run_league_training(
        league,
        [_sim()],
        CONFIG,
        lambda _i: None,
        lambda _p: ScriptedFactory,
        {INITIAL_POLICY_NAME: ScriptedFactory, BENCHMARK_NAME: ScriptedFactory},
        iterations=2,
        episodes_per_iteration=4,
        checkpoint_every=2,
        seed=SEED,
        tables_for=lambda _m: _tables(),
        play=play,
    )
    # Four games per iteration, two setups each played with both seatings.
    assert len(results) == 4
    assert seen == [False, True] * 4
    for first, second in zip(setups[::2], setups[1::2], strict=True):
        assert first == second
    assert len({(s[1], s[3]) for s in setups}) == 4


def ScriptedFactory(env: Level1Env, task: Task) -> Level1Policy:
    return ScriptedLevel1Policy(env, task.area)
