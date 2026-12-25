"""The level-1 exam: the benchmark does not pass against itself, a stronger policy does, and bytes repeat."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, level1exam
from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.level1env import Level1Config, Level1Env, Level1Episode
from mapgen.sim.level1exam import Task
from mapgen.sim.level1learn import goals_of
from mapgen.sim.level1observations import observations
from mapgen.sim.level1policy import Level1Policy, ScriptedLevel1Policy
from mapgen.sim.map import SimMap
from tests.sim.support import load_world

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
# Contract off: the synthetic games here give no result for the cells that the contract adds, and those cells have
# their own tests (`test_level1progress.py`, `test_level1route.py`).
CONFIG = Level1Config(stage=LEVEL1_1V1.stage, rounds=6, episode_seconds=3.0, contract=False)

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")


@functools.cache
def _tables() -> ExplosiveTables:
    return explosives.build_tables(_sim(), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


@functools.cache
def _sim() -> SimMap:
    return load_world(BSP)


@pytest.fixture(autouse=True)
def _small_sweeps(monkeypatch: pytest.MonkeyPatch) -> None:
    """One setting with a range stands in for the listed ones, which have no range yet."""
    monkeypatch.setattr(level1exam, "LISTED_SETTINGS", {"capture_time": ("capture_time", False)})


def _run(
    policy: Any, warm: Any, benchmark: Any, episodes: int, elo_games: int, *, seed: int = level1exam.EXAM_SEED
) -> bytes:
    report = level1exam.run(
        policy,
        warm_start=warm,
        benchmark=benchmark,
        regions=[_sim()],
        inference_p99_ms=0.5,
        config=CONFIG,
        episodes=episodes,
        elo_games=elo_games,
        seed=seed,
        tables_for=lambda _m: _tables(),
    )
    return level1exam.report_bytes(report)


class _Strength:
    """A synthetic policy: a factory with a strength that decides the games of `_synthetic_games`."""

    def __init__(self, strength: float) -> None:
        self.strength = strength

    def __call__(self, env: Level1Env, task: Task) -> Level1Policy:
        return ScriptedLevel1Policy(env, task.area)


def _synthetic_games(  # noqa: PLR0917
    sim_map: Any,
    config: Level1Config,
    learner: Any,
    other: Any,
    tasks: Any,
    episode: Any,
    seed: int,
    tables: Any = None,
    observed: Any = None,
    swapped: bool = False,
    concentrated: Any = None,
    blasts: Any = None,
    level0: Any = None,
) -> Any:
    """Games that the stronger side wins 80% of the time, so the pass rules see a stronger policy."""
    rng = np.random.default_rng(seed)
    ours, theirs = (getattr(factory, "player", factory).strength for factory in (learner, other))
    edge = np.sign(ours - theirs)
    win = rng.random(config.rounds) < 0.5 + 0.3 * edge
    return win.astype(np.float64), win.astype(np.float64) * 2, (~win).astype(np.float64)


@functools.cache
def _synthetic(strength: float, warm: float = 0.0) -> bytes:
    # The monkeypatch fixture is per test; apply the stand-in by hand for the cached run.
    original = level1exam.play_group
    level1exam.play_group = _synthetic_games  # ty: ignore[invalid-assignment]
    try:
        return _run(_Strength(strength), _Strength(warm), _Strength(0.0), 120, 60)
    finally:
        level1exam.play_group = original


@functools.cache
def _self_exam() -> bytes:
    scripted = level1exam.scripted_benchmark
    # 24 episodes per cell are few. At 192 the learner's seat wins 0.39 to 0.41 at low skill, 0.5 at mid and 0.63 to
    # 0.64 at high (seeds 2 and 11), always against the benchmark at mid skill.
    return _run(scripted, scripted, scripted, 24, 4, seed=2)


def _load(raw: bytes) -> dict[str, Any]:
    document: dict[str, Any] = json.loads(raw)
    return document


@pytest.mark.xdist_group("level1_self_exam")
def test_the_benchmark_against_itself_wins_about_half_and_does_not_pass() -> None:
    report = _load(_self_exam())
    # Only the mid cell is the benchmark against itself: the opponent keeps mid skill in every cell.
    low, mid, high = (report["cells"]["policy"][s]["win_rate"] for s in level1exam.SKILLS)
    assert 0.35 <= mid <= 0.65
    assert low < mid < high
    assert not report["rules"]["beats_benchmark_at_every_skill"]
    assert not report["passed"]


def test_a_policy_that_beats_the_benchmark_passes() -> None:
    report = _load(_synthetic(1.0))
    assert all(report["rules"].values()), report["rules"]
    assert report["passed"]


def test_the_exam_gives_the_same_bytes_twice() -> None:
    first = _synthetic(1.0)
    _synthetic.cache_clear()
    assert _synthetic(1.0) == first


def test_a_policy_over_the_inference_budget_does_not_pass() -> None:
    report = _load(_synthetic(1.0))
    rules = level1exam.pass_rules(report, budget_ms=report["inference"]["p99_ms"])
    assert not rules["within_inference_budget"]
    assert level1exam.pass_rules(report, budget_ms=report["inference"]["p99_ms"] + 1e-6)["within_inference_budget"]


def test_a_collapse_at_one_sweep_point_fails_the_sweep_rule() -> None:
    report = _load(_synthetic(1.0))
    point = next(iter(report["sweeps"]["points"]))
    report["sweeps"]["points"][point]["win_rate"] = 0.49
    assert not level1exam.pass_rules(report, 2.0)["sweeps_stay_sensible"]


@pytest.mark.parametrize(("wins", "games", "expected"), [(55, 100, 0.4524), (550, 1000, 0.5189), (0, 10, 0.0)])
def test_wilson_lower_bound(wins: int, games: int, expected: float) -> None:
    assert level1exam.wilson_lower(wins, games) == pytest.approx(expected, abs=1e-3)


def test_skill_settings_run_from_worst_to_best_knobs() -> None:
    low, mid, high = (level1exam.skill_knobs(s, 1, 0)[0] for s in level1exam.SKILLS)
    assert low.reaction_time > mid.reaction_time > high.reaction_time
    assert low.turn_rate < mid.turn_rate < high.turn_rate
    assert level1exam.skill_knobs("mixed", 3, 4) == level1exam.skill_knobs("mixed", 3, 4)


def test_a_policy_of_unknown_goal_kind_is_refused() -> None:
    with pytest.raises(ValueError, match="not in"):
        goals_of([level1exam.Task("dance", 0)])


def test_a_policy_no_stronger_than_the_warm_start_does_not_pass() -> None:
    report = _load(_synthetic(1.0, warm=1.0))
    assert not report["rules"]["elo_over_warm_start"]
    assert not report["rules"]["beats_warm_start_at_every_skill"]
    assert not report["passed"]


def test_the_damage_of_bots_is_no_setting_to_sweep() -> None:
    # The game reads `bot_damage` in single-player modes only.
    assert "bot_damage" not in level1exam.LISTED_SETTINGS


def test_listed_settings_without_a_range_are_reported_not_swept_and_do_not_fail() -> None:
    plan, skipped = level1exam.sweep_plan(CONFIG)
    assert plan == ("capture_time",)
    assert skipped == {}
    listed = {n: (n, False) for n in ("lives_per_player", "respawn_delay")}
    listed["respawn_delay"] = ("capture_time", True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(level1exam, "LISTED_SETTINGS", listed)
        plan, skipped = level1exam.sweep_plan(CONFIG)
    assert plan == ()
    assert skipped == {"lives_per_player": "no range yet", "respawn_delay": "off in this stage"}
    report = _load(_synthetic(1.0))
    report["sweeps"] = {"points": {}, "not_swept": skipped}
    assert level1exam.pass_rules(report, 2.0)["sweeps_stay_sensible"]


def test_a_win_rate_over_the_floor_with_a_wide_interval_does_not_beat_the_benchmark() -> None:
    report = _load(_synthetic(1.0))
    assert level1exam.pass_rules(report, 2.0)["beats_benchmark_at_every_skill"]
    cell = report["cells"]["policy"]["mid"]
    cell["win_rate"], cell["wilson_lower"] = 0.56, level1exam.wilson_lower(0.56 * 20, 20)
    assert cell["wilson_lower"] < 0.5
    assert not level1exam.pass_rules(report, 2.0)["beats_benchmark_at_every_skill"]


@pytest.mark.xdist_group("level1_self_exam")
def test_the_exam_reports_observations_without_changing_the_pass_result() -> None:
    report = _load(_self_exam())
    assert report["schema_version"] == level1exam.SCHEMA_VERSION
    assert sorted(report["damage_concentration"]) == sorted(level1exam.SETTINGS_SKILLS)
    assert sorted(report["observations"]) == sorted(level1exam.SETTINGS_SKILLS)
    mid = report["observations"]["mid"]
    assert mid["take_cover"]["not_measured"]
    assert mid["engage"]["enemies_seen"] >= 0
    rules = level1exam.pass_rules(report, report["inference"]["budget_ms"])
    stripped = {k: v for k, v in report.items() if k != "observations"}
    assert level1exam.pass_rules(stripped, report["inference"]["budget_ms"]) == rules


def test_the_observations_give_the_same_bytes_twice() -> None:
    # A short exam is as deterministic as a long one; two long runs would double the file's time.
    scripted = level1exam.scripted_benchmark
    first = _run(scripted, scripted, scripted, 6, 2)
    assert _load(first)["observations"]
    assert _run(scripted, scripted, scripted, 6, 2) == first


def test_the_exam_reports_each_sides_win_share_per_region_and_goal_pair() -> None:
    scripted = level1exam.scripted_benchmark
    report = _load(_run(scripted, scripted, scripted, 6, 6))
    balance = report["setup_balance"][_sim().map_name]
    assert sorted(balance) == ["leave vs take", "move vs hold", "take vs hold"]
    for pair, cell in balance.items():
        goals = pair.split(" vs ")
        assert sorted(cell) == sorted([*goals, "draw", "rounds"])
        assert cell["rounds"] == 12
        # The report has six digits of each share.
        assert abs(cell[goals[0]] + cell[goals[1]] + cell["draw"] - 1.0) < 2e-6


def test_the_setup_balance_simulates_each_setup_once_and_credits_the_goal_that_won(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Any, ...]] = []

    def stub(sim_map: Any, config: Level1Config, policy: Any, tasks: Any, *rest: Any) -> Any:
        calls.append((sim_map.map_name, tasks, rest[1]))

        def seat_zero_score(order: Any) -> Any:
            # Seat 0 wins only when its goal is "take".
            return np.full(config.rounds, 1.0 if order[0].kind == "take" else 0.0)

        return seat_zero_score(tasks), seat_zero_score((tasks[1], tasks[0]))

    monkeypatch.setattr(level1exam, "play_group", _lopsided_games)
    monkeypatch.setattr(level1exam, "play_setup", stub)
    scripted = level1exam.scripted_benchmark
    report = _load(_run(scripted, scripted, scripted, 6, 6))
    balance = report["setup_balance"][_sim().map_name]
    assert balance["take vs hold"]["take"] == 1.0
    assert balance["leave vs take"]["take"] == 1.0
    assert balance["move vs hold"]["hold"] == 0.5
    # Six groups of six rounds, each simulated once, however many ways it is scored.
    assert len(calls) == 6
    assert len({c[2] for c in calls}) == 6
    assert sum(cell["rounds"] for cell in balance.values()) == 36


def _lopsided_games(  # noqa: PLR0917
    sim_map: Any,
    config: Level1Config,
    learner: Any,
    other: Any,
    tasks: Any,
    episode: Any,
    seed: int,
    tables: Any = None,
    observed: Any = None,
    swapped: bool = False,
    concentrated: Any = None,
) -> Any:
    """A setup that the first seat always wins, whoever sits in it."""
    won = np.float64(0.0 if swapped else 1.0)
    return np.full(config.rounds, won), np.zeros(config.rounds), np.zeros(config.rounds)


def test_a_policy_that_plays_like_its_opponent_scores_half_on_a_lopsided_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(level1exam, "play_group", _lopsided_games)
    same = level1exam.scripted_benchmark
    cell = level1exam.play_cell(
        [_sim()],
        CONFIG,
        same,
        same,
        skill="mid",
        settings=CONFIG.settings,
        games=24,
        seed=1,
        tables_for=lambda _m: None,
    )
    assert cell["win_rate"] == 0.5
    assert cell["games"] == 24


def test_each_setup_is_played_twice_with_the_policies_in_each_others_seats() -> None:
    seen: list[tuple[str, Task]] = []

    def named(name: str) -> Any:
        def make(env: Level1Env, task: Task) -> Level1Policy:
            seen.append((name, task))
            return ScriptedLevel1Policy(env, task.area)

        return make

    sim = _sim()
    area = min(a.id for a in sim.areas)
    tasks = (Task("take", area), Task("hold", area))
    episode = Level1Episode(level1exam.skill_knobs("mid", 2, 0), CONFIG.settings)
    level1exam.play_group(sim, CONFIG, named("a"), named("b"), tasks, episode, 5, _tables())
    level1exam.play_group(sim, CONFIG, named("a"), named("b"), tasks, episode, 5, _tables(), swapped=True)
    assert seen == [("a", tasks[0]), ("b", tasks[1]), ("b", tasks[0]), ("a", tasks[1])]


def test_a_swapped_group_returns_the_score_flipped_and_kills_and_deaths_swapped_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rounds = CONFIG.rounds
    score = np.resize(np.array([1.0, 0.0, 0.5]), rounds)
    kills = np.arange(rounds, dtype=np.float64) + 2.0
    deaths = np.arange(rounds, dtype=np.float64) * 3.0
    monkeypatch.setattr(level1exam.Outcome, "scores", lambda _self: (score, kills, deaths))
    sim = _sim()
    area = min(a.id for a in sim.areas)
    tasks = (Task("take", area), Task("hold", area))
    episode = Level1Episode(level1exam.skill_knobs("mid", 2, 0), CONFIG.settings)
    plain = level1exam.play_group(
        sim, CONFIG, level1exam.scripted_benchmark, level1exam.scripted_benchmark, tasks, episode, 5, _tables()
    )
    swapped = level1exam.play_group(
        sim,
        CONFIG,
        level1exam.scripted_benchmark,
        level1exam.scripted_benchmark,
        tasks,
        episode,
        5,
        _tables(),
        swapped=True,
    )
    np.testing.assert_array_equal(plain[0], score)
    np.testing.assert_array_equal(plain[1], kills)
    np.testing.assert_array_equal(plain[2], deaths)
    np.testing.assert_array_equal(swapped[0], 1.0 - score)
    np.testing.assert_array_equal(swapped[1], deaths)
    np.testing.assert_array_equal(swapped[2], kills)


def test_the_intent_limits_and_the_earlier_intent_error_reach_the_observations(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[Any, Any]] = []
    real = observations

    def spy(counts: Any, limits: Any = None, previous: Any = None) -> Any:
        seen.append((limits, previous))
        return real(counts, limits, previous)

    monkeypatch.setattr(level1exam, "observations", spy)
    monkeypatch.setattr(level1exam, "play_group", _synthetic_games)
    limits = {s: {"path_error": 50.0 + i} for i, s in enumerate(level1exam.SETTINGS_SKILLS)}
    earlier = {
        s: {"intent_error": {"path_error": 10.0 + i, "aim_error": 1.0 + i}}
        for i, s in enumerate(level1exam.SETTINGS_SKILLS)
    }
    level1exam.run(
        _Strength(1.0),
        warm_start=_Strength(0.0),
        benchmark=_Strength(0.0),
        regions=[_sim()],
        inference_p99_ms=0.5,
        config=CONFIG,
        episodes=120,
        elo_games=60,
        tables_for=lambda _m: _tables(),
        intent_limits=limits,
        previous_observations=earlier,
    )
    assert seen == [
        ({"path_error": 50.0 + i}, {"path_error": 10.0 + i, "aim_error": 1.0 + i})
        for i in range(len(level1exam.SETTINGS_SKILLS))
    ]
