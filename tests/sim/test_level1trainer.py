"""The level-1 trainer: a short CPU run is repeatable for a seed and writes checkpoints that the exam plays."""

from __future__ import annotations

import functools
import json
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.atomic import write_bytes_atomic
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.league import LeagueConfig
from mapgen.sim.level1areanet import AreaNet
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Config, Level1Env, Level1Episode
from mapgen.sim.level1exam import Task, play_cell, scripted_benchmark, skill_knobs
from mapgen.sim.level1policy import Level1Policy, ScriptedLevel1Policy
from mapgen.sim.level1trainer import (
    Batch,
    Demonstrator,
    Level1TrainConfig,
    Level1TrainError,
    Rewards,
    Step,
    _flatten,
    _pad,
    _ppo_loss,
    _returns,
    _Trainer,
    _update,
    initial_params,
    load_params,
    param_bytes,
    play_recorded,
    policy_factory,
    train,
)
from mapgen.sim.map import SimMap
from mapgen.sim.settings import ROUND_SERVER
from tests.conftest import release_compiled_loops
from tests.sim.support import load_world

pytestmark = pytest.mark.xdist_group("level1trainer")

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
# The tests of the trainer play without orders (and one trains the urgency head); the contract tests ask for it.
LEVEL1 = Level1Config(stage=LEVEL1_1V1.stage, rounds=2, episode_seconds=1.0, area_rows=6, contract=False)
CONFIG = Level1TrainConfig(
    seed=5,
    iterations=2,
    episodes_per_iteration=2,
    checkpoint_every=1,
    league=LeagueConfig(pool_size=2),
)


@functools.cache
def _sim() -> SimMap:
    return load_world(BSP)


@functools.cache
def _tables() -> explosives.ExplosiveTables:
    return explosives.build_tables(_sim(), CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


def _train(level1: Level1Config, config: Level1TrainConfig, run: Path) -> None:
    train([_sim()], level1, config, run, tables_for=lambda _m: _tables())


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    dirs = (tmp_path_factory.mktemp("a"), tmp_path_factory.mktemp("b"))
    for d in dirs:
        _train(LEVEL1, CONFIG, d)
    return dirs


def _lines(run: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]


def test_the_same_seed_writes_the_same_bytes(runs: tuple[Path, Path]) -> None:
    a, b = runs
    names = sorted(p.relative_to(a).as_posix() for p in a.rglob("*") if p.is_file())
    assert names == sorted(p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file())
    for written in (
        "checkpoints/level1-00002.msgpack",
        "checkpoints/level1-00002.fingerprint.json",
        "exams/league.json",
    ):
        assert written in names
    assert "level1_train.json" in names
    assert not [n for n in names if "warm_start" in n]
    for name in names:
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_a_different_seed_trains_a_different_policy(runs: tuple[Path, Path], tmp_path: Path) -> None:
    _train(LEVEL1, replace(CONFIG, seed=6), tmp_path)
    final = "checkpoints/level1-00002.msgpack"
    assert (tmp_path / final).read_bytes() != (runs[0] / final).read_bytes()


def test_a_run_starts_from_the_initialized_policy_and_logs_only_ppo_updates(runs: tuple[Path, Path]) -> None:
    lines = _lines(runs[0])
    assert {x["phase"] for x in lines} == {"ppo"}
    assert len(lines) == CONFIG.iterations
    assert all(x["examples"] > 0 for x in lines)
    assert "warm_start" not in json.loads((runs[0] / "level1_train.json").read_text())


def test_the_first_update_starts_from_the_initialized_weights(runs: tuple[Path, Path]) -> None:
    net = AreaNet(critic_width=LEVEL1.critic_width())  # as the run makes it
    initial = initial_params([_sim()], LEVEL1, net, CONFIG.seed, tables_for=lambda _m: _tables())
    again = initial_params([_sim()], LEVEL1, net, CONFIG.seed, tables_for=lambda _m: _tables())
    other = initial_params([_sim()], LEVEL1, net, CONFIG.seed + 1, tables_for=lambda _m: _tables())
    first = load_params(runs[0] / "checkpoints" / "level1-00001.msgpack")
    final = load_params(runs[0] / "checkpoints" / "level1-00002.msgpack")
    assert all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(initial), jax.tree.leaves(again), strict=True))
    assert not all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(initial), jax.tree.leaves(other), strict=True))
    # One PPO update with a small learning rate keeps every weight close to where it started.
    spread = max(
        float(np.abs(x - y).max()) for x, y in zip(jax.tree.leaves(initial), jax.tree.leaves(first), strict=True)
    )
    assert 0.0 < spread < 0.05
    assert any(not np.array_equal(x, y) for x, y in zip(jax.tree.leaves(first), jax.tree.leaves(final), strict=True))


def test_the_exam_plays_a_written_checkpoint(runs: tuple[Path, Path]) -> None:
    params = load_params(runs[0] / "checkpoints" / "level1-00002.msgpack")
    cell = play_cell(
        [_sim()],
        LEVEL1,
        policy_factory(params),
        scripted_benchmark,
        skill="mid",
        settings=ROUND_SERVER,
        games=2,
        seed=1,
        tables_for=lambda _m: _tables(),
    )
    # A setup is played once with each seating, so the games come in pairs of rounds: two games ask for one pair.
    assert cell["games"] == 2.0 * LEVEL1.rounds
    assert 0.0 <= cell["win_rate"] <= 1.0


def test_the_pool_memory_is_the_parameter_bytes_of_each_member(runs: tuple[Path, Path]) -> None:
    summary = json.loads((runs[0] / "level1_train.json").read_text())
    params = load_params(runs[0] / "checkpoints" / "level1-00002.msgpack")
    assert summary["param_bytes"] == param_bytes(params) > 0


@pytest.mark.parametrize(
    "level1", [replace(LEVEL1, area_rows=0), replace(LEVEL1, urgency=True)], ids=["no-area-set", "urgency"]
)
def test_a_configuration_the_trainer_cannot_run_is_refused(level1: Level1Config, tmp_path: Path) -> None:
    with pytest.raises(Level1TrainError):
        _train(level1, CONFIG, tmp_path)


def _synthetic_batch(steps: int) -> Batch:
    rng = np.random.default_rng(steps)
    shape = (steps, 2, 1)
    return Batch(
        rng.random((*shape, 6, 3), dtype=np.float32),
        np.ones((*shape, 6), np.bool_),
        rng.random((*shape, 4), dtype=np.float32),
        rng.integers(0, 6, shape).astype(np.int32),
        np.full(shape, -1.8, np.float32),
        rng.standard_normal(shape).astype(np.float32),
        rng.standard_normal(shape).astype(np.float32),
        np.ones(shape, np.bool_),
    )


def test_updates_of_different_rollout_lengths_compile_once() -> None:
    trainer = _Trainer(CONFIG, LEVEL1, None, AreaNet())
    first = _synthetic_batch(5)
    trainer.params = trainer.net.init(
        jax.random.PRNGKey(0),
        first.areas.reshape(-1, 1, 6, 3)[:1],
        first.mask.reshape(-1, 1, 6)[:1],
        first.flat.reshape(-1, 1, 4)[:1],
    )
    trainer.state = trainer.optimizer.init(trainer.params)
    trainer.pending = [first]
    trainer.update()
    compiled = _update._cache_size()  # ty: ignore[missing-attribute]
    trainer.pending = [_synthetic_batch(9)]
    trainer.update()
    assert _update._cache_size() == compiled  # ty: ignore[missing-attribute]


def test_the_losses_and_the_updated_weights_are_finite(runs: tuple[Path, Path]) -> None:
    for line in _lines(runs[0]):
        assert all(np.isfinite(v) for k, v in line.items() if k not in ("phase", "step")), line
    final = load_params(runs[0] / "checkpoints" / "level1-00002.msgpack")
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(final))


def test_a_resumed_run_ends_in_the_state_of_an_unbroken_run(runs: tuple[Path, Path], tmp_path: Path) -> None:
    _train(LEVEL1, replace(CONFIG, iterations=1), tmp_path)
    train([_sim()], LEVEL1, CONFIG, tmp_path, tables_for=lambda _m: _tables(), resume=True)
    names = ["checkpoints/level1-00001.msgpack", "checkpoints/level1-00002.msgpack", "exams/league.json"]
    names += ["metrics.jsonl", "resume.msgpack"]
    for name in names:
        assert (tmp_path / name).read_bytes() == (runs[0] / name).read_bytes(), name


def test_a_fresh_start_empties_the_metrics_of_an_earlier_run(runs: tuple[Path, Path], tmp_path: Path) -> None:
    _train(LEVEL1, CONFIG, tmp_path)
    _train(LEVEL1, CONFIG, tmp_path)
    assert (tmp_path / "metrics.jsonl").read_bytes() == (runs[0] / "metrics.jsonl").read_bytes()


def test_a_stream_of_returns_ends_where_the_learner_dies() -> None:
    def step(valid: list[bool]) -> Step:
        z = np.zeros((1, 1), np.float32)
        return Step(z, z, z, z.astype(np.int32), z, z, np.array([[v] for v in valid]))

    steps = [step([True]), step([True]), step([False]), step([False])]
    reward = np.array([[1.0], [1.0], [5.0], [5.0]], np.float32)
    got = _returns(steps, reward, 0.5)[:, 0, 0]
    np.testing.assert_allclose(got, [1.5, 1.0, 0.0, 0.0])


class _StopAfter(threading.Event):
    """A stop event that reads as set from its `after`-th check on, so a test stops a run at a chosen point."""

    def __init__(self, after: int) -> None:
        super().__init__()
        self.after, self.checks = after, 0

    def is_set(self) -> bool:
        self.checks += 1
        return self.checks > self.after


RUN_FILES = [
    "checkpoints/level1-00001.msgpack",
    "checkpoints/level1-00002.msgpack",
    "exams/league.json",
    "metrics.jsonl",
    "resume.msgpack",
    "level1_train.json",
]


def _stop_then_resume(tmp_path: Path, after: int) -> None:
    stopped = train([_sim()], LEVEL1, CONFIG, tmp_path, tables_for=lambda _m: _tables(), stop=_StopAfter(after))
    assert stopped.stopped
    done = train([_sim()], LEVEL1, CONFIG, tmp_path, tables_for=lambda _m: _tables(), resume=True)
    assert not done.stopped


@pytest.mark.parametrize("after", [0, 1], ids=["before-the-first", "after-the-first"])
def test_a_run_stopped_and_resumed_ends_in_the_state_of_an_unbroken_run(
    runs: tuple[Path, Path], tmp_path: Path, after: int
) -> None:
    _stop_then_resume(tmp_path, after)
    for name in RUN_FILES:
        assert (tmp_path / name).read_bytes() == (runs[0] / name).read_bytes(), name


def test_the_resume_file_is_written_only_every_checkpoint_interval(tmp_path: Path) -> None:
    config = replace(CONFIG, iterations=3, checkpoint_every=2)
    seen: list[bool] = []
    real = _Trainer.finish_iteration

    def watch(self: _Trainer, league: Any, iteration: int, pool: Any) -> None:
        real(self, league, iteration, pool)
        seen.append((tmp_path / "resume.msgpack").exists())

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_Trainer, "finish_iteration", watch)
        train([_sim()], LEVEL1, config, tmp_path, tables_for=lambda _m: _tables())
    assert seen == [False, True, True]


def test_a_write_that_fails_leaves_the_old_file_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "checkpoints" / "x.msgpack"
    target.parent.mkdir()
    write_bytes_atomic(target, b"old")

    def broken(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk gone")

    monkeypatch.setattr(Path, "replace", broken)
    with pytest.raises(OSError, match="disk gone"):
        write_bytes_atomic(target, b"new content")
    assert target.read_bytes() == b"old"


def test_padding_rows_change_neither_the_loss_nor_the_gradients() -> None:
    trainer = _Trainer(CONFIG, LEVEL1, None, AreaNet())
    raw = _flatten(_synthetic_batch(5))
    params = trainer.net.init(jax.random.PRNGKey(0), raw.areas[:1], raw.mask[:1], raw.flat[:1])
    optimizer = trainer.optimizer
    outs = []
    for batch in (raw, _pad(raw, 64)):
        assert batch.valid.shape[0] == (10 if batch is raw else 64)
        jb = Batch(*(None if x is None else jnp.asarray(x) for x in batch))
        _, _, logged = _update(trainer.net, _ppo_loss, optimizer, CONFIG, params, optimizer.init(params), jb)
        outs.append(logged)
    for key in ("loss", "grad_norm", "policy_loss", "value_loss", "entropy"):
        np.testing.assert_allclose(outs[0][key], outs[1][key], rtol=1e-5, atol=1e-6, err_msg=key)


def test_the_jitted_learner_plays_the_same_games_as_the_eager_one(runs: tuple[Path, Path]) -> None:
    params = load_params(runs[0] / "checkpoints" / "level1-00002.msgpack")

    def cell() -> dict[str, float]:
        return play_cell(
            [_sim()],
            LEVEL1,
            policy_factory(params),
            scripted_benchmark,
            skill="mid",
            settings=ROUND_SERVER,
            games=4,
            seed=3,
            tables_for=lambda _m: _tables(),
        )

    jitted = cell()
    with jax.disable_jit():
        eager = cell()
    assert jitted["games"] == 4.0
    assert jitted == eager


def test_each_update_reports_the_distinct_setups_of_its_pairs(runs: tuple[Path, Path]) -> None:
    updates = [x for x in _lines(runs[0]) if x["phase"] == "ppo"]
    assert len(updates) == CONFIG.iterations
    assert {x["setups"] for x in updates} == {CONFIG.episodes_per_iteration // 2}


@pytest.mark.parametrize("games", [1, 3, 0])
def test_an_odd_or_empty_number_of_games_per_iteration_is_refused(games: int) -> None:
    with pytest.raises(Level1TrainError, match="even"):
        replace(CONFIG, episodes_per_iteration=games)


def test_a_swapped_game_records_the_learner_in_the_second_seat() -> None:
    seats: list[tuple[str, Task]] = []

    def learner(env: Level1Env, task: Task) -> Demonstrator:
        seats.append(("learner", task))
        return Demonstrator(env, task)

    def other(env: Level1Env, task: Task) -> Level1Policy:
        seats.append(("other", task))
        return ScriptedLevel1Policy(env, task.area)

    sim = _sim()
    area = min(a.id for a in sim.areas)
    tasks = (Task("take", area), Task("hold", area))
    episode = Level1Episode(skill_knobs("mid", 1, 0) + skill_knobs("mid", 1, 1), ROUND_SERVER)
    out = {
        swapped: play_recorded(sim, LEVEL1, learner, other, tasks, episode, 5, _tables(), Rewards(), swapped)
        for swapped in (False, True)
    }
    assert seats == [("learner", tasks[0]), ("other", tasks[1]), ("other", tasks[0]), ("learner", tasks[1])]
    for score, _kills, _deaths, steps, reward, _ends in out.values():
        assert np.isin(score, (0.0, 0.5, 1.0)).all()
        assert any(s.valid.any() for s in steps)
        # The time term is paid to the learner's living bots in either seat.
        assert (reward[0] != 0.0).all()


class _Probe(Demonstrator):
    """The scripted learner that also checks each observation it is given is its own team's."""

    seat = LEARNER_TEAM
    mismatches = 0
    calls = 0

    def __call__(self, obs: Any) -> Any:
        _Probe.calls += 1
        theirs = self.env.observation(self.seat)
        if not np.array_equal(np.asarray(obs.area_features), np.asarray(theirs.area_features)):
            _Probe.mismatches += 1
        return super().__call__(obs)

    def __init__(self, env: Level1Env, task: Task) -> None:
        super().__init__(env, task)
        self.env = env


def test_a_learner_in_either_seat_is_scored_and_paid_for_its_own_side() -> None:
    """The same world is played twice with the same scripted play: the learner in the second seat (swapped), then in
    the first. Every figure of one game is the other's mirror, and the first seat's bots are the stronger."""
    sim = _sim()
    area = min(a.id for a in sim.areas)
    tasks = (Task("take", area), Task("hold", area))
    episode = Level1Episode(skill_knobs("high", 1, 0) + skill_knobs("low", 1, 1), ROUND_SERVER)
    config = replace(LEVEL1, rounds=4, episode_seconds=20.0)
    kills_only = Rewards(dealt=1.0, taken=0.0, teammates=0.0, goal=0.0, time=0.0)

    def other(env: Level1Env, task: Task) -> Level1Policy:
        return ScriptedLevel1Policy(env, task.area)

    games = {}
    for swapped in (True, False):
        _Probe.seat, _Probe.mismatches, _Probe.calls = (OPPONENT_TEAM if swapped else LEARNER_TEAM), 0, 0
        games[swapped] = play_recorded(sim, config, _Probe, other, tasks, episode, 5, _tables(), kills_only, swapped)
        assert _Probe.calls > 1
        assert _Probe.mismatches == 0, "the learner must be shown its own team's view"
    (score2, kills2, deaths2, _, reward2, _), (score1, kills1, deaths1, _, reward1, _) = games[True], games[False]
    # Not a draw: the stronger first seat wins and kills more.
    assert kills1.sum() > kills2.sum()
    assert (score1 != 0.5).any()
    np.testing.assert_array_equal(score2, 1.0 - score1)
    np.testing.assert_array_equal(kills2, deaths1)
    np.testing.assert_array_equal(deaths2, kills1)
    # With only the kill term paying, a round's reward is that learner's own kills.
    np.testing.assert_allclose(reward1.sum(axis=(0, 2)), kills1)
    np.testing.assert_allclose(reward2.sum(axis=(0, 2)), kills2)


class _CountingNet(AreaNet):
    """The area network that counts the calls of its `apply`, which a compiled step makes only while tracing."""

    calls: ClassVar[list[int]] = []

    def apply(self, *args: Any, **kwargs: Any) -> Any:
        _CountingNet.calls.append(1)
        return super().apply(*args, **kwargs)


def test_the_learner_traces_its_network_once_across_steps_and_policy_objects(runs: tuple[Path, Path]) -> None:
    params = load_params(runs[0] / "checkpoints" / "level1-00002.msgpack")
    env = Level1Env(_sim(), replace(LEVEL1, opponents="goals"), 1, explosive_tables=_tables())
    make = policy_factory(params, _CountingNet(critic_width=LEVEL1.critic_width()))
    task = Task("move", min(a.id for a in _sim().areas))
    _CountingNet.calls.clear()
    # The first call of a policy is its scripted opening, so each policy needs four calls for three learned steps.
    for _ in range(2):
        policy = make(env, task)
        for _ in range(4):
            env.step(policy(env.observation()))
    assert len(_CountingNet.calls) == 1


def test_a_recorded_game_adds_its_damage_to_the_concentration_of_the_learner_in_either_seat() -> None:
    from dataclasses import replace  # noqa: PLC0415

    from mapgen.sim.level1concentration import Concentration  # noqa: PLC0415

    config = replace(LEVEL1, rounds=4, episode_seconds=3.0)
    sim = _sim()
    area = min(a.id for a in sim.areas)
    tasks = (Task("take", area), Task("hold", area))
    episode = Level1Episode(skill_knobs("mid", 1, 0) + skill_knobs("mid", 1, 1), ROUND_SERVER)
    totals = {}
    for swapped in (False, True):
        total = Concentration()
        play_recorded(
            sim,
            config,
            Demonstrator,
            lambda env, task: ScriptedLevel1Policy(env, task.area),
            tasks,
            episode,
            5,
            _tables(),
            Rewards(),
            swapped,
            total,
        )
        totals[swapped] = total.totals
    assert totals[False].sum() > 0.0
    assert totals[True].sum() > 0.0


def test_league_games_played_by_worker_processes_give_the_serial_runs_rollouts_and_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from mapgen.sim.level1team import Shipped  # noqa: PLC0415
    from mapgen.sim.level1trainer import default_net  # noqa: PLC0415

    # Three iterations, a checkpoint after each: the league can draw the initialized policy, a checkpoint or the
    # benchmark.
    config = replace(CONFIG, iterations=3, episodes_per_iteration=4, league=LeagueConfig(pool_size=2))
    kept: list[Any] = []
    original = _Trainer.absorb

    def spy(self: _Trainer, steps: Any, reward: Any, ends: Any) -> None:
        kept.append((steps, reward, ends))
        original(self, steps, reward, ends)

    monkeypatch.setattr(_Trainer, "absorb", spy)
    shipped = Shipped([_sim()], [None], LEVEL1, None, default_net(LEVEL1), True, label="level-1 training")
    outcomes = {}
    # The pool first, over an empty cache: its processes and this one, holding what the serial run compiles, need more
    # memory than the stage has.
    release_compiled_loops()
    for workers in (2, 1):
        kept.clear()
        run = tmp_path / f"w{workers}"
        result = train(
            [_sim()],
            LEVEL1,
            config,
            run,
            tables_for=lambda _m: _tables(),
            workers=workers,
            shipped=shipped if workers > 1 else None,
        )
        outcomes[workers] = (run, list(kept), result.episodes)
    (serial_run, serial_rollouts, serial_episodes), (pooled_run, pooled_rollouts, pooled_episodes) = (
        outcomes[1],
        outcomes[2],
    )
    err = capsys.readouterr().err
    assert "level-1 training iteration 2: games 4/4" in err  # two setups of two games: one line per finished game
    assert "team exam" not in err
    assert {e.opponent for e in serial_episodes} - {"latest"}  # a frozen opponent was met
    assert pooled_episodes == serial_episodes
    assert len(pooled_rollouts) == len(serial_rollouts) == 12
    for (s_steps, s_reward, s_ends), (p_steps, p_reward, p_ends) in zip(serial_rollouts, pooled_rollouts, strict=True):
        assert np.array_equal(p_reward, s_reward)
        assert np.array_equal(p_ends, s_ends)
        assert len(p_steps) == len(s_steps)
        for p_step, s_step in zip(p_steps, s_steps, strict=True):
            for p_field, s_field in zip(p_step, s_step, strict=True):
                assert (p_field is None) == (s_field is None)
                if p_field is not None:
                    assert np.array_equal(p_field, s_field)
    names = sorted(p.relative_to(serial_run).as_posix() for p in serial_run.rglob("*") if p.is_file())
    for name in ("exams/league.json", "checkpoints/level1-00003.msgpack"):
        assert name in names
        assert (pooled_run / name).read_bytes() == (serial_run / name).read_bytes(), name


def test_a_pool_of_no_workers_or_with_nothing_to_start_from_is_refused(tmp_path: Path) -> None:
    with pytest.raises(Level1TrainError, match="at least 1"):
        train([_sim()], LEVEL1, CONFIG, tmp_path / "a", workers=0)
    with pytest.raises(Level1TrainError, match="shipped"):
        train([_sim()], LEVEL1, CONFIG, tmp_path / "b", workers=2)
