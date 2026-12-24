from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import fingerprint, level1fights, level1team
from mapgen.sim.curriculum import LEVEL1_MANY_V_MANY, LEVEL1_RESPAWNS, StageDeclaration
from mapgen.sim.fingerprint import level0_fingerprint
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Action, Level1Config, Level1Env, Observation, no_action
from mapgen.sim.level1exam import ExamError, Task, scripted_benchmark
from mapgen.sim.level1policy import CompiledPolicy
from mapgen.sim.level1team import TeamCounts, TeamRound, hang_back, trades
from mapgen.sim.level1trainer import LEVEL0_CHECKPOINT_KEY, checkpoint_level0
from mapgen.sim.trainer import TrainConfig
from tests.conftest import release_compiled_loops
from tests.sim.film_by_steps import FilmSteps
from tests.sim.support import load_world

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
STEP = 0.1


def _round(
    steps: int,
    *,
    deaths: dict[int, int] | None = None,
    killers: dict[tuple[int, int], int] | None = None,
    positions: np.ndarray | None = None,
    sight: Sequence[tuple[int, int, int]] = (),
) -> TeamRound:
    """Agents 0, 1 are the team; 2, 3 are the enemy. `deaths` maps agent -> step of its death."""
    alive = np.ones((steps, 4), bool)
    for agent, t in (deaths or {}).items():
        alive[t:, agent] = False
    killer = np.full((steps, 4), -1, np.int32)
    for (t, victim), by in (killers or {}).items():
        killer[t, victim] = by
    seen = np.zeros((steps, 4, 4), bool)
    for t, a, b in sight:
        seen[t, a, b] = True
    pos = np.zeros((steps, 4, 3)) if positions is None else positions
    return TeamRound(STEP, np.array([True, True, False, False]), alive, pos, seen, killer)


def test_a_death_whose_killer_dies_to_a_teammate_within_the_window_is_a_trade() -> None:
    rnd = _round(100, deaths={0: 10, 2: 40}, killers={(10, 0): 2, (40, 2): 1})
    assert trades(rnd, 5.0) == (1, 1)


def test_a_killer_that_dies_after_the_window_is_not_traded() -> None:
    # 50 steps of 0.1 s is exactly the 5 s window; 51 is just outside it.
    assert trades(_round(100, deaths={0: 10, 2: 60}, killers={(10, 0): 2, (60, 2): 1}), 5.0) == (1, 1)
    assert trades(_round(100, deaths={0: 10, 2: 61}, killers={(10, 0): 2, (61, 2): 1}), 5.0) == (1, 0)


def test_the_killer_dying_to_another_enemy_is_not_a_trade() -> None:
    rnd = _round(100, deaths={0: 10, 2: 20}, killers={(10, 0): 2, (20, 2): 3})
    assert trades(rnd, 5.0) == (1, 0)


def test_the_killer_dying_in_the_same_step_counts() -> None:
    rnd = _round(50, deaths={0: 10, 2: 10}, killers={(10, 0): 2, (10, 2): 1})
    assert trades(rnd, 5.0) == (1, 1)


def test_a_death_without_an_enemy_killer_is_left_out() -> None:
    assert trades(_round(50, deaths={0: 10}), 5.0) == (0, 0)


def test_hanging_back_is_being_farther_from_the_enemy_than_every_teammate_in_contact() -> None:
    steps = 10
    pos = np.zeros((steps, 4, 3))
    pos[:, 0, 0], pos[:, 1, 0], pos[:, 2, 0] = 100.0, 500.0, 0.0  # agent 0 in contact is nearest to enemy 2
    pos[:, 3, 0] = 9000.0
    sight = [(t, 0, 2) for t in range(steps)]
    behind, eligible = hang_back(_round(steps, positions=pos, sight=sight))
    assert eligible == pytest.approx(1.0)
    assert behind == pytest.approx(1.0)
    pos[:, 1, 0] = 50.0  # now agent 1 is ahead of the teammate in contact
    behind, eligible = hang_back(_round(steps, positions=pos, sight=sight))
    assert behind == 0.0
    assert eligible == pytest.approx(1.0)


def test_a_bot_in_contact_itself_or_with_no_teammate_in_contact_does_not_count() -> None:
    steps = 5
    pos = np.zeros((steps, 4, 3))
    pos[:, 1, 0] = 800.0
    both = [(t, a, 2) for t in range(steps) for a in (0, 1)]
    assert hang_back(_round(steps, positions=pos, sight=both)) == (0.0, 0.0)
    assert hang_back(_round(steps, positions=pos)) == (0.0, 0.0)


def test_an_enemy_seeing_a_teammate_puts_it_in_contact() -> None:
    steps = 4
    pos = np.zeros((steps, 4, 3))
    pos[:, 1, 0] = 800.0
    seen_by = [(t, 2, 0) for t in range(steps)]
    behind, eligible = hang_back(_round(steps, positions=pos, sight=seen_by))
    assert behind == pytest.approx(0.4)
    assert eligible == pytest.approx(0.4)


def test_the_measures_divide_by_what_they_count() -> None:
    counts = TeamCounts()
    level1team.add_round(counts, _round(100, deaths={0: 10, 2: 40}, killers={(10, 0): 2, (40, 2): 1}), 1.0, 5.0)
    level1team.add_round(counts, _round(100, deaths={1: 10}, killers={(10, 1): 3}), 0.0, 5.0)
    measures = level1team.team_measures(counts)
    assert measures["win_rate"] == 0.5
    assert (measures["deaths"], measures["traded"], measures["trade_share"]) == (2, 1, 0.5)
    assert measures["hang_back_share"] is None


def test_the_exam_refuses_an_unknown_share_mode_and_a_one_bot_team() -> None:
    config = Level1Config(stage=LEVEL1_MANY_V_MANY.stage, rounds=2, episode_seconds=3.0)
    sim = load_world(BSP)
    with pytest.raises(ValueError, match="share_mode"):
        level1team.run([sim], config, scripted_benchmark, share_mode="all", games=4)
    one = Level1Config(stage=config.stage, rounds=2, episode_seconds=3.0, learners=1, opponents_count=1)
    with pytest.raises(ExamError):
        level1team.run([sim], one, scripted_benchmark, share_mode="none", games=4)


def test_the_exam_refuses_a_one_v_one_stage_whatever_the_team_counts() -> None:
    config = Level1Config(learners=3, opponents_count=3, rounds=2, episode_seconds=3.0)
    assert config.team_sizes() == (1, 1)
    with pytest.raises(ExamError):
        level1team.run([load_world(BSP)], config, scripted_benchmark, share_mode="none", games=4)


def test_the_exam_plays_a_scripted_policy_and_writes_the_same_bytes_twice(tmp_path: Path) -> None:
    config = Level1Config(stage=LEVEL1_MANY_V_MANY.stage, rounds=2, episode_seconds=4.0)
    sim = load_world(BSP)

    def play() -> dict[str, Any]:
        return level1team.run(
            [sim], config, scripted_benchmark, share_mode="local", games=4, tables_for=level1fights._tables
        )

    first, second = play(), play()
    assert first == second
    assert first["schema_version"] == level1team.SCHEMA_VERSION
    assert first["share_mode"] == "local"
    assert first["measures"]["rounds"] == 4
    # A policy that plays like its opponent scores exactly half over a seat-swapped pair.
    assert first["measures"]["win_rate"] == 0.5
    one, two = level1team.write(first, tmp_path / "a"), level1team.write(second, tmp_path / "b")
    assert one.read_bytes() == two.read_bytes()


@pytest.mark.parametrize("stage", [LEVEL1_MANY_V_MANY, LEVEL1_RESPAWNS])
def test_the_environment_names_an_enemy_as_the_killer_of_each_death(stage: StageDeclaration) -> None:
    config = Level1Config(stage=stage.stage, rounds=4, episode_seconds=20.0)
    sim = load_world(BSP)
    env = Level1Env(sim, replace(config, opponents="goals"), 5, explosive_tables=level1fights._tables(sim))
    task = Task("take", int(sorted(a.id for a in sim.areas)[0]))
    own, enemy = scripted_benchmark(env, task), scripted_benchmark(env, task)
    team = np.asarray(env.batch.team)
    deaths = named = 0
    while not env.done:
        counted = env.death_counts.copy()
        env.step(own(env.observation()), enemy(env.observation(OPPONENT_TEAM)))
        dead = env.death_counts > counted  # also a death that a respawn followed in the step
        for r, p in zip(*np.nonzero(dead), strict=True):
            deaths += 1
            by = int(env.killers[r, p])
            named += by >= 0
            assert by == -1 or team[by] != team[p]
        assert (env.killers[~dead] == -1).all()
    assert deaths > 0
    assert named > 0


def _no_goal(inputs: Any, state: Any, observation: Observation, call: Any) -> tuple[Action, Any, Any]:
    rounds, players = observation.alive.shape
    base = no_action(players)
    return Action(*(None if x is None else jnp.broadcast_to(x, (rounds, *x.shape)) for x in base)), state, {}


class _StandsStill(CompiledPolicy):
    """A policy with no goal: its bots stay where they start."""

    def __init__(self, env: Level1Env, task: Task) -> None:
        pass

    def compiled(self, bots: int) -> tuple[Any, Any, Any]:
        return _no_goal, {}, {}


def test_a_policy_that_stands_still_loses_and_its_own_team_is_measured() -> None:
    config = Level1Config(stage=LEVEL1_MANY_V_MANY.stage, rounds=4, episode_seconds=20.0)
    sim = load_world(BSP)
    report = level1team.run([sim], config, _StandsStill, share_mode="none", games=8, tables_for=level1fights._tables)
    measures = report["measures"]
    assert measures["win_rate"] < 0.5
    assert measures["deaths"] > 0
    assert measures["traded"] < measures["deaths"]
    # Only the standing team is shot at: the benchmark team of the same games loses fewer players.
    assert measures["deaths"] > report["benchmark_measures"]["deaths"]
    assert report["benchmark_measures"]["win_rate"] > 0.5


def test_a_living_agent_has_no_killer_so_a_respawned_one_does_not_keep_the_old_one() -> None:
    previous = jnp.array([2, 3, -1, -1], jnp.int32)  # agents 0 and 1 were killed by 2 and 3 in earlier lives
    reached = jnp.zeros((4, 4), bool).at[2, 1].set(True)  # this tick enemy 2 kills agent 1; agent 0 lives
    before = jnp.array([True, True, True, True])
    after = jnp.array([True, False, True, True])
    killer = JaxEngagement._killer_of(reached, before, after, previous)
    assert killer.tolist() == [-1, 2, -1, -1]
    # Agent 0 dies of something else this tick (no enemy rounds reached it): -1, not its old killer.
    killer = JaxEngagement._killer_of(jnp.zeros((4, 4), bool), before, after.at[0].set(False), previous)
    assert killer.tolist() == [-1, -1, -1, -1]


def test_the_recorder_sight_is_the_sight_the_environment_reports() -> None:
    config = Level1Config(stage=LEVEL1_MANY_V_MANY.stage, rounds=4, episode_seconds=20.0)
    sim = load_world(BSP)
    env = Level1Env(sim, replace(config, opponents="goals"), 5, explosive_tables=level1fights._tables(sim))
    task = Task("take", int(sorted(a.id for a in sim.areas)[0]))
    own, enemy = scripted_benchmark(env, task), scripted_benchmark(env, task)
    recorder = level1team.TeamRecorder(env)
    steps, expected = FilmSteps(env, recorder.entries), []
    team = np.asarray(env.batch.team)
    players, foes = np.flatnonzero(team == LEARNER_TEAM), np.flatnonzero(team != LEARNER_TEAM)
    seen = 0
    while not env.done:
        info = env.step(own(env.observation()), enemy(env.observation(OPPONENT_TEAM)))
        steps.step()
        alive = np.asarray(env.batch.state["alive"])
        expected.append(np.asarray(info.sees_enemy) & alive[:, players][:, :, None] & alive[:, foes][:, None, :])
        seen += int(expected[-1].sum())
    assert seen > 0
    for r, played in enumerate(recorder.rounds(steps.film(), LEARNER_TEAM)):
        assert (played.sight[1:][:, players][:, :, foes] == np.stack(expected)[:, r]).all()


def test_sight_hidden_from_the_environment_is_not_contact_even_when_the_areas_see_each_other() -> None:
    """The area visibility says everyone sees everyone; the sight memory says only agent 0 sees agent 2 now."""
    memory = object()
    last_tick = np.full((1, 4, 4), -(10**6), np.int32)
    last_tick[0, 0, 2] = 7
    batch = SimpleNamespace(
        team=np.array([0, 0, 1, 1]),
        state={
            "alive": np.ones((1, 4), bool),
            "area_index": np.zeros((1, 4), np.int64),
            "positions": np.zeros((1, 4, 3)),
        },
        _vis=np.ones((1, 1), bool),
        hooks=[memory],
        hook_state=[{"last_tick": last_tick}],
        tick=7,
    )
    env: Any = SimpleNamespace(batch=batch, _memory=memory, remembers={"step.killers": np.full((1, 4), -1, np.int32)})
    recorder = level1team.TeamRecorder(env)
    (played,) = recorder.rounds(FilmSteps(env, recorder.entries).film(), 0)
    expected = np.zeros((1, 4, 4), bool)
    expected[0, 0, 2] = True
    assert (played.sight == expected).all()


def _level0_file(root: Path, gun: int) -> Path:
    path = root / "step-00000001.msgpack"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"level0")
    document = level0_fingerprint(TrainConfig(hidden=8, orders=True))
    document["models"]["gun"] = gun
    fingerprint.write_sidecar(path, document)
    return path


def _level1_file(root: Path, below: Path | None) -> tuple[Path, dict[str, Any]]:
    path = root / "level1-00001.msgpack"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"level1")
    document = dict(
        fingerprint.level1_fingerprint(Level1Config(), None if below is None else fingerprint.read_sidecar(below))
    )
    if below is not None:
        document[LEVEL0_CHECKPOINT_KEY] = {"source": "checkpoint", "path": str(below), "sha256": "0" * 64}
    fingerprint.write_sidecar(path, document)
    return path, document


def test_the_team_exam_refuses_a_checkpoint_whose_pinned_level0_fingerprint_changed(tmp_path: Path) -> None:
    below = _level0_file(tmp_path / "run0", gun=1)
    path, stored = _level1_file(tmp_path / "run1", below)
    level1team.confirm_fingerprint(path, stored, Level1Config(), None)
    _level0_file(tmp_path / "run0", gun=2)
    with pytest.raises(ExamError, match="level-0 checkpoint it was trained over"):
        level1team.confirm_fingerprint(path, stored, Level1Config(), None)


def test_the_team_exam_keeps_a_checkpoint_with_no_level0_record_as_scripted(tmp_path: Path) -> None:
    path, stored = _level1_file(tmp_path / "run1", None)
    assert LEVEL0_CHECKPOINT_KEY not in stored
    assert checkpoint_level0(path) == {"source": "scripted"}
    level1team.confirm_fingerprint(path, stored, Level1Config(), None)


def test_a_pool_returns_each_games_scores_in_the_serial_game_order() -> None:
    config = Level1Config(stage=LEVEL1_MANY_V_MANY.stage, rounds=2, episode_seconds=4.0)
    sim = load_world(BSP)
    shipped = level1team.Shipped([sim], [None], config, None, None, True)
    serial: list[Any] = []
    pooled: list[Any] = []
    kwargs: dict[str, Any] = {"share_mode": "none", "games": 16, "tables_for": level1fights._tables}
    # The pool first, over an empty cache: its two processes and this one, holding what the serial games compile, need
    # more memory than the stage has.
    release_compiled_loops()
    level1team.run([sim], config, scripted_benchmark, workers=2, shipped=shipped, games_out=pooled, **kwargs)
    level1team.run([sim], config, scripted_benchmark, games_out=serial, **kwargs)
    assert len(serial) == 8
    assert len({repr(game) for game in serial}) > 1  # the games differ, so a changed order shows
    assert pooled == serial


def test_a_serial_run_prints_a_line_while_no_game_finishes() -> None:
    import io  # noqa: PLC0415
    import time  # noqa: PLC0415

    out = io.StringIO()
    with level1team.Progress(4, beat=True, interval=0.05, out=out) as progress:
        deadline = time.monotonic() + 10.0
        while out.getvalue().count("still working") < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        progress.done()
    lines = out.getvalue().splitlines()
    assert [line for line in lines if "still working" in line][:2] == [
        line for line in lines if line.startswith("team exam: still working, 0/4 games done, ")
    ][:2]
    assert len([line for line in lines if "still working" in line]) >= 2


def test_a_run_that_ends_before_its_total_says_where_it_stopped() -> None:
    import io  # noqa: PLC0415

    out = io.StringIO()
    with level1team.Progress(4, out=out) as progress:
        progress.done()
    last = out.getvalue().splitlines()[-1]
    assert last.startswith("team exam: stopped at 1/4 games after ")


def test_a_run_that_plays_every_game_prints_no_stopped_line() -> None:
    import io  # noqa: PLC0415

    out = io.StringIO()
    with level1team.Progress(1, out=out) as progress:
        progress.done()
    assert "stopped" not in out.getvalue()
