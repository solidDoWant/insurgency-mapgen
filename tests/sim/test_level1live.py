"""The live level-1 exam with a level 0 behind the learners' seat: the recording and the observations."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.sim import level1exam, startup
from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.grenadeenv import ALL_FUSES, ENTITIES, FUSE_STARTS
from mapgen.sim.hullfield import HullField
from mapgen.sim.level0hook import scripted_level0
from mapgen.sim.level0order import to_intents
from mapgen.sim.level1env import LEARNER_TEAM, Level0Plug, Level1Config, Level1Env, Level1EnvError
from mapgen.sim.level1exam import LiveLevel0
from mapgen.sim.level1film import Film
from mapgen.sim.level1observations import _SLOTS, Counts, Recorder, observations
from mapgen.sim.settings import GameSettings
from tests.sim.film_by_steps import FilmSteps
from tests.sim.test_level0hook import _fixture_field
from tests.sim.test_level1env import _config, _region_map, _region_world, _tables, no_action_batch

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")

CONFIG = Level1Config(stage=LEVEL1[1].stage, learners=2, opponents_count=2, rounds=2, episode_seconds=3.0)
MEASURED = ("exposure", "misses", "grenade_landing", "intent_error")


def _field(_map: Any) -> HullField:
    return _fixture_field()


def _live() -> LiveLevel0:
    return LiveLevel0(Level0Plug(scripted_level0), _field)


def _counts(live: bool) -> Counts:
    counts = Counts()
    level1exam.play_cell(
        [_region_world()],
        CONFIG,
        level1exam.scripted_benchmark,
        level1exam.scripted_benchmark,
        skill="mid",
        settings=GameSettings(),
        games=4,
        seed=level1exam.EXAM_SEED,
        tables_for=lambda _m: _tables(),
        observed=counts,
        level0=_live() if live else None,
    )
    return counts


def _cell(live: bool, *, limits: Any = None, previous: Any = None) -> dict[str, Any]:
    """The observations of the policy's rounds of one cell: what `level1exam.run` reports for a skill setting."""
    return observations(_counts(live), limits, previous)


def test_an_exam_over_a_level0_records_the_policy_in_both_seats() -> None:
    counts = _counts(True)
    assert counts.played == _counts(False).played > 0
    assert counts.with_intent == counts.played


def test_a_live_exam_with_a_level0_measures_every_new_observation() -> None:
    entries = _cell(True)
    for name in MEASURED:
        assert "not_measured" not in entries[name], name
    assert entries["intent_error"]["path_steps"] > 0
    assert entries["misses"]["rounds_fired"] >= entries["misses"]["rounds_hit"]


def test_a_live_exam_without_a_level0_leaves_the_new_observations_not_measured() -> None:
    entries = _cell(False)
    for name in ("misses", "grenade_landing", "intent_error"):
        assert "not_measured" in entries[name]
    assert "not_measured" not in entries["exposure"]


def test_the_live_observations_are_the_same_on_two_runs() -> None:
    assert dumps(_cell(True)) == dumps(_cell(True))


def _recorded() -> Any:
    env = Level1Env(
        _region_map(),
        CONFIG,
        3,
        explosive_tables=_tables(),
        level0=Level0Plug(scripted_level0),
        hull_field=_fixture_field(),
    )
    recorder = Recorder(env, LEARNER_TEAM, "take", env.sim_map.areas[0].id)
    steps = FilmSteps(env, recorder.entries, sight=True)
    for _ in range(12):
        env.step(no_action_batch(env))
        steps.step()
    return recorder.recordings(steps.film())


def test_the_recording_holds_the_rounds_the_throws_and_the_intent_trace() -> None:
    for rec in _recorded():
        assert rec.rounds is not None
        assert rec.hits is not None
        assert rec.throw_share is not None
        assert rec.throw_dwell is not None
        assert rec.intent is not None
        assert rec.rounds.shape == rec.alive.shape
        assert (rec.hits <= rec.rounds).all()
        assert np.isfinite(rec.intent.position).all()


def test_the_intent_alert_fires_in_a_live_exam_when_the_error_grows_by_more_than_a_quarter() -> None:
    path = _cell(True)["intent_error"]["path_error"]
    slight = {"path_error": path / 1.2, "aim_error": None}
    large = {"path_error": path / 1.3, "aim_error": None}
    assert _cell(True, previous=slight)["intent_error"]["grown"] == []
    grown = _cell(True, previous=large)["intent_error"]
    assert grown["grown"] == ["path_error"]
    assert grown["alert"]


def test_the_intent_alert_fires_in_a_live_exam_when_the_error_is_over_the_limit() -> None:
    entry = _cell(True, limits={"path_error": 0.0})["intent_error"]
    assert entry["over_limit"] == ["path_error"]
    assert entry["alert"]


def _fires_and_throws(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    """A level 0 that holds the trigger and throws a grenade at the area with id 9 (index 4), whatever the order."""
    del params, own
    return to_intents(order)._replace(fire=jnp.bool_(True), throw_kind=jnp.int32(0), throw_area=jnp.int32(9)), carry


def _fight(plug: Level0Plug) -> tuple[Recorder, Film]:
    env = Level1Env(
        _region_map(),
        _config(1, opponents="shooting"),
        3,
        explosive_tables=_tables(),
        level0=plug,
        hull_field=_fixture_field(),
    )
    recorder = Recorder(env, LEARNER_TEAM, "take", env.sim_map.areas[0].id)
    steps = FilmSteps(env, recorder.entries, sight=True)
    for _ in range(80):
        env.step(no_action_batch(env))
        steps.step()
    return recorder, steps.film()


def _fought(plug: Level0Plug) -> list[Any]:
    recorder, film = _fight(plug)
    return recorder.recordings(film)


def _only_fires(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    """A level 0 that holds the trigger, whatever the order."""
    del params, own
    return to_intents(order)._replace(fire=jnp.bool_(True)), carry


def test_the_recording_counts_the_rounds_fired_and_the_rounds_that_hit() -> None:
    """The rounds are those that leave the magazines, and a round hits in the ticks in which somebody loses health. No
    grenade is thrown: a thrower has no hand for its gun for most of such a short fight, and a blast hurts too."""
    # Long enough for the guns to be racked first.
    config = replace(_config(1, opponents="shooting"), episode_seconds=8.0)
    env = Level1Env(
        _region_map(),
        config,
        3,
        explosive_tables=_tables(),
        level0=Level0Plug(_only_fires),
        hull_field=_fixture_field(),
    )
    recorder = Recorder(env, LEARNER_TEAM, "take", env.sim_map.areas[0].id)
    steps = FilmSteps(env, recorder.entries, sight=True)

    def seen() -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        gun = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
        return np.asarray(gun["gun_clip"]).copy(), np.asarray(env.batch.state["health"]).copy()

    states = [seen()]
    for _ in range(80):
        env.step(no_action_batch(env))
        steps.step()
        states.append(seen())
    clips, health = (np.stack(values) for values in zip(*states, strict=True))
    for r, rec in enumerate(recorder.recordings(steps.film())):
        assert rec.rounds is not None
        assert rec.hits is not None
        left = np.maximum(-np.diff(clips[:, r], axis=0), 0)
        # The first row is the start. The recording ends with the round.
        fired, hits = rec.rounds[1:], rec.hits[1:]
        assert fired.sum() > hits.sum() > 0
        np.testing.assert_array_equal(fired, left[: len(fired)])
        hurt = (np.diff(health[:, r], axis=0) < 0).any(axis=-1)
        np.testing.assert_array_equal(hits.any(axis=-1), hurt[: len(hits)])


def test_a_grenade_that_goes_off_at_the_ordered_area_scores_one_and_has_a_dwell() -> None:
    """The throwers hold the armed grenade so that it goes off as it lands: the dwell is the flight of the landing
    table for the area they stand in, not the whole fuse."""
    landing = _tables().landing
    assert landing is not None
    ids = [int(a.id) for a in _region_map().areas]
    frag = list(ENTITIES).index("frag")
    recorder, film = _fight(Level0Plug(_fires_and_throws))
    for rec in recorder.recordings(film):
        assert rec.throw_share is not None
        assert rec.throw_dwell is not None
        thrown = np.argwhere(rec.throw_share > 0)
        assert len(thrown) >= 1
        assert float(rec.throw_share.sum()) == len(thrown)
        for step, agent in thrown:
            source = ids.index(int(rec.area[step, agent]))
            flight = float(landing.flight[source, ids.index(9), frag])
            assert 0.0 < flight < 4.0
            # The press and the blast are each rounded to a tick.
            assert float(rec.throw_dwell[step, agent]) == pytest.approx(flight, abs=TICK)
    # However long a thrower holds the grenade, it goes off one fuse (4 s) after the pin is pulled.
    last = {field: film.frames[name][-1] for field, name in _SLOTS.items() if name in film.frames}
    used = last["slot_release"] >= 0
    assert used.any()
    assert ALL_FUSES[frag] == pytest.approx(4.0)
    fused = (last["slot_blast"] - last["slot_tick"])[used] * TICK
    np.testing.assert_allclose(fused, FUSE_STARTS[frag][0] + 4.0, atol=TICK)


def test_a_level0_that_throws_nothing_scores_no_throw() -> None:
    for rec in _fought(Level0Plug(scripted_level0)):
        assert rec.throw_share is not None
        assert float(rec.throw_share.sum()) == 0.0


def _scored_throw(drop_step: int, holder_area_index: int) -> float:
    """Score one grenade ordered at area id 20 (index 1); a negative `drop_step` means it is never dropped."""
    steps = 4
    zeros = np.zeros((steps, 1, 1), dtype=np.int32)
    slot_state = zeros.copy()
    slot_state[1:] = 1
    slot_drop = zeros - 1
    if drop_step >= 0:
        slot_drop[drop_step] = 0
    stack = {
        "slot_state": slot_state,
        "slot_tick": zeros + 5,
        "slot_agent": zeros,
        "slot_target": zeros + 1,
        "slot_drop": slot_drop,
        "slot_release": zeros + 5,
        "slot_blast": zeros + 9,
        "area_index": zeros + holder_area_index,
    }
    recorder = object.__new__(Recorder)
    recorder._hook = SimpleNamespace(policies=SimpleNamespace(_ids=np.array([10, 20, 30])))
    share = np.zeros((steps, 1, 1))
    dwell = np.zeros((steps, 1, 1))
    recorder._thrown(stack, share, dwell)
    return float(share.sum())


def test_a_grenade_dropped_at_its_holders_death_scores_by_the_area_the_holder_fell_in() -> None:
    assert _scored_throw(drop_step=2, holder_area_index=0) == 0.0
    assert _scored_throw(drop_step=2, holder_area_index=1) == 1.0
    assert _scored_throw(drop_step=-1, holder_area_index=0) == 1.0


def test_a_level0_without_combat_is_refused_so_no_round_count_can_read_zero() -> None:
    with pytest.raises(Level1EnvError, match="combat"):
        Level1Env(
            _region_map(),
            _config(1, opponents="shooting", combat=False),
            3,
            explosive_tables=_tables(),
            level0=Level0Plug(scripted_level0),
            hull_field=_fixture_field(),
        )


def _scripted_maker() -> Any:
    return level1exam.scripted_benchmark


def _elo(workers: int) -> dict[str, float]:
    pool = {"scripted_benchmark": level1exam.scripted_benchmark, "other": level1exam.scripted_benchmark}
    return level1exam.elo_ratings(
        pool,
        [_region_world()],
        CONFIG,
        games=3,
        settings=GameSettings(),
        seed=level1exam.EXAM_SEED,
        tables_for=lambda _m: _tables(),
        workers=workers,
        makers=dict.fromkeys(pool, _scripted_maker),
    )


def test_elo_ratings_over_two_workers_equal_the_ratings_of_one_process() -> None:
    assert _elo(2) == _elo(1)


def test_elo_ratings_play_a_different_region_and_goal_pair_each_game(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    groups: list[int] = []
    real = level1exam.group_inputs

    def spy(regions: Any, config: Any, group: int, seed: int, *more: Any, **named: Any) -> Any:
        groups.append(group)
        return real(regions, config, group, seed, *more, **named)

    monkeypatch.setattr(level1exam, "group_inputs", spy)
    _elo(1)
    assert groups == [0, 1, 2]
    assert "elo pair 1 of 1: other vs scripted_benchmark" in capsys.readouterr().err


def test_the_setup_balance_prints_how_many_of_its_groups_it_has_played(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(startup.Ticker, "INTERVAL", 0.0)
    level1exam.setup_balance(
        level1exam.scripted_benchmark,
        [_region_world()],
        CONFIG,
        settings=GameSettings(),
        games=6,
        seed=level1exam.EXAM_SEED,
        tables_for=lambda _m: _tables(),
    )
    lines = [x for x in capsys.readouterr().err.splitlines() if "setup balance groups played" in x]
    assert lines[0].endswith("0 of 6")
    assert lines[-1].endswith("5 of 6")


def _balance(workers: int, calls: list[str] | None = None) -> bytes:
    def tables_for(sim_map: Any) -> Any:
        if calls is not None:
            calls.append(sim_map.map_name)
        return _tables()

    result = level1exam.setup_balance(
        level1exam.scripted_benchmark,
        [_region_world()],
        CONFIG,
        settings=GameSettings(),
        games=6,
        seed=level1exam.EXAM_SEED,
        tables_for=tables_for,
        workers=workers,
        makers={"scripted_benchmark": _scripted_maker},
    )
    return dumps(result)


def test_the_setup_balance_over_two_workers_gives_the_bytes_of_one_process() -> None:
    assert _balance(2) == _balance(1)


def test_the_tables_of_a_region_are_built_once_for_all_groups_of_a_pooled_setup_balance() -> None:
    calls: list[str] = []
    _balance(2, calls)
    # Six groups, one region: one build, however many tasks the workers play.
    assert len(calls) == 1
