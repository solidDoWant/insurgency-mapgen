"""Each habit of a bot (`mapgen.sim.habits`) changes the rule it names, and 1 plays the rule as it is."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import fireperception as fp
from mapgen.sim import grenadeperception, habits, jaxguns, level1sight, stepperception
from mapgen.sim.constants import TICK
from mapgen.sim.enemyevents import RELOAD, EnemyEvents
from mapgen.sim.level1env import (
    KNOB_NAMES,
    KNOB_RANGES,
    LEARNER_TEAM,
    Level1Config,
    Level1Env,
    knobs_at,
    sample_episode,
)
from mapgen.sim.level1glances import EnemyGlances
from mapgen.sim.level1mates import MatePlaces
from mapgen.sim.settings import DEFAULT_KNOBS, HABITS, AmmoNoise, Darkness, Level0Knobs, PositionNoise, SettingsError
from mapgen.sim.skillknobs import TeamSkills
from tests.sim.level1_mind import held, put, record
from tests.sim.test_darkness import _lit, _play
from tests.sim.test_fire_perception import POSITIONS, _shots
from tests.sim.test_level1env import _config, _region_map, _tables

LOW, HIGH = 0.5, 1.5


def test_the_middle_skill_plays_every_habit_as_it_is_and_the_ends_are_the_ends_of_the_ranges() -> None:
    worst, middle, best = (knobs_at(skill) for skill in (0.0, 0.5, 1.0))
    for name in HABITS:
        assert getattr(middle, name) == getattr(DEFAULT_KNOBS, name) == 1.0
        if name == "map_period":
            assert worst.map_period == best.map_period == 1.0
        else:
            assert {getattr(worst, name), getattr(best, name)} == set(KNOB_RANGES[name])
    assert (best.place_error, best.callouts, best.map_look) == (0.5, 1.6, 0.5)


def test_the_habits_of_an_episode_leave_the_older_draws_as_they_were() -> None:
    config = Level1Config()
    rng = np.random.default_rng(np.random.SeedSequence([4, 1]))
    old = [n for n in KNOB_NAMES if n not in HABITS]
    expected = [[float(rng.uniform(*KNOB_RANGES[n])) for n in old] for _ in range(6)]
    drawn = sample_episode(config, 4, 6).knobs
    assert [[getattr(k, n) for n in old] for k in drawn] == expected
    values = np.array([[getattr(k, n) for n in HABITS] for k in drawn])
    assert len(np.unique(values)) == values.size
    for column, name in enumerate(HABITS):
        assert ((values[:, column] >= KNOB_RANGES[name][0]) & (values[:, column] <= KNOB_RANGES[name][1])).all()


def test_a_habit_that_is_no_positive_number_is_refused() -> None:
    for value in (0.0, -1.0, float("nan")):
        with pytest.raises(SettingsError, match="notice"):
            Level0Knobs(notice=value)


def test_a_stock_bot_and_a_batch_without_habits_have_1() -> None:
    table = habits.matrix([Level0Knobs(notice=0.5)] * 2, 3, stock=[False, True, False])
    assert table[:, HABITS.index("notice")].tolist() == [0.5, 1.0, 1.0]
    assert habits.of({}, "notice") == 1.0
    assert habits.of({habits.STATE: table}, "notice").tolist() == [0.5, 1.0, 1.0]


# -- the fire a bot sees and hears


def _fire(now: float, buffers: Any = None, shots: Any = None, seed: int = 0, **habit: Any) -> fp.FireBuffers:
    return fp.observe_fire(
        fp.empty_buffers(3) if buffers is None else buffers,
        _shots() if shots is None else shots,
        now=now,
        players=jnp.array([1, 2, 3]),
        positions=jnp.asarray(POSITIONS),
        yaw=jnp.zeros(3, jnp.float32),
        alive=jnp.ones(3, bool),
        impact_visible=jnp.array([[True, True], [False, False], [True, True]]),
        origin_visible=jnp.zeros((3, 2), bool),
        key=jax.random.PRNGKey(seed),
        noise=PositionNoise(near=4.0, per_range=0.0, fire_time=0.0),
        **habit,
    )


def test_place_error_scales_what_fire_a_bot_hears_and_sees() -> None:
    twice = jnp.array([2.0, 1.0, 1.0])
    one, two = _fire(1.0), _fire(1.0, place_error=twice)
    true_yaw = np.degrees(np.arctan2(-POSITIONS[1, 1], -POSITIONS[1, 0]))
    off = [(float(b.heard_yaw[0, 0]) - true_yaw + 180.0) % 360.0 - 180.0 for b in (one, two)]
    assert off[1] == pytest.approx(2.0 * off[0], abs=1e-2)
    where = [np.asarray(b.seen_fire_position[0, 0]) - [1000.0, 0.0, 0.0] for b in (one, two)]
    assert where[1] == pytest.approx(2.0 * where[0], abs=1e-2)
    # The others keep their own error.
    assert np.array_equal(np.asarray(one.seen_fire_position[2]), np.asarray(two.seen_fire_position[2]), equal_nan=True)


def test_fire_memory_sets_how_long_and_how_many_shots_stay() -> None:
    memory = jnp.array([LOW, 1.0, HIGH])
    silent = _shots()._replace(live=jnp.zeros(2, bool))
    first = _fire(1.0, memory=memory)
    for later, kept in (
        (1.0 + 0.4 * fp.RECENT_SECONDS, [True, True]),
        (1.0 + 0.8 * fp.RECENT_SECONDS, [False, True]),
        (1.0 + 1.3 * fp.RECENT_SECONDS, [False, True]),
        (1.0 + 1.6 * fp.RECENT_SECONDS, [False, False]),
    ):
        after = _fire(later, first, silent, memory=memory)
        assert np.isfinite(np.asarray(after.seen_fire_time)[[0, 2], 0]).tolist() == kept
    buffers = None
    for i in range(fp.SLOTS + 2):
        buffers = _fire(1.0 + 0.3 * i, buffers, memory=memory)
    assert buffers is not None
    rows = np.isfinite(np.asarray(buffers.seen_fire_time)).sum(axis=1)
    assert rows[0] == np.ceil(LOW * fp.SLOTS)
    assert rows[2] == fp.SLOTS


def test_place_error_scales_the_error_of_a_heard_step() -> None:
    def hear(error: Any) -> Any:
        return stepperception.hear_steps(
            stepperception.empty_buffers(2, 3),
            made=jnp.asarray([True, False, False]),
            volume=jnp.asarray([1.0, 0.0, 0.0]),
            climbing=jnp.zeros(3, bool),
            now=7.0,
            players=jnp.asarray([1, 2]),
            positions=jnp.asarray([[200.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 50.0, 0.0]]),
            alive=jnp.ones(2, bool),
            walled=jnp.zeros((2, 3), bool),
            key=jax.random.PRNGKey(3),
            place_error=error,
        )

    one, two = hear(1.0), hear(jnp.asarray([[2.0], [1.0]]))
    assert float(two.yaw[0, 0]) == pytest.approx(2.0 * float(one.yaw[0, 0]), rel=1e-4)
    assert float(two.distance[0, 0]) - 200.0 == pytest.approx(2.0 * (float(one.distance[0, 0]) - 200.0), rel=1e-3)
    assert float(two.yaw[1, 0]) == float(one.yaw[1, 0])


def test_fire_memory_sets_how_long_a_heard_step_stays() -> None:
    now = 20.0
    ago = np.array([0.3, 0.8, 1.4, 1.7]) * fp.RECENT_SECONDS
    heard = np.broadcast_to((now - ago).astype(np.float32), (1, 3, 4))
    buffers = stepperception.StepBuffers(heard, np.zeros_like(heard), np.ones_like(heard))
    mates = np.zeros((3, 4), bool)
    rows = stepperception.rows(buffers, now=now, mates=mates, memory=np.array([LOW, 1.0, HIGH]))
    assert rows.known[0].sum(axis=-1).tolist() == [1, 2, 3]
    assert rows.ago[0, 2, :3] == pytest.approx(ago[:3], abs=1e-5)


def test_a_heard_landing_is_placed_and_remembered_by_the_habits() -> None:
    made = np.array([[True]])
    where, places = np.zeros((1, 1, 3)), np.zeros((1, 2, 3))
    places[:, :, 0] = -300.0
    alive = np.ones((1, 2), bool)

    def log(**habit: Any) -> grenadeperception.SoundLog:
        out = grenadeperception.SoundLog(1, 2, jax.random.PRNGKey(2), **habit)
        sounds = grenadeperception.Sounds(made, where, np.array([[-1]]), np.array([[75.0]]))
        assert out.hear(sounds, tick=10, positions=places, alive=alive).all()
        return out

    one, two = log(), log(place_error=np.array([2.0, 1.0]), memory=np.array([HIGH, LOW]))
    assert two._bearing[0, 0, 0] == pytest.approx(2.0 * one._bearing[0, 0, 0])
    assert two._bearing[0, 1, 0] == one._bearing[0, 1, 0]
    span = grenadeperception.RECENT_SECONDS / TICK
    for share, known in ((0.4, [True, True]), (0.8, [True, False]), (1.4, [True, False]), (1.6, [False, False])):
        rows = two.rows(np.arange(2), tick=10 + round(share * span), alive=alive)
        assert rows.known[0, :, 0].tolist() == known


# -- what a bot reads off an enemy


def test_misread_scales_how_often_a_bot_reads_armour_and_weapon_wrongly() -> None:
    rounds = 4000
    most = np.array([LOW, HIGH, 1.0], np.float32)[None, :, None] * 0.5
    glances = EnemyGlances(rounds, 3, ["m4a1"] * 3, 3, armour=most, weapon=most)
    sees = np.zeros((rounds, 3, 3), bool)
    sees[:, [0, 1], 2] = True
    places = np.broadcast_to(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [4000.0, 0.0, 0.0]]), (rounds, 3, 3))
    glances.watch(1, sees, places, np.zeros((rounds, 3), int))
    for shift in (glances.armour_shift, glances.weapon_shift):
        assert np.mean(shift[:, 0, 2] > 0) == pytest.approx(0.25, abs=0.03)
        assert np.mean(shift[:, 1, 2] > 0) == pytest.approx(0.75, abs=0.03)


def test_notice_scales_the_chance_to_notice_an_event_and_stops_at_1() -> None:
    rounds = 4000
    events = EnemyEvents(rounds, [0, 1], [2], 1, notice=np.array([LOW, HIGH]))
    nothing = np.zeros((rounds, 3), bool)
    reloading = nothing.copy()
    reloading[:, 2] = True
    events.update(
        5,
        shots=np.zeros((rounds, 3), int),
        reloading=reloading,
        hurt=nothing,
        died=nothing,
        sight=np.ones((rounds, 2, 1), bool),
        positions=np.zeros((rounds, 3, 3)),
        covered=None,
    )
    noticed = (events.at[:, :, 0, RELOAD] == 5).mean(axis=0)
    assert noticed[0] == pytest.approx(0.45, abs=0.03)
    assert noticed[1] == 1.0  # 0.9 x 1.5 is above 1


# -- the tactical map


def test_map_period_and_map_look_set_when_a_player_reads_the_map() -> None:
    skills = TeamSkills(map_period=5.0, map_look=1.0)
    period, look = np.array([1.0, LOW, 1.0]), np.array([1.0, 1.0, 2.0])
    mates = MatePlaces(1, [2, 2, 2], 7, skills, None, map_period=period, map_look=look)
    world: dict[str, Any] = {
        "alive": np.ones((1, 3), bool),
        "positions": np.zeros((1, 3, 3), np.float32),
        "velocity": np.zeros((1, 3, 3), np.float32),
        "sees_enemy": np.zeros((1, 3), bool),
    }
    reads: list[list[int]] = [[], [], []]
    for tick in range(400):
        mates.update(tick, **world)
        for player in range(3):
            if mates.tick[0, player, (player + 1) % 3] == tick:
                reads[player].append(tick)
    gaps = [set(np.diff(r).tolist()) for r in reads]
    assert gaps == [{round(s / TICK)} for s in (5.0 + 1.0, 2.5 + 1.0, 5.0 + 2.0)]


# -- the batch: darkness and the rounds in the gun


def test_poor_light_scales_how_often_a_target_in_the_dark_is_missed(monkeypatch: pytest.MonkeyPatch) -> None:
    from mapgen.sim import jaxbatch  # noqa: PLC0415

    dark = Darkness(full_light=100.0, per_dark=0.0, miss_dark=0.6)
    start = jaxbatch.JaxBatch.__init__

    def seen(factor: float) -> float:
        def with_habit(self: Any, *args: Any, **kw: Any) -> None:
            start(self, *args, **kw)
            table = np.ones((*np.shape(self.state["alive"]), len(HABITS)), np.float32)
            table[..., HABITS.index("poor_light")] = factor
            self.state[habits.STATE] = table

        monkeypatch.setattr(jaxbatch.JaxBatch, "__init__", with_habit)
        state = _play(_lit(0.0), dark, rounds=400).hook_state[-1]
        key = next(k for k in state if k.startswith("state."))
        return float(np.any(np.asarray(state[key]) != 0.0, axis=-1).mean())

    less, plain, always = seen(LOW), seen(1.0), seen(10.0)
    assert less > plain + 0.1
    assert always == 0.0  # the chance to miss stops at 1


def test_poor_light_scales_the_chance_to_make_out_a_thing_on_the_ground_in_the_dark() -> None:
    agents = 2
    config = Level1Config(learners=1, opponents_count=1, rounds=1, low_light=Darkness(miss_dark=0.4))
    env = Level1Env(_region_map(), config, 0, explosive_tables=_tables())
    env._habits = np.ones((agents, len(HABITS)), np.float32)
    env._habits[:, HABITS.index("poor_light")] = [LOW, 10.0]
    state = {
        **{k: jnp.zeros((1, agents), bool) for k in ("siderail_on", "night_vision_order", "night_vision_gear")},
        "siderail_kind": jnp.zeros((1, agents), jnp.int32),
        "low_light_strength": jnp.ones(1),
    }
    who = env._onlookers()._replace(state=state, view_yaw=jnp.zeros((1, agents)))
    dark = env.batch.low_light
    assert dark is not None
    chance = np.asarray(level1sight.chance_in_the_dark(who, jnp.ones((1, 1, 3)), jnp.zeros((1, 1)), dark))[0, :, 0]
    assert chance == pytest.approx([1.0 - 0.4 * LOW, 0.0], abs=1e-6)  # the chance to miss stops at 1


def test_ammo_error_scales_the_error_of_the_count() -> None:
    agents = 4000
    shots, zeros = jnp.ones(agents, jnp.int32), jnp.zeros(agents, jnp.int32)
    gun = {"estimate": jnp.full(agents, 30.0), "burst": zeros}
    scale = jnp.where(jnp.arange(agents) < agents // 2, 0.3, 3.0)
    left = jaxguns._estimate_after(
        gun,
        shots,
        jnp.full(agents, -1),
        jax.random.PRNGKey(0),
        AmmoNoise(shot=0.5, under_fire=0.0, per_burst_round=0.0),
        present=jnp.ones(agents, bool),
        scale=scale,
    )
    off = np.asarray(left) - 29.0
    assert np.std(off[: agents // 2]) == pytest.approx(0.15, rel=0.1)
    assert np.std(off[agents // 2 :]) == pytest.approx(1.5, rel=0.1)


# -- the level-1 environment


def _env(**habit: tuple[float, float]) -> Level1Env:
    """Two learners against two opponents; each habit has a value for each bot of a team."""
    config = _config(1, combat=True)
    episode = sample_episode(config, 3, 4)
    knobs = tuple(replace(DEFAULT_KNOBS, **{n: v[i % 2] for n, v in habit.items()}) for i in range(4))
    return Level1Env(_region_map(), config, 3, explosive_tables=_tables(), episode=replace(episode, knobs=knobs))


def test_callouts_and_callout_delay_set_who_calls_and_when() -> None:
    env = _env(callouts=(LOW, HIGH), callout_delay=(HIGH, LOW), place_error=(1.0, 2.0))
    skills = env.config.team_skills
    count = env.batch.team.size
    team = np.asarray(env.batch.team)
    sees = np.broadcast_to(team[:, None] != team, (env.config.rounds, count, count))
    alive = np.ones((env.config.rounds, count), bool)
    # A draw between the chances of the two bots, and the middle of the jitter.
    call = np.full((6, env.config.rounds, count), 0.5)
    call[0] = skills.callout_chance
    put(env, "call.due", -1)
    put(env, "past.tick", -1)  # a new sighting
    record(env, 100, call=call, sees=sees, alive=alive)
    due = held(env, "call.due").max(axis=1)
    assert (due[:, 0::2] == -1).all()
    assert (due[:, 1::2] == 100 + round(skills.callout_delay * LOW / TICK)).all()
    call[0] = 0.0
    put(env, "call.due", -1)
    put(env, "past.tick", -1)  # a new sighting
    record(env, 100, call=call, sees=sees, alive=alive)
    assert (held(env, "call.due").max(axis=1)[:, 0::2] == 100 + round(skills.callout_delay * HIGH / TICK)).all()
    # The error of the places it tells is the caller's.
    size = np.abs(held(env, "call.error")).max(axis=(1, -1))
    assert (size[:, 1::2] == 2.0 * size[:, 0::2]).all()


def test_the_network_reads_every_knob_of_its_own_bot() -> None:
    env = _env(notice=(0.4, 1.6))
    knobs = np.asarray(env.observation().knobs)
    learners = np.flatnonzero(env.batch.team == LEARNER_TEAM)
    assert knobs.shape[-1] == len(KNOB_NAMES)
    assert knobs[..., KNOB_NAMES.index("notice")].ravel()[: len(learners)] == pytest.approx([0.4, 1.6])


def test_another_value_of_a_habit_is_no_other_program() -> None:
    from mapgen.sim.jaxbatch import step_traces  # noqa: PLC0415

    first = _env()
    first.play(None, seconds=0.5)
    before = step_traces()
    second = _env(**{name: KNOB_RANGES[name] for name in HABITS})
    second.play(None, seconds=0.5)
    assert step_traces() == before
