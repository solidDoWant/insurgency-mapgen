"""Consolidated micro-tests: level1 c slow."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import (
    jaxbatch,
    level1guns,
    level1heads,
    level1hints,
    level1items,
    level1reports,
    level1trainer,
    level1watch,
)
from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosive_use import ALL_KINDS, GONE_OFF, KINDS
from mapgen.sim.jaxbatch import JaxBatch, as_held, peek
from mapgen.sim.jaxdrops import FREE, GRENADE, ITEM
from mapgen.sim.kitreport import ALLIES, KitReports, kit_stats
from mapgen.sim.level0loadout import ARMOUR_CLASSES
from mapgen.sim.level0order import PICKUP_DONE, PICKUP_NONE, PICKUP_NOT_FOUND
from mapgen.sim.level0tables import map_world
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Config, Level1Env, Level1Episode, _class_index
from mapgen.sim.level1exam import PolicyFactory, Task, scripted_benchmark, skill_knobs
from mapgen.sim.level1learn import Rollout
from mapgen.sim.level1learned import action_with_heads
from mapgen.sim.level1order import GoalOrder
from mapgen.sim.level1pin import Level0Spec
from mapgen.sim.level1players import Network
from mapgen.sim.level1policy import ScriptedLevel1Policy
from mapgen.sim.level1trainer import Rewards, default_net, play_recorded, policy_factory
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Env, scripted_commander
from mapgen.sim.level2pin import LowerLevels
from mapgen.sim.level2stage import scripted_defend_commander
from mapgen.sim.limits import SHARE_DELAY
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.hints_by_hand import EnemyHints
from tests.sim.items_by_hand import ByHand, Compiled
from tests.sim.level0_shared import quick_compiles
from tests.sim.lower_levels import level0_checkpoint, level1_checkpoint
from tests.sim.test_level1_cache_rounds import _cache_config
from tests.sim.test_level1_pickup_head import _logits
from tests.sim.test_level1env import _region_map
from tests.sim.test_level1env import _tables as _level1items_device_tables
from tests.sim.test_level1env import _tables as _level1reports_device_tables
from tests.sim.test_level1trainer import _sim as _level1_programs_sim
from tests.sim.test_level1trainer import _tables as _level1_programs_tables
from tests.sim.test_level2_cache import _sim as _level1_one_program_sim
from tests.sim.test_level2_cache import _tables as _level1_one_program_tables
from tests.sim.test_level2_frames import CONFIG as _level1_one_program_CONFIG
from tests.sim.watch_by_hand import ByHand as Watch

# --- test_level1_one_program ---

SECONDS = 3


@pytest.fixture(scope="module")
def lower(tmp_path_factory: pytest.TempPathFactory) -> LowerLevels:
    root = tmp_path_factory.mktemp("lower")
    level0: Level0Spec = level0_checkpoint(root)
    return LowerLevels(level1=level1_checkpoint(root, level0=level0, sights=True, player_slots=8), level0=level0)


def _level1_one_program_env(lower: LowerLevels) -> Level2Env:
    """Both sides commanded over the learned levels, on a map with its walls."""
    sim = map_world(_level1_one_program_sim(), _level1_one_program_sim().collision_mesh(player_clip=True))
    config = replace(
        _level1_one_program_CONFIG, stage=LEVEL2_STAGES[-1], opponent_commanded=True, lower=lower, rounds=2
    )
    env = Level2Env(sim, config, 4, explosive_tables=_level1_one_program_tables(), hull_field=sim.hull_field)
    assert env.batch._sight_grid is not None
    return env


def _play(env: Level2Env, seconds: int) -> list[Any]:
    attack, defend = (scripted_commander(env.sim_map, tables=env.tables), scripted_defend_commander(env.sim_map))
    return [(*env.step(attack, defend), *env.member_credit()) for _ in range(seconds)]


def _state(env: Level2Env) -> dict[tuple[int, str], Any]:
    """Every entry of the core state (-1) and of each hook's state."""
    states = enumerate((env.batch.state, *env.batch.hook_state), -1)
    return {(i, name): np.array(v) for i, state in states for name, v in jaxbatch.device_tree(state).items()}


def test_a_tick_as_one_program_gives_the_bytes_of_its_hooks_one_by_one(lower: LowerLevels) -> None:
    runs = []
    for one in (True, False):
        env = _level1_one_program_env(lower)
        assert env.batch.one_program
        env.batch.one_program = one
        paid = _play(env, SECONDS)
        assert env.level1 is not None
        read = [env.level1.observation(team) for team in np.unique(env.batch.team)]
        runs.append((_state(env), paid, read))
    (got, got_paid, got_read), (want, want_paid, want_read) = runs
    assert got.keys() == want.keys()
    differ = [k for k, v in want.items() if got[k].tobytes() != v.tobytes()]
    assert not differ
    for one_second, other in zip(got_paid, want_paid, strict=True):
        assert all((np.array_equal(a, b) for a, b in zip(one_second, other, strict=True)))
    leaves = zip(*(jaxbatch.jax.tree.leaves(r) for r in (got_read, want_read)), strict=True)
    assert all((np.asarray(a).tobytes() == np.asarray(b).tobytes() for a, b in leaves))


def test_what_the_levels_read_of_a_tick_comes_in_one_transfer(
    lower: LowerLevels, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _level1_one_program_env(lower)
    _play(env, 1)
    fetched: list[str] = []
    peek, ticks = (jaxbatch.DeviceState.peek, env.batch.tick)

    def watched(state: Any, name: str) -> Any:
        if name not in state.views and jaxbatch._held_on_device(state.raw(name)):
            fetched.append(name)
        return peek(state, name)

    monkeypatch.setattr(jaxbatch.DeviceState, "peek", watched)
    calls: list[int] = []
    frames = JaxBatch.frames
    monkeypatch.setattr(JaxBatch, "frames", lambda self, count: calls.append(count) or frames(self, count))
    _play(env, 1)
    assert calls == [1] * (env.batch.tick - ticks)
    assert not sorted(set(fetched))
    states: list[Any] = [env.batch.state, *env.batch.hook_state]
    host = {name for state in states for name in state if not jaxbatch._held_on_device(state.raw(name))}
    assert host <= {"pickup.has", "pickup.kind", "pickup.point"}


# --- test_level1_programs ---

_level1_programs_CONFIG = replace(
    _cache_config(kit=(("frag", 1),)),
    combat=True,
    opponents="goals",
    learners=2,
    opponents_count=2,
    rounds=3,
    episode_seconds=4.0,
)


def _game(config: Level1Config, opponent: str, *, swapped: bool) -> Rollout:
    sim, net = (_level1_programs_sim(), default_net(config))
    area = min(a.id for a in sim.areas)
    tasks = (Task("take", area, 0.5), Task("hold", area, 0.25))
    params, frozen = (_params(config, seed) for seed in (1, 2))

    def learner(env: Level1Env, task: Task) -> Any:
        return Network(ScriptedLevel1Policy(env, task.area), net, params, jax.random.key(3))

    other: PolicyFactory = scripted_benchmark if opponent == "scripted" else policy_factory(frozen, net)
    knobs = skill_knobs("mid", 2, 0) + skill_knobs("mid", 2, 1)
    episode = Level1Episode(knobs, ROUND_SERVER)
    return play_recorded(
        sim, config, learner, other, tasks, episode, 5, _level1_programs_tables(), Rewards(), swapped, gamma=0.99
    )


def _just_the_two(
    env: Level1Env, tasks: tuple[Task, Task], learner: PolicyFactory, other: PolicyFactory, swapped: bool
) -> tuple[tuple[Any, Any], bool]:
    """Stands in for `_seated`: a program for just the two policies that play."""
    ours, theirs = tasks[::-1] if swapped else tasks
    pair = (learner(env, ours), level1trainer.opponent_policy(env, theirs, other))
    return (pair[::-1] if swapped else pair, False)


def _params(config: Level1Config, seed: int) -> Any:
    return level1trainer.initial_params(
        [_level1_programs_sim()], config, default_net(config), seed, None, lambda _: _level1_programs_tables()
    )


def test_who_plays_and_in_which_seat_compiles_nothing_and_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The learner in either seat, against a network and against the scripted benchmark, are one program, and each game
    is the one of a program that is made for it alone."""
    games = [("scripted", True), ("network", False), ("scripted", False), ("network", True)]
    with quick_compiles():
        _params(_level1_programs_CONFIG, 1)
        together, traces = ({}, [])
        for who, swapped in games:
            before = jaxbatch.step_traces()
            together[who, swapped] = _game(_level1_programs_CONFIG, who, swapped=swapped)
            traces.append(jaxbatch.step_traces() - before)
        assert traces[0] > 0
        assert traces[1:] == [0, 0, 0]
        monkeypatch.setattr(level1trainer, "_seated", _just_the_two)
        alone = {key: _game(_level1_programs_CONFIG, key[0], swapped=key[1]) for key in games[:2]}
    for key, game in alone.items():
        assert np.asarray(game.batch.valid).any()
        ours, theirs = (jax.tree_util.tree_flatten_with_path(g)[0] for g in (together[key], game))
        assert len(ours) == len(theirs)
        for (path, a), (_, b) in zip(ours, theirs, strict=True):
            name = f"{key} {jax.tree_util.keystr(path)}"
            if np.issubdtype(np.asarray(a).dtype, np.floating):
                np.testing.assert_allclose(a, b, rtol=1e-05, atol=1e-05, err_msg=name)
            else:
                np.testing.assert_array_equal(a, b, err_msg=name)
    prints = {np.asarray(g.batch.log_prob).tobytes() for g in together.values()}
    assert len(prints) == len(games)


# --- test_level1items_device ---

_level1items_device_MOMENTS = 80

STIRRED = 14


def _level1items_device_env() -> Level1Env:
    stage = LEVEL1[1].stage
    config = Level1Config(
        stage=replace(stage, features=replace(stage.features, drops=True)),
        learners=3,
        opponents_count=3,
        rounds=2,
        episode_seconds=20.0,
        opponents="goals",
        contract=True,
        heads=True,
        area_rows=6,
        low_light=None,
    )
    return Level1Env(_region_map(), config, 3, explosive_tables=_level1items_device_tables())


def _beside(env: Level1Env) -> tuple[ByHand, Counter[str]]:
    """The host's memory, fed with the same ticks, decisions and reports as `env`'s own."""
    hand, seen = (ByHand(env), Counter())
    feed, hold, report, set_action = (env._feed_items, env._hold_pickups, env.report_pickup_status, env.set_action)

    def fed(before: Any) -> None:
        was = {k: np.array(v) for k, v in before.items()}
        feed(before)
        hand.feed(was)

    def held(team: int, slot: Any, has_pickup: Any, point: Any) -> None:
        hold(team, slot, has_pickup, point)
        hand.hold(team, slot, has_pickup, point)
        seen["held"] += int(env.pickup_orders(team)[0].sum())

    def reported(status: Any, team: int = LEARNER_TEAM) -> None:
        status = np.array(status)
        seen["not found"] += int(((status == PICKUP_NOT_FOUND) & env.pickup_orders(team)[0]).sum())
        report(status, team)
        hand.report(team, status)

    def acted(action: Any, team: int = LEARNER_TEAM) -> None:
        hand.decide(team)
        set_action(action, team)

    env._feed_items, env._hold_pickups, env.report_pickup_status, env.set_action = (fed, held, reported, acted)
    return (hand, seen)


def _same(env: Level1Env, hand: ByHand, moment: int) -> Counter[str]:
    seen: Counter[str] = Counter()
    for team, players in hand.teams.items():
        memory, compiled = (hand.memory[team], Compiled(env=env, team=team))
        for r, row in enumerate(compiled.slots):
            for i, mine in enumerate(row):
                theirs = memory.slots[r][i]
                at = (moment, team, r, i)
                assert len(mine) == len(theirs), at
                seen["full"] += len(mine) == level1items.SLOTS
                for a, b in zip(mine, theirs, strict=True):
                    exact = ("item", "kind", "gun", "grenade_kind", "count", "not_found")
                    assert [getattr(a, n) for n in exact] == [getattr(b, n) for n in exact], (
                        f"{at} {env.batch.state['positions'][r, players[i]]}\n{mine}\n{theirs}"
                    )
                    np.testing.assert_allclose(a.position, b.position, atol=0.0001, err_msg=str(at))
                    np.testing.assert_allclose([a.fill, a.seen_at], [b.fill, b.seen_at], atol=1e-05, err_msg=str(at))
        places = np.asarray(env.batch.state["positions"])[:, players]
        rows = env._item_reading(team, places)
        want = memory.rows(places, env.time, memory.seen_since(env.time - 0.05))
        for name in level1items.FIELDS:
            np.testing.assert_allclose(np.asarray(rows[name]), want[name], atol=1e-05, err_msg=f"{moment} {name}")
        has, point = env.pickup_orders(team)
        if team in hand.held:
            handles, spots = hand.held[team]
            assert has.tolist() == [[h is not None for h in row] for row in handles], (moment, team)
            np.testing.assert_allclose(point, spots, atol=0.0001)
    assert env.repeated_pickups == (hand.spots.orders, hand.spots.repeated), moment
    return seen


def _lie(env: Level1Env, rng: np.random.Generator) -> None:
    """Items appear, move, change and go around the players of each round."""
    own = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
    positions = np.asarray(env.batch.state["positions"])
    areas = np.asarray(env.batch.state["area_index"])
    leaves = {
        k: np.array(as_held(own, ITEM + k)) for k in ("kind", "pos", "gun", "rounds", "count", "grenade_kind", "area")
    }
    rounds, agents = areas.shape
    for r in range(rounds):
        for n in rng.choice(STIRRED, 5, replace=False):
            who = rng.integers(agents)
            kind = rng.choice([FREE, 1, GRENADE])
            step = rng.choice([0.0, 40.0, 100.0, 300.0]) * rng.choice([-1.0, 1.0], 2)
            leaves["kind"][r, n] = kind
            step = step + rng.uniform(-0.3, 0.3, 2) * (step != 0.0)
            leaves["pos"][r, n] = positions[r, who] + np.array([*step, 0.0])
            leaves["area"][r, n] = areas[r, who]
            leaves["gun"][r, n] = rng.integers(3)
            leaves["rounds"][r, n] = rng.integers(20)
            leaves["count"][r, n] = rng.integers(1, 4)
            leaves["grenade_kind"][r, n] = rng.integers(3)
    for name, value in leaves.items():
        own[ITEM + name] = jnp.asarray(value)


def _level1items_device_stir(env: Level1Env, rng: np.random.Generator) -> None:
    state = env.batch.state
    positions = np.array(state["positions"])
    moves = rng.choice([0.0, 0.0, 30.0, -30.0], positions[..., :2].shape)
    positions[..., :2] += (moves * [1.0, 1.013]).astype(positions.dtype)
    state["positions"] = jnp.asarray(positions)
    shape = positions.shape[:2]
    state["alive"] = jnp.asarray(rng.random(shape) < 0.9)
    own = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
    if "gun_shots" in own:
        own["gun_shots"] = jnp.asarray(rng.choice([0, 0, 1, 3], shape).astype(np.int32))
    if "reloading" in state:
        state["reloading"] = jnp.asarray(rng.random(shape) < 0.05)


def _act(env: Level1Env, rng: np.random.Generator) -> None:
    """A decision that asks for a random slot's item, and level 0's answers to the orders held."""
    for team in (LEARNER_TEAM, OPPONENT_TEAM):
        has = env.pickup_orders(team)[0]
        if rng.random() < 0.5:
            status = rng.choice([PICKUP_NONE, PICKUP_NOT_FOUND, PICKUP_DONE], has.shape, p=[0.4, 0.5, 0.1])
            env.report_pickup_status(status.astype(np.int32), team)
        obs = env.observation(team)
        shape = np.asarray(obs.alive).shape
        choice = int(rng.integers(1, level1items.SLOTS + 1))
        action = action_with_heads(obs, jnp.zeros(shape, jnp.int32), _logits(shape, choice, env.config.urgency))
        env.set_action(action, team)


def _level1items_device_moments(env: Level1Env) -> tuple[ByHand, Counter[str]]:
    """`MOMENTS` disturbed moments, each a tick of drops and then a decision, compared after both."""
    hand, seen = _beside(env)
    rng = np.random.default_rng(7)
    for moment in range(_level1items_device_MOMENTS):
        _level1items_device_stir(env, rng)
        before = env._world_items()
        _lie(env, rng)
        env.batch.tick += 1
        env._feed_items(before)
        seen.update(_same(env, hand, moment))
        _act(env, rng)
        seen.update(_same(env, hand, moment))
    return (hand, seen)


def test_the_compiled_memory_holds_what_the_host_rules_hold_over_disturbed_moments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(level1heads, "PICKUPS_PLAYED", True)
    env = _level1items_device_env()
    env.step(None)
    hand, seen = _level1items_device_moments(env)
    assert seen["full"] > _level1items_device_MOMENTS, seen
    assert seen["held"] > 20, seen
    assert seen["not found"] > 10, seen
    assert hand.drops_seen > 20
    assert hand.spots.repeated > 0, (hand.spots.orders, seen)


def test_a_play_with_deaths_leaves_the_same_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(level1heads, "PICKUPS_PLAYED", True)
    env = _level1items_device_env()
    hand, seen = _beside(env)
    rng = np.random.default_rng(11)
    moment = 0
    while not env.done:
        if moment % 12 == 5:
            alive = np.array(env.batch.state["alive"])
            health = np.array(env.batch.state["health"])
            for r in range(alive.shape[0]):
                living = np.flatnonzero(alive[r])
                if living.size > 1:
                    victim = rng.choice(living)
                    alive[r, victim], health[r, victim] = (False, 0.0)
            env.batch.state["alive"], env.batch.state["health"] = (jnp.asarray(alive), jnp.asarray(health))
        _act(env, rng)
        env.step(None)
        seen.update(_same(env, hand, moment))
        moment += 1
    assert moment >= 60
    assert hand.drops_seen > 0, seen
    assert seen["held"] > 0, seen


@pytest.mark.parametrize("fault", ["a slot's distance", "a drop's fill"])
def test_a_planted_fault_shows_level1items_device(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    monkeypatch.setattr(level1heads, "PICKUPS_PLAYED", True)
    if fault == "a slot's distance":
        real = level1items._worse
        monkeypatch.setattr(level1items, "_worse", lambda a, b: real({**a, "gap": -a["gap"]}, {**b, "gap": -b["gap"]}))
    else:
        real_fallen = level1items.fallen
        monkeypatch.setattr(level1items, "fallen", lambda *args, fired, **kw: real_fallen(*args, fired=fired * 0, **kw))
    jax.clear_caches()
    try:
        env = _level1items_device_env()
        env.step(None)
        with pytest.raises(AssertionError):
            _level1items_device_moments(env)
    finally:
        jax.clear_caches()


# --- test_level1reports_device ---

_level1reports_device_MOMENTS = 90

DROP = 0.3

STAGE = next((i for i, s in enumerate(LEVEL1) if s.stage.features.respawns and s.stage.features.explosives.smoke))


def _level1reports_device_env() -> Level1Env:
    config = Level1Config(
        stage=replace(LEVEL1[STAGE].stage),
        learners=3,
        opponents_count=3,
        rounds=2,
        episode_seconds=35.0,
        opponents="goals",
        contract=True,
        heads=True,
        area_rows=6,
        team_counts=True,
        respawn_lives=True,
        live_grenades=True,
        report_drop=DROP,
        low_light=None,
    )
    return Level1Env(_region_map(), config, 3, explosive_tables=_level1reports_device_tables())


class _Beside:
    """The host's rules, fed with the same states as `env`'s own at each call, and compared after each."""

    def __init__(self, env: Level1Env) -> None:
        self.env, self.seen = (env, Counter[str]())
        rounds, teams = (env.config.rounds, np.asarray(env.batch.team))
        self.players = {team: np.flatnonzero(teams == team) for team in (LEARNER_TEAM, OPPONENT_TEAM)}
        self.kits = {
            team: KitReports(env.seed, side, rounds, self.players[team].size, readers=(ALLIES,))
            for side, team in enumerate(self.players)
        }
        self.respawns = np.asarray(peek(env.batch.state, "respawns")).copy()
        self.hints = EnemyHints(rounds, env.learners)
        self.watch = {team: Watch(rounds, p.size) for team, p in self.players.items()}
        send, take, watch, hold = (env._send_kit_reports, env._take_hints, env._watch_utility, env._hold_utility)

        def sent() -> None:
            send()
            self._send()
            self._same_kits()

        def taken(tick: int) -> None:
            take(tick)
            self._take(tick)
            self._same_hints(tick)

        def watched() -> None:
            watch()
            self._watch()
            self._same_watch()

        def held(grid: list[list[GoalOrder | None]], team: int, shape: tuple[int, ...]) -> None:
            hold(grid, team, shape)
            self._hold(grid, team, shape)
            self._same_watch()

        env._send_kit_reports, env._take_hints, env._watch_utility, env._hold_utility = (sent, taken, watched, held)
        self._send()
        self._same_kits()
        self._take(int(env.batch.tick))
        self._same_hints(int(env.batch.tick))

    def _send(self) -> None:
        env = self.env
        state = env.batch.state
        respawns = np.asarray(peek(state, "respawns"))
        spawned = respawns > self.respawns
        self.respawns = respawns.copy()
        resupplied = np.asarray(peek(state, "resupplied")) if "resupplied" in state else np.zeros_like(spawned)
        counts = np.asarray(peek(state, "explosive_count")).astype(np.int32)
        worn = env.worn_armour()
        armour = np.full(respawns.shape[-1], ARMOUR_CLASSES.index("none")) if worn is None else worn
        guns = np.asarray([_class_index(w) for w in env._weapons], np.int64)
        if env.kits is not None:
            first = level1guns.first_gun(env._gun_state())
            guns = np.where(first < 0, -1, env._gun_classes[np.maximum(first, 0)])
        goggles = np.asarray(peek(state, "night_vision_gear"))
        for team, reports in self.kits.items():
            p = self.players[team]
            stats = kit_stats(counts[:, p], guns[..., p], np.asarray(armour)[..., p], goggles[:, p])
            events = reports.send(env.time, stats, spawned[:, p], resupplied[:, p], DROP)
            self.seen["events"] += int(events.sum()) if reports.batches > 1 else 0
            self.seen["lost"] += int((events & ~reports.queue[-1][1]).sum()) if events.any() else 0

    def _same_kits(self) -> None:
        env = self.env
        for team, reports in self.kits.items():
            reports.deliver(ALLIES, env.time, SHARE_DELAY)
            count = self.players[team].size
            mates = ~np.eye(count, dtype=bool)
            known = reports.known(ALLIES)[:, None, :] & mates
            age = reports.report_age(ALLIES, env.time)[:, None, :] * known
            got = env._ally_report_reading(team)
            np.testing.assert_array_equal(np.asarray(got["ally_known"]), known.astype(np.float32), err_msg="known")
            np.testing.assert_allclose(np.asarray(got["ally_report_age"]), age, atol=0.0001, err_msg="age")
            self.seen["known"] += int(known.sum())
            self.seen["older"] += int((age > 1.0).sum())

    def _take(self, tick: int) -> None:
        env = self.env
        assert env.rules is not None
        live = env.rules.respawn_state(env.batch)
        self.hints.update(
            tick,
            receives=np.asarray(peek(env.batch.state, "alive"))[:, env._players],
            alive=live["defenders_alive"],
            pool=live["defenders_pool"],
            countdown=live["defenders_countdown"] * 1.0,
            running=live["defenders_countdown_running"],
            feed_deaths=np.asarray(env._feed_deaths(tick)),
        )

    def _same_hints(self, tick: int) -> None:
        env = self.env
        deaths = np.asarray(env._feed_deaths(tick))
        want = self.hints.reading(tick, deaths)
        got = level1hints.reading(env.remembers, tick=tick, feed_deaths=jnp.asarray(deaths))
        assert want.keys() == got.keys()
        assert want
        for name, value in want.items():
            np.testing.assert_allclose(np.asarray(got[name]), value, atol=0.0001, err_msg=name)
        self.seen["hinted"] += int((want["enemy_hint_age"] < 600.0).sum())
        self.seen["announced"] += int((want["reinforce_hint_age"] < 600.0).sum())
        self.seen["arrived"] += int((want["reinforce_arrived_ago"] < 600.0).sum())

    def _hold(self, grid: list[list[GoalOrder | None]], team: int, shape: tuple[int, ...]) -> None:
        env = self.env
        kind, target = (np.full(shape, -1, np.int64), np.full(shape, -1, np.int64))
        for r, row in enumerate(grid):
            for i, one in enumerate(row):
                if one is not None and one.utility_kind is not None:
                    kind[r, i], target[r, i] = (ALL_KINDS.index(one.utility_kind), one.utility_area)
        held = env.held_explosives(team)
        on = np.pad(np.asarray(env.explosives.enabled()), (0, len(ALL_KINDS) - held.shape[-1]))
        new = np.asarray([[one is not None for one in row] for row in grid], bool).reshape(shape)
        self.watch[team].hold(new, kind, target, int(env.batch.tick), held, on)

    def _watch(self) -> None:
        env = self.env
        hook = env._grenade_hook()[1]
        own = {k: np.asarray(peek(hook, k)) for k in level1watch.OWN_KEYS if k in hook}
        for team, host in self.watch.items():
            p = self.players[team]
            tick = int(env.batch.tick)
            host.watch(tick, own, env.batch.geometry.ids, p, env.batch.area_ids[:, p], len(env.batch.team))

    def _same_watch(self) -> None:
        env = self.env
        for team, host in self.watch.items():
            for name in ("kind", "area", "since", "done", "failed"):
                want, got = (getattr(host, name), np.asarray(env.remembers[f"utility.{team}.{name}"]))
                assert got.shape == want.shape
                assert want.size
                np.testing.assert_array_equal(got, want, err_msg=f"{team} {name}")
            self.seen["done"] += int((host.done >= 0).sum())
            self.seen["late"] += int((host.failed == level1watch.UTILITY_LATE).sum())
            self.seen["no kit"] += int((host.failed == level1watch.UTILITY_NO_KIT).sum())


def _order(env: Level1Env, rng: np.random.Generator) -> None:
    """New utility orders for some bots of a team; the others keep theirs."""
    team = int(rng.choice([LEARNER_TEAM, OPPONENT_TEAM]))
    shape = (env.config.rounds, env._team_players(team).size)
    areas = [a.id for a in env.sim_map.areas]
    grid: list[list[GoalOrder | None]] = []
    for _ in range(shape[0]):
        row: list[GoalOrder | None] = []
        for _ in range(shape[1]):
            if rng.random() < 0.5:
                row.append(None)
                continue
            kind = str(rng.choice(["frag", "smoke"]))
            area = int(rng.choice(areas))
            row.append(GoalOrder(kind=None, utility_kind=kind, utility_area=area))
        grid.append(row)
    env._hold_utility(grid, team, shape)


def _set_off(env: Level1Env, rng: np.random.Generator) -> None:
    """Items that the bots threw lie, fly and go off, some of them the ordered one in the ordered area."""
    own = env._grenade_hook()[1]
    teams = np.asarray(env.batch.team)
    rounds, agents = (env.config.rounds, teams.size)
    names = ("command_state", "command_tick", "command_kind", "command_target", "blast_tick")
    leaves = {k: np.array(as_held(own, k)) for k in names}
    first = leaves["command_state"].shape[1] - agents
    ids = np.asarray(env.batch.geometry.ids)
    tick = int(env.batch.tick)
    for r in range(rounds):
        for team in (LEARNER_TEAM, OPPONENT_TEAM):
            for i, agent in enumerate(np.flatnonzero(teams == team)):
                if rng.random() < 0.6:
                    continue
                slot = first + agent
                kind = int(np.asarray(env.remembers[f"utility.{team}.kind"])[r, i])
                area = int(np.asarray(env.remembers[f"utility.{team}.area"])[r, i])
                leaves["command_state"][r, slot] = GONE_OFF if rng.random() < 0.8 else 0
                leaves["command_tick"][r, slot] = max(tick - int(rng.integers(0, 120)), 0)
                leaves["command_kind"][r, slot] = max(kind, 0) if rng.random() < 0.7 else rng.integers(len(KINDS))
                right = area >= 0 and rng.random() < 0.7
                leaves["command_target"][r, slot] = np.flatnonzero(ids == area)[0] if right else rng.integers(ids.size)
                leaves["blast_tick"][r, slot] = max(tick - int(rng.integers(0, 3)), 0)
    for name, value in leaves.items():
        own[name] = jnp.asarray(value)


def _level1reports_device_stir(env: Level1Env, rng: np.random.Generator) -> None:
    state = env.batch.state
    respawns = np.array(state["respawns"])
    state["respawns"] = jnp.asarray(respawns + (rng.random(respawns.shape) < 0.05))
    state["alive"] = jnp.asarray(rng.random(respawns.shape) < 0.85)
    counts = np.array(state["explosive_count"])
    change = rng.choice([-1, 0, 1], counts.shape, p=[0.02, 0.96, 0.02])
    state["explosive_count"] = jnp.asarray(np.maximum(counts + change, 0).astype(counts.dtype))
    goggles = np.array(state["night_vision_gear"])
    state["night_vision_gear"] = jnp.asarray(goggles ^ (rng.random(goggles.shape) < 0.02))
    assert env.rules is not None
    own = env.batch.hook_state[env.batch.hooks.index(env.rules)]
    pool, countdown = (np.array(own["pool"]), np.array(own["countdown"]))
    fresh = rng.random(pool.shape) < 0.1
    pool = np.where(fresh, rng.choice([0, 1, 3, 8, 20], pool.shape), pool)
    countdown = np.where(fresh, rng.choice([1420, 1400, 705, 101, 12], countdown.shape), countdown - 9)
    own["pool"] = jnp.asarray(pool.astype(np.asarray(own["pool"]).dtype))
    own["countdown"] = jnp.asarray(countdown.astype(np.asarray(own["countdown"]).dtype))


def _level1reports_device_moments() -> Counter[str]:
    env = _level1reports_device_env()
    beside = _Beside(env)
    rng = np.random.default_rng(7)
    for moment in range(_level1reports_device_MOMENTS):
        if moment % 8 == 0:
            _order(env, rng)
        _level1reports_device_stir(env, rng)
        env.batch.tick += int(rng.integers(1, 12))
        _set_off(env, rng)
        env._send_kit_reports()
        env._take_hints(int(env.batch.tick))
        env._watch_utility()
    return beside.seen


def test_the_compiled_rules_hold_what_the_host_rules_hold_over_disturbed_moments() -> None:
    seen = _level1reports_device_moments()
    for name in ("events", "lost", "known", "older", "hinted", "announced", "arrived", "done", "late", "no kit"):
        assert seen[name] > 0, (name, seen)


def test_a_play_with_deaths_leaves_the_same_state() -> None:
    env = _level1reports_device_env()
    beside = _Beside(env)
    rng = np.random.default_rng(11)
    moment = deaths = 0
    _order(env, rng)
    while not env.done:
        if moment % 25 == 10:
            alive = np.array(env.batch.state["alive"])
            health = np.array(env.batch.state["health"])
            for r in range(alive.shape[0]):
                team = np.asarray(env.batch.team)
                living = np.flatnonzero(alive[r])
                living = living[[np.count_nonzero(alive[r] & (team == team[p])) > 1 for p in living]]
                if living.size:
                    victim = rng.choice(living)
                    alive[r, victim], health[r, victim] = (False, 0.0)
                    deaths += 1
            env.batch.state["alive"], env.batch.state["health"] = (jnp.asarray(alive), jnp.asarray(health))
        if moment % 60 == 30:
            _order(env, rng)
        if moment % 20 == 7:
            _set_off(env, rng)
        state = env.batch.state
        state["health"] = jnp.where(state["alive"], 1000000.0, state["health"])
        env.step(None)
        moment += 1
    assert deaths > 0
    assert moment * TICK > 30.0, moment
    for name in ("events", "known", "older", "hinted", "done", "late"):
        assert beside.seen[name] > 0, (name, beside.seen)


_SHOWS = {"the share delay": "known|age", "a countdown's tick": "reinforce", "the deadline": "done|failed"}


@pytest.mark.parametrize("fault", list(_SHOWS))
def test_a_planted_fault_shows_level1reports_device(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    if fault == "the share delay":
        monkeypatch.setattr(level1reports, "SHARE_TICKS", level1reports.SHARE_TICKS + 1)
    elif fault == "a countdown's tick":
        monkeypatch.setattr(level1hints, "_ABOVE", tuple(t + 9 for t in level1hints._ABOVE))
    else:
        monkeypatch.setattr(level1watch, "UTILITY_DEADLINE", level1watch.UTILITY_DEADLINE - 3.0)
    jax.clear_caches()
    try:
        with pytest.raises(AssertionError, match=_SHOWS[fault]):
            _level1reports_device_moments()
    finally:
        jax.clear_caches()
