"""The compiled kit reports, count hints and utility watch of level 1 against the rules as the host played them, over
disturbed moments and over a play with deaths."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level1guns, level1hints, level1reports, level1watch
from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosive_use import ALL_KINDS, GONE_OFF, KINDS
from mapgen.sim.jaxbatch import as_held, peek
from mapgen.sim.kitreport import ALLIES, KitReports, kit_stats
from mapgen.sim.level0loadout import ARMOUR_CLASSES
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Config, Level1Env, _class_index
from mapgen.sim.level1order import GoalOrder
from mapgen.sim.limits import SHARE_DELAY
from tests.sim.hints_by_hand import EnemyHints
from tests.sim.test_level1env import _region_map, _tables
from tests.sim.watch_by_hand import ByHand as Watch

MOMENTS = 90
DROP = 0.3
STAGE = next(i for i, s in enumerate(LEVEL1) if s.stage.features.respawns and s.stage.features.explosives.smoke)


def _env() -> Level1Env:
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
    return Level1Env(_region_map(), config, 3, explosive_tables=_tables())


class _Beside:
    """The host's rules, fed with the same states as `env`'s own at each call, and compared after each."""

    def __init__(self, env: Level1Env) -> None:
        self.env, self.seen = env, Counter[str]()
        rounds, teams = env.config.rounds, np.asarray(env.batch.team)
        self.players = {team: np.flatnonzero(teams == team) for team in (LEARNER_TEAM, OPPONENT_TEAM)}
        self.kits = {
            team: KitReports(env.seed, side, rounds, self.players[team].size, readers=(ALLIES,))
            for side, team in enumerate(self.players)
        }
        self.respawns = np.asarray(peek(env.batch.state, "respawns")).copy()
        self.hints = EnemyHints(rounds, env.learners)
        self.watch = {team: Watch(rounds, p.size) for team, p in self.players.items()}
        send, take, watch, hold = env._send_kit_reports, env._take_hints, env._watch_utility, env._hold_utility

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

        env._send_kit_reports, env._take_hints, env._watch_utility, env._hold_utility = sent, taken, watched, held
        # What the construction of the env already did, at the state it left.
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
            # Ticks in 32 bits where the host had seconds in 64.
            np.testing.assert_allclose(np.asarray(got["ally_report_age"]), age, atol=1e-4, err_msg="age")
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
            np.testing.assert_allclose(np.asarray(got[name]), value, atol=1e-4, err_msg=name)
        self.seen["hinted"] += int((want["enemy_hint_age"] < 600.0).sum())
        self.seen["announced"] += int((want["reinforce_hint_age"] < 600.0).sum())
        self.seen["arrived"] += int((want["reinforce_arrived_ago"] < 600.0).sum())

    def _hold(self, grid: list[list[GoalOrder | None]], team: int, shape: tuple[int, ...]) -> None:
        env = self.env
        kind, target = np.full(shape, -1, np.int64), np.full(shape, -1, np.int64)
        for r, row in enumerate(grid):
            for i, one in enumerate(row):
                if one is not None and one.utility_kind is not None:
                    kind[r, i], target[r, i] = ALL_KINDS.index(one.utility_kind), one.utility_area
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
                want, got = getattr(host, name), np.asarray(env.remembers[f"utility.{team}.{name}"])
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
    rounds, agents = env.config.rounds, teams.size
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


def _stir(env: Level1Env, rng: np.random.Generator) -> None:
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
    pool, countdown = np.array(own["pool"]), np.array(own["countdown"])
    fresh = rng.random(pool.shape) < 0.1
    pool = np.where(fresh, rng.choice([0, 1, 3, 8, 20], pool.shape), pool)
    countdown = np.where(fresh, rng.choice([1420, 1400, 705, 101, 12], countdown.shape), countdown - 9)
    own["pool"] = jnp.asarray(pool.astype(np.asarray(own["pool"]).dtype))
    own["countdown"] = jnp.asarray(countdown.astype(np.asarray(own["countdown"]).dtype))


def _moments() -> Counter[str]:
    env = _env()
    beside = _Beside(env)
    rng = np.random.default_rng(7)
    for moment in range(MOMENTS):
        if moment % 8 == 0:
            _order(env, rng)
        _stir(env, rng)
        env.batch.tick += int(rng.integers(1, 12))
        _set_off(env, rng)
        env._send_kit_reports()
        env._take_hints(int(env.batch.tick))
        env._watch_utility()
    return beside.seen


def test_the_compiled_rules_hold_what_the_host_rules_hold_over_disturbed_moments() -> None:
    seen = _moments()
    # The moments reached what the rules are about.
    for name in ("events", "lost", "known", "older", "hinted", "announced", "arrived", "done", "late", "no kit"):
        assert seen[name] > 0, (name, seen)


def test_a_play_with_deaths_leaves_the_same_state() -> None:
    env = _env()
    beside = _Beside(env)
    rng = np.random.default_rng(11)
    moment = deaths = 0
    _order(env, rng)
    while not env.done:
        if moment % 25 == 10:
            alive = np.array(env.batch.state["alive"])
            health = np.array(env.batch.state["health"])
            for r in range(alive.shape[0]):
                # Not the last of a team: without them the round is over.
                team = np.asarray(env.batch.team)
                living = np.flatnonzero(alive[r])
                living = living[[np.count_nonzero(alive[r] & (team == team[p])) > 1 for p in living]]
                if living.size:
                    victim = rng.choice(living)
                    alive[r, victim], health[r, victim] = False, 0.0
                    deaths += 1
            env.batch.state["alive"], env.batch.state["health"] = jnp.asarray(alive), jnp.asarray(health)
        if moment % 60 == 30:
            _order(env, rng)
        if moment % 20 == 7:
            _set_off(env, rng)
        # Nobody else dies: the bots shot each other and the rounds were over before the second hint.
        state = env.batch.state
        state["health"] = jnp.where(state["alive"], 1e6, state["health"])
        env.step(None)
        moment += 1
    assert deaths > 0
    assert moment * TICK > 30.0, moment  # past the second hint
    for name in ("events", "known", "older", "hinted", "done", "late"):
        assert beside.seen[name] > 0, (name, beside.seen)


# What the comparison says for each planted fault.
_SHOWS = {"the share delay": "known|age", "a countdown's tick": "reinforce", "the deadline": "done|failed"}


@pytest.mark.parametrize("fault", list(_SHOWS))
def test_a_planted_fault_shows(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    if fault == "the share delay":
        monkeypatch.setattr(level1reports, "SHARE_TICKS", level1reports.SHARE_TICKS + 1)
    elif fault == "a countdown's tick":
        monkeypatch.setattr(level1hints, "_ABOVE", tuple(t + 9 for t in level1hints._ABOVE))
    else:
        monkeypatch.setattr(level1watch, "UTILITY_DEADLINE", level1watch.UTILITY_DEADLINE - 3.0)
    # The compiled functions hold the rules they were traced with.
    jax.clear_caches()
    try:
        with pytest.raises(AssertionError, match=_SHOWS[fault]):
            _moments()
    finally:
        jax.clear_caches()
