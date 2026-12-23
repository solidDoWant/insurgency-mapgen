"""The compiled reading of level 0's own state (`mapgen.sim.level1own`) and the compiled kill credit
(`mapgen.sim.level1device`) against the rules as the host played them (`tests.sim.own_by_hand`,
`tests.sim.credit_by_hand`): over disturbed moments and over a play with deaths."""

from __future__ import annotations

from collections import Counter
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level1device, level1own
from mapgen.sim.level0hook import Level0Switches
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Env
from mapgen.sim.level1heads import AIM_MOVE, orders_from_choices
from mapgen.sim.movement import SPRINT_SPEED
from tests.sim import credit_by_hand, own_by_hand
from tests.sim.test_level1_heads import _choices, _fixture_field, _plug
from tests.sim.test_level1env import _config, _goto, _region_map, _tables

MOMENTS = 60
TEAMS = (LEARNER_TEAM, OPPONENT_TEAM)


def _gun(env: Level1Env) -> Any:
    """The guns' state as it is now: a tick puts a new one in its place."""
    return env.batch.hook_state[env.batch.hooks.index(env._engagement)]


def _env(*, plugged: bool) -> Level1Env:
    config = _config(1, heads=True, area_rows=6, level0_state=True, contract=True, opponents="goals")
    return Level1Env(
        _region_map(),
        config,
        3,
        explosive_tables=_tables(),
        level0=_plug("scripted", Level0Switches(weapon_lowering=True)) if plugged else None,
        hull_field=_fixture_field() if plugged else None,
    )


def _act(env: Level1Env, rng: np.random.Generator) -> None:
    """One step with random orders of both teams: stances, primitives, throws, sprints and reloads."""
    actions = []
    for team in TEAMS:
        obs = env.observation(team)
        shape = np.asarray(obs.alive).shape
        choices = _choices(
            shape,
            # Also prone: a crouch is over before the next decision, so the reading of a level 0 sees no change of it.
            stance=int(rng.integers(3)),
            aim=AIM_MOVE,
            primitive=int(rng.integers(3)),
            primitive_hold=int(rng.integers(2)),
        )
        orders = orders_from_choices(obs, choices, jnp.zeros(shape, jnp.int32))
        orders = orders._replace(
            speed=jnp.asarray(rng.choice([0.0, 100.0, SPRINT_SPEED], shape), jnp.float32),
            reload=jnp.asarray(rng.random(shape) < 0.2),
            throw_kind=jnp.asarray(rng.choice([-1, -1, 0], shape), jnp.int32),
            throw_area=jnp.ones(shape, jnp.int32),
        )
        actions.append(_goto(env, 0)._replace(orders=orders))
    env.step(actions[0], actions[1])


def _kill(env: Level1Env, rng: np.random.Generator) -> None:
    alive = np.array(env.batch.state["alive"])
    health = np.array(env.batch.state["health"])
    for r in range(alive.shape[0]):
        living = np.flatnonzero(alive[r])
        if living.size > 1:
            victim = rng.choice(living)
            alive[r, victim], health[r, victim] = False, 0.0
    env.batch.state["alive"], env.batch.state["health"] = jnp.asarray(alive), jnp.asarray(health)


class _ByHand:
    """The host's reading beside `env`'s own, fed with the same steps and reports (without a level 0)."""

    def __init__(self, env: Level1Env, patch: pytest.MonkeyPatch) -> None:
        self.env, self.seen = env, Counter[str]()
        rounds = env.config.rounds
        self.tracks = {t: own_by_hand.OwnTrack(rounds, len(env._team_players(t))) for t in env._tracks}
        advance, report, read = level1own.advance, env.report_pickup_status, env._own_level0

        def advanced(memory: Any, *, team: int, orders: Any, moved: Any, players: Any, died: Any, **kw: Any) -> Any:
            shape = (rounds, len(players))
            mine = np.asarray(players)
            self.tracks[team].advance(
                own_by_hand.orders_of(orders, shape),
                np.asarray(moved)[:, mine],
                kw["now"],
                kw["dt"],
                np.asarray(died)[:, mine],
            )
            self.seen["died"] += int(np.asarray(died)[:, mine].sum())
            return advance(memory, team=team, orders=orders, moved=moved, players=players, died=died, **kw)

        def reported(status: Any, team: int = LEARNER_TEAM) -> None:
            if team in self.tracks:
                self.tracks[team].report_pickup(np.asarray(status))
            report(status, team)

        def reads(team: int) -> Any:
            got = read(team)
            self.compare(team, got)
            return got

        patch.setattr(level1own, "advance", advanced)
        patch.setattr(env, "report_pickup_status", reported)
        patch.setattr(env, "_own_level0", reads)

    def reference(self, team: int) -> level1own.OwnLevel0:
        env, players = self.env, self.env._team_players(team)
        state = {n: np.asarray(env.batch.state[n]) for n in ("round_over", "crouched", "prone", "respawns", "lives")}
        positions = np.asarray(env.batch.state["positions"])[:, players]
        gun = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
        busy = np.asarray(gun["gun_kind"])[:, players] != 0
        left = np.where(busy, np.maximum(np.asarray(gun["gun_reload"])[:, players], 0.0), 0.0).astype(np.float32)
        tables = env._engagement._guns
        assert tables is not None
        by_round = np.asarray(tables.by_round)[np.asarray(gun["gun_kit"])[:, players]]
        in_play = ~state["round_over"][:, None] & np.ones(positions.shape[:2], bool)
        if env._level0_hook is None:
            return self.tracks[team].read(env.time, positions, left, in_play, by_round)
        held, rows = env._level0_hook.learners_held(env.batch.hook_state[0], team)
        return own_by_hand.read_level0(
            jax.tree.map(lambda x: np.asarray(x)[:, rows], held),
            crouched=state["crouched"][:, players],
            prone=state["prone"][:, players],
            fresh=(state["respawns"] != state["lives"])[:, players],
            now=env.time,
            reload_left=left,
            in_play=in_play,
        )

    def compare(self, team: int, got: level1own.OwnLevel0) -> None:
        want = self.reference(team)
        at = (team, self.env.time)
        for name, mine, theirs in zip(level1own.OwnLevel0._fields, got, want, strict=True):
            a, b = np.asarray(mine), np.asarray(theirs)
            assert (a.shape, a.dtype) == (b.shape, b.dtype), (at, name)
            if a.dtype.kind == "f":
                # A sum of times rounded to 32 bits at another place.
                np.testing.assert_allclose(a, b, atol=1e-5, err_msg=f"{at} {name}")
            else:
                np.testing.assert_array_equal(a, b, err_msg=f"{at} {name}")
        self.seen["moments"] += 1
        self.seen["changing"] += int(np.asarray(got.stance_changing).sum())
        self.seen["lowered"] += int(np.asarray(got.weapon_lowered).sum())
        self.seen["primitive"] += int((np.asarray(got.primitive_state) > 0).sum())
        self.seen["refused"] += int((np.asarray(got.conflict_flag) > 0).sum())
        self.seen["reloading"] += int(np.asarray(got.reloading).sum())


def _disturbed(env: Level1Env, hand: _ByHand, rng: np.random.Generator) -> None:
    """`MOMENTS` disturbed moments: a step under random orders, then lives, guns, reports and the round changed."""
    tick, pushed = env.batch.step, []

    def shoved() -> None:
        tick()
        if pushed:
            positions = np.array(env.batch.state["positions"])
            positions[..., 0] += pushed.pop() * 60.0
            env.batch.state["positions"] = jnp.asarray(positions)

    env.batch.step = shoved  # type: ignore[method-assign]
    for moment in range(MOMENTS):
        shape = np.asarray(env.batch.state["alive"]).shape
        if moment % 4 == 1:
            pushed.append(rng.random(shape) < 0.5)
        _act(env, rng)
        gun = _gun(env)
        busy = rng.random(shape) < 0.3
        gun["gun_reload"] = jnp.asarray(np.where(busy, 1.5, 0.0), jnp.float32)
        gun["gun_kind"] = jnp.asarray(busy, np.asarray(gun["gun_kind"]).dtype)
        if moment % 7 == 3:
            status = rng.integers(0, 4, (shape[0], len(env._team_players(LEARNER_TEAM))))
            env.report_pickup_status(status.astype(np.int32))
        if moment % 9 == 4:
            _kill(env, rng)
        if moment % 11 == 6:
            env.batch.state["respawns"] = jnp.asarray(
                np.asarray(env.batch.state["respawns"]) + (rng.random(shape) < 0.3), env.batch.state["respawns"].dtype
            )
        for team in TEAMS:
            env._own_level0(team)


class _Credit:
    """The host's kill credit and killers beside the step's own (`env.step_record`), fed with the same ticks."""

    def __init__(self, env: Level1Env, patch: pytest.MonkeyPatch) -> None:
        self.env, self.seen = env, Counter[str]()
        self.start()
        tick, record = env._credit_tick, env.step_record

        def ticked(kills: Any, mates: Any, died: Any) -> None:
            team = np.asarray(env.batch.team)
            now_kills, now_mates = (np.asarray(x) for x in env._credit_counts())
            blasts = tuple(np.asarray(x) for x in env._command_state())
            credit_by_hand.credit_tick(
                self.credit,
                kills=np.asarray(kills),
                mates=np.asarray(mates),
                now_kills=now_kills,
                now_mates=now_mates,
                blasts=blasts,
                team=team,
            )
            gun = env.batch.hook_state[env.batch.hooks.index(env._engagement)]
            self.killers = credit_by_hand.log_killers(
                self.killers, died=died, gun_killer=np.asarray(gun["killer"]), blasts=blasts, team=team
            )
            tick(kills, mates, died)
            self.seen["ticks"] += 1

        def recorded() -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
            credit, killers = record()
            np.testing.assert_array_equal(credit, self.credit)
            np.testing.assert_array_equal(killers, self.killers)
            self.seen["moments"] += 1
            self.seen["kills"] += int(credit.sum())
            self.seen["killers"] += int((killers >= 0).sum())
            self.start()
            return credit, killers

        patch.setattr(env, "_credit_tick", ticked)
        patch.setattr(env, "step_record", recorded)

    def start(self) -> None:
        shape = self.env.death_counts.shape
        self.credit, self.killers = np.zeros((2, *shape), np.int64), np.full(shape, -1)


def _wound(env: Level1Env, rng: np.random.Generator) -> None:
    """The guns' counts and killers moved as if they had killed, between ticks of the next step."""
    shape = env.death_counts.shape
    tick = env.batch.step

    def shot() -> None:
        tick()
        gun = _gun(env)
        for name in ("kills", "team_kills"):
            was = np.asarray(gun[name])
            gun[name] = jnp.asarray(was + (rng.random(shape) < 0.05), was.dtype)
        gun["killer"] = jnp.asarray(rng.integers(-1, shape[1], shape), np.asarray(gun["killer"]).dtype)
        if rng.random() < 0.2:
            _kill(env, rng)

    env.batch.step = shot  # type: ignore[method-assign]


def test_the_step_s_credit_and_killers_are_the_host_s(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _env(plugged=False)
    hand = _Credit(env, monkeypatch)
    rng = np.random.default_rng(5)
    _wound(env, rng)
    for _ in range(MOMENTS):
        _act(env, rng)
    assert hand.seen["moments"] == MOMENTS
    assert hand.seen["kills"] > 5, hand.seen
    assert hand.seen["killers"] > 0, hand.seen


@pytest.mark.parametrize("plugged", [False, True])
def test_the_compiled_reading_is_the_host_s_over_disturbed_moments(
    monkeypatch: pytest.MonkeyPatch, *, plugged: bool
) -> None:
    env = _env(plugged=plugged)
    hand = _ByHand(env, monkeypatch)
    _disturbed(env, hand, np.random.default_rng(7))
    seen = hand.seen
    assert seen["moments"] >= MOMENTS
    assert min(seen["changing"], seen["lowered"], seen["primitive"], seen["reloading"]) > 0, seen
    assert seen["refused"] > 0, seen


@pytest.mark.parametrize("plugged", [False, True])
def test_a_play_with_deaths_reads_the_same(monkeypatch: pytest.MonkeyPatch, *, plugged: bool) -> None:
    env = _env(plugged=plugged)
    hand, credit = _ByHand(env, monkeypatch), _Credit(env, monkeypatch)
    rng = np.random.default_rng(11)
    # Deaths and kills inside the ticks.
    _wound(env, rng)
    step = 0
    while not env.done:
        _act(env, rng)
        step += 1
    assert step >= 8
    assert hand.seen["moments"] >= step
    assert credit.seen["moments"] == step
    assert hand.seen["primitive"] > 0, hand.seen
    assert credit.seen["kills"] > 0, credit.seen
    if not plugged:
        assert hand.seen["died"] > 0, hand.seen


def test_a_planted_fault_shows(monkeypatch: pytest.MonkeyPatch) -> None:
    real = level1own._reload_of
    monkeypatch.setattr(level1own, "_reload_of", lambda *args: (real(*args)[0] * 0.5, real(*args)[1]))
    # The compiled functions hold the rules they were traced with.
    jax.clear_caches()
    try:
        env = _env(plugged=False)
        hand = _ByHand(env, monkeypatch)
        with pytest.raises(AssertionError):
            _disturbed(env, hand, np.random.default_rng(7))
    finally:
        jax.clear_caches()


def test_a_planted_fault_in_the_credit_shows(monkeypatch: pytest.MonkeyPatch) -> None:
    real = level1device.credit_tick

    def no_teammate_kills(credit: Any, **kw: Any) -> Any:
        return real(credit, **{**kw, "now_mates": kw["mates"]})

    monkeypatch.setattr(level1device, "credit_tick", no_teammate_kills)
    # The compiled functions hold the rules they were traced with.
    jax.clear_caches()
    try:
        env = _env(plugged=False)
        _Credit(env, monkeypatch)
        rng = np.random.default_rng(5)
        _wound(env, rng)

        def played() -> None:
            for _ in range(MOMENTS):
                _act(env, rng)

        with pytest.raises(AssertionError, match="Arrays are not equal"):
            played()
    finally:
        jax.clear_caches()
