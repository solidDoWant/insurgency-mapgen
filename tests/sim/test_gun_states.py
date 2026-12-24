"""What a gun keeps between two steps and what it does with an order: a bolt or pump gun that was put away before it
cocked, the aim button during a round-by-round load, and a trigger delay. The expected times are the game's (measured,
or the theater's own delay), never this package's tables."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import weapon_stats
from mapgen.sim.constants import TICK
from mapgen.sim.guns import Gun
from mapgen.sim.jaxguns import NONE, gun_list, gun_state, gun_tables, gun_tick, switch_guns
from mapgen.sim.settings import AmmoNoise

QUIET = AmmoNoise(shot=0.0, under_fire=0.0, per_burst_round=0.0, per_second=0.0)
SERVER_TICK = 1 / 64


def _gun(weapon: str) -> Gun:
    doc = weapon_stats.load()
    return weapon_stats.gun(doc, weapon_stats.configure(doc, weapon))


class _Bot:
    """One bot with a list of guns, the first in hand, ready to fire."""

    def __init__(self, *weapons: str) -> None:
        guns = [_gun(w) for w in weapons]
        self.tables = gun_tables(guns)
        state = {k: jnp.asarray(v[0][:1]) for k, v in gun_state(guns, self.tables, 1).items()}
        state |= gun_list(self.tables, np.arange(len(guns))[None])
        self.state = state | {"wait": jnp.zeros(1, jnp.float32), "racked": jnp.ones(1, bool)}
        self.now = 0.0
        self.shots: list[float] = []
        self._tick = jax.jit(lambda g, **kw: gun_tick(self.tables, g, noise=QUIET, **kw))

    def step(self, **orders: Any) -> None:
        one = jnp.ones(1, bool)
        ladder = jnp.full(1, orders.pop("ladder", False))
        # The time at which a grenade thrown before this step leaves the hand, from the start of the step.
        thrown = orders.pop("thrown_until", None)
        self.state = self._tick(
            self.state,
            alive=one,
            aiming=jnp.full(1, orders.pop("fire", False)),
            live=one,
            tick=jnp.int32(1),
            target=jnp.zeros(1, jnp.int32),
            key=jax.random.key(0),
            reload_request=jnp.full(1, orders.pop("reload", False)),
            aim_held=jnp.full(1, orders.pop("aim", False)),
            on_ladder=ladder,
            bipod_left=jnp.full(1, orders.pop("bipod_left", 0.0), jnp.float32),
            hands_free_at=jnp.full(1, -jnp.inf if thrown is None else thrown, jnp.float32),
        )
        assert not orders
        if int(self.state["shots"][0]):
            self.shots.append(self.now + float(self.state["shot_at"][0]))
        self.now += TICK

    def switch(self, to: int) -> None:
        self.state = switch_guns(self.tables, self.state, jnp.full(1, to))

    def fire_after(self, seconds: float) -> float:
        """The seconds from now until the next shot, with the trigger held from now on."""
        start, fired = self.now, len(self.shots)
        while len(self.shots) == fired:
            assert self.now - start < seconds
            self.step(fire=True)
        return self.shots[-1] - start


def _idle(bot: _Bot, seconds: float) -> None:
    for _ in range(round(seconds / TICK)):
        bot.step()


def _draw_after_shot(weapon: str, held: float, how: str) -> float:
    """The seconds until the next shot after `weapon` fired, was held `held` seconds and then put away for 4 s."""
    bot = _Bot(weapon, "weapon_m9")
    bot.step(fire=True)
    assert bot.shots
    _idle(bot, held)
    if how == "switch":
        bot.switch(1)
        _idle(bot, 4.0)
        bot.switch(0)
    else:
        for _ in range(round(4.0 / TICK)):
            bot.step(ladder=True)
    return bot.fire_after(12.0)


# weapon, what the draw takes more when the gun had not cocked (measured in the game).
@pytest.mark.parametrize("how", ["switch", "ladder"])
@pytest.mark.parametrize(("weapon", "cocking"), [("weapon_m40a1", 1.53), ("weapon_m590", 0.69)])
def test_a_gun_put_away_before_it_cocked_cocks_after_its_draw(weapon: str, cocking: float, how: str) -> None:
    cocked = _draw_after_shot(weapon, 3.0, how)
    assert _draw_after_shot(weapon, 0.2, how) - cocked == pytest.approx(cocking, abs=2 * SERVER_TICK)


def _load(press_aim_at: float | None, hold_aim: bool = False) -> tuple[int, float]:
    """The rounds in an m40a1 after a reload from one round, and the time at which the load ended."""
    bot = _Bot("weapon_m40a1")
    bot.state["clip"] = jnp.ones(1, jnp.int32)
    bot.step(reload=True, aim=hold_aim)
    while int(bot.state["kind"][0]) != NONE:
        bot.step(aim=hold_aim or (press_aim_at is not None and bot.now >= press_aim_at))
    return int(bot.state["clip"][0]), bot.now


def test_a_press_of_the_aim_button_ends_a_round_by_round_load_and_holding_it_does_not() -> None:
    full, seconds = _load(None)
    assert _load(None, hold_aim=True) == (full, pytest.approx(seconds))
    rounds, ended = _load(2.0)
    assert 1 < rounds < full
    assert ended < seconds


def test_a_gun_with_a_trigger_delay_fires_after_it_without_the_trigger() -> None:
    bot = _Bot("weapon_cobra", "weapon_m9")
    bot.state["wait"] = jnp.full(1, 0.08, jnp.float32)
    bot.step(fire=True)
    # The press queued the round: it blocks a switch, and it leaves with the trigger released.
    assert not bot.shots
    bot.switch(1)
    assert int(bot.state["hand"][0]) == 0
    _idle(bot, 0.3)
    # 0.04 s from the press, at the server's next tick.
    assert bot.shots == [pytest.approx(0.08 + 3 * SERVER_TICK)]
    plain = _Bot("weapon_m9")
    plain.step(fire=True)
    assert plain.shots == [pytest.approx(0.0)]


def test_the_round_of_a_dry_load_shows_before_the_start_ends() -> None:
    bot = _Bot("weapon_m590")
    bot.state["clip"] = jnp.zeros(1, jnp.int32)
    bot.step(reload=True)
    shown = None
    while int(bot.state["kind"][0]) != NONE:
        bot.step()
        if shown is None and int(bot.state["clip"][0]) > 0:
            shown = bot.now - TICK
    # The start of a dry m590 ends 2.578 s after the press (measured); the game shows its round up to 0.4 s sooner.
    assert shown is not None
    assert 2.578 - 0.4 <= shown < 2.578 - TICK
    assert int(bot.state["clip"][0]) == 9


def test_a_reload_asked_while_the_bipod_changes_starts_when_it_is_at_rest() -> None:
    ends = []
    for left in (0.0, 1.0):
        bot = _Bot("weapon_m9")
        bot.state["clip"] = jnp.ones(1, jnp.int32)
        bot.step(reload=True, bipod_left=left)
        while int(bot.state["kind"][0]) != NONE:
            bot.step()
        ends.append(bot.now)
    assert ends[1] - ends[0] == pytest.approx(1.0)


@pytest.mark.parametrize("how", ["ladder", "throw"])
def test_a_ladder_or_a_throw_does_not_end_a_burst(how: str) -> None:
    bot = _Bot("weapon_cobra")
    bot.state["wait"] = jnp.full(1, 0.08, jnp.float32)
    bot.step(fire=True)
    # A round is queued: the gun is not put away until it has left.
    bot.step(**({"ladder": True} if how == "ladder" else {"thrown_until": 1.0}))
    assert bot.shots == [pytest.approx(0.08 + 3 * SERVER_TICK)]
