"""A scripted bot that holds its place turns to an enemy that hits it, fires at it or slips out of its view, and to
nobody that it can't know of. The expected numbers are those of the game's own bots, read from its server library."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import TURN_FIGHT, TURN_HIT, TURN_LOST, TURN_RANGE, TURN_SHOT
from mapgen.sim.jaxbatch import JaxBatch
from mapgen.sim.jaxmotor import command, idle_intents
from tests.sim.test_told_to_stay import _batch

BOT, ENEMY = 0, 1
WALK, RUN = 120.0, 250.0  # units a second
NEAR = 80.0  # units between the bot and the enemy behind it
# From straight behind to the edge of the 150 degree cone, at the 18 degrees a tick that a standing bot turns at most,
# and a tick to start and to look.
TURNED = 9


def _hold(obs: Any, state: Any, params: Any, key: Any) -> Any:
    return command(idle_intents(obs.alive.shape[0])._replace(move_to=obs.nav_area.astype(jnp.int32))), state


def _scene() -> JaxBatch:
    """The bot in area 2 looks along x, with the enemy in front of it."""
    batch = _batch((1, 2, 3, 5, 9, 10), _hold, [3])
    batch.step()
    return batch


def _view(batch: JaxBatch) -> float:
    return float(np.asarray(batch.state["view"])[0, BOT, 0])


def _behind(start: float, away: float) -> tuple[float, float]:
    """The place `away` units behind a bot that looks along `start` (degrees)."""
    return -away * float(np.cos(np.radians(start))), -away * float(np.sin(np.radians(start)))


def _step(
    batch: JaxBatch, place: tuple[float, float], *, fires: tuple[int, int] | None = None, hits: bool = False
) -> None:
    """One tick with the enemy at `place` from the bot. `fires`: who fired at whom in the tick before."""
    places = np.array(batch.state["positions"])
    places[0, ENEMY] = places[0, BOT] + [*place, 0.0]
    batch.state["positions"] = places
    fired, reached = np.full((1, 2), -1, np.int32), np.zeros((1, 2, 2), bool)
    if fires is not None:
        fired[0, fires[0]] = fires[1]
        reached[(0, *fires)] = hits
    batch.state["fired_at"], batch.state["reached"] = fired, reached
    batch.step()


def _aware(batch: JaxBatch, place: tuple[float, float], ticks: int) -> int | None:
    """After how many of `ticks` ticks with the enemy at `place` the bot sees them; None for never."""
    for k in range(1, ticks + 1):
        _step(batch, place)
        if bool(np.asarray(batch.sight)[0, BOT, ENEMY]):
            return k
    return None


def _ready() -> tuple[JaxBatch, float, tuple[float, float]]:
    """The scene once the bot forgot the enemy it saw at the start: the bot, where it looks, and a place behind it."""
    batch = _scene()
    start = _view(batch)
    place = _behind(start, NEAR)
    batch.state["enemy_tick"] = np.full((1, 2), -1, np.int32)
    batch.state["turn_enemy"] = np.full((1, 2), -1, np.int32)
    batch.state["turn_until"] = np.full((1, 2), -1, np.int32)
    return batch, start, place


@pytest.mark.parametrize("speed", [WALK, RUN])
@pytest.mark.parametrize("hits", [True, False])
def test_an_enemy_that_comes_from_behind_is_seen_once_it_fires(speed: float, hits: bool) -> None:
    """The bot holds its place. The enemy comes up behind it and opens fire: only then the bot turns, and at once. Its
    steps are left out, because they would turn the bot before."""
    batch, start, _ = _ready()
    away = 160.0
    while away > NEAR:
        away -= speed * TICK
        batch.state["turn_from"] = np.full((1, 2, 3), 1e6, np.float32)  # too fast for a walker: no steps
        _step(batch, _behind(start, away))
        assert not bool(np.asarray(batch.sight)[0, BOT, ENEMY])
    assert abs(_view(batch) - start) < 1.0, "a silent enemy turned the bot"
    place = _behind(start, away)
    _step(batch, place, fires=(ENEMY, BOT), hits=hits)
    seen = _aware(batch, place, 2 * TURNED)
    assert seen is not None
    assert seen <= TURNED


def test_a_shot_does_not_turn_a_bot_that_fights_but_a_hit_does() -> None:
    batch, _, place = _ready()
    _step(batch, place, fires=(BOT, ENEMY))
    _step(batch, place, fires=(ENEMY, BOT))
    assert _aware(batch, place, 2 * TURNED) is None
    for _ in range(round(TURN_FIGHT / TICK)):
        _step(batch, place)
    _step(batch, place, fires=(ENEMY, BOT))
    assert _aware(batch, place, 2 * TURNED) is not None
    batch, _, place = _ready()
    _step(batch, place, fires=(BOT, ENEMY))
    _step(batch, place, fires=(ENEMY, BOT), hits=True)
    assert _aware(batch, place, 2 * TURNED) is not None


@pytest.mark.parametrize(("speed", "turns"), [(WALK, True), (30.0, False)])
def test_a_bot_turns_to_the_steps_of_an_enemy_behind_it(speed: float, turns: bool) -> None:
    """At 120 units a second steps reach 300 units, at 30 only 75."""
    batch, start, _ = _ready()
    away = 160.0
    seen = False
    while away > NEAR:
        away -= speed * TICK
        _step(batch, _behind(start, away))
        seen |= bool(np.asarray(batch.sight)[0, BOT, ENEMY])
    seen |= _aware(batch, _behind(start, away), TURNED) is not None  # the look lasts 1 s
    turned = abs((_view(batch) - start + 180.0) % 360.0 - 180.0) > 1.0
    assert seen is turns
    assert turned is turns


def test_steps_do_not_turn_a_bot_that_fights() -> None:
    batch, start, _ = _ready()
    _step(batch, _behind(start, 160.0), fires=(BOT, ENEMY))
    for k in range(1, 11):
        _step(batch, _behind(start, 160.0 - k * WALK * TICK))
    assert abs(_view(batch) - start) < 1.0


def test_a_bot_follows_the_enemy_that_slips_out_of_its_view() -> None:
    """The enemy passes the bot. This is the round in which every bot kept its first view for good."""
    batch = _scene()
    start = _view(batch)
    front, behind = _behind(start, -NEAR), _behind(start, NEAR)
    _step(batch, front)
    assert bool(np.asarray(batch.sight)[0, BOT, ENEMY])
    _step(batch, behind)
    assert not bool(np.asarray(batch.sight)[0, BOT, ENEMY])
    seen = _aware(batch, behind, 2 * TURNED)
    assert seen is not None
    assert seen <= TURNED


def test_the_times_and_ranges_are_those_of_the_game() -> None:
    assert (TURN_HIT, TURN_SHOT, TURN_FIGHT, TURN_LOST, TURN_RANGE) == (1.0, 0.75, 5.0, 3.0, 256.0)
