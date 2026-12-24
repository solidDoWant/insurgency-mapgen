"""Where a bot sees an enemy and turns to one, and what the dust of an explosion hides. The parity guard compares the
levels (see `test_parity_guard.py`)."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0hook, level1env
from mapgen.sim.jaxbatch import clear_loop_cache, device_tree
from mapgen.sim.jaxmotor import STAND_EYE_HEIGHT
from mapgen.sim.level0hook import Level0Hook
from mapgen.sim.settings import DEFAULT_KNOBS
from tests.sim import parity_world as world
from tests.sim.parity_world import Point
from tests.sim.test_hull_clip import SPACING

START: Point = (2 * SPACING, 2 * SPACING, 0.0)
GOAL: Point = (4 * SPACING, 2 * SPACING, 0.0)


def view_cone(level: str) -> float:
    """How far off the middle of its view a bot sees an enemy, in degrees: at rest, plus 1000 times the same in the
    tick after its gun fired, plus 1e6 times the same while it only remembers an enemy."""
    source = world.yard(sees=True)
    env: Any = world.level1_env(source, START) if level == "level1" else world.level2_env(source, START, GOAL)
    batch, now = env.batch, 1000
    core = {name: jnp.asarray(leaf[0]) for name, leaf in device_tree(batch.state).items()}
    places = jnp.asarray([START, GOAL], jnp.float32)
    core |= {
        "positions": places,
        "eye_z": places[:, 2],
        "area_index": jnp.asarray(batch.area_at(places)).astype(jnp.int32),
        "alive": jnp.ones(2, jnp.bool_),
        "round_over": jnp.bool_(False),
    }

    def sees(yaw: Any, target: Any, last: Any) -> Any:
        mine = {
            **core,
            "view": core["view"].at[0].set(jnp.stack([yaw, 0.0])),
            "fired_at": core["fired_at"].at[0].set(target),
            "enemy_tick": core["enemy_tick"].at[0].set(last),
        }
        return batch._sight(mine, jnp.int32(now))[1][0, 1]

    look = jax.jit(jax.vmap(sees, in_axes=(0, None, None)))
    angles = np.arange(0.5, 180.0)

    def widest(target: int, last: int = -1) -> float:
        seen = np.asarray(look(jnp.asarray(angles, jnp.float32), jnp.int32(target), jnp.int32(last)))
        assert seen[0]
        assert not seen[-1]
        return float(np.floor(angles[seen].max()) + 1.0)

    # The bot shoots at nobody, and then at the enemy, which is player 1.
    rest, attack = widest(-1), widest(1)
    assert attack < rest
    return rest + 1e3 * attack + 1e6 * widest(-1, now - 1)


# The bot stands in the open. The enemy is `NEAR` units before or behind it.
PLACE: Point = (3.5 * SPACING, 3.5 * SPACING, 0.0)
NEAR = 80.0
# A standing bot turns from straight behind into its view well within these ticks.
TURN_TICKS = 25


@contextlib.contextmanager
def _eye_heights(enemy: int, height: float) -> Generator[None]:
    """The eye of agent `enemy` is `height` units over its feet and every other one at a standing bot's, whatever their
    stance. The view cone counts height, and level 2's enemy is a scripted bot that holds and crouches when it sees,
    while level 1's is a learner without an order, which stands."""
    offsets = Level0Hook._eye_offset

    def held(self: Level0Hook, positions: Any, head_from: Any, moved: Any) -> Any:
        out = offsets(self, positions, head_from, moved)
        return out.at[:, 2].set(STAND_EYE_HEIGHT).at[enemy, 2].set(height)

    # A step compiled without the patch would play on without it, and one with it in later cases.
    clear_loop_cache()
    try:
        with mock.patch.object(Level0Hook, "_eye_offset", held):
            yield
    finally:
        clear_loop_cache()


def scripted_turn(level: str, skill: float | None = None, enemy_eye: float = STAND_EYE_HEIGHT) -> np.ndarray[Any, Any]:
    """`_scripted_turn` with the eye of the enemy at `enemy_eye`, the same at every level."""
    with _eye_heights(0 if level == "level1" else 1, enemy_eye):
        return _scripted_turn(level, skill)


def _scripted_turn(level: str, skill: float | None = None) -> np.ndarray[Any, Any]:
    """After how many ticks a scripted bot sees an enemy behind it, -1 for never: an enemy it lost there, one that makes
    no sound, one that fires, one that fires while the bot fights, and one that hits it while it fights. Every bot has
    the `skill`, or the default knobs without one."""

    def no_draw(keys: Any, players: int, steps: float) -> np.ndarray[Any, Any]:
        # Every bot waits the same whole steps for its orders, so that no draw makes the levels differ.
        return np.zeros((len(keys), players), bool)

    source = world.yard(sees=True)
    # Level 1 draws the knobs of each bot, its turn speed too. With a skill nobody has an aim error: it is a draw of
    # its own for each bot, and a bad bot turns to where it wrongly aims.
    exact = {} if skill is None else {"aim_spread": (0.0, 0.0)}
    with mock.patch.object(level0hook, "waits_less", no_draw), mock.patch.dict(level1env.KNOB_RANGES, exact):
        knobs = DEFAULT_KNOBS if skill is None else level1env.knobs_at(skill)
        drawn = {name: (getattr(knobs, name),) * 2 for name in level1env.KNOB_NAMES}
        # The scripted bot is level 1's opponent, and at level 2 the bot of the commander.
        if level == "level1":
            with mock.patch.dict(level1env.KNOB_RANGES, drawn):
                env: Any = world.level1_env(source, PLACE)
        else:
            env = world.level2_env(source, PLACE, GOAL, walks=False, skill=skill)
    batch, (bot, enemy) = env.batch, (1, 0) if level == "level1" else (0, 1)

    def step(way: np.ndarray[Any, Any], fires: tuple[int, int] | None = None, hits: bool = False) -> bool:
        """One tick with the enemy at `way` from the bot, and whether the bot then sees it. `fires`: who fired at whom
        in the tick before, and `hits` whether it hit."""
        shape = np.shape(batch.state["alive"])
        places = np.array(batch.state["positions"])
        places[0, bot] = PLACE
        places[0, enemy] = np.add(PLACE, [*way, 0.0])
        fired, reached = np.full(shape, -1, np.int32), np.zeros((*shape, shape[1]), bool)
        if fires is not None:
            fired[0, fires[0]], reached[(0, *fires)] = fires[1], hits
        health = np.full(shape, world.UNKILLABLE, np.float32)
        values = {"positions": places, "fired_at": fired, "reached": reached, "health": health}
        for name, value in values.items():
            batch.state[name] = value
        batch.step()
        assert batch.sight is not None
        moved = np.linalg.norm(np.asarray(batch.state["positions"])[0] - places[0], axis=-1)
        assert (moved[[bot, enemy]] < NEAR / 2).all(), f"a bot is not where the case put it: {moved}"
        return bool(np.asarray(batch.sight)[0, bot, enemy])

    def after(way: np.ndarray[Any, Any]) -> float:
        """How many ticks with the enemy at `way` pass until the bot sees it."""
        return next((float(k) for k in range(1, TURN_TICKS + 1) if step(way)), -1.0)

    def ahead() -> np.ndarray[Any, Any]:
        yaw = np.radians(float(np.asarray(batch.state["view"])[0, bot, 0]))
        return NEAR * np.array([np.cos(yaw), np.sin(yaw)])

    def forget() -> np.ndarray[Any, Any]:
        """The bot knows of no enemy any more. Returns the place behind it."""
        for name in ("enemy_tick", "turn_enemy", "turn_until", "own_shot_tick", "view_memory_tick", "view_heard_tick"):
            if name in batch.state:
                batch.state[name] = np.full(np.shape(batch.state[name]), -1, np.int32)
        return -ahead()

    # A bad bot takes long to look at the enemy it sees.
    for _ in range(1 if skill is None else TURN_TICKS):
        step(np.array([NEAR, 0.0]))
    front = ahead()
    assert step(front)
    lost = after(-front)
    silent = after(forget())
    back = forget()
    step(back, fires=(enemy, bot))
    shot = after(back)
    back = forget()
    step(back, fires=(bot, enemy))
    step(back, fires=(enemy, bot))
    fight = after(back)
    step(back, fires=(enemy, bot), hits=True)
    return np.array([lost, silent, shot, fight, after(back)])


def bot_skill(level: str) -> np.ndarray[Any, Any]:
    """`scripted_turn` of the worst bot and of the best one."""
    return np.stack([scripted_turn(level, skill) for skill in (0.0, 1.0)])


def through_dust(level: str) -> float:
    """Sight past the dust of a frag that went off 2 s ago, wider than a smoke cloud of that age, for a stock bot: one
    bit for a pair it lets through, one for a pair it hides."""
    look = {"level1": world.obscured_level1, "level2": world.obscured_level2}
    return look[level](world.yard(), "stock_dust")


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "view_cone": (view_cone, 0.0),
    "scripted_turn": (scripted_turn, 0.0),
    "bot_skill": (bot_skill, 0.0),
    "sight_through_dust": (through_dust, 0.0),
}
# Only levels 1 and 2 play them (rows `sight.enemy_fov`, `sight.turns` and `w49.explosion_dust` of the ledger).
NO_LEVEL_0: tuple[str, ...] = ("view_cone", "scripted_turn", "bot_skill", "sight_through_dust")
NO_LEVEL_2: dict[str, str] = {}
