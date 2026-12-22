"""What a bot sees and hears of the fight, in each simulator world (see `test_parity_cases_perception.py`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import fireperception, level0env, level0loadout, level1env, level1glances, level2env
from mapgen.sim.settings import SETTING_RANGES, GameSettings
from tests.sim import parity_puppets as puppets
from tests.sim import parity_squads as squads
from tests.sim import parity_world as world
from tests.sim.parity_squads import FOE, MATE, THROWER
from tests.sim.parity_world import SPACING, Point

Samples = np.ndarray[Any, Any]


def _perceived(level: str, field: str, state: dict[str, Any], of: Any) -> np.ndarray[Any, Any]:
    """Whether the enemy of the shooter `FOE` that `state` puts in the first place has perceived a shot of it, for each
    of `of`: `state` gives the changes of the world for one of them. The level's own perception decides."""
    env = squads._env_level1() if level == "level1" else squads._env_level2()
    # The policies perceive. The hook that moves the bots wraps them, and keeps their state with its own.
    pairs: list[tuple[Any, Any]] = list(zip(env.batch.hooks, env.batch.hook_state, strict=True))
    hook, own = next((h.policies, o) for h, o in pairs if hasattr(h, "policies"))
    core = {name: jnp.asarray(leaf[0]) for name, leaf in env.batch.state.items()}
    core |= {
        "alive": jnp.ones(4, jnp.bool_),
        "round_over": jnp.bool_(False),
        "shot_tracer": jnp.zeros(4, jnp.bool_),
    }
    mine = {name: jnp.asarray(leaf[0]) for name, leaf in own.items()}
    team = next(team for team, players in hook._players.items() if THROWER in players)

    def once(value: Any) -> Any:
        now = {**core, **{name: jnp.asarray(leaf(value)) for name, leaf in state.items()}}
        nobody = jnp.zeros((4, 4), jnp.bool_)
        after = hook._perceive_fire(env.batch, now, mine, sight=nobody, key=jax.random.key(0), tick=jnp.int32(9))
        return ~jnp.isnan(after[f"perceived.{field}.{team}"][0]).all()

    return np.asarray(jax.vmap(once)(jnp.asarray(of, jnp.float32)))


def _shot_at(target: int) -> Callable[[Any], Any]:
    return lambda _: jnp.full(4, -1, jnp.int32).at[FOE].set(target)


def hearing_range(level: str, *, silenced: bool) -> float:
    """How far away a bot hears a shot of an enemy that it does not see, to 100 units."""
    distances = np.arange(100.0, 10000.0, 100.0)
    changes: dict[str, Any] = {
        "positions": jnp.zeros((4, 3), jnp.float32).at[FOE, 0].set,
        "fired_at": _shot_at(MATE),
        "shot_db": lambda _: jnp.full(4, fireperception.shot_level(silenced), jnp.float32),
    }
    heard = _perceived(level, "heard_time", changes, distances)
    assert heard[0]
    assert not heard[-1]
    return float(distances[heard].max())


# In the open part of the yard.
LOOKOUT: Point = (3.5 * SPACING, 2 * SPACING, 0.0)


def impact_view(level: str) -> float:
    """How far off the middle of its view a bot sees a round hit its teammate 80 units away, to 1 degree."""
    angles = np.arange(0.0, 180.0)

    def places(angle: Any) -> Any:
        turn = jnp.radians(angle)
        at = jnp.asarray([LOOKOUT] * 4, jnp.float32).at[FOE].set(jnp.asarray((LOOKOUT[0], 4 * SPACING, 0.0)))
        return at.at[MATE, :2].add(80.0 * jnp.stack([jnp.cos(turn), jnp.sin(turn)]))

    changes: dict[str, Any] = {
        "positions": places,
        "fired_at": _shot_at(MATE),
        "shot_end": lambda angle: jnp.zeros((4, 3), jnp.float32).at[FOE].set(places(angle)[MATE]),
        "view": lambda _: jnp.zeros((4, 2), jnp.float32),
    }
    seen = _perceived(level, "seen_fire_time", changes, angles)
    assert seen[0]
    assert not seen[-1]
    return float(angles[seen].max())


def settings_drawn(level: str) -> Samples:
    """The game settings of many seeded episodes, each as a share of its range (seeds x settings)."""
    shares = []
    for seed in range(1000):
        drawn = _drawn_settings(level, seed)
        shares.append([(getattr(drawn, name) - r.low) / (r.high - r.low) for name, r in SETTING_RANGES.items()])
    return np.asarray(shares, np.float64)


def _drawn_settings(level: str, seed: int) -> GameSettings:
    if level == "level1":
        return level1env.sample_episode(level1env.Level1Config(), seed, 2).settings
    return level2env.sample_episode(level2env.Level2Config(), seed).settings


def silencer(level: str) -> float:
    """How far a shot is heard, plus 1e5 times how far one with a silencer is heard."""
    loud, silenced = (hearing_range(level, silenced=on) for on in (False, True))
    assert silenced < loud
    return loud + 1e5 * silenced


# Between the range at which nobody misreads and the one at which most do.
READ_RANGE = 1500.0


def armour_misread(level: str) -> Samples:
    """Whether a bot reads the armour of an enemy as the next class, and as the one after it (reads x 2)."""
    count, worn = 4000, 0
    if level == "level0":
        most = level0env.Level0Config().skills.armour_misread
        keys = jax.random.split(jax.random.key(5), count)
        read = jax.vmap(lambda key: level0loadout.glance(key, worn, READ_RANGE, True, most))(keys)
    else:
        config = level1env.Level1Config()
        glances = level1glances.EnemyGlances(
            count, 2, ["weapon_mp5"], 5, armour=config.armour_misread, weapon=config.weapon_misread
        )
        places = np.zeros((count, 2, 3))
        places[:, 1, 0] = READ_RANGE
        sees = np.broadcast_to(~np.eye(2, dtype=bool), (count, 2, 2))
        glances.watch(3, sees, places, np.zeros((count, 2), np.int32))
        read = glances.armour(np.full((count, 2), worn), [0], np.ones((count, 1, 1), np.int64))[:, 0, 0]
    read = np.asarray(read)
    return np.stack([read == worn + 1, read == worn + 2], axis=1).astype(np.float64)


def tracking_lag(level: str) -> float:
    """How many seconds after a passing enemy a bot's view gets to a yaw, less the bot's own tracking lag."""
    trace, now = (puppets.level0 if level == "level0" else puppets.level1)().of("tracks"), 15
    lag = float(trace.lag)
    assert lag >= world.TICK / 2, "the bot has no lag"
    assert (np.diff(trace.bearing[: now + 1]) > 0.0).all(), "the enemy does not pass"
    there = np.interp(trace.yaw[now], trace.bearing[: now + 1], np.arange(now + 1) * world.TICK)
    return now * world.TICK - float(there) - lag


RULES: dict[str, tuple[Callable[[str], float | Samples], float | None]] = {
    "silencer": (silencer, 0.0),
    "seen_impacts": (impact_view, 0.0),
    "armour_misread": (armour_misread, None),
    "tracking_lag": (tracking_lag, 0.005),
    "bipod": (puppets.gunners, None),
    "settings_drawn": (settings_drawn, None),
}
NO_LEVEL_0: tuple[str, ...] = ("silencer", "seen_impacts", "settings_drawn")
NO_LEVEL_2: dict[str, str] = {
    "bipod": "its bots get no order to put a bipod down",
    "tracking_lag": "its bots get no order that names an enemy to follow",
    "armour_misread": "none of its bots reads the armour class of an enemy",
}
