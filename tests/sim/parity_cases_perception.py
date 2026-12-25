"""What a bot sees and hears of the fight, in each simulator world (see `test_parity_cases_perception.py`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import fireperception, level0env, level0loadout, level1env, level1memory, level2env
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.settings import HABITS, SETTING_RANGES, GameSettings
from tests.sim import parity_puppets as puppets
from tests.sim import parity_squads as squads
from tests.sim import parity_world as world
from tests.sim.parity_squads import FOE, MATE, THROWER
from tests.sim.parity_world import FLOOR_START, SPACING, TICK, Point, level1_env, move_to_area, nearest_area, yard
from tests.sim.servers import drawn_servers

Samples = np.ndarray[Any, Any]


# What the learner of a kick case goes through, by step and world: the degrees between the view it sees and its aim, and
# the health that a round took from it.
Kicks = tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]
KICK_TICKS = 40
# The share of its damage that a round takes in a kick case. The kick of a full round of a rifle is always at its cap,
# so it does not show how the kick grows with the damage.
WEAK_ROUND = 0.1


def _kicks_seen_level0() -> Kicks:
    """A standing learner of level 0 that its target shoots."""
    config = level0env.Level0Config(
        batch=32, episode_seconds=KICK_TICKS * TICK + 2.0, map_seeds=2, guns="full", falling=True, target_fires=True
    )
    state, _ = level0env.reset(jax.random.key(3), config)
    # A round takes a tenth of its health, so the learner lives through more of them.
    state = state._replace(bot_scale=jnp.full_like(state.bot_scale, 0.1))
    model = state.target_hit_model
    state = state._replace(target_hit_model=model._replace(damages=WEAK_ROUND * model.damages))
    stepper, seen, lost = jax.jit(level0env.step), [], []
    for _ in range(KICK_TICKS):
        result = stepper(state, idle_intents(config.batch))
        state = result.state
        seen.append(np.asarray(result.observation.pitch) - np.asarray(state.motors.pitch)[:, 0])
        lost.append(np.asarray(result.info.taken))
    hurt = np.asarray(lost)
    # Not the round that kills: it takes only what is left.
    return np.asarray(seen), 10.0 * np.where(hurt.cumsum(axis=0) < 99.0, hurt, 0.0)


def _reads_view(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    """A level 0 that stands and never turns, with the pitch that it sees as its carry."""
    from mapgen.sim.level0order import to_intents  # noqa: PLC0415

    del params, carry
    still = to_intents(order)._replace(view_change=jnp.zeros(2, jnp.float32), fire=jnp.bool_(False))
    return still, own.view[1]


def _kicks_seen_level1() -> Kicks:
    """A standing learner of level 1's world that its opponent shoots."""
    source, rounds = yard(sees=True), 32
    env = level1_env(source, FLOOR_START, _reads_view, carry=np.float32(0.0), rounds=rounds, opponents="shooting")
    bullets = env._engagement._bullets
    assert bullets is not None
    bullets.damages = WEAK_ROUND * bullets.damages
    stay = move_to_area(env, nearest_area(source, FLOOR_START))
    places = np.asarray(env.batch.state["positions"]).copy()
    places[:, 1] = (FLOOR_START[0] + 2 * SPACING, 0.0, 0.0)
    seen, lost = [], []
    for _ in range(KICK_TICKS):
        env.batch.state["positions"] = places.copy()
        env.batch.state["shot_from"] = places.copy()
        health = np.asarray(env.batch.state["health"]).copy()
        health[:, 0] = UNHURT
        env.batch.state["health"] = health
        env.step(stay)
        hook, own = env._level0_hook, env.batch.hook_state[0]
        assert hook is not None
        net = jax.tree_util.tree_unflatten(hook._tree, [own[n] for n in hook._names])["carry"].net
        # The view that the bot sees in a step holds the hits of the step before it.
        seen.append(np.asarray(net)[:, 0] - np.asarray(env.batch.state["view"])[:, 0, 1])
        lost.append(UNHURT - np.asarray(env.batch.state["health"])[:, 0])
    return np.asarray(seen)[1:], np.asarray(lost)[:-1]


UNHURT = 1000.0


def hit_kick(level: str) -> float:
    """How far a round throws the view of the learner it hits: the degrees for each 10 points of damage of a round in
    the body, and the share that is left one step later (a hundredth of the result)."""
    seen, lost = _kicks_seen_level0() if level == "level0" else _kicks_seen_level1()
    before = np.concatenate([np.zeros_like(seen[:1]), seen[:-1]])
    # A round that finds the view at rest and does not throw it as far as a round can.
    fresh = (lost > 0.0) & (before < 0.01) & (seen > 0.01) & (np.abs(seen - 4.0) > 0.01) & (np.abs(seen - 12.0) > 0.01)
    assert fresh.any(), "no round hits the learner"
    alone = fresh[:-1] & (lost[1:] == 0.0)
    assert alone.any(), "a round follows each hit at once"
    left = np.median((seen[1:] / np.maximum(seen[:-1], 0.01))[alone])
    # Most rounds hit the body. The median leaves out the head, and the steps in which two rounds hit: they take the
    # health of both and throw the view as the stronger one does.
    return float(np.median(10.0 * seen[fresh] / lost[fresh]) + left / 100.0)


def _perceived(
    level: str, field: str, state: dict[str, Any], of: Any, *, kind: int | None = None
) -> np.ndarray[Any, Any]:
    """Whether the enemy of the shooter `FOE` that `state` puts in the first place has perceived a shot of it, for each
    of `of`: `state` gives the changes of the world for one of them. The level's own perception decides.
    `kind`: only this kind of seen fire counts."""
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
        known = ~jnp.isnan(after[f"perceived.{field}.{team}"][0])
        if kind is not None:
            known &= after[f"perceived.seen_fire_kind.{team}"][0] == kind
        return known.any()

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
    # The round also passes close to the bot, which hears that behind its back too.
    seen = _perceived(level, "seen_fire_time", changes, angles, kind=fireperception.IMPACT)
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
    with drawn_servers():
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
        skills = config.team_skills
        rules = level1memory.Rules(None, None, skills, None, config.armour_misread, config.weapon_misread)
        memory = level1memory.setup(count, 2, skills=skills, seed=5, step=1, habits=np.ones((2, len(HABITS))))
        places = np.zeros((2, 3), np.float32)
        places[1, 0] = READ_RANGE
        stood = level1memory.World(*[None] * len(level1memory.World._fields))._replace(
            positions=places, held=np.zeros(2, np.int32), habits=np.ones((2, len(HABITS)), np.float32)
        )
        draws = level1memory.host_draws(5, 3, count, 2).glance
        glance = {k: v for k, v in memory.items() if k.startswith("glance.")}
        watch = jax.vmap(lambda m, d: level1memory._glance(rules, m, stood, ~jnp.eye(2, dtype=bool), d))
        read = (worn + np.asarray(watch(glance, draws)["glance.armour"])[:, 0, 1]) % len(level0loadout.ARMOUR_CLASSES)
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
    "hit_kick": (hit_kick, 2e-4),
    "settings_drawn": (settings_drawn, None),
}
NO_LEVEL_0: tuple[str, ...] = ("silencer", "seen_impacts", "settings_drawn")
NO_LEVEL_2: dict[str, str] = {
    "bipod": "its bots get no order to put a bipod down",
    "tracking_lag": "its bots get no order that names an enemy to follow",
    "hit_kick": "none of its bots reads its own view",
    "armour_misread": "none of its bots reads the armour class of an enemy",
}
