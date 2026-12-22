"""Every round that a gun fires in a level-0 step lands on its own, for the learner's gun and for the target's, and
the rounds of the two go in the order of their times."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0draw, level0guns, level0weapons
from mapgen.sim.guns import Gun
from mapgen.sim.level0env import Level0Config, Level0State, reset, scripted_policy, step

BATCH = 8
# So much health that nobody dies, small enough that a 32-bit float still holds the loss of one round.
HEALTH = 1e5
# A gun of the shortest fire cycle in the game: it fires 1 or 2 rounds in a step.
FAST = Gun(cycle=4 / 64, magazine=200, spares=0, chamber=False, tactical=1.0, empty=1.0)
CONFIG = Level0Config(
    batch=BATCH,
    episode_seconds=3.0,
    map_seeds=2,
    guns="full",
    gun=FAST,
    target_health=True,
    target_fires=True,
    falling=True,
    knob_ranges={
        "reaction_time": (0.0, 0.0),
        "aim_spread": (0.0, 0.0),
        "tracking_lag": (0.0, 0.0),
        "decision_noise": (0.0, 0.0),
    },
)


def _started(config: Level0Config, seed: int = 1) -> tuple[Level0State, Any]:
    """Episodes whose bots cannot die, and whose guns are ready and neither kick nor spread."""
    state, obs = reset(jax.random.key(seed), config)
    still = jax.tree.map(jnp.zeros_like, (state.recoil_table, state.target_recoil_table))
    # A round takes a full health wherever it lands: a bot that walks is often hit in an arm or a leg.
    deadly = [
        model._replace(factors=jnp.full_like(model.factors, 10.0))
        for model in (state.hit_model, state.target_hit_model)
    ]
    return state._replace(
        hit_model=deadly[0],
        target_hit_model=deadly[1],
        target_health=jnp.full(BATCH, HEALTH, jnp.float32),
        fall_lost=state.fall_lost - HEALTH,
        recoil_table=still[0],
        target_recoil_table=still[1],
    ), obs


def _play(state: Level0State, obs: Any, steps: int = 30) -> dict[str, np.ndarray[Any, Any]]:
    """Per step and episode: the rounds that left each magazine, and the health they took."""
    out: dict[str, list[Any]] = {"fired": [], "lost": [], "target_fired": [], "taken": []}
    for k in range(steps):
        before = state
        result = step(state, scripted_policy(obs, jax.random.key(k)))
        state, obs = result.state, result.observation
        out["fired"].append(before.gun["clip"][:, 0] - state.gun["clip"][:, 0])
        out["lost"].append(before.target_health - state.target_health)
        out["target_fired"].append(state.target_gun["shots"][:, 0])
        out["taken"].append(result.info.taken)
    return {name: np.asarray(jnp.stack(rows)) for name, rows in out.items()}


def test_the_health_lost_is_that_of_every_round_that_left_the_magazine() -> None:
    played = _play(*_started(CONFIG))
    for fired, lost in ((played["fired"], played["lost"]), (played["target_fired"], played["taken"])):
        landed = lost > 0.0
        assert landed.sum() > 50
        assert set(fired[landed].tolist()) == {1, 2}
        assert lost[landed].tolist() == (100.0 * fired[landed]).tolist()


def test_each_round_of_a_step_has_a_spread_draw_of_its_own() -> None:
    state, obs = _started(CONFIG)
    # A spread much wider than the target: of two rounds in a step, often only one lands.
    wide = state._replace(
        recoil_table=state.recoil_table._replace(spread=jnp.float32(8.0)),
        target_recoil_table=state.target_recoil_table._replace(spread=jnp.full(BATCH, 8.0, jnp.float32)),
    )
    played = _play(wide, obs)
    for fired, lost in ((played["fired"], played["lost"]), (played["target_fired"], played["taken"])):
        two = lost[fired == 2]
        assert (two == 100.0).sum() > 5
        assert (two == 200.0).sum() > 5


def test_the_targets_drawn_shotgun_fires_every_pellet() -> None:
    config = replace(CONFIG, gun=None, episode_loadout=True, weapon_draw=True)
    state, obs = _started(config)
    index = level0weapons.pool().weapons.index("weapon_saiga12auto")
    one = jnp.ones(len(level0draw.FACTOR_NAMES), jnp.float32)
    table = jax.tree.map(lambda a: jnp.broadcast_to(a[None], (BATCH, *a.shape)), level0weapons.episode_guns(index, one))
    armed = state._replace(
        target_weapon=jnp.full(BATCH, index, jnp.int32),
        target_factors=jnp.ones_like(state.target_factors),
        target_gun_table=table,
        target_gun=jax.vmap(level0weapons.gun_start)(table),
    )
    taken = _play(armed, obs)["taken"]
    pellet = float(level0weapons.hit_lost(index, 1.0, "chest", 100.0, jnp.ones(7, jnp.float32)))
    # With no spread, a round takes 25 times the health of one pellet, each rounded and capped on its own.
    assert taken.max() >= 20 * pellet > 0.0


def test_no_drawn_weapon_fires_more_rounds_in_a_step_than_the_step_plays() -> None:
    count = len(level0weapons.pool().weapons)
    quick = jnp.full(len(level0draw.FACTOR_NAMES), level0draw.DrawConfig().perturbation[0], jnp.float32)
    cycles = jax.vmap(lambda i: level0weapons.episode_guns(i, quick).cycle[0])(jnp.arange(count))
    assert float(cycles.min()) * level0guns.ROUNDS_PER_STEP >= 0.1
    # The step plays one round of pellets.
    pellets = level0weapons.catalogue().pellets[:count]
    assert (pellets > 1).any()
    assert float(cycles[pellets > 1].min()) >= 0.1
    with pytest.raises(ValueError, match="more than 3 rounds"):
        level0guns.initial(replace(FAST, cycle=0.03), 1)


def _duel(lead: float, key: int = 5) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Of the pairs that fire at each other in one step: who died (learner, target). Each round kills. The target's gun
    is ready `lead` seconds after the learner's (before it when negative)."""
    state, obs = _started(CONFIG)
    # The learner looks at the target, and each sees the other, before the guns are ready.
    for k in range(20):
        result = step(state, scripted_policy(obs, jax.random.key(k))._replace(fire=jnp.zeros(BATCH, bool)))
        state, obs = result.state, result.observation
    dead_l, dead_t = [], []
    for k in range(6):
        armed = state._replace(
            gun={**state.gun, "wait": jnp.full_like(state.gun["wait"], max(-lead, 0.0))},
            target_gun={**state.target_gun, "wait": jnp.full_like(state.target_gun["wait"], max(lead, 0.0))},
            key=jax.random.split(jax.random.key(key + k), BATCH),
            target_health=jnp.full(BATCH, 100.0, jnp.float32),
            fall_lost=jnp.zeros_like(state.fall_lost),
        )
        after = step(armed, scripted_policy(obs, jax.random.key(k)))
        dead_l.append(np.asarray(after.info.taken) >= 100.0)
        dead_t.append(np.asarray(after.state.target_health) <= 0.0)
        # A dead learner's later rounds stay in its magazine.
        fired = np.asarray(armed.gun["clip"] - after.state.gun["clip"])[:, 0]
        assert (fired == np.asarray(after.info.shots)).all()
        assert (fired[dead_l[-1] & ~dead_t[-1]] == 0).all() or lead > 0.0
    return np.asarray(dead_l), np.asarray(dead_t)


@pytest.mark.parametrize("lead", [0.05, -0.05])
def test_only_the_one_whose_gun_is_ready_later_in_the_step_dies(lead: float) -> None:
    def dies_first(lead: float) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        # Twelve rounds of the draw: about one pair in four hits.
        learner, target = (np.concatenate(dead) for dead in zip(*(_duel(lead, key) for key in (5, 105)), strict=True))
        return (target, learner) if lead > 0.0 else (learner, target)

    # The pairs whose first gun hits when the second one fires nothing in the step: no aim is certain to hit.
    hits = dies_first(4.0 * lead)[0]
    assert hits.sum() > 12
    first, second = dies_first(lead)
    assert first[hits].all()
    assert not second[hits].any()


def test_of_two_guns_ready_at_the_same_time_exactly_one_kills_and_either_may() -> None:
    dead = [_duel(0.0, key=100 * k) for k in range(4)]
    learner, target = np.concatenate([d[0] for d in dead]), np.concatenate([d[1] for d in dead])
    assert not (learner & target).any()
    assert learner.sum() > 20
    assert target.sum() > 20


def test_a_later_round_of_a_step_leaves_with_the_kick_of_the_one_before() -> None:
    state, obs = _started(CONFIG)
    table = state.recoil_table
    # Every round kicks 40 degrees up: the first round of a step hits, and a second one flies over.
    up = table._replace(vertical=jnp.full(2, 40.0, jnp.float32), cycle=jnp.float32(FAST.cycle), by_weight=None)
    for k in range(20):
        result = step(state, scripted_policy(obs, jax.random.key(k))._replace(fire=jnp.zeros(BATCH, bool)))
        state, obs = result.state, result.observation
    lost = {}
    for name, kick in (("still", table), ("up", up)):
        after = step(state._replace(recoil_table=kick), scripted_policy(obs, jax.random.key(9))).state
        assert (np.asarray(state.gun["clip"][:, 0] - after.gun["clip"][:, 0]) == 2).all()
        lost[name] = np.asarray(state.target_health - after.target_health)
    # A target that stands in the shooter is hit in every direction.
    apart = np.linalg.norm(np.asarray(state.motors.position[:, 0] - state.motors.position[:, 1]), axis=-1) > 40.0
    assert (lost["still"][apart] == 200.0).sum() >= BATCH / 2
    assert lost["up"][apart].tolist() == (lost["still"][apart] / 2).tolist()
