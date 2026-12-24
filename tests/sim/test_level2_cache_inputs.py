"""The level-2 commander's inputs of the objective's cache: its place, the health that the setting gives a new one, and
the damage that the team saw or did, never the true health."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.explosive_use import FRAG
from mapgen.sim.jaxbatch import CACHE_HEALTH, device_tree
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.level2env import Level2Env
from mapgen.sim.level2policy import CACHE_HEALTH_SCALE, PLACE_SCALE, features
from tests.sim.test_level2_cache import PLAYERS, _env, _health, _play, _sim, _throw

LOSS = 60.0


def test_the_commander_reads_the_place_of_the_cache_and_the_setting_of_its_health() -> None:
    env = _env()
    obs = env.observation()
    objective = _sim().stages[0].objective
    assert objective is not None
    place = np.asarray(objective.position, np.float32)
    np.testing.assert_allclose(np.asarray(obs.cache_place)[0], place)
    assert float(obs.cache_health[0]) == CACHE_HEALTH
    assert float(obs.cache_seen[0]) == 0.0
    inputs = features(obs, 100.0)
    context = np.asarray(inputs.context)[0]
    np.testing.assert_allclose(context[7:12], [*(place / PLACE_SCALE), CACHE_HEALTH / CACHE_HEALTH_SCALE, 0.0])
    way = (place - np.asarray(obs.position)[0]) / PLACE_SCALE
    expected = np.concatenate([way, np.linalg.norm(way, axis=-1, keepdims=True)], axis=-1)
    np.testing.assert_allclose(np.asarray(inputs.tokens)[0, :, 7:11], expected, rtol=1e-6)
    assert (expected[:, 3] > 0.0).all()


def test_the_damage_of_a_frag_that_the_team_saw_is_what_the_cache_lost() -> None:
    env = _env()
    _throw(env, FRAG, 1)
    _play(env, 8.0)
    obs = env.observation()
    assert 0.0 < float(obs.cache_seen[0]) == pytest.approx(CACHE_HEALTH - _health(env))
    share = float(np.asarray(features(obs, 100.0).context)[0, 11])
    assert share == pytest.approx(float(obs.cache_seen[0]) / CACHE_HEALTH)


def _after_a_hit(
    env: Level2Env, *, sees: list[int], alive: list[int], by: int = 0, before: float = 0.0, **core_changes: Any
) -> tuple[float, np.ndarray[Any, Any]]:
    """What the attackers know of the damage after a tick in which the cache lost `LOSS` by the hit of agent `by`, with
    the agents `sees` in sight of the cache and the agents `alive` alive, and what their reports on the way hold."""
    batch = env.batch
    at = batch.hooks.index(env.memory)
    explosives = next(i for i, h in enumerate(batch.hooks) if isinstance(h, JaxExplosives))
    core = {name: value[0] for name, value in device_tree(batch.state).items()}
    owns = [{name: value[0] for name, value in device_tree(own).items()} for own in batch.hook_state]
    agents = core["alive"].shape[0]
    living = jnp.zeros(agents, bool).at[jnp.asarray(alive, jnp.int32)].set(True)
    seeing = jnp.zeros(agents, bool).at[jnp.asarray(sees, jnp.int32)].set(True)
    core |= {"alive": living, "cache_lost": jnp.full_like(core["cache_lost"], LOSS), **core_changes}
    owns[explosives]["cache_by"] = jnp.full_like(owns[explosives]["cache_by"], by)
    team = env.attack_team
    owns[at][f"side.{team}.cache_seen"] = jnp.float32(before)
    owns[at][f"report.{team}.cache_seen"] = jnp.full_like(owns[at][f"report.{team}.cache_seen"], before)
    sight = jnp.zeros((agents, agents), bool)
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(batch, "point_sight", lambda *_: (seeing & living)[:, None])
        mine = env.memory.after(batch, core, owns, seen={"sight": sight}, tick=jnp.int32(1))[at]
    return float(mine[f"side.{team}.cache_seen"]), np.asarray(mine[f"report.{team}.cache_seen"])


@pytest.mark.parametrize(
    ("sees", "alive", "by", "known"),
    [
        ([], [1, 2], 0, 0.0),  # thrown by one who is dead by now, and nobody looks
        ([3], [1, 2, 3], 0, 0.0),  # only a defender looks
        ([0], [1, 2], 0, 0.0),  # the dead do not look
        ([1], [1, 2], 0, LOSS),  # a living teammate looks
        ([], [0, 1], 0, LOSS),  # the thrower lives
    ],
)
def test_a_hit_counts_only_when_a_living_member_of_the_team_saw_or_did_it(
    sees: list[int], alive: list[int], by: int, known: float
) -> None:
    env = _env(guarded=True)
    assert PLAYERS == 3  # agent 3 is the defender
    assert _after_a_hit(env, sees=sees, alive=alive, by=by)[0] == known


@pytest.mark.parametrize("news", [{"stage": jnp.int32(1)}, {"counterattack": jnp.bool_(True)}])
def test_the_damage_starts_again_with_a_new_cache(news: dict[str, Any]) -> None:
    env = _env()
    assert _after_a_hit(env, sees=[0], alive=[0], before=50.0)[0] == 50.0 + LOSS
    known, on_the_way = _after_a_hit(env, sees=[0], alive=[0], before=50.0, **news)
    assert known == 0.0
    assert not on_the_way.any()
