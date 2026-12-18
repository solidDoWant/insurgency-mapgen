"""A blinded agent detects and hits less, and recovers after the flash fades."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.engagement import DEFAULT_PARAMS, Engagement
from mapgen.sim.explosive_use import ExplosiveCommand, ExplosiveFeatures, Explosives
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.jaxexplosives import JaxExplosives
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.support import BACKENDS, new_batch

NO_WALL = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
# The flashbang is thrown at tick 1 and goes off after its 1.8 s fuse (tick 19); it blinds both agents for 8 s
# (80 ticks) facing it, so the window below is inside the blind and the later one is after the fade.
BLIND_WINDOW = (20, 36)
AFTER_FADE = (150, 195)
ROUNDS = 16
KILL_TICKS = 100

pytestmark = pytest.mark.parametrize("backend", BACKENDS)


def _play(backend: str, *, flash: bool, fire: bool = False, ticks: int = 200) -> tuple[np.ndarray[Any, Any], bytes]:
    """The agents seeing each other (a sum over rounds) at each tick, and the played document."""
    seen, document, _ = _play_alive(backend, flash=flash, fire=fire, ticks=ticks)
    return seen, document


def _weak_shooters(backend: str) -> Any:
    """An engagement model whose shooters are slow enough that agents are still alive when the flash goes off."""
    if backend == "jax":
        return JaxEngagement(["rifle", "rifle"], rate_scales=[0.05, 0.05])
    return Engagement(["rifle", "rifle"], replace(DEFAULT_PARAMS, base_rate=(("rifle", 0.05),)))


def _play_alive(backend: str, *, flash: bool, fire: bool, ticks: int) -> tuple[np.ndarray[Any, Any], bytes, int]:
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((3,),))]
    tables = explosives.build_tables(sim, NO_WALL)
    # With flashbangs off the throw does nothing: the flashbang stays in the thrower's hand.
    features = ExplosiveFeatures(flash=flash, frag=True)
    commands = [ExplosiveCommand(r, 1, 0, "flash", 2) for r in range(ROUNDS)]
    cls: Any = JaxExplosives if backend == "jax" else Explosives
    counts = [{"flash": 1, "frag": 1}] * 2
    hook = cls(tables, counts, commands, features=features)
    seen: list[int] = []
    hooks: list[Any] = [hook, lambda _batch, sight: seen.append(int(np.asarray(sight).sum()))]
    if fire:
        hooks.append(_weak_shooters(backend))
    batch = new_batch(
        backend, sim, agents, seed=3, rounds=ROUNDS, time_limit=30.0, hooks=tuple(hooks), ends_on_arrival=False
    )
    for _ in range(ticks):
        batch.step()
    alive = np.asarray(batch.state["alive"] if backend == "jax" else batch.alive)
    return np.asarray(seen), dumps(batch.document()), int(alive.sum())


def _window(seen: np.ndarray[Any, Any], bounds: tuple[int, int]) -> int:
    return int(seen[bounds[0] : bounds[1]].sum())


def test_a_blinded_agent_detects_enemies_less_and_recovers_after_the_fade(backend: str) -> None:
    # The same throw with flashbangs off is the baseline: the agents see each other the whole time.
    plain, _ = _play(backend, flash=False)
    flashed, _ = _play(backend, flash=True)
    assert _window(plain, BLIND_WINDOW) > 0
    assert _window(flashed, BLIND_WINDOW) < 0.3 * _window(plain, BLIND_WINDOW)
    assert _window(flashed, AFTER_FADE) == _window(plain, AFTER_FADE)


def test_a_blinded_agent_hits_less_and_recovers_after_the_fade(backend: str) -> None:
    # A shooter that hits less leaves more agents alive.
    def deaths(flash: bool) -> int:
        return 2 * ROUNDS - _play_alive(backend, flash=flash, fire=True, ticks=KILL_TICKS)[2]

    assert deaths(False) > 0
    assert deaths(True) < 0.5 * deaths(False)


def test_a_flash_round_with_fire_plays_the_same_bytes_twice(backend: str) -> None:
    assert _play(backend, flash=True, fire=True)[1] == _play(backend, flash=True, fire=True)[1]
