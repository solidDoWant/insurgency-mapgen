"""A blinded agent detects and hits less, and recovers after the flash fades."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.explosive_use import ExplosiveCommand, ExplosiveFeatures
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
# The deaths are counted from the blast on, over the first half of the blindness: its strength is at least a half there.
# A shooter then sees with a chance of at most a half and hits by that share again, so a twelfth of the deaths is
# expected of a flash that fades from its full strength.
FIRE_ROUNDS, BLAST, HALF_BLIND, FADED = 64, 19, 59, 99

pytestmark = pytest.mark.parametrize("backend", BACKENDS)


def _play(backend: str, *, flash: bool, fire: bool = False, ticks: int = 200) -> tuple[np.ndarray[Any, Any], bytes]:
    """The agents seeing each other (a sum over rounds) at each tick, and the played document."""
    seen, document, _ = _play_alive(backend, flash=flash, fire=fire, ticks=ticks)
    return seen, document


def _weak_shooters(backend: str) -> Any:
    """An engagement model whose shooters are slow enough that agents are still alive when the flash goes off."""
    return JaxEngagement(["rifle", "rifle"], rate_scales=[0.05, 0.05])


def _play_alive(
    backend: str, *, flash: bool, fire: bool, ticks: int, rounds: int = ROUNDS
) -> tuple[np.ndarray[Any, Any], bytes, list[int]]:
    """`_play`, and how many agents are alive after each tick."""
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((3,),))]
    tables = explosives.build_tables(sim, NO_WALL)
    # With flashbangs off the throw does nothing: the flashbang stays in the thrower's hand.
    features = ExplosiveFeatures(flash=flash, frag=True)
    commands = [ExplosiveCommand(r, 1, 0, "flash", 2) for r in range(rounds)]
    cls: Any = JaxExplosives
    counts = [{"flash": 1, "frag": 1}] * 2
    hook = cls(tables, counts, commands, features=features)
    seen: list[int] = []
    hooks: list[Any] = [hook, lambda _batch, sight: seen.append(int(np.asarray(sight).sum()))]
    if fire:
        hooks.append(_weak_shooters(backend))
    batch = new_batch(
        backend, sim, agents, seed=3, rounds=rounds, time_limit=30.0, hooks=tuple(hooks), ends_on_arrival=False
    )
    alive = []
    for _ in range(ticks):
        batch.step()
        alive.append(int(np.asarray(batch.state["alive"]).sum()))
    return np.asarray(seen), dumps(batch.document()), alive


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
    def alive(flash: bool) -> list[int]:
        return _play_alive(backend, flash=flash, fire=True, ticks=200, rounds=FIRE_ROUNDS)[2]

    def share_killed(living: list[int]) -> float:
        return 1.0 - living[HALF_BLIND] / living[BLAST]

    plain, flashed = alive(False), alive(True)
    assert plain[BLAST] - plain[HALF_BLIND] >= 10  # enough deaths to compare
    assert share_killed(flashed) < 0.5 * share_killed(plain)
    assert flashed[FADED] > flashed[-1]  # the shooters hit again after the fade


def test_a_flash_round_with_fire_plays_the_same_bytes_twice(backend: str) -> None:
    assert _play(backend, flash=True, fire=True)[1] == _play(backend, flash=True, fire=True)[1]
