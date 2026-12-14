"""Launcher rounds in flight on both cores: walls, spread, arming and where a round lands."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mapgen.sim.core import AgentSpec
from mapgen.sim.explosive_use import ExplosiveCommand
from mapgen.sim.settings import ROUND_SERVER
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.support import BACKENDS, checkpoint_rules, new_batch
from tests.sim.test_explosive_use import ALL_ON, _batch, _cache_map, _hook, _own, _tables

GRENADE = {"frag": "grenade_m67", "smoke": "grenade_m18", "launcher": "grenade_m203_he"}
ROCKET = {"frag": "grenade_m67", "smoke": "grenade_m18", "launcher": "rocket_rpg7"}


def _fired(
    backend: str, target: int, *, sight: int = 10, places: tuple[int, int] = (1, 10), rocket: bool = False
) -> tuple[Any, Any]:
    """Agent 0 fires one round at `target` at tick 2; the batch after 20 ticks."""
    batch, hook = _batch(
        backend,
        corridor_map(sight=sight),
        places,
        [{"launcher": 1}, {}],
        [ExplosiveCommand(0, 2, 0, "launcher", target)],
        features=ALL_ON,
        definitions=ROCKET if rocket else GRENADE,
    )
    for _ in range(20):
        batch.step()
    return batch, hook


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_round_stops_at_the_wall_short_of_a_target_out_of_sight(backend: str) -> None:
    # Area 1 sees only up to area 4: the round aimed at area 6 stops in area 4, the last area it was seen in.
    batch, hook = _fired(backend, 6, sight=3)
    own = _own(backend, batch, hook)
    assert int(own["command_target"][0]) == 3
    assert 300.0 <= float(own["launch_point"][0][0]) <= 400.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_round_in_sight_lands_in_the_area_it_was_aimed_at(backend: str) -> None:
    batch, hook = _fired(backend, 6)
    own = _own(backend, batch, hook)
    assert int(own["command_target"][0]) == 5


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_round_that_lands_before_it_is_armed_makes_no_blast(backend: str) -> None:
    # Area 3 is 200 units away, inside the 40 mm round's 360 units of arming: a dud. The defender one area past
    # where it lands would take a blast of about 140 (170 damage, 600 radius) from an armed round.
    batch, _ = _fired(backend, 3, places=(1, 4))
    assert float(np.asarray(batch.health)[0, 1]) == 100.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_armed_round_blasts_the_player_beside_where_it_lands(backend: str) -> None:
    # The same layout further out: area 6 is 500 units away, past the arming distance; the defender is in area 7.
    batch, _ = _fired(backend, 6, places=(1, 7))
    assert not bool(np.asarray(batch.alive)[0, 1])


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_dud_hurts_the_player_it_hits_directly(backend: str) -> None:
    # A dud at about 3000 units per second takes about 140 health on the impact curve: the defender dies.
    batch, _ = _fired(backend, 3, places=(1, 3))
    assert not bool(np.asarray(batch.alive)[0, 1])


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_rocket_arms_on_touch_and_blasts_inside_the_grenade_arming_distance(backend: str) -> None:
    batch, _ = _fired(backend, 3, places=(1, 4), rocket=True)
    assert float(np.asarray(batch.health)[0, 1]) < 100.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_cache_falls_only_when_the_round_lands_on_it(backend: str) -> None:
    # A rocket starts at 200 units per second: it takes about 12 ticks to fly the 500 units to the cache.
    sim = _cache_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    hook = _hook(
        backend,
        _tables(sim),
        [{"launcher": 1}, {}],
        [ExplosiveCommand(0, 2, 0, "launcher", 6)],
        features=ALL_ON,
        definitions=ROCKET,
    )
    rules = checkpoint_rules(backend, sim, ROUND_SERVER)
    batch = new_batch(
        backend, sim, agents, seed=1, rounds=1, time_limit=30.0, hooks=(hook, rules), ends_on_arrival=False
    )

    def done() -> bool:
        stage = np.asarray(batch.hook_state[1]["stage_done"]) if backend == "jax" else batch.hooks[1].stage_done
        return bool(np.isfinite(stage[0, 0]) and stage[0, 0] >= 0)

    for _ in range(6):
        batch.step()
    assert not done()
    for _ in range(14):
        batch.step()
    assert done()


def _landings(backend: str, spread: float, seed: int = 1, rounds: int = 16) -> np.ndarray[Any, Any]:
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    hook = _hook(
        backend,
        _tables(sim),
        [{"launcher": 1}, {}],
        [ExplosiveCommand(r, 2, 0, "launcher", 6) for r in range(rounds)],
        features=ALL_ON,
        definitions=GRENADE,
        launcher_spread={"stand": spread, "move": spread, "aimed": spread},
    )
    batch = new_batch(
        backend, sim, agents, seed=seed, rounds=rounds, time_limit=30.0, hooks=(hook,), ends_on_arrival=False
    )
    for _ in range(10):
        batch.step()
    state = batch.hook_state[0] if backend == "jax" else hook.state
    return np.asarray(state["launch_point"])[:, 0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_launcher_spread_scatters_where_rounds_land(backend: str) -> None:
    still = _landings(backend, 0.0)
    scattered = _landings(backend, 3.0)
    assert np.ptp(still[:, 1]) == 0.0
    # 3 degrees at about 500 units is about 26 units sideways: 16 rounds spread over more than 20 units.
    assert np.ptp(scattered[:, 1]) > 20.0


def test_launcher_landings_are_the_same_bytes_in_two_runs() -> None:
    assert _landings("jax", 3.0).tobytes() == _landings("jax", 3.0).tobytes()


def test_both_cores_land_an_unscattered_round_at_the_same_point() -> None:
    np.testing.assert_allclose(_landings("numpy", 0.0), _landings("jax", 0.0), rtol=1e-6, atol=1e-4)
