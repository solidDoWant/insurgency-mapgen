"""The engagement model plays level 0's gun in every level: its racking, its bursts, no reload that starts by itself."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.guns import TICK_RATE, Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.settings import DEFAULT_AMMO_NOISE
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
RACK = 1.5
EMPTY = 3.0
RIFLE = Gun(cycle=0.08, magazine=5, spares=3, chamber=True, tactical=2.0, empty=EMPTY, rack=RACK)
BURSTER = replace(RIFLE, magazine=30, cycle=0.1, burst_rounds=3, burst_delay=0.5, burst_only=True)


def _duel(gun: Gun) -> JaxBatch:
    """An attacker with a defender in sight; nobody dies (the rate scale is 0)."""
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    engagement = JaxEngagement(["rifle", "rifle"], reactions=[0.1] * 2, rate_scales=[0.0] * 2, guns=[gun, gun])
    return JaxBatch(
        corridor_map(), agents, seed=3, rounds=1, time_limit=60.0, hooks=(engagement,), ends_on_arrival=False
    )


def _steps(batch: JaxBatch, ticks: int) -> list[dict[str, Any]]:
    seen = []
    for _ in range(ticks):
        batch.step()
        own = batch.hook_state[0]
        seen.append({k.removeprefix("gun_"): np.asarray(v)[0].copy() for k, v in own.items() if k.startswith("gun_")})
    return seen


def test_a_dry_gun_stays_dry_without_a_reload_request() -> None:
    states = _steps(_duel(RIFLE), 400)
    assert states[-1]["clip"][0] == 0
    assert int(states[-1]["shots"][0]) == 0
    assert all(int(s["kind"][0]) == 0 for s in states)
    assert sum(int(s["shots"][0]) for s in states) == RIFLE.magazine


def test_a_reload_request_on_a_dry_gun_takes_the_empty_reload_time() -> None:
    batch = _duel(RIFLE)
    states = _steps(batch, 400)
    assert states[-1]["clip"][0] == 0
    batch.state["reload_request"] = np.ones((1, 2), bool)
    after = _steps(batch, int(EMPTY / TICK) + 20)
    started = next(i for i, s in enumerate(after) if int(s["kind"][0]) != 0)
    refilled = next(i for i, s in enumerate(after) if s["clip"][0] > 0)
    seconds = (refilled - started) * TICK
    assert abs(seconds - EMPTY) <= 2 * TICK


def test_the_first_shot_waits_for_the_rack() -> None:
    states = _steps(_duel(RIFLE), 200)
    first = next(float(s["shot_at"][0]) for s in states if s["shots"][0] > 0)
    assert first >= RACK - TICK


def test_a_burst_only_gun_fires_burst_after_burst_while_its_bot_fires() -> None:
    states = _steps(_duel(BURSTER), 400)
    fired = [float(s["shot_at"][0]) for s in states if s["shots"][0] > 0]
    assert sum(int(s["shots"][0]) for s in states) == BURSTER.magazine
    # Three rounds a cycle apart, then the delay.
    gaps = np.diff(fired)[:5]
    np.testing.assert_allclose(gaps, [7 / 64, 7 / 64, 32 / 64, 7 / 64, 7 / 64], atol=1e-4)


def test_the_count_error_has_no_under_fire_term() -> None:
    on = JaxEngagement(["rifle"], guns=[RIFLE])
    assert on.ammo_noise.under_fire == 0.0
    assert on.ammo_noise.shot == DEFAULT_AMMO_NOISE.shot


def test_no_weapon_switch_while_rounds_of_a_burst_are_to_fire() -> None:
    import jax.numpy as jnp  # noqa: PLC0415

    from mapgen.sim.jaxguns import gun_list, gun_state, gun_tables, switch_guns  # noqa: PLC0415

    guns = [BURSTER, RIFLE]
    catalogue = gun_tables(guns)
    state = {k: jnp.asarray(v)[0, :1] for k, v in gun_state(guns, catalogue, 1).items()}
    state = {
        **state,
        "queue": jnp.asarray([2], jnp.int32),
        **gun_list(catalogue, jnp.asarray([[0, 1]])),
    }
    kept = switch_guns(catalogue, state, jnp.asarray([-1]))
    assert int(kept["queue"][0]) == 2
    refused = switch_guns(catalogue, state, jnp.asarray([1]))
    assert (int(refused["hand"][0]), int(refused["queue"][0])) == (0, 2)
    done = switch_guns(catalogue, {**state, "queue": jnp.asarray([0], jnp.int32)}, jnp.asarray([1]))
    assert int(done["hand"][0]) == 1


def _fired_with(gun: Gun, **asks: bool) -> int:
    batch = _duel(gun)
    for name, on in asks.items():
        batch.state[name] = np.array([[on, False]])
    return sum(int(s["shots"][0]) for s in _steps(batch, 40))


def test_the_fire_mode_asks_of_the_batch_state_make_a_burst_gun_fire_a_burst_and_a_semi_gun_tap() -> None:
    switchable = replace(RIFLE, rack=0.0, magazine=30, burst_rounds=3, burst_delay=2.0, has_semi=True, mode_change=0.0)
    assert _fired_with(switchable) > 3
    # Automatic to burst goes through semi. Each change takes time, and the gun fires nothing until it ends.
    in_game = replace(switchable, mode_change=0.2)
    assert 3 <= _fired_with(in_game, fire_burst=True) <= 6 < _fired_with(in_game)
    # `fire` means keep firing, so the bot taps a gun in semi: a press and a release take two ticks, which halves the
    # rate of a gun that fires each tick.
    each_tick = replace(switchable, cycle=1 / TICK_RATE, magazine=1000)
    automatic, tapped = _fired_with(each_tick), _fired_with(each_tick, fire_semi=True)
    assert automatic > 200
    assert abs(automatic - 2 * tapped) <= 2
