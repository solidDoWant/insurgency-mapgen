"""The time between two rounds of a held trigger: a whole number of the game's 1/64 s ticks, as the game measured it."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0draw, level0guns, level0weapons, weapon_stats
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.guns import BURST, GUNS, Gun, table_row, whole_ticks
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

GOLDEN = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))
MEASURED_CYCLES = {
    row["name"].split(".")[1]: float(row["expected"])
    for row in GOLDEN["values"]
    if row["name"].startswith("fire.") and row["name"].endswith(".cycle_seconds")
}
# Under half a tick of 1/64 s, so an interval one tick off fails.
TOLERANCE = 0.007
GAME_TICK = 1 / 64
HOLD_STEPS = round(10.0 / TICK)

Trigger = Callable[[dict[str, Any]], bool]


def _held(state: dict[str, Any]) -> bool:
    del state
    return True


def _play(gun: Gun, trigger: Trigger, *, burst: bool) -> list[tuple[float, int]]:
    """The time of the first round and the count of rounds of each step that fires, over 10 s with endless rounds."""
    tables, start = level0guns.initial(gun, 1)
    g = {k: v[0] for k, v in start.items()}
    step = jax.jit(
        lambda g, firing, key: level0guns.tick(
            tables,
            g,
            unlimited=jnp.bool_(True),
            firing=firing,
            reload=jnp.bool_(False),
            key=key,
            burst=jnp.bool_(burst),
        )
    )
    fired = []
    for i in range(HOLD_STEPS):
        g, shots = step(g, jnp.bool_(trigger(g)), jax.random.key(i))
        if int(shots) > 0:
            fired.append((i * TICK + float(g["shot_at"][0]), int(shots)))
    return fired


def _mean_interval(fired: list[tuple[float, int]]) -> float:
    return (fired[-1][0] - fired[0][0]) / sum(shots for _, shots in fired[:-1])


def test_the_golden_file_holds_the_cycles_of_the_measured_weapons() -> None:
    assert {"weapon_ump45", "weapon_m4a1", "weapon_m249", "weapon_m590", "weapon_m40a1"} <= set(MEASURED_CYCLES)


@pytest.mark.parametrize("weapon", sorted(MEASURED_CYCLES))
def test_a_held_trigger_fires_at_the_interval_the_game_measured(weapon: str) -> None:
    assert _mean_interval(_play(GUNS[weapon], _held, burst=False)) == pytest.approx(
        MEASURED_CYCLES[weapon], abs=TOLERANCE
    )


def test_a_held_trigger_in_the_engagement_fires_at_the_interval_the_game_measured() -> None:
    guns = [replace(GUNS["weapon_ump45"], magazine=1000), replace(GUNS["weapon_m4a1"], magazine=1000)]
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    engagement = JaxEngagement(["rifle", "rifle"], reactions=[0.1, 0.1], rate_scales=[0.0, 0.0], guns=guns)
    batch = JaxBatch(
        corridor_map(), agents, seed=3, rounds=1, time_limit=20.0, hooks=(engagement,), ends_on_arrival=False
    )
    fired: list[list[tuple[float, int]]] = [[], []]
    for _ in range(HOLD_STEPS):
        batch.step()
        state = batch.hook_state[0]
        for agent, seen in enumerate(fired):
            shots = int(np.asarray(state["gun_shots"])[0, agent])
            if shots > 0:
                seen.append((float(np.asarray(state["gun_shot_at"])[0, agent]), shots))
    assert min(len(seen) for seen in fired) > HOLD_STEPS / 2
    for seen, weapon in zip(fired, ("weapon_ump45", "weapon_m4a1"), strict=True):
        assert _mean_interval(seen) == pytest.approx(MEASURED_CYCLES[weapon], abs=TOLERANCE)


@pytest.mark.parametrize(
    ("weapon", "ticks"),
    [
        # Two rounds one cycle of 0.1 s (7 ticks) apart, then the delay of 0.1 s (7 ticks).
        ("weapon_ump45", 7 + 7),
        # Three rounds, then the delay of 0.22 s (14.08 ticks, so 15). 60 / 780 s is 4.92 ticks, so 5.
        ("weapon_m16a4", 2 * 5 + 15),
    ],
)
def test_the_burst_delay_replaces_the_cycle_after_the_last_round_and_is_whole_ticks(weapon: str, ticks: int) -> None:
    gun = table_row(weapon_stats.load(), weapon)
    fired = _play(gun, _held, burst=True)
    starts, rounds = [], 0
    for at, shots in fired:
        if rounds % gun.burst_rounds == 0:
            starts.append(at)
        rounds += shots
    assert len(starts) > 10
    np.testing.assert_allclose(np.diff(starts), ticks * GAME_TICK, atol=1e-3)


def _golden(name: str) -> tuple[float, float]:
    """The expected value and the tolerance of a row of the golden file, both in ticks."""
    row = next(row for row in GOLDEN["values"] if row["name"] == name)
    return float(row["expected"]), float(row["tolerance"])


@pytest.mark.parametrize("name", ["m9", "sks", "m4a1", "m249", "ump45", "m590", "m40a1"])
def test_a_held_fire_order_fires_each_kind_of_gun_at_the_engines_interval(name: str) -> None:
    ticks, tolerance = _golden(f"fire_order.weapon_{name}.interval_ticks")
    gun = table_row(weapon_stats.load(), f"weapon_{name}")
    assert gun.semi_only == (name in {"m9", "sks"})
    interval = _mean_interval(_play(gun, lambda _: True, burst=False))
    assert interval == pytest.approx(ticks * GAME_TICK, abs=tolerance * GAME_TICK + 1e-4)


@pytest.mark.parametrize("weapon", ["weapon_m16a4", "weapon_mp5"])
def test_a_burst_has_the_rounds_and_the_interval_that_the_engine_gives(weapon: str) -> None:
    measured = {row["name"]: row.get("expected") for row in GOLDEN["values"]}
    size, apart = (measured[f"held_trigger.{weapon}.burst.{n}"] for n in ("rounds", "interval_ticks"))
    pressed = []

    def once(g: dict[str, Any]) -> bool:
        # One press, as soon as the gun is in burst mode and ready.
        ready = int(g["fire_mode"][0]) == BURST and float(g["wait"][0]) <= 1e-4 and not pressed
        pressed.extend([True] * ready)
        return ready

    fired = _play(table_row(weapon_stats.load(), weapon), once, burst=True)
    assert sum(shots for _, shots in fired) == size
    before = 0
    for at, shots in fired:
        assert at - fired[0][0] == pytest.approx(before * apart * GAME_TICK, abs=1e-4)
        before += shots


def test_the_next_burst_of_a_held_fire_order_starts_when_the_engine_starts_it() -> None:
    gun = table_row(weapon_stats.load(), "weapon_m16a4")
    assert gun.burst_rounds == _golden("fire_order.weapon_m16a4.burst_rounds")[0]
    assert gun.played_cycle == _golden("fire_order.weapon_m16a4.interval_ticks")[0] * GAME_TICK
    assert gun.played_burst_delay == _golden("fire_order.weapon_m16a4.burst_gap_ticks")[0] * GAME_TICK


@pytest.mark.parametrize(
    ("seconds", "ticks"),
    [(0.0, 0), (7 / 64, 7), (7 / 64 + 1e-4, 8), (7 / 64 - 1e-4, 7), (0.1, 7), (0.05, 4), (60 / 640, 6)],
)
def test_a_time_rounds_up_to_whole_ticks_and_a_whole_one_stays(seconds: float, ticks: int) -> None:
    assert whole_ticks(seconds) == ticks * GAME_TICK
    assert float(whole_ticks(jnp.float32(seconds))) == ticks * GAME_TICK


def test_a_measured_cycle_is_played_as_measured_and_a_theater_cycle_in_whole_ticks() -> None:
    tables = level0guns.initial(GUNS["weapon_mosin"], 1)[0]
    assert float(tables.cycle[0]) == pytest.approx(1.7677, abs=1e-6)
    tables = level0guns.initial(GUNS["weapon_akm"], 1)[0]
    assert float(tables.cycle[0]) == 7 * GAME_TICK
    # The bot still reads the theater's own number.
    assert GUNS["weapon_akm"].cycle == pytest.approx(0.1)


def _factors(**by_name: float) -> jnp.ndarray:
    out = np.ones(len(level0draw.FACTOR_NAMES), np.float32)
    for name, value in by_name.items():
        out[level0draw.FACTOR_NAMES.index(level0draw.factor_name(name))] = value
    return jnp.asarray(out)


def test_a_drawn_gun_fires_and_kicks_at_its_perturbed_cycle_in_whole_ticks() -> None:
    ump = level0weapons.pool().weapons.index("weapon_ump45")
    row = level0weapons.episode_guns(ump, _factors())
    assert (float(row.cycle[0]), float(row.burst_delay[0])) == (7 * GAME_TICK, 7 * GAME_TICK)
    slow = _factors(fire_cycle=1.2, cycling_burst_delay=1.2)  # 0.12 s is 7.68 ticks
    row = level0weapons.episode_guns(ump, slow)
    assert (float(row.cycle[0]), float(row.burst_delay[0])) == (8 * GAME_TICK, 8 * GAME_TICK)
    m4a1 = level0weapons.pool().weapons.index("weapon_m4a1")
    fast = _factors(fire_cycle=0.9)  # 0.073 s is 4.67 ticks
    assert float(level0weapons.episode_guns(m4a1, fast).cycle[0]) == 5 * GAME_TICK
    assert float(level0weapons.episode_recoil(m4a1, fast).cycle) == pytest.approx(5 * GAME_TICK)


def test_a_drawn_gun_with_a_measured_cycle_keeps_it() -> None:
    mosin = level0weapons.pool().weapons.index("weapon_mosin")
    assert float(level0weapons.episode_guns(mosin, _factors()).cycle[0]) == pytest.approx(1.7677, abs=1e-5)
    slow = level0weapons.episode_guns(mosin, _factors(fire_cycle=1.1))
    assert float(slow.cycle[0]) == pytest.approx(1.1 * 1.7677, abs=1e-5)
