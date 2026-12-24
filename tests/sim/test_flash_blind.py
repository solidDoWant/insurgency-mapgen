"""Flashbangs in the explosives hooks of both cores: who a flash blinds, how strongly and for how long."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, keepapart
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import KINDS, ExplosiveCommand, ExplosiveFeatures, blind_strength, flash_stop_end
from mapgen.sim.flash import flash_stops
from mapgen.sim.jaxbatch import JaxBatch, JaxPolicies, JaxTeam, _flash_peak
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.jaxstock import stock_defenders, stock_params, stock_state
from mapgen.sim.launcher_flight import INTERIM_LAUNCHER_SPREAD as NO_SPREAD
from mapgen.sim.map import SimMap
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map, wide_corridor_map
from tests.sim.support import BACKENDS, new_batch, on_motor
from tests.sim.test_movement_class import _tables_holding

NO_WALL = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
FLASH_ON = ExplosiveFeatures(flash=True)
# More ticks than the flashbang's fuse (grenade_m84, 1.8 s) after a throw at tick 1.
AFTER_FUSE = 25
# The measured flash 200 units from the blast (tests/fixtures/engine_golden.json): facing it, alpha 255 for
# 8.0 s; facing away, alpha 180 for 4.8 s. The eye is 64 units above the floor the grenade lies on, which
# shortens the durations by a few hundredths of a second.
FACING_TICKS = 80
AWAY_TICKS = 48
AWAY_STRENGTH = 180 / 255
# Ticks for which `_FlashAt` stops a bot.
HELD = 40

pytestmark = pytest.mark.parametrize("backend", BACKENDS)


def _blind_after(
    backend: str,
    sim: SimMap,
    agents: list[AgentSpec],
    commands: list[ExplosiveCommand],
    *,
    features: ExplosiveFeatures = FLASH_ON,
    ticks: int = AFTER_FUSE,
) -> tuple[dict[str, np.ndarray[Any, Any]], bytes]:
    """Each agent's blind state and flashbang count in round 0 after `ticks` ticks, and the played round's
    document."""
    tables = explosives.build_tables(sim, NO_WALL)
    counts = [{"flash": 1}] * len(agents)
    hook: Any = JaxExplosives(
        tables, counts, commands, features=features, launcher_spread=NO_SPREAD if features.launcher else None
    )
    batch = new_batch(backend, sim, agents, seed=1, rounds=1, time_limit=30.0, hooks=(hook,), ends_on_arrival=False)
    for _ in range(ticks):
        batch.step()
    state = batch.state
    keys = ("blind_peak", "blind_from", "blind_ticks", "flashed_until")
    blind = {k: np.asarray(state[k])[0] for k in keys if k in state}
    own = batch.hook_state[0]
    blind["flashbangs"] = np.asarray(own["count"])[0, :, KINDS.index("flash")]
    return blind, dumps(batch.document())


def _line_up(backend: str) -> dict[str, np.ndarray[Any, Any]]:
    """A flash in area 5 of the corridor, thrown by the attacker in area 1. The defender in area 3 looks at
    the nearer attacker, west, so the flash 200 units east is behind it; the attacker in area 7 looks at the
    defender, west, straight at the flash 200 units away."""
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((3,),)), AgentSpec(ATTACK, ((7,),))]
    blind, _ = _blind_after(backend, corridor_map(), agents, [ExplosiveCommand(0, 1, 0, "flash", 5)])
    return blind


def test_an_agent_facing_a_flash_is_blinded_longer_and_more_strongly_than_one_facing_away(backend: str) -> None:
    blind = _line_up(backend)
    away, facing = 1, 2
    assert blind["blind_peak"][facing] == pytest.approx(1.0, abs=1e-3)
    assert blind["blind_ticks"][facing] == FACING_TICKS
    assert blind["blind_peak"][away] < blind["blind_peak"][facing]
    assert blind["blind_ticks"][away] < blind["blind_ticks"][facing]


def test_an_agent_facing_away_from_a_flash_is_still_blinded_as_measured(backend: str) -> None:
    blind = _line_up(backend)
    assert blind["blind_peak"][1] == pytest.approx(AWAY_STRENGTH, abs=1e-3)
    assert blind["blind_ticks"][1] == AWAY_TICKS


def test_an_agent_the_flash_does_not_see_is_not_blinded(backend: str) -> None:
    # Areas see only the areas up to 3 away: the flash in area 4 sees the thrower in area 1, not the defender
    # in area 8, 400 units away, well inside the radius.
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((8,),))]
    blind, _ = _blind_after(backend, corridor_map(sight=3), agents, [ExplosiveCommand(0, 1, 0, "flash", 4)])
    assert blind["blind_peak"][0] > 0.0
    assert blind["blind_peak"][1] == 0.0
    assert blind["blind_ticks"][1] == 0


def test_blindness_starts_after_the_flash_delay_of_the_theater(backend: str) -> None:
    blind = _line_up(backend)
    peak, start, length = blind["blind_peak"], blind["blind_from"], blind["blind_ticks"]
    bang = int(start[2])
    assert float(start[2]) - bang == pytest.approx(0.05 / TICK)
    assert blind_strength(np, peak, start, length, bang)[2] == 0.0
    assert blind_strength(np, peak, start, length, bang + 1)[2] > 0.0


def test_the_blind_state_ends_after_the_flash_duration(backend: str) -> None:
    blind = _line_up(backend)
    peak, length = blind["blind_peak"], blind["blind_ticks"]
    start = np.zeros_like(length)
    assert blind_strength(np, peak, start, length, 0)[2] == pytest.approx(1.0, abs=1e-3)
    assert blind_strength(np, peak, start, length, FACING_TICKS // 2)[2] == pytest.approx(0.5, abs=1e-2)
    assert blind_strength(np, peak, start, length, FACING_TICKS)[2] == 0.0


def test_a_flash_switched_off_neither_is_thrown_nor_adds_a_blind_state(backend: str) -> None:
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((3,),))]
    features = ExplosiveFeatures(frag=True, smoke=True, launcher=True)
    blind, _ = _blind_after(backend, corridor_map(), agents, [ExplosiveCommand(0, 1, 0, "flash", 5)], features=features)
    assert sorted(blind) == ["flashbangs"], "no blind state"
    assert list(blind["flashbangs"]) == [1, 1], "the flashbang stays in the thrower's hand"


def test_a_flash_round_plays_the_same_bytes_twice(backend: str) -> None:
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((3,),)), AgentSpec(ATTACK, ((7,),))]

    def played() -> tuple[bytes, bytes]:
        blind, document = _blind_after(backend, corridor_map(), agents, [ExplosiveCommand(0, 1, 0, "flash", 5)])
        return document, b"".join(v.tobytes() for v in blind.values())

    assert played() == played()


def test_a_flash_stops_a_stock_bot_for_the_hold_and_half_of_the_fade(backend: str) -> None:
    # The theater's damage of 6 is the hold, and its 12 s over 1.4 the fade. The hold ends at 1500 units, where half of
    # the fade is left.
    fade = 12.0 / 1.4
    distance, front = np.array([0.0, 750.0, 1500.0, 1501.0]), np.zeros(4)
    stops = flash_stops(np, distance, front, np.full(4, True))
    assert stops == pytest.approx([6.0 + fade / 2, 3.0 + 0.75 * fade / 2, fade / 4, 0.0])
    sides = flash_stops(np, np.zeros(3), np.array([0.0, 90.0, 180.0]), np.full(3, True))
    assert sides / sides[0] == pytest.approx([1.0, 0.75, 0.6])
    assert not flash_stops(np, distance, front, np.full(4, False)).any()

    # A second flash adds its time to what is left of the first.
    eyes, yaw, centre = np.zeros((1, 3)), np.zeros(1), np.array([750.0, 0.0, 0.0])
    until = np.zeros(1, np.int32)
    for tick in (100, 110):
        until = flash_stop_end(np, eyes, yaw, centre, np.ones(1), tick=tick, until=until)
    length = round((3.0 + 0.75 * fade / 2) / 0.1)
    assert until.tolist() == [100 + 2 * length]
    # Of a flash round an edge, the share that reaches the bot counts for the hold and for the fade.
    part = flash_stop_end(np, eyes, yaw, centre, np.full(1, 0.5), tick=100, until=np.zeros(1, np.int32))
    assert part.tolist() == [100 + round((3.0 + 0.75 * fade / 2) * 0.5 / 0.1)]

    # In a round, the bot that faces the flash is stopped longer than one that looks away from it.
    blind = _line_up(backend)
    assert blind["flashed_until"][2] > blind["flashed_until"][1] > 0


def test_a_flash_dims_the_sight_of_a_learner_and_not_that_of_a_stock_bot(backend: str) -> None:
    assert backend
    peak = np.array([1.0, 1.0], np.float32)
    assert np.asarray(_flash_peak({"blind_peak": peak})).tolist() == [1.0, 1.0]
    assert np.asarray(_flash_peak({"blind_peak": peak, "sees_in_flash": np.array([False, True])})).tolist() == [
        1.0,
        0.0,
    ]


class _FlashAt:
    """Flashes each bot once, as soon as it is in `area`, for `HELD` ticks."""

    def __init__(self, area: int) -> None:
        self.area = area

    def trace_key(self) -> tuple[str, int]:
        return "flash-at", self.area

    def setup(self, batch: JaxBatch) -> dict[str, Any]:
        batch.state["flashed_until"] = np.zeros(batch.alive.shape, np.int32)
        self.row = batch.geometry.index[self.area]
        return {}

    def tick(
        self, batch: JaxBatch, core: dict[str, Any], own: dict[str, Any], *, sight: Any, key: Any, tick: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        del batch, sight, key
        fresh = (core["area_index"] == self.row) & (core["flashed_until"] == 0)
        return {**core, "flashed_until": jnp.where(fresh, tick + HELD, core["flashed_until"]).astype(jnp.int32)}, own


def test_a_flash_ends_the_walk_of_a_bot_in_the_last_area_of_its_way(backend: str) -> None:
    """Areas of 600 units: a bot that walks from area 3 to guard area 2 is flashed at the edge of it, 300 units before
    the centre where its walk ends."""
    sim, goal = wide_corridor_map(600.0), 2
    # The other bot starts far behind: a teammate that is near pushes a stopped bot too (`mapgen.sim.keepapart`).
    agents = [AgentSpec(DEFEND, ((10,),)), AgentSpec(DEFEND, ((3,),))]
    stock = JaxTeam(stock_defenders(_tables_holding(goal)), stock_state, stock_params())
    hooks = [_FlashAt(goal), on_motor(JaxPolicies(sim, {DEFEND: stock}, [goal]), (DEFEND,))]
    batch = new_batch(backend, sim, agents, seed=5, rounds=1, time_limit=30.0, ends_on_arrival=False, hooks=hooks)
    places, gaps, until = [], [], 0
    for _ in range(150):
        batch.step()
        until = int(batch.state["flashed_until"][0, 1])
        if until:
            other, bot = np.asarray(batch.state["positions"])[0, :, 0]
            places.append(float(bot))
            gaps.append(float(other - bot))
        if len(places) == HELD:
            break
    assert until, "the bot came into the area"
    assert min(gaps) > keepapart.REACH
    # It slides to a stand first.
    held = np.asarray(places[10 : HELD - 1])
    assert np.ptp(held) < 0.5
    assert held.min() > 900.0 + 100.0
