"""Values read from the game files, played through the simulator.

`tests/fixtures/engine_golden.json` holds them under `static_reads`, each with the theater key or the server library
offset it was read at. Each test takes the number from there and compares it with what the simulator does."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.sim import explosives, suicide
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import ExplosiveCommand
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.support import BACKENDS, new_batch
from tests.sim.test_explosive_use import ALL_ON, SMOKE_FUSE, _hook, _SightLog, _solid_smoke, _tables

GOLDEN = json.loads((Path(__file__).parent.parent / "fixtures" / "engine_golden.json").read_text())
READS = {r["name"]: r for r in GOLDEN["static_reads"]}
# The explosives the simulator plays, by the name the golden file reads them under.
PLAYED = (
    "grenade_anm14",
    "grenade_c4",
    "grenade_f1",
    "grenade_gp25_he",
    "grenade_m18",
    "grenade_m203_he",
    "grenade_m67",
    "grenade_m84",
    "grenade_molotov",
)


def test_every_static_read_names_its_source() -> None:
    for read in READS.values():
        assert read["source"] in GOLDEN["static_sources"], read["name"]
        assert "key" in read or "offsets" in read, read["name"]


@pytest.mark.parametrize("name", PLAYED)
def test_the_simulator_fuses_each_explosive_as_the_theater_reads(name: str) -> None:
    read = READS[f"explosive.{name}"]["expected"]
    held = explosives.explosive_facts()[name]
    assert held["fuse"].value == read["fuse_seconds"]


def test_an_explosive_that_goes_off_on_impact_has_no_fuse_in_the_theater() -> None:
    for name in ("grenade_molotov", "grenade_gp25_he", "grenade_m203_he"):
        read = READS[f"explosive.{name}"]["expected"]
        assert read == {"fuse_seconds": 0.0, "impact_detonation": True}
    for name in ("grenade_m67", "grenade_f1", "grenade_m18", "grenade_m84", "grenade_anm14"):
        assert READS[f"explosive.{name}"]["expected"]["impact_detonation"] is False


def test_the_simulator_throws_at_the_theater_throw_speed() -> None:
    assert explosives.throw_speed().value == READS["grenade_physics.weapon_grenade_base.throw_speed"]["expected"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_smoke_grenade_blocks_sight_for_the_read_life_and_not_after(backend: str) -> None:
    life = float(READS["smoke.life"]["expected"])
    log = _SightLog()
    sim = corridor_map()
    hook = _hook(backend, _tables(sim), [{"smoke": 1}, {}], [ExplosiveCommand(0, 1, 0, "smoke", 5)], features=ALL_ON)
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    # The round outlasts the smoke: the default round is 30 s.
    batch = new_batch(
        backend, sim, agents, seed=1, rounds=1, time_limit=120.0, hooks=(hook, log), ends_on_arrival=False
    )
    _solid_smoke(batch)
    assert hook.smoke_radius == READS["smoke.radius"]["expected"]
    ticks = round(life / TICK)
    for _ in range(SMOKE_FUSE + ticks + 5):
        batch.step()
    # Ticks count from 1: the smoke goes off at tick 1 + fuse and blocks sight from the next tick on.
    off = 1 + SMOKE_FUSE
    seen: list[Any] = log.seen
    assert not any(seen[off : off + ticks]), "the cloud blocks sight for its whole life"
    assert seen[off + ticks], "sight is back once the life has passed"


def test_the_command_to_die_refuses_only_the_dead_and_the_wait_that_was_read() -> None:
    wait = READS["player.command_to_die"]["expected"]["wait_seconds"]
    assert wait == suicide.WAIT_SECONDS
    ticks = round(wait / TICK)
    alive, not_before = np.array([True, False, True, True]), np.array([0, 0, 100, 101])
    dies, again = suicide.step(np, np.full(4, True), alive, not_before, 100, wait=ticks)
    assert dies.tolist() == [True, False, True, False]
    assert again.tolist() == [100 + ticks, 0, 100 + ticks, 101]
