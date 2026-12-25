"""Barbed wire and fire take health from everybody who touches them (`mapgen.sim.hurt`)."""

from __future__ import annotations

import json
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import hurt, level0env
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import next_power_of_two
from mapgen.sim.map import SimMap
from mapgen.sim.mapkeys import hurts_of, night_lighting, with_hurts, with_night_lighting
from mapgen.sim.regions import ExportedMap, RegionSource
from mapgen.sim.spawnpoints import HurtVolume, SpawnPointError, read_hurts, write_points
from tests.sim.jax_support import ATTACK, corridor_map
from tests.sim.support import new_batch
from tests.sim.test_hullfall import _ledge_yard


def _box(low: tuple[float, float, float], high: tuple[float, float, float], damage: float = 15.0) -> HurtVolume:
    sides = [(-1.0, 0.0, 0.0, -low[0]), (0.0, -1.0, 0.0, -low[1]), (0.0, 0.0, -1.0, -low[2])]
    sides += [(1.0, 0.0, 0.0, high[0]), (0.0, 1.0, 0.0, high[1]), (0.0, 0.0, 1.0, high[2])]
    return HurtVolume(damage, (tuple(sides),))


@pytest.mark.parametrize("bucket", [None, next_power_of_two], ids=["plain", "padded"])
def test_wire_takes_8_health_at_the_touch_and_every_half_second(bucket: Any) -> None:
    sim = corridor_map()
    x, y, z = next(a.center for a in sim.areas if a.id == 1)
    # The wire begins 15 units beside the body's middle: the body's box reaches it.
    sim = with_hurts(sim, (_box((x + 15.0, y - 200.0, z), (x + 60.0, y + 200.0, z + 20.0)),))
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(ATTACK, ((6,),))]
    batch = new_batch("jax", sim, agents, seed=1, rounds=1, time_limit=60.0, ends_on_arrival=False, bucket=bucket)
    health = []
    for _ in range(3 * hurt.HURT_TICKS):
        batch.step()
        health.append(np.asarray(batch.state["health"])[0].copy())
    mine = [float(row[0]) for row in health]
    assert mine == [92.0] * hurt.HURT_TICKS + [84.0] * hurt.HURT_TICKS + [76.0] * hurt.HURT_TICKS
    assert all(row[1] == 100.0 for row in health)


def test_a_body_beside_or_over_the_wire_is_not_hurt_and_one_at_no_health_dies() -> None:
    tables = hurt.tables((_box((0.0, 0.0, 0.0), (10.0, 10.0, 20.0)),))
    feet = np.array([[-17.0, 5.0, 0.0], [5.0, 5.0, 21.0], [5.0, 5.0, -73.0], [-15.0, 5.0, 0.0]])
    health = np.full(4, 8.0)
    after, (next_pass, _, _) = hurt.step(np, tables, feet, health, np.ones(4, bool), _quiet(tables, 4), 5)
    assert after.tolist() == [8.0, 8.0, 8.0, 0.0]
    assert next_pass[0] == 5 + hurt.HURT_TICKS


def _quiet(tables: tuple[np.ndarray, np.ndarray, np.ndarray], bodies: int) -> tuple[Any, Any, Any]:
    count = tables[2].shape[0]
    return np.zeros(count, np.int32), np.zeros((bodies, count), bool), np.zeros((bodies, count), bool)


def test_a_trigger_has_one_timer_for_all_who_are_in_it_and_one_who_leaves_early_is_hurt() -> None:
    tables = hurt.tables((_box((0.0, 0.0, 0.0), (10.0, 10.0, 20.0)),))
    inside, away = [5.0, 5.0, 0.0], [500.0, 5.0, 0.0]
    # The first stays; the second comes after the first pass and stays; the third is through between two passes.
    ways = [
        [inside] * 8,
        [away, away] + [inside] * 6,
        [away, inside, inside, away, away, away, away, away],
    ]
    state, health, seen = _quiet(tables, 3), np.full(3, 100.0), []
    for tick in range(8):
        feet = np.array([way[tick] for way in ways])
        health, state = hurt.step(np, tables, feet, health, np.ones(3, bool), state, tick)
        seen.append(health.tolist())
    assert [row[0] for row in seen] == [92.0] * 5 + [84.0] * 3
    assert [row[1] for row in seen] == [100.0] * 5 + [92.0] * 3
    assert [row[2] for row in seen] == [100.0] * 3 + [92.0] * 5


def test_maps_with_and_without_triggers_have_tables_of_one_shape() -> None:
    none = [t.shape for t in hurt.tables(())]
    some = [t.shape for t in hurt.tables([_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))] * 12)]
    # The most planes of a brush on a stock map: the fire of buhriz.
    many = [t.shape for t in hurt.tables([HurtVolume(15.0, (((1.0, 0.0, 0.0, 5.0),) * 17,))])]
    assert none == some == many


def test_the_triggers_come_back_from_the_file_and_a_file_without_them_is_refused(tmp_path: Path) -> None:
    volumes = (_box((0.0, 0.0, 0.0), (10.0, 10.0, 20.0), damage=5.0),)
    path = tmp_path / "m.json"
    write_points({}, "a" * 64, path, hurts=volumes)
    assert read_hurts(path) == volumes
    path.write_text(path.read_text().replace('"hurts"', '"other"'))
    with pytest.raises(SpawnPointError, match="triggers that hurt"):
        read_hurts(path)


def test_the_time_between_two_hits_is_the_one_read_from_the_game() -> None:
    golden = json.loads((Path(__file__).parent.parent / "fixtures" / "engine_golden.json").read_text())
    read = next(r for r in golden["static_reads"] if r["name"] == "trigger.hurt")
    assert read["expected"]["interval_seconds"] == hurt.HURT_SECONDS


def test_what_is_read_beside_an_export_keeps_the_map_that_it_is_added_to(tmp_path: Path) -> None:
    hurts = (HurtVolume(20.0, (((1.0, 0.0, 0.0, 5.0),),)),)
    plain = corridor_map()
    parts = {f.name: getattr(plain, f.name) for f in fields(SimMap) if f.init}
    exported = with_hurts(ExportedMap(**parts, night_lighting=True, mesh_path=tmp_path / "mesh"), hurts)
    assert isinstance(exported, ExportedMap)
    assert (exported.mesh_path, night_lighting(exported), hurts_of(exported)) == (tmp_path / "mesh", True, hurts)
    assert hurts_of(with_night_lighting(with_hurts(plain, hurts), True)) == hurts
    assert night_lighting(with_hurts(with_night_lighting(plain, True), hurts))


def test_level_0_hurts_its_learner_in_the_wire_of_its_regions_map_and_shows_it_in_the_health() -> None:
    yard = _ledge_yard(top=0.0)
    everywhere = _box((-1e5, -1e5, -10.0), (1e5, 1e5, 10.0))
    wired = RegionSource(with_hurts(yard.sim, (everywhere,)), yard.mesh)

    def play(source: RegionSource) -> tuple[list[float], list[float]]:
        config = replace(
            level0env.Level0Config(batch=2, episode_seconds=12.0, falling=True),
            region_sources={"ledge_coop": source},
            region_count=1,
            held_out=(),
        )
        state, obs = level0env.reset(jax.random.key(3), config)
        assert (state.hurting is None) == (source is yard), "a map without triggers costs nothing"
        action = level0env.scripted_policy(obs, jax.random.key(0))._replace(has_move_point=jnp.zeros(2, jnp.bool_))
        stepper = jax.jit(level0env.step)
        lost, health = [], []
        for _ in range(12):
            result = stepper(state, action)
            state = result.state
            lost.append(float(np.asarray(state.fall_lost)[0, 0]))
            health.append(float(np.asarray(result.observation.health)[0]))
        return lost, health

    lost, health = play(wired)
    assert lost == [8.0] * 5 + [16.0] * 5 + [24.0] * 2
    assert (np.array(health) < 1.0).all()
    assert play(yard) == ([0.0] * 12, [1.0] * 12)
