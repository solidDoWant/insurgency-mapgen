"""The simulator plays each gun's own times: the m1897's measured pump cycle and each weapon's draw after a throw."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0draw, level0weapons, weapon_stats
from mapgen.sim.constants import TICK
from mapgen.sim.kits import attacker_weapons, kit_guns
from mapgen.sim.level0hook import level0_carry, scripted_level0
from mapgen.sim.level0io import Level0Input
from mapgen.sim.level0order import DRAW_SECONDS, Order
from mapgen.sim.level1env import Level0Plug
from tests.sim.test_jax_guns import RIFLE, _duel, _shot_times, _steps
from tests.sim.test_level0hook import _order, _play, _step

M1897 = "weapon_doi2ins_m1897"
# The operator's measured time between two m1897 shots. The theater's 0.06 s is a placeholder.
M1897_CYCLE = 0.7794


def test_the_m1897_of_the_stat_table_fires_no_faster_than_its_measured_pump_cycle() -> None:
    doc = weapon_stats.load()
    gun = weapon_stats.gun(doc, weapon_stats.configure(doc, M1897, ()))
    times = _shot_times(_steps(_duel([gun, RIFLE]), 100), 0)
    gaps = np.diff(times[:5])  # one full tube, before the first load
    assert len(gaps) == 4
    assert gaps.min() >= M1897_CYCLE - 1e-4
    assert gaps.max() < M1897_CYCLE + TICK


def test_an_unperturbed_level0_episode_with_the_m1897_gets_its_measured_cycle() -> None:
    index = level0weapons.catalogue_index(M1897)
    episode = level0weapons.episode_guns(index, jnp.ones(len(level0draw.FACTOR_NAMES)))
    assert float(episode.cycle[0]) == pytest.approx(M1897_CYCLE, abs=1e-4)


def test_the_level1_hook_gives_each_bot_the_draw_time_of_the_gun_it_holds() -> None:
    seen: list[np.ndarray[Any, Any]] = []

    def probe(params: Any, carry: Any, own: Level0Input, order: Order) -> Any:
        jax.debug.callback(lambda draw: seen.append(np.asarray(draw)), own.draw_seconds)
        return scripted_level0(params, carry, own, order)

    # The guns' times reach the level 0 from the second tick on: the engagement hook publishes them at the first.
    env = _play(Level0Plug(probe), ticks=3)
    jax.effects_barrier()  # type: ignore[no-untyped-call]
    expected = [float(gun.draw or 0.0) for gun in kit_guns(attacker_weapons(env.learners))]
    assert any(abs(draw - DRAW_SECONDS) > 0.01 for draw in expected)
    # Each bot's own time, as the hook hands it on. The callbacks come in no fixed order, so of what the level 0 got
    # only the values count: each gun's time and no other.
    own_times = np.asarray(env.batch.state["draw_seconds"])[0, : env.learners]
    assert own_times.tolist() == pytest.approx(expected, abs=1e-4)
    assert {round(float(d), 4) for d in np.ravel(seen)} == {round(draw, 4) for draw in expected}


def test_fire_after_a_throw_waits_for_the_held_guns_own_draw_time() -> None:
    draw = 1.5
    held = jnp.float32(draw)
    fire = _order(fire=True)
    throw = fire._replace(throw_kind=jnp.int32(0), throw_area=jnp.int32(5))
    _, carry = _step(level0_carry(), throw, 0.0, throw_point=jnp.asarray([10.0, 0.0, 0.0]), draw_seconds=held)
    _, carry = _step(carry, fire, 0.1, draw_seconds=held)
    assert float(carry.draw_ready_at) == pytest.approx(0.1 + draw)
    early, carry = _step(carry, fire, 0.1 + DRAW_SECONDS + 0.1, draw_seconds=held)
    assert not bool(early.fire)
    late, _ = _step(carry, fire, 0.1 + draw + 0.1, draw_seconds=held)
    assert bool(late.fire)
