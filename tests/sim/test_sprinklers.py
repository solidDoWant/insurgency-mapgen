"""A sprinkler on the ceiling puts out the fires under it."""

from __future__ import annotations

import json
import logging
import multiprocessing
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import sprinklers
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import ExplosiveCommand
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.regionmap import region_sim_map
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.support import new_batch
from tests.sim.test_explosive_use import _tables
from tests.sim.test_fire import FIRE_ON, NO_SPREAD, VALUES
from tests.sim.test_region_map import _region, _source

# The grenade hits once when it goes off, as in the game, and that starts the sprinkler.
LONG = replace(VALUES, lifetime=15.0, burst_damage=3.0, burst_radius=240.0)
# The middle of area 6 of the corridor, which the molotov is thrown at.
OVER = (550.0, 50.0, 180.0, 0.0)


def _burning(sprinkler: tuple[float, float, float, float] | None, monkeypatch: pytest.MonkeyPatch) -> tuple[int, int]:
    """The first and the last tick of a molotov's fire in area 6 with this sprinkler, at most 60 ticks later."""
    sim = corridor_map()
    monkeypatch.setattr(sprinklers, "_LEARNED", {})
    if sprinkler is not None:
        sprinklers._LEARNED[sim.map_name] = np.asarray([sprinkler], np.float32)
    command = ExplosiveCommand(0, 1, 0, "fire", 6)
    hook = JaxExplosives(
        _tables(sim), [{"fire": 1}, {}], [command], features=FIRE_ON, fire_values=LONG, launcher_spread=NO_SPREAD
    )
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    batch = new_batch("jax", sim, agents, seed=1, rounds=1, time_limit=60.0, hooks=(hook,), ends_on_arrival=False)
    burns: list[int] = []
    while len(burns) < 60:
        batch.step()
        if int(np.asarray(batch.state["fire_start"]).max()) >= 0:
            burns.append(int(batch.tick))
        elif burns or int(batch.tick) > 200:
            break
    return burns[0], burns[-1]


def test_a_fire_under_a_sprinkler_goes_out_three_seconds_after_it_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    first, last = _burning(OVER, monkeypatch)
    # The first look comes one second after the grenade's hit starts the sprinkler, and the fire dies two seconds later.
    assert (last - first + 1) * TICK == pytest.approx(3.0)
    # Beside the square, or over another floor: the fire burns on.
    for other in (None, (OVER[0] + 113.0, *OVER[1:]), (*OVER[:2], 400.0, 200.0)):
        first, last = _burning(other, monkeypatch)
        assert last - first + 1 == 60


def test_a_region_of_a_map_has_the_sprinklers_over_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Level 1 plays a region, which has a name of its own. Areas 13 to 17 reach from x 1260 to 1740."""
    over, far = (1500.0, 0.0, 180.0, 0.0), (1000.0, 0.0, 180.0, 0.0)
    source = _source()
    monkeypatch.setattr(sprinklers, "_LEARNED", {source.map_name: np.asarray([over, far], np.float32)})
    cut = region_sim_map(source, _region((13, 14, 15, 16, 17)))
    assert cut.map_name != source.map_name
    command = ExplosiveCommand(0, 1, 0, "fire", 14)
    hook = JaxExplosives(
        _tables(cut), [{"fire": 1}, {}], [command], features=FIRE_ON, fire_values=LONG, launcher_spread=NO_SPREAD
    )
    agents = [AgentSpec(ATTACK, ((13,),)), AgentSpec(DEFEND, ((17,),))]
    new_batch("jax", cut, agents, seed=1, rounds=1, time_limit=60.0, hooks=(hook,), ends_on_arrival=False)
    found = np.asarray(hook._sprinklers)
    np.testing.assert_array_equal(found[np.isfinite(found).all(axis=1)], [over])


def test_the_second_hit_that_is_not_fire_breaks_a_sprinkler() -> None:
    off, none = jnp.asarray([-1]), jnp.asarray([0])
    yes, no = jnp.asarray([True]), jnp.asarray([False])
    start, hits = sprinklers.hit(off, none, no, yes, 5)
    assert (int(start[0]), int(hits[0])) == (5, 1)
    # A fire that burns on does not start it again, and after 30 s it is off.
    start, hits = sprinklers.hit(start, hits, yes, no, 100)
    assert int(start[0]) == 5
    assert int(sprinklers.hit(start, hits, no, no, 305)[0][0]) == -1
    assert int(sprinklers.hit(start, hits, yes, no, 305)[0][0]) == 305
    start, hits = sprinklers.hit(start, hits, no, yes, 110)
    assert (int(start[0]), int(hits[0])) == (-1, 2)
    assert int(sprinklers.hit(start, hits, yes, no, 120)[0][0]) == -1


def test_a_map_gets_the_sprinklers_of_the_file_beside_its_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(sprinklers, "_LEARNED", {})
    document: dict[str, Any] = {"schema_version": 1, "map": "embassy_coop", "sprinklers": [list(OVER), [9e3, 0, 9, 0]]}
    (tmp_path / f"embassy_coop{sprinklers.SUFFIX}").write_text(json.dumps(document), encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        sprinklers.learn(tmp_path, ["embassy_coop", "market_coop", "ministry_coop"])
    assert [r.args[0] for r in caplog.records if isinstance(r.args, tuple)] == ["ministry_coop"]
    assert np.isfinite(sprinklers.of_map("embassy_coop")).all(axis=1).sum() == 2
    near = sprinklers.of_map("embassy_coop", (0.0, 0.0), (1000.0, 100.0))
    np.testing.assert_array_equal(near[0], OVER)
    assert np.isinf(near[1:]).all()
    with pytest.raises(sprinklers.SprinklerError):
        sprinklers.parse({**document, "schema_version": 2})


def _nothing(*_args: Any) -> None:
    """A start of a process that does nothing of its own."""


def test_a_new_process_knows_the_sprinklers_that_this_one_has_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sprinklers, "_LEARNED", {"some_map": np.asarray([OVER], np.float32)})
    spawn = multiprocessing.get_context("spawn")
    found = {}
    for start in (_nothing, sprinklers.shared(_nothing)):
        with ProcessPoolExecutor(1, mp_context=spawn, initializer=start) as pool:
            found[start is _nothing] = pool.submit(sprinklers.of_map, "some_map").result()
    assert np.isinf(found[True]).all()
    np.testing.assert_array_equal(found[False], sprinklers.of_map("some_map"))
    np.testing.assert_array_equal(found[False][0], OVER)


@pytest.mark.parametrize(("file", "pools"), [("level1exam", 2), ("level1team", 1), ("level2exam", 1)])
def test_every_pool_that_plays_rounds_shares_the_sprinklers(file: str, pools: int) -> None:
    source = (Path(sprinklers.__file__).parent / f"{file}.py").read_text(encoding="utf-8")
    assert re.findall(r"initializer=([\w.]+)\(", source) == ["sprinklers.shared"] * pools
    assert source.count('get_context("spawn")') == pools
