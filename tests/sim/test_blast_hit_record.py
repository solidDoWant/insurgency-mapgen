"""The explosives hook records where the last blast that struck each agent went off, and when."""

from __future__ import annotations

import numpy as np

from mapgen.sim.explosive_use import ExplosiveCommand
from tests.sim.jax_support import corridor_map
from tests.sim.test_explosive_use import ALL_ON, FRAG_FUSE, _batch


def test_a_frag_records_its_place_and_tick_for_the_agent_it_struck() -> None:
    sim = corridor_map()
    batch, _ = _batch("jax", sim, (1, 6), [{"frag": 1}, {}], [ExplosiveCommand(0, 1, 0, "frag", 6)], features=ALL_ON)
    assert (np.asarray(batch.state["blast_hit_tick"]) == -1).all()
    for _ in range(FRAG_FUSE + 2):
        batch.step()
    ticks = np.asarray(batch.state["blast_hit_tick"])[0]
    assert ticks[1] == 1 + FRAG_FUSE
    centre = np.asarray(next(a.center for a in sim.areas if a.id == 6), np.float32)
    assert np.allclose(np.asarray(batch.state["blast_from"])[0, 1], centre)
