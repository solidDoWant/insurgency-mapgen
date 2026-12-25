"""`test_side_by_side.py` for a group whose commanders choose kits. A file of its own: it shares no program with the
others, and one stage cannot hold them all in its time."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import jaxbatch
from mapgen.sim.jaxbatch import FramesTogether
from mapgen.sim.kit_table import KIT_ROWS
from mapgen.sim.level2env import Level2Env, scripted_commander
from mapgen.sim.level2kits import KitCommander
from mapgen.sim.sidebyside import Playing, play_alone, play_side_by_side
from tests.sim import test_level2_kit_choice as kit_choice
from tests.sim.test_level2_cache import _tables
from tests.sim.test_side_by_side import SEEDS

# Environments of different servers play side by side.
pytestmark = pytest.mark.drawn_server


def _kit_round(seed: int, seconds: int) -> Playing[dict[str, Any]]:
    """The whole state of an environment whose commander chooses kits, another one after the first deaths."""
    # Kit tables of one size, as in training: without it each environment's tables, and so its programs, depend on the
    # kits that it drew.
    config = replace(kit_choice.CONFIG, knob_ranges={**kit_choice.KNOBS, "latency": (0.1, 0.9)}, kit_rows=KIT_ROWS)
    env = Level2Env(kit_choice._sim(), config, seed, explosive_tables=_tables())
    _, gun, launcher = kit_choice._names()
    lead = scripted_commander(env.sim_map, tables=env.tables)
    first, second = [(gun,), (gun, launcher)][:: 1 if seed % 2 else -1]
    chosen = []
    for k in range(seconds):
        yield from env.playing(KitCommander(lead, kit_choice._policy(env, *(first if k < 2 else second))))
        chosen.append(np.array(env.batch.state["chosen_kit_explosives"]))
        if k == 1 + seed % 2:
            kit_choice._kill(env, 0)
    # The bots chose, and chose other kits while it played: the launcher is an explosive, the gun alone is none.
    assert np.array(env.batch.state["kit_chosen"]).any()
    # A round that ended before the death asks nobody again, and some seeds' rounds end in their first seconds.
    assert (chosen[-1] != chosen[0]).any() or np.all(env.batch.state["round_over"])
    saved = env.save()
    return {**saved.arrays, "meta": np.array(repr(saved.meta))}


def test_a_group_whose_commanders_choose_kits_gives_the_bytes_of_each_environment_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    alone = [play_alone(_kit_round(seed, 5)) for seed in SEEDS]
    # The programs of the single plays are not the group's: kept, they and it need more memory than a stage has.
    jaxbatch.clear_loop_cache()
    jax.clear_caches()
    sizes, frames = set(), FramesTogether.frames

    def counted(self: FramesTogether, count: int, playing: Any = None) -> list[Iterator[int]]:
        sizes.add(len(self.batches))
        return frames(self, count, playing)

    monkeypatch.setattr(FramesTogether, "frames", counted)
    together = play_side_by_side([_kit_round(seed, 5) for seed in SEEDS], 4)
    assert sizes == {4}
    for one, other in zip(alone, together, strict=True):
        assert [k for k in one if one[k].dtype != other[k].dtype or one[k].tobytes() != other[k].tobytes()] == []
