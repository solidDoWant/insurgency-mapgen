"""What a bot carries when a new life begins. The parity guard compares the levels (see `test_parity_guard.py`).

Every bot of a world has used up its kit. Then its next life begins, with the next kit that the world deals. Levels 1
and 2 deal the same kits for the same seed, so all bots together carry the same again."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np

from mapgen.sim.jaxbatch import JaxBatch
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Env
from tests.sim import test_level1_drawn_kits as level1
from tests.sim import test_level2_drawn_kits as level2

SEED = 5
POINTS = 60


def _batch(level: str) -> JaxBatch:
    """The world of `level` with two teams of three in two rounds, one tick old."""
    # The last stage of level 2 plays the explosives. A kind that a level does not play has no count, so level 1 plays
    # the same kinds here.
    last = LEVEL2_STAGES[-1]
    if level == "level1":
        kinds = {"explosives": last.features.explosives, "flash": last.features.flash}
        stage = replace(level1.STAGE, features=replace(level1.STAGE.features, **kinds))
        env: Any = level1._env(seed=SEED, stage=stage, learners=3, opponents_count=3, kit_budget=POINTS)
    else:
        env = Level2Env(level2._sim(), replace(level2.CONFIG, stage=last, kit_budget=POINTS), SEED)
    batch: JaxBatch = env.batch
    batch.step()
    return batch


def _gun_state(batch: JaxBatch) -> Any:
    return next(own for own in batch.hook_state if "gun_clip" in own)


def carried(batch: JaxBatch) -> np.ndarray[Any, Any]:
    """What all bots together carry: the rounds and the magazines of the gun in hand and of every gun, the explosives,
    the armour and the weight."""
    guns, core = _gun_state(batch), batch.state
    names = ("gun_clip", "gun_mags", "gun_list_clip", "gun_list_mags")
    held = [np.asarray(guns[n], np.float64).sum() for n in names]
    worn = [np.asarray(core[n], np.float64).sum() for n in ("kit_armour", "kit_weight")]
    return np.asarray([*held, np.asarray(core["explosive_count"]).sum(), *worn])


def next_life(batch: JaxBatch, *, noticed: bool = True) -> np.ndarray[Any, Any]:
    """`carried` after every bot has used up its kit and begun its next life. Without `noticed` the batch does not see
    that a new life began."""
    guns = _gun_state(batch)
    for name in ("gun_clip", "gun_mags", "gun_list_clip", "gun_list_mags"):
        guns[name] = np.zeros_like(np.asarray(guns[name]))
    for state in (batch.state, *batch.hook_state):
        for name in ("explosive_count", "count"):
            if name in state:
                state[name] = np.zeros_like(np.asarray(state[name]))
    batch.state["respawns"] = np.asarray(batch.state["respawns"]) + 1
    if not noticed:
        batch.state["lives"] = np.asarray(batch.state["lives"]) + 1
    batch.step()
    return carried(batch)


def new_life(level: str) -> np.ndarray[Any, Any]:
    return next_life(_batch(level))


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "new_life_kit": (new_life, 0.001),
}
NO_LEVEL_0: tuple[str, ...] = ("new_life_kit",)
NO_LEVEL_2: dict[str, str] = {}
