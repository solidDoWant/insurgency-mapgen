"""`test_side_by_side.py` for the environments of a training step. A file of its own: it shares no program with the
others, and one stage cannot hold them all in its time."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import jaxbatch, level2stage
from mapgen.sim.jaxbatch import JaxBatch, play_together
from mapgen.sim.level2stage import LEVEL2, Level2Environment
from mapgen.sim.sidebyside import play_alone
from tests.sim.support import load_world
from tests.sim.test_level2stage import FIXTURE
from tests.sim.test_level2stage import _config as training_config

BSP = FIXTURE / "fixture_checkpoint.bsp"


def _shapes_of(batch: JaxBatch) -> dict[str, Any]:
    """The shape of every input and every entry of the state, by name."""
    named = {
        f"{type(owner).__name__}{jax.tree_util.keystr(path)}": (leaf.shape, str(leaf.dtype))
        for owner in batch._owners()
        for path, leaf in jax.tree_util.tree_flatten_with_path(jaxbatch._device_inputs(owner))[0]
    }
    own = {type(h).__name__: state for h, state in zip(batch.hooks, batch.hook_state, strict=True)}
    states = {"core": batch.state} | own
    for owner, state in states.items():
        named |= {f"{owner}.{name}": (np.shape(v), str(v.dtype)) for name, v in jaxbatch._spec(state).items()}
    return named


@pytest.mark.parametrize(("kind", "side"), [("scripted", "attack"), ("stock", "attack"), ("model", "defend")])
def test_the_environments_of_a_training_step_on_one_map_can_all_play_together(
    kind: str, side: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever the seed draws (kits, team size, difficulty) it changes no shape, else each seed plays by itself."""
    monkeypatch.setattr(Level2Environment, "_kind", lambda *_: kind)
    monkeypatch.setattr(level2stage, "MID_SHARE", 0.0)
    level2: Any = {
        "level2_attackers": 6,
        "level2_exam_defenders": (15,),
        "level2_defender_range": (5, 25),
        "level2_rounds": 16,
    }
    stage = Level2Environment(training_config(tmp_path).model_copy(update=level2), tmp_path / "run", len(LEVEL2) - 1)
    state = stage.start(None)
    sim = load_world(BSP)
    first: Any = None
    for seed in range(100_003, 100_013):
        batch = play_alone(stage._episode(sim, side, seed, state, 0, 0))[0].batch
        shapes, together = _shapes_of(batch), play_together(batch)
        first = first or (shapes, together)
        differ = {n: (first[0].get(n), shapes.get(n)) for n in first[0] | shapes if first[0].get(n) != shapes.get(n)}
        assert differ == {}
        assert together == first[1]
